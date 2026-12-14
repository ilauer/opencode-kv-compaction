// Core KV-compaction flow, independent of the OpenCode runtime so it can be
// exercised standalone (see /tmp/opencode/plugin-hook-test.ts).
//
// Alignment matters: the edit positions p0/p1 are positions in the slot's
// rendered prompt. The slot's prompt is the exact OpenAI chat body the runtime
// sent, so we align on that captured wire body whenever possible. Re-rendering
// the hook's message objects is only a fallback, and it is lossy (tool results,
// tool calls and reasoning parts are not reproduced), hence the guard below.
import { countChatTokens, countChatTokensFull, countHeadSpecialTokens, countTokens, getContextSize, getSlots, HttpError, kvEdit, type KvEditResult } from "./kv"

export interface CompactEvent {
	sessionID: string
	model: { providerID: string; id: string }
	system: Array<{ text?: string }>
	messages: Array<{ role?: string; content?: ReadonlyArray<Record<string, unknown>> }>
	/** Tools registered for the request (hook event shape). */
	tools?: Record<string, { description?: string; input?: unknown }>
	/** Set to record the compaction and skip the model request. */
	result?: { summary: string; metadata?: Record<string, unknown> }
}

/** Last OpenAI chat body the runtime sent for the session (wire capture). */
export interface WireRequest {
	messages: Array<{ role?: string; content?: unknown; tool_calls?: unknown }>
	tools?: Array<Record<string, unknown>>
}

export interface CompactDeps {
	baseUrl: string
	keepTokens: number
	/**
	 * Fraction of the server context at which the plugin stops editing the KV
	 * and falls back to standard (wire-rewriting) compaction. KV edits keep the
	 * wire append-only and free positions in the model's view, but they do not
	 * reclaim KV positions: depth grows with the wire until a real compaction.
	 * Default: 0.85.
	 */
	maxContextRatio?: number
	slotId?: number
	/** Summarize a conversation segment; returns the summary text. */
	generate: (prompt: string, model: CompactEvent["model"]) => Promise<string>
	log: (msg: string) => void
	/** Exact body of the last primary request for this session, if captured. */
	wire?: WireRequest
}

interface ChatMsg {
	role: string
	content: string
}

export function textOf(msg: { content?: ReadonlyArray<Record<string, unknown>> }): string {
	if (!Array.isArray(msg.content)) return ""
	return msg.content
		.filter((p) => p.type === "text" && typeof p.text === "string")
		.map((p) => p.text as string)
		.join("\n")
}

export function toChatMsgs(messages: ReadonlyArray<{ role?: string; content?: ReadonlyArray<Record<string, unknown>> }>): ChatMsg[] {
	const out: ChatMsg[] = []
	for (const m of messages) {
		const text = textOf(m as { content?: ReadonlyArray<Record<string, unknown>> })
		if (!text) continue // messages without text parts are skipped
		out.push({ role: m.role ?? "user", content: text })
	}
	return out
}

/**
 * True when the hook's message objects cannot be re-rendered faithfully: tool
 * calls, tool results, attachments or reasoning parts are not reproduced by
 * `toChatMsgs`, so token positions computed from them would be shifted.
 */
export function hasNonTextParts(event: CompactEvent): boolean {
	return event.messages.some((m) => {
		const role = m.role ?? "user"
		if (role !== "user" && role !== "assistant") return true
		if (!Array.isArray(m.content)) return false
		return m.content.some((p) => {
			const type = p && typeof p === "object" ? String((p as Record<string, unknown>).type ?? "text") : "text"
			return type !== "text"
		})
	})
}

/** Hook tool shape -> OpenAI wire tool shape (verified to render identically). */
export function toOaiTools(tools?: CompactEvent["tools"]): Array<Record<string, unknown>> {
	if (!tools) return []
	return Object.entries(tools).map(([name, t]) => ({
		type: "function",
		function: {
			name,
			description: t.description ?? "",
			parameters: t.input ?? {},
		},
	}))
}

/** Flatten one wire message to the text that will be summarized. */
function wireText(msg: WireRequest["messages"][number]): string {
	const c = msg.content
	let text = ""
	if (typeof c === "string") text = c
	else if (Array.isArray(c)) {
		text = c
			.map((p) => (p && typeof p === "object" && "text" in p ? String((p as Record<string, unknown>).text ?? "") : ""))
			.join("\n")
	}
	if (msg.tool_calls) text += `\n[tool_calls] ${JSON.stringify(msg.tool_calls)}`
	return text
}

/**
 * Find the cut point: the smallest prefix length i such that
 * count(system + messages[0..i)) >= total - keepTokens.
 */
async function findCut(
	baseUrl: string,
	systemMsg: ChatMsg | null,
	msgs: ChatMsg[],
	tools: ReadonlyArray<Record<string, unknown>>,
	total: number,
	keepTokens: number,
	log: (msg: string) => void,
): Promise<{ cut: number; p1: number }> {
	const target = total - keepTokens
	const prefix = (i: number) => (systemMsg ? [systemMsg, ...msgs.slice(0, i)] : msgs.slice(0, i))
	for (let i = 1; i <= msgs.length; i++) {
		const n = await countChatTokens(baseUrl, prefix(i), tools)
		if (n >= target) {
			log(`cut at message ${i}/${msgs.length}: prefix=${n} tokens (target=${target}, total=${total})`)
			return { cut: i, p1: n }
		}
	}
	return { cut: msgs.length, p1: total }
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

// How long to keep polling for the expected prompt hash to appear on a slot.
// The compaction hook often fires before the turn's request has landed on a
// slot; observed hook-to-land deltas were 0.4–2.6 s, so ~6 s leaves margin.
const LANDING_POLL_MS = 200
const LANDING_ATTEMPTS = 30

/**
 * Find the slot that holds this session's last request.
 *
 * Primary match is the rendered-prompt hash: the slot's `prompt_hash` covers
 * exactly the prompt portion of its KV (generated tokens excluded), the same
 * token list the count endpoint hashes, so an exact match identifies the
 * session's KV even when several slots hold similar-sized prompts. When the
 * server reports hashes but none match, this session's prompt is not cached in
 * an idle slot (or another request took it); editing any other slot would
 * corrupt it, so we give up instead of guessing.
 *
 * When the matching slot is still `is_processing` (the HTTP stream outlives
 * message persistence) we wait for it to finish — up to ~20 s, since a turn's
 * stream may still be draining. When no slot carries the hash yet the hook
 * usually fired before this turn's request landed on a slot (observed deltas
 * up to ~2.6 s), so we poll briefly (~6 s) before concluding the KV was
 * evicted or taken by another request and refusing.
 *
 * Fallback (servers without hashes): the slot's `n_prompt_tokens` is the
 * rendered prompt plus the tokens it generated, so it matches `wireTotal` from
 * above within the generation length — only accept slots at or above
 * `wireTotal - tol`. Right after a turn the slot may still be marked
 * `is_processing`, so retry briefly before giving up.
 */
async function findSessionSlot(deps: CompactDeps, wireTotal: number, expectedHash?: string) {
	const { baseUrl, log } = deps
	const tol = 128
	// hash path waits longer (stream drain); heuristic path gives up quickly
	const maxAttempts = expectedHash ? 100 : 15
	let landMisses = 0
	for (let attempt = 0; attempt < maxAttempts; attempt++) {
		const slots = await getSlots(baseUrl)
		if (deps.slotId != null) {
			const s = slots.find((x) => x.id === deps.slotId)
			return s && !s.is_processing ? s : null
		}
		const describe = (list: typeof slots) =>
			list.map((s) => `${s.id}:${s.n_prompt_tokens}${s.is_processing ? "*" : ""}${s.prompt_hash ? `#${s.prompt_hash.slice(0, 8)}` : ""}`).join(",")

		if (expectedHash) {
			const byHash = slots.find((s) => s.prompt_hash === expectedHash)
			if (byHash && !byHash.is_processing) {
				log(`slot match by prompt_hash: id=${byHash.id} n_prompt_tokens=${byHash.n_prompt_tokens} hash=${expectedHash.slice(0, 12)}`)
				return byHash
			}
			if (byHash) {
				// the slot holds this session's prompt but its stream is still open:
				// wait for it to go idle (bounded), logging progress sparingly
				if (attempt < maxAttempts - 1) {
					if (attempt === 25) log(`slot ${byHash.id} holds the prompt but is still processing; waiting for the stream to drain`)
					await sleep(200)
					continue
				}
				log(`slot ${byHash.id} still processing after ~20s; giving up on KV edit`)
				return null
			}
			if (slots.some((s) => s.prompt_hash)) {
				// hashes reported, none carries ours. Usually the request just
				// hasn't landed yet (hook fires early): poll briefly before
				// concluding the KV was evicted or taken by another request.
				if (landMisses === 0) {
					log(`no slot with prompt_hash=${expectedHash.slice(0, 12)} yet; waiting for the request to land (slots=${describe(slots)})`)
				}
				landMisses++
				if (landMisses < LANDING_ATTEMPTS) {
					await sleep(LANDING_POLL_MS)
					continue
				}
				log(`no slot with prompt_hash=${expectedHash.slice(0, 12)} after ~${(LANDING_ATTEMPTS * LANDING_POLL_MS) / 1000}s (slots=${describe(slots)})`)
				return null
			}
			// no slot reports hashes: fall through to the count heuristic below
		}
		// the heuristic path keeps its own short budget (~3 s) even when reached
		// after the hash path, which waits far longer for a draining stream
		if (attempt >= 15) return null

		const cands = slots
			.filter((s) => !s.is_processing && s.n_prompt_tokens >= wireTotal - tol && s.n_prompt_tokens <= wireTotal + tol + 4096)
			.sort((a, b) => Math.abs(a.n_prompt_tokens - wireTotal) - Math.abs(b.n_prompt_tokens - wireTotal))
		const best = cands[0]
		if (best) {
			log(
				`slot match: id=${best.id} n_prompt_tokens=${best.n_prompt_tokens} (wire=${wireTotal}, all=${describe(slots)})`,
			)
			return best
		}
		if (attempt === 0) {
			log(`waiting for slot: wire=${wireTotal} slots=${describe(slots)}`)
		}
		await sleep(200)
	}
	return null
}

/** Shared tail: pick the slot, gate on depth, summarize, edit. */
export async function finishCompaction(
	deps: CompactDeps,
	event: CompactEvent,
	args: { p0: number; p1: number; wireTotal: number; rawTotal?: number; droppedText: string; align: string; detail: string; promptHash?: string },
): Promise<string> {
	const { baseUrl, log } = deps
	const { p0, p1 } = args
	const span = p1 - p0
	if (span <= 0) return `skip: empty span (p0=${p0}, p1=${p1})`
	log(`span [${p0}, ${p1}) = ${span} tokens; ${args.detail}`)

	// Pick the slot that holds this session's prompt (not just the fullest slot:
	// other sessions' slots can be larger, and ours is still `is_processing`
	// while the response stream is open).
	const slot = await findSessionSlot(deps, args.wireTotal, args.promptHash)
	if (!slot) return `skip: no idle slot holding this session's prompt (wire=${args.wireTotal})`
	if (slot.n_prompt_tokens < p1) return `skip: slot ${slot.id} cached ${slot.n_prompt_tokens} tokens (< p1=${p1})`

	// KV edits do not reclaim KV positions: the wire stays append-only and the
	// slot keeps one cell per wire token, so depth grows with the session while
	// only the model-visible view shrinks. Near the context limit, hand back to
	// standard compaction so the wire (and the depth) is rewritten. Do this with
	// headroom: the standard summarization request itself carries the transcript.
	//
	// Gate on the slot's own n_ctx, not the server-wide context: with -np > 1 the
	// server splits the global context across slots and rejects any prompt longer
	// than one slot's share (this is what produced the 48,684 > 41,472 overflow).
	// /props may report the global size or be absent, so the per-slot value from
	// /slots wins; the raw-wire count is included in the depth because the
	// flattened render underestimates the real prompt by hundreds of tokens.
	const maxContextRatio = deps.maxContextRatio ?? 0.85
	const ctx = slot.n_ctx && slot.n_ctx > 0 ? slot.n_ctx : await getContextSize(baseUrl).catch(() => 0)
	const depth = Math.max(slot.n_prompt_tokens, p1, args.rawTotal ?? 0)
	if (ctx > 0 && depth > ctx * maxContextRatio) {
		return `skip: KV depth ${depth} near per-slot context ${ctx} (ratio ${maxContextRatio}); falling back to standard compaction to reclaim positions`
	}
	log(`editing slot ${slot.id} (n_prompt_tokens=${slot.n_prompt_tokens})`)

	// Summarize the compacted span with the session's model.
	// The segment can contain direct questions (and their answers). Without an
	// explicit instruction the model sometimes just answers the last question
	// instead of summarizing, which yields a near-empty "summary".
	const prompt =
		`Write a self-contained summary of an earlier part of this conversation, for use as context later. ` +
		`Preserve facts, decisions, file paths, code identifiers, commands, errors, and open tasks. ` +
		`Do not answer questions that appear in the text and do not continue the conversation; summarize it. ` +
		`Aim for 100-300 words. This summary replaces about ${span} tokens of context.\n\n` +
		`Conversation segment:\n\n${args.droppedText}`
	const summary = await deps.generate(prompt, event.model)

	// Enforce len(summary) <= p1 - p0 (server enforces too; pre-check avoids a wasted edit).
	const nSummary = await countTokens(baseUrl, summary)
	if (nSummary > span) return `skip: summary too long (${nSummary} tokens > span ${span})`
	log(`summary: ${nSummary} tokens (span ${span}) ${JSON.stringify(summary.slice(0, 80))}`)

	// Fail soft on a degenerate summary: a couple of tokens cannot stand in for a
	// large span, and applying it would silently drop the session's context. Hand
	// back to standard compaction, which summarizes with the runtime's own prompt.
	if (summary.trim().length === 0) return "skip: empty summary; falling back to standard compaction"
	if (span >= 256 && nSummary < 8) {
		return `skip: degenerate summary (${nSummary} tokens for a ${span}-token span: ${JSON.stringify(summary.slice(0, 40))}); falling back to standard compaction`
	}

	// Direct the KV edit.
	// Fail soft on the server's deterministic rejections: 400 (invalid request),
	// 501 (configuration not supported) and 500 (slot failure) come from server
	// state or config, so the event-alignment retry would hit the same rejection
	// after paying for a second summarize call. Hand back to standard compaction
	// instead. Anything else (network errors, transient 5xx) keeps the existing
	// throw-and-retry behavior.
	let res: KvEditResult
	try {
		res = await kvEdit(baseUrl, { id_slot: slot.id, p0, p1, summary })
	} catch (err) {
		const status = err instanceof HttpError ? err.status : undefined
		if (status === 400 || status === 500 || status === 501) {
			return `skip: kv/edit rejected with HTTP ${status} (${err instanceof Error ? err.message : String(err)}); falling back to standard compaction`
		}
		throw err
	}
	log(
		`kv/edit ok: slot=${res.id_slot} summary_tokens=${res.n_summary_tokens} ` +
			`repaired=${res.n_tokens_repaired} reprefilled=${res.reprefilled} t_ms=${res.t_ms.toFixed(1)}`,
	)

	// The server hashes the slot's prompt before applying the edit. A mismatch
	// means another request was processed on the slot between the count and the
	// edit, so the edit acted on a stale KV: the slot is now inconsistent, but
	// our session's KV is untouched — hand back to standard compaction.
	if (args.promptHash && res.prompt_hash && res.prompt_hash !== args.promptHash) {
		return `skip: slot ${slot.id} prompt_hash changed under us (edit hash=${res.prompt_hash.slice(0, 12)} != expected=${args.promptHash.slice(0, 12)}); falling back to standard compaction`
	}

	// Record the compaction; OpenCode skips the model call.
	event.result = { summary, metadata: { kvEdit: { slot: slot.id, p0, p1, span, nSummary, align: args.align } } }
	return `ok: edited slot ${slot.id} [${p0}, ${p1}) with ${nSummary}-token summary (${args.align} alignment)`
}

/** Exact path: align on the captured wire body. */
async function runWireCompaction(deps: CompactDeps, event: CompactEvent, wire: WireRequest): Promise<string> {
	const { baseUrl, keepTokens, log } = deps
	if (!Array.isArray(wire.messages) || wire.messages.length < 2) return "skip: wire transcript too short"

	const msgs: ChatMsg[] = wire.messages.map((m) => ({ role: String(m.role ?? "user"), content: wireText(m) }))
	const tools = wire.tools ?? []
	const total = await countChatTokens(baseUrl, msgs, tools)
	log(`wire transcript: ${msgs.length} messages, ${total} rendered tokens (${tools.length} tools)`)

	// Expected slot hash: have the server render the RAW wire body (structured
	// content and tool_calls fields included — the flattening above is lossy and
	// would hash a different token list). This renders exactly the tokens the
	// slot holds for the captured request.
	let promptHash: string | undefined
	let rawTotal: number | undefined
	try {
		const full = await countChatTokensFull(baseUrl, wire.messages, tools)
		promptHash = full.prompt_hash
		rawTotal = full.tokens
		if (promptHash && full.tokens !== total) {
			log(`note: raw-wire render is ${full.tokens} tokens vs flattened ${total} (flattening is lossy)`)
		}
	} catch (err) {
		log(`raw-wire hash unavailable (${err instanceof Error ? err.message : String(err)}); falling back to count matching`)
	}

	// Leading system messages (system + tool schemas) are the anchored head.
	let nSys = 0
	while (nSys < msgs.length && msgs[nSys].role === "system") nSys++
	const head = await countHeadSpecialTokens(baseUrl)
	const sysTokens = nSys > 0 ? await countChatTokens(baseUrl, msgs.slice(0, nSys), tools) : 0
	const p0 = Math.max(sysTokens, head)

	const target = total - keepTokens
	if (target <= p0) return `skip: keepTokens=${keepTokens} leaves nothing to compact (target=${target}, p0=${p0})`

	// Binary search the smallest message prefix whose rendered size reaches target.
	let lo = nSys + 1
	let hi = msgs.length
	let cut = -1
	let p1 = 0
	while (lo <= hi) {
		const mid = (lo + hi) >> 1
		const n = await countChatTokens(baseUrl, msgs.slice(0, mid), tools)
		if (n >= target) {
			cut = mid
			p1 = n
			hi = mid - 1
		} else {
			lo = mid + 1
		}
	}
	if (cut < 0) return "skip: wire cut not found"
	log(`wire cut at message ${cut}/${msgs.length}: prefix=${p1} tokens (target=${target}, total=${total})`)

	const droppedText = msgs
		.slice(nSys, cut)
		.map((m) => `[${m.role}] ${m.content}`)
		.join("\n\n")
	return finishCompaction(deps, event, {
		p0,
		p1,
		wireTotal: total,
		rawTotal,
		droppedText,
		align: "wire",
		detail: `wire cut at ${cut}/${msgs.length}`,
		promptHash,
	})
}

/** Fallback path: re-render the hook's message objects (text transcripts only). */
async function runEventCompaction(deps: CompactDeps, event: CompactEvent): Promise<string> {
	const { baseUrl, keepTokens, log } = deps

	if (hasNonTextParts(event)) {
		return "skip: transcript has non-text parts (tool calls/results); exact wire alignment unavailable"
	}

	// 1. Flatten the transcript being summarized.
	const sysText = event.system
		.map((p) => (typeof p.text === "string" ? p.text : ""))
		.join("\n")
		.trim()
	const systemMsg: ChatMsg | null = sysText ? { role: "system", content: sysText } : null
	const msgs = toChatMsgs(event.messages)
	if (msgs.length < 2) return "skip: transcript too short"

	// 2. Align: rendered token counts via the server's own template, tools included.
	const tools = toOaiTools(event.tools)
	const withSystem = systemMsg ? [systemMsg, ...msgs] : msgs
	const total = await countChatTokens(baseUrl, withSystem, tools)
	log(`transcript: ${msgs.length} messages, ${total} rendered tokens (${tools.length} tools)`)

	const { cut, p1 } = await findCut(baseUrl, systemMsg, msgs, tools, total, keepTokens, log)
	if (cut >= msgs.length) return "skip: nothing to compact (cut reached transcript end)"

	// p0 = position right after the system block (system text + tool schemas).
	// Never let the edit cover the leading special tokens (e.g. Gemma 4's <bos>):
	// without a system message p0 would be 0 and clobber the anchor, which makes
	// anchor-requiring architectures incoherent after the edit.
	const head = await countHeadSpecialTokens(baseUrl)
	const p0 = systemMsg ? Math.max(await countChatTokens(baseUrl, [systemMsg], tools), head) : head

	const droppedText = msgs.slice(0, cut).map((m) => `[${m.role}] ${m.content}`).join("\n\n")
	return finishCompaction(deps, event, {
		p0,
		p1,
		wireTotal: total,
		droppedText,
		align: "event",
		detail: `event cut at ${cut}/${msgs.length}`,
	})
}

/**
 * Run one KV-assisted compaction. Mutates `event.result` on success; on any
 * problem leaves it unset so OpenCode falls back to normal compaction.
 * Returns a short status string for logging/tests.
 */
export async function runKvCompaction(deps: CompactDeps, event: CompactEvent): Promise<string> {
	if (deps.wire) {
		try {
			return await runWireCompaction(deps, event, deps.wire)
		} catch (err) {
			deps.log(`wire alignment failed, trying event alignment: ${err instanceof Error ? err.message : String(err)}`)
		}
	}
	return runEventCompaction(deps, event)
}
