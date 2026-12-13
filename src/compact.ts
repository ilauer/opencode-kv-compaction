// Core KV-compaction flow, independent of the OpenCode runtime so it can be
// exercised standalone (see /tmp/opencode/plugin-hook-test.ts).
import { countChatTokens, countHeadSpecialTokens, countTokens, getContextSize, getSlots, kvEdit } from "./kv"

export interface CompactEvent {
	sessionID: string
	model: { providerID: string; id: string }
	system: Array<{ text?: string }>
	messages: Array<{ role?: string; content?: ReadonlyArray<Record<string, unknown>> }>
	/** Set to record the compaction and skip the model request. */
	result?: { summary: string; metadata?: Record<string, unknown> }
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
		if (!text) continue // v1 limitation: messages without text parts are skipped
		out.push({ role: m.role ?? "user", content: text })
	}
	return out
}

/**
 * Find the cut point: the smallest prefix length i such that
 * count(system + messages[0..i)) >= total - keepTokens.
 */
async function findCut(
	baseUrl: string,
	systemMsg: ChatMsg | null,
	msgs: ChatMsg[],
	total: number,
	keepTokens: number,
	log: (msg: string) => void,
): Promise<{ cut: number; p1: number }> {
	const target = total - keepTokens
	const prefix = (i: number) => (systemMsg ? [systemMsg, ...msgs.slice(0, i)] : msgs.slice(0, i))
	for (let i = 1; i <= msgs.length; i++) {
		const n = await countChatTokens(baseUrl, prefix(i))
		if (n >= target) {
			log(`cut at message ${i}/${msgs.length}: prefix=${n} tokens (target=${target}, total=${total})`)
			return { cut: i, p1: n }
		}
	}
	return { cut: msgs.length, p1: total }
}

/**
 * Run one KV-assisted compaction. Mutates `event.result` on success; on any
 * problem leaves it unset so OpenCode falls back to normal compaction.
 * Returns a short status string for logging/tests.
 */
export async function runKvCompaction(deps: CompactDeps, event: CompactEvent): Promise<string> {
	const { baseUrl, keepTokens, log } = deps

	// 1. Flatten the transcript being summarized.
	const sysText = event.system
		.map((p) => (typeof p.text === "string" ? p.text : ""))
		.join("\n")
		.trim()
	const systemMsg: ChatMsg | null = sysText ? { role: "system", content: sysText } : null
	const msgs = toChatMsgs(event.messages)
	if (msgs.length < 2) return "skip: transcript too short"

	// 2. Align: rendered token counts via the server's own template.
	const withSystem = systemMsg ? [systemMsg, ...msgs] : msgs
	const total = await countChatTokens(baseUrl, withSystem)
	log(`transcript: ${msgs.length} messages, ${total} rendered tokens`)

	const { cut, p1 } = await findCut(baseUrl, systemMsg, msgs, total, keepTokens, log)
	if (cut >= msgs.length) return "skip: nothing to compact (cut reached transcript end)"

	// p0 = position right after the system block. Never let the edit cover the
	// leading special tokens (e.g. Gemma 4's <bos>): without a system message
	// p0 would be 0 and clobber the anchor, which makes anchor-requiring
	// architectures incoherent after the edit. countChatTokens already includes
	// the template's specials (the server counts with add_special=true); the
	// empty-string probe covers the no-system case.
	const head = await countHeadSpecialTokens(baseUrl)
	const p0 = systemMsg ? Math.max(await countChatTokens(baseUrl, [systemMsg]), head) : head
	const span = p1 - p0
	if (span <= 0) return `skip: empty span (p0=${p0}, p1=${p1})`
	log(`span [${p0}, ${p1}) = ${span} tokens over ${cut}/${msgs.length} messages`)

	// 3. Pick the slot to edit.
	const slots = await getSlots(baseUrl)
	const slot =
		deps.slotId != null
			? slots.find((s) => s.id === deps.slotId)
			: slots
					.filter((s) => !s.is_processing && s.n_prompt_tokens > 0)
					.sort((a, b) => b.n_prompt_tokens - a.n_prompt_tokens)[0]
	if (!slot) return "skip: no suitable slot found"
	if (slot.n_prompt_tokens < p1) return `skip: slot ${slot.id} cached ${slot.n_prompt_tokens} tokens (< p1=${p1})`

	// KV edits do not reclaim KV positions: the wire stays append-only and the
	// slot keeps one cell per wire token, so depth grows with the session while
	// only the model-visible view shrinks. Near the context limit, hand back to
	// standard compaction so the wire (and the depth) is rewritten. Do this with
	// headroom: the standard summarization request itself carries the transcript.
	const maxContextRatio = deps.maxContextRatio ?? 0.85
	const ctx = await getContextSize(baseUrl).catch(() => 0)
	const depth = Math.max(slot.n_prompt_tokens, total)
	if (ctx > 0 && depth > ctx * maxContextRatio) {
		return `skip: KV depth ${depth} near context ${ctx} (ratio ${maxContextRatio}); falling back to standard compaction to reclaim positions`
	}
	log(`editing slot ${slot.id} (n_prompt_tokens=${slot.n_prompt_tokens})`)

	// 4. Summarize the compacted span with the session's model.
	const oldText = msgs.slice(0, cut).map((m) => `[${m.role}] ${m.content}`).join("\n\n")
	const prompt =
		`Summarize the following conversation segment for continuity. ` +
		`Preserve decisions, file paths, code identifiers, and open tasks. ` +
		`Be concise; the summary replaces these ${span} tokens in the model's KV cache.\n\n${oldText}`
	const summary = await deps.generate(prompt, event.model)

	// 5. Enforce len(summary) <= p1 - p0 (server enforces too; pre-check avoids a wasted edit).
	const nSummary = await countTokens(baseUrl, summary)
	if (nSummary > span) return `skip: summary too long (${nSummary} tokens > span ${span})`
	log(`summary: ${nSummary} tokens (span ${span})`)

	// 6. Direct the KV edit.
	const res = await kvEdit(baseUrl, { id_slot: slot.id, p0, p1, summary })
	log(
		`kv/edit ok: slot=${res.id_slot} summary_tokens=${res.n_summary_tokens} ` +
			`repaired=${res.n_tokens_repaired} reprefilled=${res.reprefilled} t_ms=${res.t_ms.toFixed(1)}`,
	)

	// 7. Record the compaction; OpenCode skips the model call.
	event.result = { summary, metadata: { kvEdit: { slot: slot.id, p0, p1, span, nSummary } } }
	return `ok: edited slot ${slot.id} [${p0}, ${p1}) with ${nSummary}-token summary`
}