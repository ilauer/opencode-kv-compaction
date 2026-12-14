import { appendFileSync, mkdirSync } from "node:fs"
import { dirname } from "node:path"
import { Plugin } from "@opencode/plugin"
import { runKvCompaction } from "./compact"
import { beginTurnWatch, noteCompactionHook, type SlotWatchOptions } from "./slotwatch"

// ---------------------------------------------------------------------------
// Options (opencode.json: { "plugins": [{ "package": "...", "options": {...} }] })
// ---------------------------------------------------------------------------

export interface KvCompactionOptions {
	/** Base URL of the patched llama-server. Default: http://127.0.0.1:8080 */
	serverUrl?: string
	/** Pin the slot to edit. Default: auto-pick (busiest idle slot with cached KV). */
	slotId?: number
	/**
	 * Tokens of the transcript tail to keep uncompacted. Default: 512 (matches
	 * the server's default --kv-repair-window). A larger tail stays
	 * stale-contextualized after the edit: the repair window only refreshes the
	 * first --kv-repair-window tokens after the edited span, so facts from the
	 * compacted span can no longer be recalled from a long kept tail. Raise it
	 * only together with --kv-repair-window, and expect the edit to cost a
	 * re-prefill of the tail (see README, Benchmarks).
	 */
	keepTokens?: number
	/**
	 * Fraction of the server context at which to stop editing the KV and fall
	 * back to standard compaction, which rewrites the wire and reclaims KV
	 * positions. KV compaction keeps the wire append-only, so without this the
	 * session would hit the server's context limit. Default: 0.85.
	 */
	maxContextRatio?: number
	/** Master switch. Default: true. */
	enabled?: boolean
	/** Verbose logging to the OpenCode log. Default: true. */
	verbose?: boolean
	/**
	 * Optional file that receives the same log lines (best effort, appended).
	 * The OpenCode server keeps plugin stdout, so this is the only reliable way
	 * to observe hook activity. Default: /tmp/opencode/kv-compaction.log
	 */
	logFile?: string
	/**
	 * Debug: mirror each outgoing primary model request body (system/messages/
	 * tools, as sent on the wire) to `wireFile`. Alignment always uses the
	 * in-memory body; this only helps when inspecting what the runtime sent.
	 * Only requests from llama.cpp-backed providers are mirrored.
	 */
	captureWire?: boolean
	/** Capture file for `captureWire`. Default: /tmp/opencode/kv-wire.log */
	wireFile?: string
	/**
	 * Debug: sample GET /slots between each primary request and the session's
	 * next turn event, recording every slot's id_task, token counts and
	 * prompt_hash as JSON lines in `slotWatchFile`. Used to trace when a slot
	 * loses the session's prompt_hash (reuse, clear, or never assigned).
	 * Default: false.
	 */
	slotWatch?: boolean
	/** Sample file for `slotWatch`. Default: /tmp/opencode/kv-slotwatch.log */
	slotWatchFile?: string
}

export default Plugin.define({
	id: "kv-compaction",
	async setup(ctx) {
		const opts = (ctx.options ?? {}) as KvCompactionOptions
		const baseUrl = opts.serverUrl ?? "http://127.0.0.1:8080"
		const keepTokens = opts.keepTokens ?? 512
		const maxContextRatio = opts.maxContextRatio ?? 0.85
		const enabled = opts.enabled !== false
		const verbose = opts.verbose !== false
		const logFile = opts.logFile ?? "/tmp/opencode/kv-compaction.log"

		const log = (msg: string) => {
			if (!verbose) return
			const line = `${new Date().toISOString()} [kv-compaction] ${msg}`
			console.log(line)
			try {
				mkdirSync(dirname(logFile), { recursive: true })
				appendFileSync(logFile, line + "\n")
			} catch {
				// logging is best effort; never fail the session over it
			}
		}

		const slotWatchOpts: SlotWatchOptions | undefined =
			opts.slotWatch === true ? { baseUrl, file: opts.slotWatchFile ?? "/tmp/opencode/kv-slotwatch.log", log } : undefined

		if (!enabled) {
			log("disabled via options; compaction hook not registered")
			return
		}

		log(`ready, server=${baseUrl} keepTokens=${keepTokens}${opts.slotId != null ? ` slotId=${opts.slotId}` : ""}`)

		// Exact alignment source: the last primary request body the runtime sent
		// for each session. The slot's rendered prompt is exactly this body, so
		// positions derived from it match the cached KV (tools included).
		const wires = new Map<string, { messages: Array<{ role?: string; content?: unknown; tool_calls?: unknown }>; tools?: Array<Record<string, unknown>> }>()
		await ctx.session.hook("http.request", async (event) => {
			if (!event.model.providerID.startsWith("llamacpp")) return
			if (event.kind !== "primary") return
			try {
				const body = JSON.parse(await event.request.clone().text()) as {
					messages?: Array<{ role?: string; content?: unknown; tool_calls?: unknown }>
					tools?: Array<Record<string, unknown>>
				}
				if (!Array.isArray(body.messages) || body.messages.length === 0) return
				wires.set(event.sessionID, { messages: body.messages, tools: body.tools })
				if (wires.size > 32) wires.delete(wires.keys().next().value as string)
				if (slotWatchOpts) {
					// Detached: the sampler runs until this turn is superseded or the
					// compaction hook fires; errors are logged, never thrown here.
					void beginTurnWatch(slotWatchOpts, event.sessionID, { messages: body.messages, tools: body.tools }).catch((err) => {
						log(`slotwatch: watch failed (${err instanceof Error ? err.message : String(err)})`)
					})
				}
				if (opts.captureWire) {
					const wireFile = opts.wireFile ?? "/tmp/opencode/kv-wire.log"
					try {
						mkdirSync(dirname(wireFile), { recursive: true })
						appendFileSync(
							wireFile,
							JSON.stringify({ t: new Date().toISOString(), kind: event.kind, session: event.sessionID, provider: event.model.providerID, model: event.model.id, url: event.request.url, body: JSON.stringify(body).slice(0, 120_000) }) + "\n",
						)
					} catch {}
				}
			} catch {
				// capture is best effort
			}
		})

		await ctx.session.hook("compaction", async (event) => {
			log(
				`hook fired: session=${event.sessionID} model=${event.model.providerID}/${event.model.id} messages=${event.messages.length} wire=${wires.has(event.sessionID) ? "yes" : "no"}`,
			)
			if (slotWatchOpts) noteCompactionHook(slotWatchOpts, event.sessionID)
			try {
				const status = await runKvCompaction(
					{
						baseUrl,
						keepTokens,
						maxContextRatio,
						slotId: opts.slotId,
						wire: wires.get(event.sessionID),
						log,
						generate: async (prompt, model) => {
							const out = await ctx.experimental.generate.text({ prompt, model })
							return out.text
						},
					},
					event,
				)
				if (!event.result) log(status)
				else log(`compaction recorded via KV edit: ${status}`)
			} catch (err) {
				// Fail soft: any problem falls back to normal OpenCode compaction.
				log(`error, falling back to normal compaction: ${err instanceof Error ? err.message : String(err)}`)
			}
		})
	},
})