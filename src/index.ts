import { Plugin } from "@opencode/plugin"
import { runKvCompaction } from "./compact"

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

		const log = (msg: string) => {
			if (verbose) console.log(`[kv-compaction] ${msg}`)
		}

		if (!enabled) {
			log("disabled via options; compaction hook not registered")
			return
		}

		log(`ready, server=${baseUrl} keepTokens=${keepTokens}${opts.slotId != null ? ` slotId=${opts.slotId}` : ""}`)

		await ctx.session.hook("compaction", async (event) => {
			try {
				const status = await runKvCompaction(
					{
						baseUrl,
						keepTokens,
						maxContextRatio,
						slotId: opts.slotId,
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