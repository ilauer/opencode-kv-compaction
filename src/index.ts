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
	/** Tokens of the transcript tail to keep uncompacted. Default: 15000 (OpenCode's default keep). */
	keepTokens?: number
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
		const keepTokens = opts.keepTokens ?? 15_000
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