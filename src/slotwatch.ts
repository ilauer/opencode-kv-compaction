// Slot-lifecycle instrumentation (debug). Samples GET /slots for the window
// between a primary request and the next event for the session (compaction
// hook or the following request), recording every slot's id_task, token
// counts, processing flag and prompt_hash. This answers "when and how does a
// slot lose this session's prompt_hash": a changed id_task means another task
// took the slot, a vanished hash with an unchanged task means the KV was
// cleared, and a hash that never appears means the request never landed on a
// slot we can see. Enabled via the `slotWatch` option; writes JSON lines to
// its own file so the compaction log stays readable.
import { appendFileSync, mkdirSync } from "node:fs"
import { dirname } from "node:path"
import { countChatTokensFull, getSlots } from "./kv"

export interface SlotWatchOptions {
	baseUrl: string
	/** JSON-lines output file, e.g. /tmp/opencode/kv-slotwatch.log */
	file: string
	/** Sampling interval in ms. Default: 500. */
	intervalMs?: number
	/** Hard stop per turn in ms. Default: 180000. */
	maxDurationMs?: number
	/** Plugin log for watch-level errors (not the samples). */
	log?: (msg: string) => void
}

interface Watcher {
	stop: false | "superseded" | "compaction-hook"
}

const watchers = new Map<string, Watcher>()

function emit(file: string, rec: Record<string, unknown>): void {
	try {
		mkdirSync(dirname(file), { recursive: true })
		appendFileSync(file, JSON.stringify(rec) + "\n")
	} catch {
		// instrumentation must never break a turn
	}
}

const now = () => new Date().toISOString()

/**
 * Watch the slot state for one turn of `sessionID`. Computes the expected
 * prompt hash from the wire body (best effort), then samples /slots until the
 * turn ends: superseded by the next request for the session, stopped by the
 * compaction hook, or the max-duration deadline. A new call for the same
 * session replaces any in-flight watcher.
 */
export async function beginTurnWatch(
	opts: SlotWatchOptions,
	sessionID: string,
	wire: { messages: Array<{ role?: string; content?: unknown; tool_calls?: unknown }>; tools?: Array<Record<string, unknown>> },
): Promise<void> {
	const prev = watchers.get(sessionID)
	if (prev) prev.stop = "superseded"

	const intervalMs = opts.intervalMs ?? 500
	const maxDurationMs = opts.maxDurationMs ?? 180_000

	let expected: string | undefined
	let wireTokens = 0
	try {
		const full = await countChatTokensFull(opts.baseUrl, wire.messages, wire.tools)
		expected = full.prompt_hash
		wireTokens = full.tokens
	} catch (err) {
		opts.log?.(`slotwatch: expected hash unavailable (${err instanceof Error ? err.message : String(err)})`)
	}

	const watcher: Watcher = { stop: false }
	watchers.set(sessionID, watcher)
	emit(opts.file, { t: now(), event: "watch-start", session: sessionID, expected, wireTokens })

	// Sampling runs detached; the hook returns immediately so the model request
	// is not delayed by the extra token-count call above being the only await.
	void (async () => {
		let sawExpected = false
		let firstSeen: string | undefined
		let lastSeen: string | undefined
		let reason: "timeout" | "error" = "timeout"
		const deadline = Date.now() + maxDurationMs
		try {
			while (!watcher.stop && Date.now() < deadline) {
				const slots = await getSlots(opts.baseUrl)
				const t = now()
				if (expected) {
					const hit = slots.find((s) => s.prompt_hash === expected)
					if (hit) {
						sawExpected = true
						firstSeen ??= t
						lastSeen = t
					}
				}
				emit(opts.file, {
					t,
					session: sessionID,
					expected: expected?.slice(0, 12),
					slots: slots.map((s) => ({
						id: s.id,
						task: s.id_task,
						n: s.n_prompt_tokens,
						cache: s.n_prompt_tokens_cache,
						proc: s.is_processing,
						gen: s.n_decoded,
						h: s.prompt_hash?.slice(0, 12),
					})),
				})
				await new Promise((r) => setTimeout(r, intervalMs))
			}
			if (Date.now() >= deadline) reason = "timeout"
		} catch (err) {
			reason = "error"
			opts.log?.(`slotwatch: sampling stopped (${err instanceof Error ? err.message : String(err)})`)
		}
		if (watchers.get(sessionID) === watcher) watchers.delete(sessionID)
		emit(opts.file, {
			t: now(),
			event: "watch-end",
			session: sessionID,
			reason: watcher.stop === "superseded" || watcher.stop === "compaction-hook" ? watcher.stop : reason,
			sawExpected,
			firstSeen,
			lastSeen,
		})
	})()
}

/** Record the compaction hook firing and stop that session's watcher. */
export function noteCompactionHook(opts: Pick<SlotWatchOptions, "file">, sessionID: string): void {
	const w = watchers.get(sessionID)
	if (w) w.stop = "compaction-hook"
	emit(opts.file, { t: now(), event: "compaction-hook", session: sessionID })
}