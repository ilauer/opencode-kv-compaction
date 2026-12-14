// Client for the patched llama-server KV diff-layer endpoints.
//
// Endpoints used:
//   GET  /slots                        -> slot list (id, n_prompt_tokens, is_processing)
//   POST /chat/completions/input_tokens -> rendered-chat token count for alignment
//   POST /tokenize                    -> raw token count for a text snippet
//   POST /kv/edit                     -> the KV diff-layer edit directive

export interface KvSlot {
	id: number
	n_prompt_tokens: number
	is_processing: boolean
	/**
	 * SHA-256 of the rendered prompt the slot's KV holds (prompt portion only;
	 * generated tokens are excluded). Matches the prompt_hash of the token-count
	 * endpoint for the same rendered prompt. Absent on servers without the patch.
	 */
	prompt_hash?: string
}

export interface KvEditRequest {
	id_slot: number
	p0: number
	p1: number
	summary: string
}

export interface KvEditResult {
	id_slot: number
	n_summary_tokens: number
	n_tokens_repaired: number
	reprefilled: boolean
	t_ms: number
	/**
	 * SHA-256 of the slot's rendered prompt at the time of the edit (same token
	 * list as /slots' prompt_hash). Compare against the prompt_hash from the
	 * token-count endpoint for the wire you last sent: a mismatch means another
	 * request was processed on this slot in between.
	 */
	prompt_hash?: string
}

function url(baseUrl: string, path: string): string {
	return `${baseUrl.replace(/\/+$/, "")}${path}`
}

async function postJson<T>(baseUrl: string, path: string, body: unknown): Promise<T> {
	const res = await fetch(url(baseUrl, path), {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(body),
	})
	if (!res.ok) {
		const text = await res.text().catch(() => "")
		throw new Error(`llama-server ${path} failed: HTTP ${res.status} ${text.slice(0, 300)}`)
	}
	return (await res.json()) as T
}

/**
 * Context size the server is servicing (positions per slot). KV compaction does
 * not reclaim KV positions, so callers use this to fall back to a real
 * (wire-rewriting) compaction before the session outgrows the context.
 * Returns 0 when the server does not report it.
 */
export async function getContextSize(baseUrl: string): Promise<number> {
	const res = await fetch(url(baseUrl, "/props"))
	if (!res.ok) throw new Error(`llama-server /props failed: HTTP ${res.status}`)
	const raw = (await res.json()) as { default_generation_settings?: { n_ctx?: number } }
	return raw.default_generation_settings?.n_ctx ?? 0
}

export async function getSlots(baseUrl: string): Promise<KvSlot[]> {
	const res = await fetch(url(baseUrl, "/slots"))
	if (!res.ok) throw new Error(`llama-server /slots failed: HTTP ${res.status}`)
	const raw = (await res.json()) as Array<Record<string, unknown>>
	return raw.map((s) => ({
		id: s.id as number,
		n_prompt_tokens: (s.n_prompt_tokens as number) ?? 0,
		is_processing: (s.is_processing as boolean) ?? false,
		prompt_hash: typeof s.prompt_hash === "string" ? (s.prompt_hash as string) : undefined,
	}))
}

export interface ChatTokenCount {
	tokens: number
	/**
	 * SHA-256 of the rendered prompt (the server hashes the exact token list it
	 * counted). Matches /slots' prompt_hash for the same rendered prompt, which
	 * is how a slot holding this session's KV is identified unambiguously.
	 * Absent on servers without the patch.
	 */
	prompt_hash?: string
}

/**
 * Token count of the chat rendered by the server's own template for the given
 * messages (OpenAI-style body: [{role, content}, ...], system included as a message).
 * This is the alignment primitive: the count equals the position in the slot's
 * prompt.tokens where this prefix ends, as long as the slot's cached prompt was
 * rendered through the same template with the same tools.
 */
export async function countChatTokensFull(
	baseUrl: string,
	// OpenAI-style messages; content may be a string or an array of content
	// parts. Extra per-message fields (tool_calls, tool_call_id, ...) pass
	// through when the caller's type carries them, so the server renders exactly
	// the captured wire body.
	messages: Array<{ role?: string; content?: unknown }>,
	tools?: ReadonlyArray<Record<string, unknown>>,
): Promise<ChatTokenCount> {
	const body: Record<string, unknown> = { messages, stream: false }
	if (tools && tools.length > 0) body.tools = tools
	const out = await postJson<{ input_tokens: number; prompt_hash?: string }>(baseUrl, "/chat/completions/input_tokens", body)
	return { tokens: out.input_tokens, prompt_hash: out.prompt_hash }
}

/** Token count only (see countChatTokensFull for the rendered-prompt hash). */
export async function countChatTokens(
	baseUrl: string,
	messages: Array<{ role?: string; content?: unknown }>,
	tools?: ReadonlyArray<Record<string, unknown>>,
): Promise<number> {
	return (await countChatTokensFull(baseUrl, messages, tools)).tokens
}

/** Raw token count of a text snippet via /tokenize (no chat template). */
export async function countTokens(baseUrl: string, content: string): Promise<number> {
	const out = await postJson<{ tokens: unknown[] }>(baseUrl, "/tokenize", { content })
	return out.tokens.length
}

/**
 * Number of special tokens the server's tokenizer prepends to any text
 * (e.g. Gemma 4's leading <bos>). Tokenizing an empty string with
 * add_special=true yields exactly those prefix tokens (0 on tokenizers
 * without a BOS). KV edits must never cover them: on architectures that
 * require the anchor, overwriting it makes the model incoherent even though
 * the KV mechanics are correct.
 */
export async function countHeadSpecialTokens(baseUrl: string): Promise<number> {
	const out = await postJson<{ tokens: unknown[] }>(baseUrl, "/tokenize", { content: "", add_special: true })
	return out.tokens.length
}

export async function kvEdit(baseUrl: string, req: KvEditRequest): Promise<KvEditResult> {
	return postJson<KvEditResult>(baseUrl, "/kv/edit", req)
}