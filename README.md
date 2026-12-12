# kv-compaction

An OpenCode plugin that makes session compaction dramatically cheaper by
rewriting the KV cache of a [llama.cpp](https://github.com/ggml-org/llama.cpp)
server in place, instead of re-prefilling the whole conversation after
compaction.

Patched server: **[ilauer/llama.cpp](https://github.com/ilauer/llama.cpp)**,
branch `kv-diff-compaction` (commits M1 `520a25a2a`, M2 `4e659a87b`, fix
`dc4be246c`).

## How it works

Normally, when OpenCode compacts a session, the next request carries a new
prompt (system prompt + summary + kept tail) that shares no cacheable prefix
with the old one, so the server re-prefills thousands of tokens.

With this plugin:

1. The `compaction` hook intercepts the compaction and generates a summary of
   the compacted-away segment.
2. It calls the patched server's `POST /kv/edit` endpoint, which removes the
   KV cells of the old transcript span and writes the summary's KV into those
   positions (overwrite-in-place, no position shifting).
3. The transcript on the wire stays append-only; subsequent requests reuse the
   edited KV and only prefill the small delta.

If anything is not supported (unpatched server, unsupported model, edit
rejected), the plugin logs the reason and falls back to standard OpenCode
compaction. It never fails a session.

## Requirements

- A llama-server built from the fork above.
- Start it with `--no-cache-idle-slots` (required: idle-slot saving restores
  the original token list and would silently discard edits). Optional tuning:
  `--kv-repair-window 512`, `--kv-drift-max-edits`, `--kv-drift-max-tokens`.
- `GET /slots` and `POST /slots/:id?action=erase` need `--slot-save-path` set
  for the plugin's slot bookkeeping (the plugin itself only uses `/slots`,
  `/tokenize`, `/chat/completions/input_tokens` and `/kv/edit`).

## Configuration

```jsonc
// opencode.json
{
  "plugins": [{
    "package": "/path/to/this/repo",
    "options": {
      "serverUrl": "http://127.0.0.1:8080", // patched llama-server (default)
      "enabled": true,                       // master switch (default true)
      "verbose": true,                      // log to the OpenCode log
      "keepTokens": 15000,                  // transcript tail kept uncompacted
      "slotId": 0                           // pin a slot; default: auto-pick
    }
  }]
}
```

## Limitations

- **Attention-only models only.** Recurrent and hybrid models compress the
  entire prefix into a rolling state. A removed span cannot be subtracted
  from that state, and the recurrent-state rollback mechanism (`n_rs_seq`
  snapshots) is unavailable without speculative decoding and, even then,
  only covers a handful of tokens. In-place edits are therefore unsound, and
  the patched server rejects them with `501 not supported on recurrent/hybrid
  models`. The plugin falls back to normal compaction on those models —
  correct, but with no speed win. There is no hybrid-safe compaction shape
  that avoids a full re-prefill.

  Per-architecture guidance (llama.cpp's `llm_arch_is_hybrid` decides what
  the server rejects):

  | Model family | KV edits | Why |
  |---|---|---|
  | Plain transformers (Llama, Qwen2/2.5, Mistral, Gemma 1-3, ...) | ✅ | standard per-position KV |
  | M-RoPE / multimodal (Qwen2-VL, ...) | ✅ | position checks gated by `skip_pos_continuity` |
  | Gemma 4 | ✅ (expected, untested) | attention-only "hybrid attention" (SWA + global); KV-shared layers read the writing layers' KV, so edits stay consistent; verify empirically |
  | Mamba, RWKV | ❌ | fully recurrent |
  | Jamba, Falcon-H1, Qwen3-Next, Qwen3.5, Qwen4-Exp, Kimi Linear/K3, Nemotron-H, LFM2/3, Inkling 2, ... | ❌ | attention + SSM/recurrent hybrid; rolling state absorbs removed spans |
- **Idle-slot caching must be off** on the server (`--no-cache-idle-slots`).
- **Edits are approximate.** Replacing a span's KV with a summary's KV drifts
  from what a true re-prefill would produce. The server bounds this with a
  repair window (re-running the KV of tokens just after the edit) and a drift
  budget (after `--kv-drift-max-edits` edits or `--kv-drift-max-tokens`
  generated tokens, the slot is force-re-prefilled).
- **Text-only transcripts.** Messages without text parts are skipped when
  aligning the transcript to slot tokens.
- **Draft models and multimodal slots** are rejected by the server.

## Development

```sh
npm install
npx tsc --noEmit   # typecheck
```

Core logic lives in `src/compact.ts` (`runKvCompaction`), independent of the
OpenCode runtime so it can be exercised standalone against a live server.