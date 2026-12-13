# kv-compaction

An OpenCode plugin that makes session compaction dramatically cheaper by
rewriting the KV cache of a [llama.cpp](https://github.com/ggml-org/llama.cpp)
server in place, instead of re-prefilling the whole conversation after
compaction.

Patched server: **[ilauer/llama.cpp](https://github.com/ilauer/llama.cpp)**,
branch `kv-diff-compaction` (commits M1 `520a25a2a`, M2 `4e659a87b`, fixes
`dc4be246c`, `2ffb5a759`, `80f9ce38f`, `149c09604`).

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
  | Gemma 4 | ✅ verified 2026-12-12 | attention-only "hybrid attention" (SWA + global); KV-shared layers read the writing layers' KV, so edits stay consistent. Validated on `gemma-4-26B-A4B-it-UD-IQ4_XS` and `gemma-4-31B-it-UD-Q4_K_XL`: single mid-span edit + append-only resend answers from edited KV with `prompt_n` ≈ question tail only and `cached_tokens` = the post-edit prefix; plugin-shape tests (with and without a system message, whole-message spans incl. chat markers, plain-text summary) pass; drift-budget re-prefill and repair-window suites pass. Requires `149c09604` (post-edit KV reuse on resubmit) to avoid re-prefilling the suffix. Caveat: tokens prefilled *before* an edit keep stale context beyond the repair window (see limitations). Requires `2ffb5a759` (SWA reuse-gate fix) for post-edit cache reuse |
  | Mamba, RWKV | ❌ | fully recurrent |
  | Jamba, Falcon-H1, Qwen3-Next, Qwen3.5, Qwen4-Exp, Kimi Linear/K3, Nemotron-H, LFM2/3, Inkling 2, ... | ❌ | attention + SSM/recurrent hybrid; rolling state absorbs removed spans |
- **Idle-slot caching must be off** on the server (`--no-cache-idle-slots`).
- **Edits are approximate.** Replacing a span's KV with a summary's KV drifts
  from what a true re-prefill would produce. The server bounds this with a
  repair window (re-running the KV of tokens just after the edit) and a drift
  budget (after `--kv-drift-max-edits` edits or `--kv-drift-max-tokens`
  generated tokens, the slot is force-re-prefilled).
- **Tokens prefilled before an edit keep stale contextualization.** The KV of
  tokens cached *before* an edit was computed against the pre-edit prefix; the
  repair window only refreshes the `--kv-repair-window` tokens immediately
  after the span, so a question sitting deep in the old prompt can still be
  answered from stale context even though the wire view is compacted (verified
  on Gemma 4: a fresh prefill of the identical view answers correctly, the
  edited slot does not, beyond the repair window). The production shape avoids
  this: post-compaction questions are *new* tokens evaluated fresh against the
  edited KV, and the plugin performs one edit per compaction with drift-budget
  re-prefill as the backstop. Do not reuse pre-edit prompt cells for semantic
  probes.
- **Edits must leave a recent tail.** A span may not reach the very end of the
  prompt (`p1 < end`); the server rejects tail-inclusive edits with a 400.
  Freeing the last cached position would break the position-continuity check
  of every following append-only resend (the mandatory "evaluate ≥ 1 token"
  position would land inside the freed gap), which aborts the decode loop.
  Compaction should keep a short uncompacted tail anyway.
- **Spans must preserve chat structure.** The summary replaces the span's text
  in the model's view of the conversation. A span that swallows structural
  markers (e.g. a turn's opening `<start_of_turn>user\n`) yields a malformed
  view on which the model degenerates — verified on Gemma 4, where a fresh
  full prefill of the same malformed view fails identically, so it is a view
  artifact, not a KV bug. This plugin cuts spans at message boundaries, so
  markers stay intact and summaries are plain text. Related: several surgical
  edits stacked in one slot before any generation are bounded by the drift
  budget, but the force-re-prefill view (plain-text summaries spliced into
  the transcript) can degrade answer quality; the plugin performs one edit
  per compaction, which is the verified-good path.
- **Leading special tokens are never edited.** The plugin probes the server
  (`/tokenize` with an empty string, `add_special: true`) and clamps `p0` past
  any leading specials — e.g. Gemma 4's `<bos>`. Anchor-requiring
  architectures degrade if the position-0 `<bos>` KV is overwritten,
  independent of the KV-edit mechanics (verified on Gemma 4).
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