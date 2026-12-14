# kv-compaction

An OpenCode plugin that makes session compaction dramatically cheaper by
rewriting the KV cache of a [llama.cpp](https://github.com/ggml-org/llama.cpp)
server in place, instead of re-prefilling the whole conversation after
compaction.

Patched server: **[ilauer/llama.cpp](https://github.com/ilauer/llama.cpp)**,
branch `kv-diff-compaction` (commits M1 `520a25a2a`, M2 `4e659a87b`, fixes
`dc4be246c`, `2ffb5a759`, `80f9ce38f`, `149c09604`, drift repair `6998aa7d7`).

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
4. The server bounds drift: after a few edits (or once enough tokens have been
   generated), the next edit re-prefills the whole kept tail in place, so the
   tail stays consistent with the summary instead of accumulating stale
   context.

If anything is not supported (unpatched server, unsupported model, edit
rejected, or a summary that comes back empty or too short for its span),
the plugin logs the reason and falls back to standard OpenCode
compaction. It never fails a session.

## Requirements

- A llama-server built from the fork above.
- Start it with `--no-cache-idle-slots` (required: idle-slot saving restores
  the original token list and would silently discard edits). Optional tuning:
  `--kv-repair-window 512`, `--kv-drift-max-edits`, `--kv-drift-max-tokens`.
- `GET /slots` and `POST /slots/:id?action=erase` need `--slot-save-path` set
  for the plugin's slot bookkeeping (the plugin itself only uses `/slots`,
  `/tokenize`, `/chat/completions/input_tokens`, `/props` and `/kv/edit`).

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
      "keepTokens": 512,                    // transcript tail kept uncompacted (default 512)
      "maxContextRatio": 0.85,              // fall back to standard compaction near the limit
      "slotId": 0                           // pin a slot; default: auto-pick
    }
  }]
}
```

`keepTokens` should stay at or below the server's `--kv-repair-window`
(default 512): the repair window is what re-contextualizes the kept tail
against the summary, so a longer kept tail silently reintroduces facts from the
compacted span. If the session needs a longer recent tail, raise both together
(e.g. `--kv-repair-window 8192` and `keepTokens: 8192`) and expect each edit to
cost a re-prefill of that tail — still cheaper than re-prefilling the whole
view, but no longer ~1 s. See [Benchmarks](#benchmarks).

`maxContextRatio` exists because KV edits free positions in the model's *view*
but not in the KV cache: the wire stays append-only and depth grows with the
session. Near the context limit the plugin returns without editing, so OpenCode
performs a standard compaction that rewrites the wire and reclaims the
positions.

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
  budget (`--kv-drift-max-edits`, `--kv-drift-max-tokens`): when the budget is
  exceeded, the next edit re-prefills the *whole* post-edit tail in place at the
  slot's original positions, summary end-aligned at `[p1 - n, p1)`. The drift
  counters keep accumulating across the resubmit rebases (they bound total
  drift, not edits-per-burst) and reset only on a full-tail repair, so the
  production append-only flow is bounded too. Verified on Gemma 4 31B: edits 1–3
  surgical (`repaired=512`), edit 4 `reprefilled=True repaired=14999` (~5.4 s at
  15k tokens), and the post-repair resends still reuse the KV (`cached` = LCP,
  `prompt_n` = the new turn only) with the fact recalled. The plugin enforces a
  second, coarser bound via `maxContextRatio`, handing back to standard
  compaction with headroom.
- **SWA models with unified KV need single-slot serving.** The patched server
  now rejects `/kv/edit` with 501 when the model has SWA, `--kv-unified` is on
  and `--parallel > 1`: in that layout the repair-window/drift re-prefill
  corrupts the sliding-window state (reproduced on Gemma 3 4B and Gemma 4;
  the plugin fails soft to standard compaction). Verified working with the
  same SWA model: `-np 1` (any KV mode), `-np 4` **without** `--kv-unified`
  (Gemma 3 4B, 32k/slot), and `-np 4` unified on non-SWA models
  (Qwen2.5-0.5B). For SWA models, run either `--parallel 1` or drop
  `--kv-unified` (note: non-unified splits the context per slot).
- **KV edits do not reclaim KV positions.** The model-visible view shrinks to
  `head + summary + keepTokens`, but the wire stays append-only and the slot
  keeps one KV cell per wire token. Depth therefore grows linearly with the
  session (measured ~615 tokens/turn with ~600-token turns) until a standard
  compaction rewrites the wire. Without `maxContextRatio`, a session hits the
  server's context limit and requests fail with `400 ... exceeds the available
  context size` (observed at ~80 turns from a 16k-token start on a 65,536-token
  server). This is the central trade-off of the approach: cheap compaction at
  the cost of no window reclamation; vanilla compaction sawtooths depth between
  `keepTokens` and the compaction threshold but pays a full re-prefill.
- **Tokens prefilled before an edit keep stale contextualization.** The KV of
  tokens cached *before* an edit was computed against the pre-edit prefix; the
  repair window only refreshes the `--kv-repair-window` tokens immediately
  after the span, so a question sitting deep in the old prompt can still be
  answered from stale context even though the wire view is compacted (verified
  on Gemma 4: a fresh prefill of the identical view answers correctly, the
  edited slot does not, beyond the repair window). The production shape avoids
  this: post-compaction questions are *new* tokens evaluated fresh against the
  edited KV, and the plugin keeps `keepTokens` at or below the repair window.
  Do not reuse pre-edit prompt cells for semantic probes.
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

## Benchmarks

Two harnesses in [`bench/`](bench) drive a live patched server. Both follow
llama-bench's pp/tg conventions and read the server's own `timings` block;
`llama-bench` itself cannot drive `/kv/edit`.

Reference machine: RTX 4090 24 GB, `gemma-4-31B-it-UD-Q4_K_XL` (22.5 GB VRAM,
context 65,536, 4 slots), server flags `--kv-repair-window 512
--no-cache-idle-slots --slot-save-path ...`.

### Compaction cost at increasing context sizes

Prime the slot with a pre-compaction transcript of `N` tokens, then compare:

- **vanilla** — send the stock post-compaction view
  `head + summary + 15k tail + question`; it shares almost no prefix with the
  primed slot, so the whole view is re-prefilled.
- **patched** — `POST /kv/edit` the compacted span, then resend the append-only
  transcript plus the question; only the question is evaluated.

```sh
python3 bench/context_size.py http://127.0.0.1:8080 20480,32768,49152,61440 15000
```

| Wire prompt N | Vanilla prefill | Vanilla total* | Patched prefill | Edit | Patched total* | Speedup |
|---|---|---|---|---|---|---|
| 20,490 | 18,584 tok / 23.0 s (808 t/s) | 24.3 s | 13 tok / 1.25 s | 0.74 s | 3.6 s | 6.7× |
| 32,762 | 18,584 tok / 23.4 s (793 t/s) | 24.7 s | 13 tok / 1.24 s | 0.76 s | 3.6 s | 6.9× |
| 49,168 | 18,584 tok / 24.3 s (764 t/s) | 25.6 s | 13 tok / 1.22 s | 0.78 s | 3.6 s | 7.2× |
| 61,440 | 18,584 tok / 25.5 s (729 t/s) | 26.8 s | 13 tok / 1.22 s | 0.80 s | 3.6 s | 7.5× |

\* includes the same 16-token generation both ways. Generation speed after
compaction was identical (6.2–6.5 t/s), so the deeper patched KV costs nothing
per token.

### Session growth rate

`bench/session_growth.py` simulates an agentic session: each turn appends a
~600-token block and asks a question; compaction triggers when the effective
context reaches a threshold. It reports wire length, KV depth, prefill tokens
and time, cache reuse, and generation t/s per turn.

```sh
python3 bench/session_growth.py http://127.0.0.1:8080 \
  --keep 15000 --threshold 24000 --delta 600 --turns 42 --initial 16000
```

42 turns, `keep=15000`, threshold 24k, ~14 turns between compactions:

| | Compactions | Compaction cost | Total wall | Avg turn | Total prefill | Max KV depth |
|---|---|---|---|---|---|---|
| patched | 3 | 5.6 s (3 × ~1.8 s edits) | 104.4 s | 2.48 s | 25,704 tok / 82.0 s | 41,831 |
| vanilla | 3 | ~72 s (3 × ~24 s re-prefills) | 148.7 s | 3.54 s | 55,177 tok / 126.3 s | 23,996 |

The per-compaction win is ~13× (1.8 s edit vs ~24 s re-prefill), but between
compactions both modes pay the same 612-token/turn prefill, so the end-to-end
win over 42 turns is ~30 % wall clock. **What does not shrink is depth:** the
patched run's KV depth grew 16.6k → 65.2k over 80 turns (~615 tokens/turn) and
the next request failed with `400: request (65812 tokens) exceeds the available
context size (65536 tokens)`. Vanilla's depth sawtooths between `keepTokens`
and the threshold because every compaction rewrites the wire.

That is why the plugin defaults `maxContextRatio: 0.85`: it lets a real
compaction rewrite the wire (and reclaim depth) before the limit, instead of
failing the session. With it, steady-state cost is a ~1.8 s edit per
compaction plus one full re-prefill every time depth approaches 85 % of the
context.

### Compaction quality

The benchmarks also probe answer quality, which is where `keepTokens` matters.
With a 15k kept tail and a 512-token repair window, patched runs failed to
recall a fact that existed only in the compacted span (answered "I do not know
the secret code word", twice degenerating to "I do la la la…"), while vanilla
answered correctly every time. Controls:

- `keepTokens = 1024` (tail inside the repair window): patched answers
  `PAPAYA` ✅
- a question about the *kept tail* with `keepTokens = 15000`: correct — the
  tail stays coherent; the failure is specific to facts from the edited span.

So keep the tail at or below `--kv-repair-window`, or raise both together and
accept the tail re-prefill on each edit. In the production flow the drift
budget covers the second case: after `--kv-drift-max-edits` edits (or
`--kv-drift-max-tokens` generated tokens) the next edit re-prefills the whole
kept tail in place, which restores recall from the compacted span (verified:
`reprefilled=True`, fact recalled, resends still reuse the KV).

## Development

```sh
npm install
npx tsc --noEmit   # typecheck
```

Core logic lives in `src/compact.ts` (`runKvCompaction`), independent of the
OpenCode runtime so it can be exercised standalone against a live server.