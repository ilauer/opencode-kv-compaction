# Rolling Compaction: Amortizing Context Compression for Long-Running Language-Model Sessions

## Abstract

Long-running LLM sessions (agentic coding, multi-session chat, perpetual companions)
eventually outgrow the context window. The dominant strategy is *batch compaction*:
when the transcript crosses a threshold, stop, summarize a large middle segment in
one call, rewrite the transcript, and pay a full re-prefill of the rewritten prompt.
This note describes an alternative scheduling policy — **rolling compaction** — in
which the same compression work is amortized across turns: after each completed turn,
the oldest un-absorbed exchange is folded into a single running summary. We formalize
the policy, relate it to prior academic work on context management and KV-cache
compression, and discuss its principal cost: rolling compaction rewrites already-sent
history, breaking prefix cacheability unless the serving stack can edit cached state
in place. Nous Research's Hermes agent ships this policy as opt-in
`compression.micro_compact` [hermes]; we treat it as a concrete existence proof and
reference implementation.

## 1. Problem setting

Let a session transcript be a token sequence `x = x_1 … x_T` rendered through a chat
template, occupying a context window of size `W`. Two costs grow with `T`:

1. **Latency.** Prefill is roughly linear in prompt tokens; a batch compaction at
   threshold forces re-prefill of the whole rewritten view (no cacheable prefix
   survives a mid-prompt rewrite), producing one long stall.
2. **Occupancy.** Context usage sawtooths between `keepTokens` and the compaction
   threshold, periodically consuming most of `W`.

Batch compaction optimizes neither: it concentrates latency into one event and lets
occupancy climb. The question rolling compaction asks is whether the *same total
summarization work* can be rescheduled into small per-turn increments.

## 2. The rolling policy

Rolling compaction maintains three protected regions — a **head** (system prompt and
opening messages; founding instructions), a **tail** (a token-budgeted window of the
most recent messages), and a **middle** between them that is the only compressible
region — plus a **cursor**: the index of the first message not yet absorbed.

After every completed turn:

1. Advance to the oldest exchange (assistant message with its tool results through
   the next user message) at or after the cursor.
2. Fold that exchange into one **running summary** via a small, fast, non-reasoning
   auxiliary model; the summary is cumulative, and superseded summary markers are
   dropped.
3. Advance the cursor past the absorbed exchange.

Three invariants are worth stating because prior work does not always keep them:

- **User messages are never compacted.** The policy walks past user turns to reach
  assistant material. Rationale: assistant output is largely *derived* narration
  ("it did X and got Y") that survives summarization losslessly enough; user
  instructions are the *source of truth* everything else is derived from, and
  paraphrasing them is a documented failure mode for agents.
- **The transcript is the source of truth for the cursor.** If in-memory state is
  lost (process restart, session resume), the cursor is recovered by scanning for
  the last summary marker.
- **Failures are best-effort.** A failed summarization pass leaves the transcript
  untouched; after a fixed number of consecutive failures on one exchange, the cursor
  skips it (deferred to batch compaction) so one bad exchange cannot wedge the policy.

A fourth mechanism, **defrag**, bounds the summary itself: when the running summary
crosses a token threshold, one pass re-summarizes the summary in place, without
moving the cursor or touching transcript structure. This prevents the "baggy
summary" drift that accumulates when summaries are repeatedly folded into.

### Relationship to Hermes micro-compaction

Hermes (Nous Research) implements exactly this policy as `compression.micro_compact`
(off by default), with per-turn cadence, the head/tail/middle split, cumulative
rolling summary, defrag at a 2000-token threshold, cursor recovery from transcript
markers, three-strike skip, and telemetry reporting occupancy as the headline
metric [hermes]. Hermes's own documentation makes the honest framing: rolling
compaction is not primarily a token-saving optimization; it trades one long stall
for per-turn amortized passes, and keeps occupancy flat instead of sawtoothing.
Their measured session: occupancy flattened at ~22% of threshold, zero batch
compactions fired over a 3.5-hour, ~75k-token session [hermes].

## 3. Position in the literature

Rolling compaction is a *scheduling* policy for context management, not a new model
or memory architecture. It composes with prior work along three axes.

### 3.1 Hierarchical / virtual context management

MemGPT [packer2023memgpt] establishes the dominant framing: treat the context window
as physical memory in an OS-like hierarchy, page information between in-context
"main context" and external storage, and let a recursive summary head the eviction
queue. MemGPT's eviction is *reactive* (triggered by memory pressure) and its
external tier is a searchable index. Rolling compaction shares the reactive-summary
component but moves it off the critical path: compression happens continuously at
turn boundaries rather than as a paging event, and (in the Hermes form) needs no
external retrieval tier at all. The two are complementary — rolling compaction can
delay, or even eliminate, the MemGPT-style flush.

### 3.2 Prompt compression

LLMLingua-style prompt compression [jiang2023llmlingua] compresses tokens
*within* a prompt at inference time, orthogonal to rolling compaction, which
compresses *across time*. Both trade fidelity for context economy; rolling
compaction's fidelity loss is temporal (older facts become second-hand sooner)
rather than per-token.

### 3.3 KV-cache compression and the cache-invalidation problem

The strongest argument *against* rolling compaction in API-served settings is prompt
cache invalidation: every pass rewrites already-sent history, breaking the cached
prefix from the rewrite point onward — Hermes documents this explicitly and ships
the feature opt-in for exactly this reason [hermes]. The KV-cache literature is
relevant here because it shows both that (a) cached prefixes are not sacred and
(b) the serving stack, not the agent, is the right place to fix this:

- **StreamingLLM** [xiao2023streamingllm] shows that dropping initial tokens
  collapses perplexity unless the first few tokens ("attention sinks") are kept —
  the empirical basis for rolling compaction's protected head, and a caution that
  position-0 state deserves special treatment in any KV-level scheme.
- **H2O** [zhang2023h2o] and **Scissorhands** [liu2023scissorhands] demonstrate
  that most cached tokens contribute little to attention and that importance
  *persists* over time: evicting or rewriting non-essential KV cells is viable.
  Scissorhands' persistence-of-importance hypothesis is the theoretical hook that
  makes in-place KV editing plausible at all.
- **LM-Infinite** [han2023lminfinite] shows that a cached prefix can be reused at
  shifted positions with interpolation, i.e., cached KV is not rigidly bound to
  absolute positions.

These results motivate the natural next step, which we have been exploring in a
separate project: instead of rewriting the wire transcript (and invalidating the
cache), keep the wire **append-only** and perform the rolling compaction at the
**KV level** — overwrite the KV cells of the compacted span with the summary's KV
in place, via a patched server endpoint, with bounded-drift repair (a repair window
that re-prefills tokens just after each edit, and a drift budget that forces a
full in-place re-prefill of the kept tail every few edits). In that architecture
the "cache break every turn" cost of rolling compaction disappears: the serving
stack edits the cache, and subsequent requests reuse the edited prefix exactly as
before. The failure modes are different rather than absent — edited KV drifts from
what a true re-prefill would produce, and KV positions are not reclaimed — which is
why the drift budget and a coarse occupancy guard remain necessary. To make the
edit verifiable rather than a leap of faith, the serving stack content-addresses
each slot's cached prompt (a hash of its prompt token list, exposed on `/slots`
and returned by the edit itself), so the client can confirm it edited the KV of
the request it last sent — and refuse rather than corrupt another session's cache
when it cannot.

### 3.4 Since 2023: two literatures converge on this problem (2024–2026)

The anchor papers above are 2023; the field moved quickly. Two parallel
literatures have since converged on exactly the problem this note frames —
how to keep long-running agent sessions inside a context window without
paying one large cache-breaking stall. (Current as of December 2026;
found by citation-chaining from the papers above.)

**Agent context compression as a policy problem.** MemGPT's paging framing
has been joined in agent research by compaction/folding systems that
*learn* or *systematize* the rolling policy: CompactionRL
[liu2026compactionrl] trains task execution and summary generation jointly
under RL; SWE-MeM [song2026swemem] learns adaptive memory management for
coding agents; Memento [zhang2026memento] bootstraps note-taking
compaction with SFT+RL and extends to folding at test time; Context Folding
[sun2026folding] learns per-subtask branch folding with process rewards at
10× smaller active context; Folio [wang2026folio] folds multi-resolution
handles (turn notes / event manifest / source records) programmatically with
zero model calls per fold; ACON [kang2026acon] optimizes compression
guidelines in natural-language space from failure analysis. On the
recoverability axis, Context Bookmarking [kim2026cb] keeps deterministic
pointers into compressed content, and ReFold [su2026refold] folds history
*reversibly* at the rendering layer — its chunked prefix rewriting avoids up
to 92% of forced compactions and halves KV-cache memory per session.

**Compaction is now measured, not assumed safe.** A 2026 evaluation wave
finds that compaction silently changes agent behavior. "Benchmarks Are
Surprisingly Compaction-Friendly" [opencode2026friendly] fixes its scaffold
to **OpenCode**, implements five compaction strategies, and shows compaction
drops roughly a third of task constraints on ProgramBench — directly
relevant to any KV-editing plugin, since a KV edit is a compaction whose
fidelity must be audited, not trusted. CompAct-Bench [compact2026] treats
compaction as an execution-critical model capability (frontier models average
56.7% post-compaction accuracy); TRACE [zhang2026trace] shows compression
weakens the influence of recent interactions and introduces verifier-guided
evaluation; and *What Does Context Compression Cost an Agent?*
[compresscost2026] quantifies the interaction between compression and agent
behavior. The EMNLP 2026 survey [survey2026contextcomp] organizes this
failure taxonomy.

**KV-cache work grows up — and one paper is direct prior art.** The
eviction line (StreamingLLM/H2O/Scissorhands) has matured into budgeted,
intent-aware pruning: ChunkKV [fang2025chunkkv] compresses by semantic
chunks, RetrievalAttention [fu2024retrievalattn] moves evicted KV to disk and
retrieves by vector search, Ada-KV [xie2024adakv] allocates eviction budgets
adaptively per layer, and IntentKV [zhang2026intentkv] scores tokens against a
session-level intent memory. *Practical Online KV Cache Compaction for LLM
Agents* [practical2026online] studies online compaction for agent trajectories
(token eviction vs. attention matching) and finds that immediate compaction
often hurts while delaying it to use future queries helps — it never engages
prefix-cache economics. *The Risk of KV Cache Compression* [risk2026] gives
the theoretical counterweight (minimax risk: without future-query information,
uniform compression cannot beat random sampling under sharp retrieval), and
the TMLR survey [hao2024kvcm] maps the whole space.

The most consequential find is *"Models Take Notes at Prefill: KV Cache Can
Be Editable and Composable"* [liu2026editable], which is direct prior art for
in-place KV editing and must be stated precisely. Its causal finding: at
prefill the model memoizes field-conditioned conclusions into *downstream* KV
("notes"), so **naive in-place editing fails by design** — refreshing a span's
KV while reusing the stale downstream leaves the model acting on the old
value. That is exactly the drift our repair window and drift budget exist to
bound; the paper independently validates the necessity of re-prefilling after
an edit. Its own fixes are (i) field+selective recomputation of the top-K
highest-effect downstream positions — cheaper than full re-prefill but
model-dependent and unreliable — or (ii) an **append-only erratum** ("this
field now reads X; overrides earlier value"), which composes with production
prefix caching (98.5% hit-rate on vLLM) but does not reduce context occupancy.
The paper contains no compaction and no summarization: it edits single
facts, not multi-turn history.

**Where the gap is — stated conservatively.** In-place KV editing itself is
*not* novel: [liu2026editable] establishes the mechanism, its failure mode,
and two fixes; [practical2026online] establishes online KV compaction for
agents. What the 2026 literature does not cover, to our knowledge, is
**session compaction as an in-place KV edit**: replacing a large multi-turn
span with summary KV to reduce occupancy, on a stock serving stack, with
bounded drift repair (contiguous re-prefill window + drift budget) and
fail-soft integration into an agent harness. The nearest alternatives each
give up something: the erratum approach [liu2026editable] preserves prefix
alignment but leaves occupancy untouched (it appends, it does not reclaim);
ReFold/Folio [su2026refold, wang2026folio] fold at the rendering layer and
still pay re-warm or recompute; token-eviction compaction [practical2026online]
reclaims occupancy but shifts positions and breaks prefix caching. The agent
papers' policy questions (what to protect, when to fold) are absent from the
KV-editable line. Our forks (§6) sit in the intersection — a positioning we
state as engineering synthesis, not a novel mechanism.

### 3.5 Recurrent and hybrid models: editing state, not KV

Hybrid and recurrent models (Gated DeltaNet layers interleaved with full
attention, e.g. Qwen3.5, Qwen4-Exp, Kimi-Linear) compress the whole prefix
into a rolling recurrent state: there are no per-token KV cells to edit for
the recurrent layers. The 2026 serving literature has converged on
*checkpoint-and-replay* as the standard repair primitive: sparse prefix
caching [shirokikh2026sparsepc] stores exact recurrent states at sparse
checkpoint positions and resumes by recomputing the remaining suffix exactly;
Tail-Replay [liu2026tailreplay] observes that gated recurrent updates
attenuate early inputs, so replaying a short suffix (5–10% of the prefix)
approximates the matched prefix's state well; DASC [yu2026dasc] compresses
the checkpoints themselves along per-head "retention horizons". Production
stacks ship the same primitives (SGLang's `MambaRadixCache`; vLLM's
`--use-replayssm`).

Our llama.cpp fork applies this primitive to *session compaction* rather
than cache reuse: for non-SWA recurrent/hybrid models, `/kv/edit` rewinds
the recurrent state to a context checkpoint at or below the edit start
`p0` (a partial-state snapshot that is recurrent-only for these models),
then replays the gap `[c, p0)` in view order before repairing the tail.
Because the gap is replayed with exact tokens, the post-edit state is
*exactly* what an honest re-prefill would produce — not a drift-bounded
approximation; the drift budget then only bounds the full-attention layers'
repair window. SWA hybrids are rejected (501): sliding-window attention has
neither roll-backable state nor cheap replay boundaries. Two implementation
notes: a rewind point requires enabled context checkpoints, and prompts
without user-message spans (plain completions) are checkpointed at regular
min-step boundaries so any edit span has a rewind point below it; any
restore/replay failure clears the slot so the next request re-prefills from
scratch.

Measured on a Qwen3.5-0.8B hybrid (RTX 4090): a 908-token session with a
428-position span replaced by an 85-token summary edits in ~11 ms versus
~40 ms for an honest view re-prefill (3.6×; 5.2× versus full re-prefill),
with 64/64 top-1 parity and KL ≈ 0 against the honest re-prefill — the
same parity bar as the attention path.

## 4. Trade-off summary

| | Batch compaction | Rolling compaction |
|---|---|---|
| Compression stalls | One long stall at threshold | Amortized per-turn passes |
| Context occupancy | Sawtooths to threshold | Flat, low (Hermes: ~22% in measured session) |
| Prompt cache | Intact between compactions | Broken every pass (API-served); intact under KV-level editing |
| Fidelity | Verbatim until threshold | Older material summarized sooner |
| Failure mode | Session-blocking stall if summarizer is slow | Degrades gracefully; batch path remains as backstop |

## 5. Open questions

- **Cadence vs. cache economics.** With deep provider cache discounts, per-turn
  prefix breaks may cost more than the stall they remove; the right cadence
  (`every_n_turns`) is deployment-specific. Hermes exposes this as a knob rather
  than pretending it away.
- **Drift bounds for KV-level rolling compaction.** How much in-place editing can a
  cache absorb before quality degrades, and can persistence-of-importance results
  predict it? (Our current answer: bound edits and generated tokens, then repair.)
  Preliminary calibration: on a 12-turn dictated-facts transcript (Gemma 3 4B,
  432-position span replaced by an 83-token summary, full tail repaired), the
  edited slot's greedy continuation over a 64-token probe matched an honest
  re-prefill of the post-edit view at 64/64 top-1 tokens with renormalized
  top-20 KL ≈ 0, and recall of facts inside the compacted span was
  character-identical. The repair window evidently restores the state an
  honest re-prefill would produce; the open question is how far one can push
  *without* the repair window before [liu2026editable]'s memoized-conclusion
  effect bites — i.e., empirically calibrating `--kv-drift-max-edits` rather
  than guessing it. On recurrent hybrids the question dissolves differently:
   checkpoint-and-replay (§3.5) makes the edit exact rather than
   drift-bounded, at the cost of a bounded replay per edit.
- **What never to compact.** The user-message exclusion is principled but adds a
  floor on compressible mass; sessions dominated by large pasted user content keep
  that weight forever by design.

## 6. Reference implementations (our forks)

The KV-level variant sketched in §3.3 exists today as three patches, one per
serving stack, plus a client plugin. All are public forks; none is posted
upstream yet.

| Stack | Fork | Branch | What it adds |
|---|---|---|---|
| llama.cpp | https://github.com/ilauer/llama.cpp | `kv-diff-compaction` | Patched `llama-server`: `POST /kv/edit` (in-place KV overwrite of a prompt span with summary KV, contiguous repair window `--kv-repair-window`, drift budget `--kv-drift-max-edits` / `--kv-drift-max-tokens` forcing periodic re-prefill of the post-edit tail at original positions) and `GET /kv/stats`. Content-addressable slots: `GET /slots` reports each slot's `prompt_hash` (SHA-256 of its cached prompt token list, generated tokens excluded), the token-count endpoints and the `/kv/edit` result carry the same hash, so a client can verify exactly which KV state it is editing. Append-only wire protocol; 501 fail-soft gates for unsupported configs (SWA + unified KV + multi-slot, multimodal, draft, SWA hybrids, slots affected by `--cache-idle-slots` — run with `--no-cache-idle-slots`). Recurrent/hybrid models are supported via context-checkpoint rewind + gap replay (§3.5). Measured ~6.7–7.5× faster than vanilla re-prefill in context (attention); ~3.6× on a Qwen3.5-0.8B hybrid with exact parity. |
| OpenCode | https://github.com/ilauer/opencode-kv-compaction | `main` | Plugin that drives the patched server: session compaction becomes a KV edit instead of a transcript rewrite. The plugin identifies the session's slot by rendered-prompt hash (`/slots` `prompt_hash` vs. the token-count endpoint's hash) rather than by token count — `n_prompt_tokens` includes generated tokens and cannot distinguish similar slots — waits (bounded, ~20 s) only when the hash-matching slot's stream is still draining, and refuses immediately when no slot carries the hash instead of editing another session's KV. After the edit it verifies the result's `prompt_hash`; any mismatch, or any server rejection, falls back to standard OpenCode compaction (fail-soft by construction). In production a hash-matched edit removed ~36k prompt tokens behind a ~0.6k-token summary with a 512-token repair window in ~0.6 s. |
| Hermes Agent | https://github.com/ilauer/hermes-agent | `kv-micro-compaction` | KV-backed micro-compaction (rolling compaction, §2) behind `compression.kv_micro_compact` (default off). Replaces the transcript-rewriting fold with a server-side KV edit when the slot geometry matches; falls back to the existing micro/batch compaction on any rejection. Keeps Hermes's fold invariants (head/tail/user-message protection, cursor recovery, defrag). |
| vLLM | https://github.com/ilauer/vllm | `kv-compaction` | Dev endpoint `POST /compact_prefix` for paged, content-addressed KV where in-place editing is unsound: a two-request warm-then-hit protocol (prefetch the summary so its blocks land in the prefix cache under their own hash chain, then resubmit summary + kept tail to hit them). Gated by `VLLM_SERVER_DEV_MODE`, no scheduler/engine-core changes. |

The llama.cpp/Hermes line edits contiguous per-slot KV in place; the vLLM line
shows the same rolling-compaction policy implemented against paged KV without
touching the block pool — cache invalidation is avoided by re-warming the
prefix instead. Both directions are bounded-drift: correctness is preserved by
re-prefilling whatever the cache cannot honestly reuse.

**Reversibility.** The 2026 agent papers (ReFold, Context Bookmarking) treat
recoverable compaction as a first-class property; a destructive KV overwrite
naively lacks it. In the llama.cpp fork it is nearly free: with
`--slot-save-path`, `POST /slots/{id}?action=save` snapshots the slot's KV
state (including the edit log), and `action=restore` rolls a fold back —
"KV edit + slot snapshot" is a reversible compaction workflow with no new
machinery. A client that saves before folding can undo any fold, which also
makes the drift metric above measurable in production, not just in a testbed.

## References

- [hermes] Nous Research. *Micro-compaction — Hermes Agent developer guide.*
  https://hermes-agent.nousresearch.com/docs/developer-guide/micro-compaction
- [packer2023memgpt] Packer, C., Wooders, S., Lin, K., Fang, V., Patil, S. G.,
  Stoica, I., Gonzalez, J. E. *MemGPT: Towards LLMs as Operating Systems.*
  arXiv:2310.08560, 2023. https://arxiv.org/abs/2310.08560
- [xiao2023streamingllm] Xiao, G., Tian, Y., Chen, B., Han, S., Lewis, M.
  *Efficient Streaming Language Models with Attention Sinks.* ICLR 2024.
  arXiv:2309.17453. https://arxiv.org/abs/2309.17453
- [zhang2023h2o] Zhang, Z., Sheng, Y., Zhou, T., et al. *H2O: Heavy-Hitter Oracle
  for Efficient Generative Inference of Large Language Models.* NeurIPS 2023.
  arXiv:2306.14048. https://arxiv.org/abs/2306.14048
- [liu2023scissorhands] Liu, Z., Desai, A., Liao, F., et al. *Scissorhands:
  Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression
  at Test Time.* NeurIPS 2023. arXiv:2305.17118.
  https://arxiv.org/abs/2305.17118
- [han2023lminfinite] Han, C., Wang, Q., Peng, H., et al. *LM-Infinite: Zero-Shot
  Extreme Length Generalization for Large Language Models.* ACL 2024.
  arXiv:2308.16137. https://arxiv.org/abs/2308.16137
- [jiang2023llmlingua] Jiang, H., Wu, Q., Lin, C. Y., Yang, Y., Qiu, L.
  *LLMLingua: Compressing Prompts for Accelerated Inference of Large Language
  Models.* EMNLP 2023. arXiv:2310.05736. https://arxiv.org/abs/2310.05736
- [liu2026compactionrl] Liu et al. *CompactionRL: Reinforcement Learning with
  Context Compaction for Long-Horizon Agents.* arXiv:2607.05378, 2026.
  https://arxiv.org/abs/2607.05378
- [song2026swemem] Song et al. *SWE-MeM: Learning Adaptive Memory Management
  for Long-Horizon Coding Agents.* EMNLP 2026. arXiv:2606.28434.
  https://arxiv.org/abs/2606.28434
- [zhang2026memento] Zhang et al. *Memento: Note-Taking Compaction via SFT+RL.*
  arXiv:2611.00244, 2026. https://arxiv.org/abs/2611.00244
- [sun2026folding] Sun et al. *Context Folding / FoldAgent: Long-Horizon Agent
  Folding with Process Rewards.* ICML 2026.
- [wang2026folio] Wang et al. *Folio: Recoverable Multi-Resolution Context
  Folding for Long-Horizon Language Agents.* arXiv:2611.16627, 2026.
  https://arxiv.org/abs/2611.16627
- [kang2026acon] Kang et al. *ACON: Optimizing Context Compression Guidelines
  from Agent Failure Analysis.* Microsoft, 2026.
- [kim2026cb] Kim et al. *Context Bookmarking: Recoverable Compression via
  Deterministic Pointers.* arXiv:2612.12493, 2026.
  https://arxiv.org/abs/2612.12493
- [su2026refold] Su et al. *ReFold: Training-Free Reversible Inter-Turn Context
  Folding for Long-Horizon Agents.* arXiv:2610.07863, 2026.
  https://arxiv.org/abs/2610.07863
- [opencode2026friendly] *Benchmarks Are Surprisingly Compaction-Friendly: An
  OpenCode-Scaffolded Study of Compaction Strategies.* arXiv:2610.31778, 2026.
  https://arxiv.org/abs/2610.31778
- [compact2026] *CompAct-Bench: Compaction as an Execution-Critical Capability.*
  arXiv:2611.25673, 2026. https://arxiv.org/abs/2611.25673
- [zhang2026trace] Zhang et al. *Towards Reliable Context Compression for
  Long-Horizon Agents: An Empirical Study of Execution Instability (TRACE).*
  arXiv:2608.06503, 2026. https://arxiv.org/abs/2608.06503
- [compresscost2026] *What Does Context Compression Cost an Agent?* 2026.
- [survey2026contextcomp] *Context Compression for LLM Agents: A Survey.*
  EMNLP 2026.
- [hao2024kvcm] Hao et al. *A Survey on Large Language Model Acceleration based
  on KV Cache Management.* TMLR 2025. arXiv:2412.19442.
  https://arxiv.org/abs/2412.19442
- [fang2025chunkkv] Fang et al. *ChunkKV: Semantic-Preserving KV Cache
  Compression for Efficient Long-Context LLM Inference.* NeurIPS 2025.
  arXiv:2502.00299. https://arxiv.org/abs/2502.00299
- [fu2024retrievalattn] Fu et al. *RetrievalAttention: Accelerating Long-Context
  LLM Inference via Vector Retrieval.* NeurIPS 2024. arXiv:2409.10516.
  https://arxiv.org/abs/2409.10516
- [xie2024adakv] Xie et al. *Ada-KV: Optimizing KV Cache Eviction by Adaptive
  Budget Allocation.* NeurIPS 2024. arXiv:2407.11550.
  https://arxiv.org/abs/2407.11550
- [zhang2026intentkv] Zhang et al. *IntentKV: Cross-Turn Intent-Aware KV Cache
  Pruning for Agent Inference.* arXiv:2606.09916, 2026.
  https://arxiv.org/abs/2606.09916
- [liu2026editable] Liu et al. *Models Take Notes at Prefill: KV Cache Can Be
  Editable and Composable.* arXiv:2606.17107, 2026.
  https://arxiv.org/abs/2606.17107
- [practical2026online] *Practical Online KV Cache Compaction for LLM Agents.*
  arXiv:2608.00902, 2026. https://arxiv.org/abs/2608.00902
- [risk2026] *The Risk of KV Cache Compression.* arXiv:2607.01520, 2026.
  https://arxiv.org/abs/2607.01520
- [liu2026tailreplay] Liu, Y., Qi, R., Wu, X., Liu, P., Chen, J. *Tail-Replay:
  Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs.*
  arXiv:2608.30310, 2026. https://arxiv.org/abs/2608.30310
- [shirokikh2026sparsepc] Shirokikh, M., Nikolenko, S. *Sparse Prefix Caching
  for Hybrid and Recurrent LLM Serving.* arXiv:2605.05219, 2026.
  https://arxiv.org/abs/2605.05219
- [yu2026dasc] Yu, Y., Sun, P., Tan, J., et al. *DASC: Decay-Aware State
  Compression for Hybrid Linear-Attention Serving.* arXiv:2608.30386, 2026.
  https://arxiv.org/abs/2608.30386