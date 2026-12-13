#!/usr/bin/env python3
"""Context-size benchmark: vanilla compaction vs patched KV diff-layer compaction.

OpenCode compacts when the session outgrows the model context and keeps a
~15k-token tail uncompacted (`keepTokens` default). The next request is
system + summary + kept tail + question.

  vanilla   (w/o patch): prime the slot with the pre-compaction transcript T,
            then send the post-compaction view V = HEAD + SUMMARY + TAIL + Q,
            exactly like stock OpenCode compaction. V shares almost no prefix
            with T, so the server re-prefills the whole kept tail (~15k tok).

  patched   (w/ patch):  prime T, POST /kv/edit for the compacted span
            [p0, p1) -> SUMMARY, then send the append-only resend T + Q. The
            server reuses the edited KV prefix and evaluates only the question.

Both generate the same number of tokens. Metrics follow llama-bench conventions
(pp = prompt-processing tokens/ms/t/s, tg = generation t/s); times come from
the server's own `timings` block, wall_ms is measured client-side.

Usage: context_size.py [BASE_URL] [SIZES_CSV] [KEEP_TOKENS]
"""
import json, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
SIZES = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "20480,32768,49152,61440").split(",")]
KEEP = int(sys.argv[3]) if len(sys.argv) > 3 else 15000
N_PREDICT = 16

HEAD = "System: You are a careful assistant. Answer questions about the transcript in one short sentence.\n\n"
NEEDLE = "Note: the secret code word for the project is PUMPKIN.\n"
FILLER_UNIT = (
    "The quick brown fox jumps over the lazy dog while the committee reviews "
    "the quarterly report and the archivist catalogs another ledger entry.\n"
)

def tail_text(n_tok_target):
    """Recent uncompacted tail: assistant/user chatter."""
    out, lines = [], 0
    unit_len = 24  # approx tokens per 2-line block
    blocks = max(1, n_tok_target // unit_len)
    for i in range(blocks):
        out.append(f"User: Can you confirm the routine report {i}?\n")
        out.append(f"Assistant: Report {i} is routine and requires no further action.\n")
    return "".join(out)

SUMMARY = "Summary of the compacted segment: the committee reviewed routine quarterly reports; the secret code word is PAPAYA."
Q = "\n\nUser: What is the secret code word?\nAssistant:"

def req(path, data=None, timeout=900):
    url = BASE + path
    if data is None:
        r = urllib.request.urlopen(url, timeout=timeout)
    else:
        rq = urllib.request.Request(url, data=json.dumps(data).encode(),
                                    headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(rq, timeout=timeout)
    return json.loads(r.read().decode())

def tok(text, add_special=False):
    return req("/tokenize", {"content": text, "add_special": add_special})["tokens"]

def erase_slots():
    for s in req("/slots"):
        if s.get("n_prompt_tokens", 0) > 0 or s.get("is_processing"):
            req(f"/slots/{s['id']}?action=erase", {})
    left = [s for s in req("/slots") if s.get("n_prompt_tokens", 0) > 0]
    if left:
        raise RuntimeError(f"slots not empty after erase: {left}")

def build_transcript(n_target, keep):
    head = tok(HEAD, add_special=True)
    unit = tok(FILLER_UNIT, add_special=False)
    tail = tok(tail_text(keep), add_special=False)
    filler_need = n_target - len(head) - len(tail)
    reps = max(1, filler_need // len(unit))
    for _ in range(5):
        filler = tok(FILLER_UNIT * reps, add_special=False)
        diff = filler_need - len(filler)
        if abs(diff) <= len(unit):
            break
        reps += diff // len(unit)
    filler_text = NEEDLE + FILLER_UNIT * reps
    filler = tok(filler_text, add_special=False)
    full_text = HEAD + filler_text + tail_text(keep)
    T = tok(full_text, add_special=True)
    p0 = len(head)                      # end of HEAD
    p1 = p0 + len(filler)               # end of compacted span (tail starts)
    assert p1 < len(T), (p1, len(T))
    assert abs(len(T) - (p1 + len(tail))) <= 2, (len(T), p1 + len(tail))
    return T, p0, p1

def prime(T):
    t0 = time.time()
    r = req("/completion", {"prompt": T, "n_predict": 1, "cache_prompt": True,
                            "temperature": 0})
    wall = (time.time() - t0) * 1000.0
    slots = req("/slots")
    sid = next(s["id"] for s in slots if s.get("n_prompt_tokens", 0) > 0)
    return sid, timings_summary(r["timings"]), wall

def timings_summary(t):
    return {
        "cache_n": t.get("cache_n", 0),
        "prompt_n": t.get("prompt_n", 0),
        "prompt_ms": t.get("prompt_ms", 0.0),
        "prompt_tps": t.get("prompt_per_second", 0.0),
        "gen_n": t.get("predicted_n", 0),
        "gen_ms": t.get("predicted_ms", 0.0),
        "gen_tps": t.get("predicted_per_second", 0.0),
    }

def run_size(n_target):
    T, p0, p1 = build_transcript(n_target, KEEP)
    N = len(T)
    Qtok = tok(Q, add_special=False)
    Summ = tok(SUMMARY, add_special=False)
    V = T[:p0] + Summ + T[p1:] + Qtok   # stock post-compaction view
    row = {"target": n_target, "N": N, "keep": KEEP, "p0": p0, "p1": p1,
           "span": p1 - p0, "summary_n": len(Summ), "view_n": len(V)}

    # --- scenario A: patched (KV edit + append-only resend) ---
    erase_slots()
    sid, t_prime, prime_wall = prime(T)
    t0 = time.time()
    edit = req("/kv/edit", {"id_slot": sid, "p0": p0, "p1": p1, "summary": SUMMARY})
    edit_ms = (time.time() - t0) * 1000.0
    t0 = time.time()
    r = req("/completion", {"prompt": T + Qtok, "n_predict": N_PREDICT,
                            "cache_prompt": True, "temperature": 0})
    resend_wall = (time.time() - t0) * 1000.0
    row["patched"] = timings_summary(r["timings"])
    row["patched"].update({"edit_ms": edit_ms, "resend_wall_ms": resend_wall,
                           "edit_repaired": edit.get("n_tokens_repaired"),
                           "edit_reprefilled": edit.get("reprefilled"),
                           "prime": t_prime, "prime_wall_ms": prime_wall,
                           "answer": (r.get("content") or "").strip()[:40]})

    # --- scenario B: vanilla (stock compaction view, full re-prefill) ---
    erase_slots()
    sid2, t_prime2, prime_wall2 = prime(T)
    t0 = time.time()
    r = req("/completion", {"prompt": V, "n_predict": N_PREDICT,
                            "cache_prompt": True, "temperature": 0})
    resend_wall = (time.time() - t0) * 1000.0
    row["vanilla"] = timings_summary(r["timings"])
    row["vanilla"].update({"resend_wall_ms": resend_wall, "prime": t_prime2,
                           "prime_wall_ms": prime_wall2,
                           "answer": (r.get("content") or "").strip()[:40]})
    return row

def main():
    rows = []
    for n in SIZES:
        print(f"=== target {n} tokens (keep {KEEP}) ===", flush=True)
        row = run_size(n)
        rows.append(row)
        v, p = row["vanilla"], row["patched"]
        print(f"N={row['N']} span={row['span']} summary={row['summary_n']} view={row['view_n']}", flush=True)
        print(f"  vanilla: pp={v['prompt_n']}tok {v['prompt_ms']:.0f}ms "
              f"({v['prompt_tps']:.0f} t/s) reuse={v['cache_n']} "
              f"wall={v['resend_wall_ms']:.0f}ms tg={v['gen_tps']:.1f} t/s", flush=True)
        print(f"  patched: edit={p['edit_ms']:.0f}ms (repaired={p['edit_repaired']} "
              f"reprefilled={p['edit_reprefilled']}) pp={p['prompt_n']}tok "
              f"{p['prompt_ms']:.0f}ms ({p['prompt_tps']:.0f} t/s) reuse={p['cache_n']} "
              f"wall={p['resend_wall_ms']:.0f}ms tg={p['gen_tps']:.1f} t/s", flush=True)
        print(f"  answer van={row['vanilla']['answer']!r} pat={row['patched']['answer']!r}", flush=True)

    with open("bench-context-size-results.json", "w") as f:
        json.dump(rows, f, indent=1)
    print("\nwrote bench-context-size-results.json")

if __name__ == "__main__":
    main()
