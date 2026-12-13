#!/usr/bin/env python3
"""Session-growth benchmark: compaction cost as a conversation grows.

Models an agentic session: every turn appends a fixed block of new content
(user message + tool output + assistant answer) and asks one question. When
the *effective* context (the compacted view the model is supposed to see)
would exceed THRESHOLD tokens, the client compacts. Two modes:

  vanilla   stock OpenCode compaction. The wire is rewritten to
            system + summary + kept tail; the server re-prefills the whole
            kept tail on the next request, and the slot depth resets.

  patched   plugin KV compaction. The compacted span is edited in place with
            POST /kv/edit and the *same append-only wire* is resent with the
            next turn; the server reuses the edited KV prefix and evaluates
            only the new turn. The slot depth tracks the wire, i.e. it is NOT
            reclaimed by compaction.

Per turn the script logs: wire length, slot depth, prompt-eval tokens/time,
cache reuse and generation t/s. The summary compares compaction cadence,
compaction cost, cumulative prefill and observed depth behaviour.

Usage: session_growth.py [BASE_URL] [--keep N] [--threshold N] [--turns N]
       [--delta N] [--predict N] [--initial N] [--modes patched,vanilla]
       [--out FILE]
"""
import json, sys, time, urllib.request

DEFAULTS = {
    "base": "http://127.0.0.1:8080",
    "keep": 15000,       # uncompacted tail kept by compaction
    "threshold": 24000,  # effective-context size that triggers compaction
    "turns": 42,         # total turns to simulate
    "delta": 600,        # tokens appended per turn (user + tool + assistant text)
    "predict": 4,        # tokens generated per turn (kept small for speed)
    "initial": 16000,    # initial transcript (system + prior history)
    "modes": "patched,vanilla",
    "out": "bench-session-growth-results.json",
}
STRING_OPTS = {"base", "modes", "out"}

HEAD = "System: You are a careful assistant. Answer questions about the transcript in one short sentence.\n\n"
NEEDLE = "Note: the secret code word for the project is PUMPKIN.\n"
FILLER_UNIT = (
    "The quick brown fox jumps over the lazy dog while the committee reviews "
    "the quarterly report and the archivist catalogs another ledger entry.\n"
)
SUMMARY = "Summary of the compacted segment: the committee reviewed routine quarterly reports; the secret code word is PAPAYA."
Q = "\n\nUser: What is the secret code word?\nAssistant:"

def parse_args(argv):
    cfg = dict(DEFAULTS)
    i = 1
    while i < len(argv):
        a = argv[i]
        if a.startswith("--"):
            k = a[2:]
            if k not in cfg:
                raise SystemExit(f"unknown option {a}")
            cfg[k] = argv[i + 1] if k in STRING_OPTS else int(argv[i + 1])
            i += 2
        else:
            cfg["base"] = a
            i += 1
    return cfg

def req(base, path, data=None, timeout=900):
    url = base + path
    if data is None:
        r = urllib.request.urlopen(url, timeout=timeout)
    else:
        rq = urllib.request.Request(url, data=json.dumps(data).encode(),
                                    headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(rq, timeout=timeout)
    return json.loads(r.read().decode())

def tok(base, text, add_special=False):
    return req(base, "/tokenize", {"content": text, "add_special": add_special})["tokens"]

def erase_slots(base):
    for s in req(base, "/slots"):
        if s.get("n_prompt_tokens", 0) > 0 or s.get("is_processing"):
            req(base, f"/slots/{s['id']}?action=erase", {})

def build_initial(base, n_target):
    head = tok(base, HEAD, add_special=True)
    unit = tok(base, FILLER_UNIT, add_special=False)
    reps = max(1, (n_target - len(head)) // len(unit))
    filler = tok(base, NEEDLE + FILLER_UNIT * reps, add_special=False)
    return head + filler

def turn_block(base, n_new):
    unit = tok(base, FILLER_UNIT, add_special=False)
    reps = max(1, n_new // len(unit))
    return tok(base, FILLER_UNIT * reps, add_special=False)

def request(base, prompt_tokens, n_predict):
    t0 = time.time()
    r = req(base, "/completion", {"prompt": prompt_tokens, "n_predict": n_predict,
                                  "cache_prompt": True, "temperature": 0,
                                  "return_tokens": True})
    wall = (time.time() - t0) * 1000.0
    return r, wall

def run_mode(cfg, mode, log):
    base = cfg["base"]
    keep, threshold, initial = cfg["keep"], cfg["threshold"], cfg["initial"]
    head_n = len(tok(base, HEAD, add_special=True))
    delta = turn_block(base, cfg["delta"])
    Qtok = tok(base, Q, add_special=False)
    Summ = tok(base, SUMMARY, add_special=False)
    if keep < 1 or threshold <= keep + head_n + len(Summ) + len(delta):
        raise SystemExit("threshold must exceed the post-compaction view (head+summary+keep)")
    if initial <= keep + head_n + len(Summ):
        raise SystemExit("initial transcript must be larger than the kept tail")

    erase_slots(base)
    wire = build_initial(base, initial)

    # prime the slot with the pre-compaction transcript
    r, _ = request(base, wire, 1)
    wire = wire + (r.get("tokens") or [])
    eff = len(wire)                      # size of the model-visible context
    depth_start = len(wire)              # KV positions consumed = wire length
    last_sid = r["id_slot"]

    turns, compactions = 0, 0
    tot_wall = tot_pp_ms = tot_pp_n = tot_gen_ms = tot_gen_n = 0.0
    compact_ms = 0.0                     # patched: edit time
    compact_prefill_ms = 0.0             # vanilla: post-compaction prefill
    depth_max = depth_start
    rows = []
    just_compacted = False

    while turns < cfg["turns"]:
        growth = len(delta) + len(Qtok)
        if eff + growth > threshold and len(wire) > keep + head_n + len(Summ) + 100:
            if mode == "patched":
                p0e, p1e = head_n, len(wire) - keep
                t0 = time.time()
                edit = req(base, "/kv/edit", {"id_slot": last_sid, "p0": p0e, "p1": p1e,
                                              "summary": SUMMARY})
                ms = (time.time() - t0) * 1000.0
                compact_ms += ms
                log(f"    [compact {compactions+1}] edit [{p0e},{p1e}) span={p1e-p0e} "
                    f"-> {edit['n_summary_tokens']} tok repaired={edit['n_tokens_repaired']} "
                    f"reprefilled={edit['reprefilled']} t={ms:.0f}ms")
                eff = head_n + len(Summ) + keep
            else:
                wire = wire[:head_n] + Summ + wire[len(wire) - keep:]
                eff = len(wire)
                log(f"    [compact {compactions+1}] wire rewritten: head+summary+tail = {eff} tok")
                just_compacted = True
            compactions += 1

        wire = wire + delta + Qtok
        eff += growth
        r, wall = request(base, wire, cfg["predict"])
        tm = r["timings"]
        gen = r.get("tokens") or []
        wire = wire + gen
        eff += len(gen)
        last_sid = r["id_slot"]
        turns += 1
        tot_wall += wall
        tot_pp_n += tm.get("prompt_n", 0)
        tot_pp_ms += tm.get("prompt_ms", 0.0)
        tot_gen_n += tm.get("predicted_n", 0)
        tot_gen_ms += tm.get("predicted_ms", 0.0)
        if just_compacted:
            compact_prefill_ms += tm.get("prompt_ms", 0.0)
            just_compacted = False
        d = len(wire)
        depth_max = max(depth_max, d)
        rows.append({"turn": turns, "wire": len(wire), "eff": eff, "depth": d,
                     "pp_n": tm.get("prompt_n", 0), "cache_n": tm.get("cache_n", 0),
                     "pp_ms": tm.get("prompt_ms", 0.0),
                     "gen_tps": tm.get("predicted_per_second", 0.0), "wall_ms": wall})
        log(f"  turn {turns:>3} wire={len(wire):>6} eff={eff:>6} depth={d:>6} "
            f"pp={rows[-1]['pp_n']:>6}tok/{rows[-1]['pp_ms']:>7.0f}ms "
            f"reuse={rows[-1]['cache_n']:>6} tg={rows[-1]['gen_tps']:>4.1f} "
            f"wall={wall:>6.0f}ms")
    depth_end = len(wire)

    return {
        "mode": mode, "keep": keep, "threshold": threshold,
        "turns": turns, "compactions": compactions,
        "wire_final": len(wire), "eff_final": eff,
        "depth_start": depth_start, "depth_end": depth_end, "depth_max": depth_max,
        "total_wall_ms": tot_wall, "avg_turn_ms": tot_wall / turns,
        "total_pp_n": tot_pp_n, "total_pp_ms": tot_pp_ms,
        "avg_pp_tps": (tot_pp_n / (tot_pp_ms / 1000.0)) if tot_pp_ms else 0.0,
        "total_gen_n": tot_gen_n, "total_gen_ms": tot_gen_ms,
        "avg_gen_tps": (tot_gen_n / (tot_gen_ms / 1000.0)) if tot_gen_ms else 0.0,
        "compact_edit_ms": compact_ms,
        "compact_prefill_ms": compact_prefill_ms,
        "rows": rows,
    }

def main():
    cfg = parse_args(sys.argv)
    out = {}
    for mode in cfg["modes"].split(","):
        print(f"=== {mode} (keep={cfg['keep']}, threshold={cfg['threshold']}, "
              f"delta={cfg['delta']}, turns={cfg['turns']}) ===", flush=True)
        out[mode] = run_mode(cfg, mode, print)
        s = out[mode]
        print(f"  -> {s['compactions']} compactions, total wall {s['total_wall_ms']/1000:.1f}s, "
              f"avg turn {s['avg_turn_ms']/1000:.2f}s, pp {s['total_pp_n']:.0f}tok/"
              f"{s['total_pp_ms']/1000:.1f}s, tg {s['avg_gen_tps']:.1f} t/s, "
              f"depth {s['depth_start']}..{s['depth_max']} (max)", flush=True)
    with open(cfg["out"], "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {cfg['out']}")

if __name__ == "__main__":
    main()
