"""Per-phase profiling of the megakernel: work cycles vs total (work+barrier-wait) cycles.

Usage: python prof_mega.py --packed build/gpu/packed-doom160.pt --tokens 3000 [--ncta 0] [--no-spec]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "megakernel"))

from packed_model import (add_lxsrc, build_decode_plan, load_packed_runtime,  # noqa: E402
                          make_session)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packed", required=True)
    ap.add_argument("--elf", default=str(HERE.parents[2] / "build" / "asm-ray0-small.elf"))
    ap.add_argument("--lxsrc", default=str(HERE.parents[4] / "lxsrc"))
    ap.add_argument("--tokens", type=int, default=3000)
    ap.add_argument("--launch", type=int, default=256, help="tokens per launch")
    ap.add_argument("--ncta", type=int, default=0)
    ap.add_argument("--no-spec", action="store_true")
    ap.add_argument("--pair-layers", default="auto")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    add_lxsrc(a.lxsrc)
    import torch
    torch.set_grad_enabled(False)
    import mega

    rt = load_packed_runtime(a.elf, a.packed, a.lxsrc, device="cuda", compile_fast=False)
    rt.fast.dec = build_decode_plan(rt.fast, rt.model)
    probe = make_session(rt, 1)
    kw = {}
    if a.pair_layers == "auto":
        kw["pair_layers"] = tuple(range(6, rt.fast.n_chip - 1, 2))
    elif a.pair_layers:
        kw["pair_layers"] = tuple(int(x) for x in a.pair_layers.split(",") if x)
    mg = mega.Mega(rt.fast, rt.model, probe.cache, 0, ncta=a.ncta or None,
                   spec=not a.no_spec, **kw)
    dev = torch.device("cuda")
    n_ph, ncta = mg.n_phases, mg.ncta
    prof = torch.zeros(n_ph * ncta * 2 + n_ph * ncta * 8 + n_ph * 10, dtype=torch.int64, device=dev)

    # a few warmup steps, then timed+profiled launches
    preds = mg.run([0], 16, prof=prof)
    prof.zero_()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    done = 0
    while done < a.tokens:
        n = min(a.launch, a.tokens - done)
        preds = mg.run([preds[-1]], n, prof=prof)
        done += n
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    toks = done

    pr = prof[: n_ph * ncta * 2].view(n_ph, ncta, 2).cpu()
    work = pr[:, :, 0].float()  # cycles of math per phase per cta
    tot = pr[:, :, 1].float()   # work + barrier wait
    # per phase: mean over ctas; launches = toks
    clk = 1.41e9  # A100 boost clock; absolute us are approximate, ratios exact
    rows = []
    kinds = {0: "gdn", 1: "mlp", 2: "head"}
    for k in range(n_ph):
        w = work[k].mean().item() / toks
        wmax = work[k].max().item() / toks
        tt = tot[k].mean().item() / toks
        rows.append({
            "phase": k,
            "work_us": round(w / clk * 1e6, 2),
            "work_max_us": round(wmax / clk * 1e6, 2),
            "total_us": round(tt / clk * 1e6, 2),
            "wait_us": round((tt - w) / clk * 1e6, 2),
            "wait_vs_max_us": round((tt - wmax) / clk * 1e6, 2),
        })
    # note: phases overlap across ctas; wall-time share is what matters. Sum of per-phase
    # total_us is a lower-bound-ish structural view; also report aggregated stats.
    out = {
        "tok_per_s": round(toks / wall, 1),
        "wall_s": round(wall, 2),
        "tokens": toks,
        "n_phases": n_ph,
        "ncta": ncta,
        "us_per_token": round(wall / toks * 1e6, 1),
        "clock_hz": clk,
        "sum_work_us": round(sum(r["work_us"] for r in rows), 1),
        "sum_total_us": round(sum(r["total_us"] for r in rows), 1),
        "sum_wait_us": round(sum(r["wait_us"] for r in rows), 1),
        "phases": rows,
        "stats": mg.stats,
    }
    txt = json.dumps(out)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt[:2000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
