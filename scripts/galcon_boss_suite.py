"""160g Boss Suite screener: Sparky 40g + Waffle 40g (18pl, 1t), Esparan 24g (2t), Large 24pl Sp/Wf 12g+12g (1t), Heuristics 32g (2t).

Usage: python scripts/galcon_boss_suite.py LABEL=search:ckpt.pt [LABEL=pure:ckpt.pt ...] [--workers 4] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from galcon.tournament import _run_single_game  # noqa: E402

SPARKY = "lua:external/GalconModVault/esparano/bots/sparky/bot_sparky_v1.6.lua"
WAFFLE = "lua:external/GalconModVault/esparano/bots/bot_hivemind/mod_botwar_testing.lua::bots_waffle3z_optimized"
ESPARAN = "lua:external/GalconModVault/esparano/bots/bot_esparanbot_v0.2/bot_esparanbot.lua"
STD = dict(num_planets=18, width=400.0, height=240.0, symmetric=True, max_ticks=200)
LG = dict(num_planets=24, width=560.0, height=340.0, symmetric=False, max_ticks=240)


def suite_tasks(spec: str):
    t = []

    def add(bucket, opp, bases, n_per_base, arena, act_every):
        for base in bases:
            for g in range(n_per_base):
                t.append((bucket, dict(spec_a=spec, spec_b=opp, seat_a=1 + (g % 2), map_seed=base + g // 2, act_every=act_every, **arena)))

    add("sparky", SPARKY, (9500, 14000), 20, STD, 1)
    add("waffle", WAFFLE, (9500, 14000), 20, STD, 1)
    add("esparan", ESPARAN, (9500, 15300), 12, STD, 2)
    add("lg_sparky", SPARKY, (39500,), 12, LG, 1)
    add("lg_waffle", WAFFLE, (39500,), 12, LG, 1)
    for i, h in enumerate(("tactical", "rusher", "macro", "classic")):
        add("heur", f"heuristic:{h}", (12000 + 100 * i,), 8, STD, 2)
    return t


def _run(item):
    label, bucket, task = item
    r = _run_single_game(task)
    return label, bucket, r["res_a"], float(sum(r["lat_a"]) / max(1, len(r["lat_a"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bots", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    items = []
    for b in a.bots:
        label, spec = b.split("=", 1)
        items += [(label, bk, tk) for bk, tk in suite_tasks(spec)]
    # Interleave expensive Large games first for better load balance
    items.sort(key=lambda x: 0 if x[1].startswith("lg_") else 1)
    res = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    lat = defaultdict(list)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
        for i, (label, bucket, r, ms) in enumerate(ex.map(_run, items, chunksize=1)):
            res[label][bucket][{"win": 0, "draw": 1, "loss": 2}[r]] += 1
            lat[label].append(ms)
            if (i + 1) % 40 == 0:
                print(f"  ... {i+1}/{len(items)} games ({time.time()-t0:.0f}s)", flush=True)
    out = {}
    for label, bks in res.items():
        sc = {k: (v[0] + 0.5 * v[1]) / max(1, sum(v)) for k, v in bks.items()}
        tot_w = sum(v[0] + 0.5 * v[1] for v in bks.values())
        tot_n = sum(sum(v) for v in bks.values())
        elo_w = 0.5 * sc["sparky"] + 0.4 * sc["waffle"] + 0.1 * sc["esparan"]
        out[label] = dict(buckets={k: list(v) for k, v in bks.items()}, scores=sc, elo_weighted=elo_w, total=tot_w / tot_n, ms=sum(lat[label]) / len(lat[label]))
        parts = " ".join(f"{k}={100*sc[k]:.1f}%({bks[k][0]}-{bks[k][1]}-{bks[k][2]})" for k in ("sparky", "waffle", "esparan", "lg_sparky", "lg_waffle", "heur"))
        print(f"[{label}] EloWtd={100*elo_w:.2f}% Total={100*tot_w/tot_n:.2f}% ({tot_n}g, {out[label]['ms']:.1f}ms/t) | {parts}", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
