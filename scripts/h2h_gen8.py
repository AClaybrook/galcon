#!/usr/bin/env python3
"""Paired head-to-head between two Gen 8 agents on the eval-preset boards (local C++ sim).

Each map seed is played twice with seats swapped, so map asymmetry cancels. Reports W-D-L,
score, Elo with a 95% CI (paired over seeds), timeout draws, average game length and per-tick
latency for each side.

    OMP_NUM_THREADS=1 python3 scripts/h2h_gen8.py --a mcts --b search --board 16 --seeds 50 --seed-base 60000

Agent specs: ``pure`` (gen8_pure), ``search`` (Search v3), ``mcts`` (Search v4/v5), ``beam`` (Reactive Beam Search); add overrides as
``mcts:sims=32,c_puct=1.5``. ``--checkpoint`` defaults to checkpoints/galcon_gen8_pure.pt; ``ckpt=PATH``
in a spec, or ``--ckpt-a`` / ``--ckpt-b``, gives that side its own checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BOARDS: Dict[str, Dict[str, Any]] = {
    "16": {"is_s16": True},
    "20": {"is_s20": True},
    "26": {},
}

_AGENTS: Dict[str, Any] = {}


def _parse_spec(spec: str) -> Tuple[str, Dict[str, Any]]:
    kind, _, rest = spec.partition(":")
    kw: Dict[str, Any] = {}
    for part in filter(None, rest.split(",")):
        k, _, v = part.partition("=")
        try:
            kw[k] = json.loads(v)
        except json.JSONDecodeError:
            kw[k] = v
    return kind, kw


def build_agent(spec: str, checkpoint: str) -> Any:
    import torch

    torch.set_num_threads(1)
    kind, kw = _parse_spec(spec)
    checkpoint = str(kw.pop("ckpt", checkpoint))
    if kind == "pure":
        from galcon.gen8_model import GalconGen8Agent

        return GalconGen8Agent(checkpoint, **kw)
    if kind == "search":
        from galcon.gen8_model import GalconGen8SearchAgent

        return GalconGen8SearchAgent(checkpoint, **kw)
    if kind == "mcts":
        from galcon.gen8_mcts import GalconGen8MCTSAgent

        return GalconGen8MCTSAgent(checkpoint, **kw)
    if kind == "beam":
        from galcon.gen8_mcts import GalconGen8BeamSearchAgent

        return GalconGen8BeamSearchAgent(checkpoint, **kw)
    raise ValueError(f"unknown agent spec {spec!r}")


def _init_worker(spec_a: str, spec_b: str, checkpoint: str) -> None:
    _AGENTS["a"] = build_agent(spec_a, checkpoint)
    _AGENTS["b"] = build_agent(spec_b, checkpoint) if spec_b != spec_a else build_agent(spec_b, checkpoint)


def play_game(agent_a: Any, agent_b: Any, board: str, map_seed: int, seat_a: int) -> Dict[str, Any]:
    from galcon.gen7_vec_env import make_env_spec
    from galcon.sim import GalconSim, generate_galcon_map

    spec = make_env_spec(int(map_seed), **BOARDS[board])
    planets = generate_galcon_map(
        seed=spec.seed, num_planets=spec.num_planets, width=spec.width, height=spec.height,
        symmetric=spec.symmetric, neutral_ships_max=spec.neutral_ships_max,
    )
    sim = GalconSim(planets, [], width=spec.width, height=spec.height, max_ticks=spec.max_ticks,
                    allow_redirect=spec.allow_redirect, use_cpp=True)
    seat_b = 2 if seat_a == 1 else 1
    for ag in (agent_a, agent_b):
        if hasattr(ag, "reset"):
            ag.reset()
    lat_a: List[float] = []
    lat_b: List[float] = []
    while not sim.done:
        t0 = time.perf_counter()
        oa = agent_a.act(sim, seat_a)
        t1 = time.perf_counter()
        ob = agent_b.act(sim, seat_b)
        t2 = time.perf_counter()
        lat_a.append((t1 - t0) * 1e3)
        lat_b.append((t2 - t1) * 1e3)
        sim.step({seat_a: oa, seat_b: ob})
    w = sim.winner()
    res = 1.0 if w == seat_a else (0.0 if w == seat_b else 0.5)
    return {
        "seed": int(map_seed), "seat_a": int(seat_a), "board": board, "score_a": res,
        "ticks": int(sim.tick), "timeout": bool(w not in (1, 2) and sim.tick >= sim.max_ticks),
        "ms_a": float(sum(lat_a) / max(1, len(lat_a))), "ms_b": float(sum(lat_b) / max(1, len(lat_b))),
        "ms_a_max": float(max(lat_a, default=0.0)), "ms_b_max": float(max(lat_b, default=0.0)),
    }


def _run_task(task: Tuple[str, int, int]) -> Dict[str, Any]:
    board, seed, seat = task
    return play_game(_AGENTS["a"], _AGENTS["b"], board, seed, seat)


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    w = sum(r["score_a"] == 1.0 for r in rows)
    d = sum(r["score_a"] == 0.5 for r in rows)
    l_ = n - w - d
    by_seed: Dict[Tuple[str, int], List[float]] = {}
    for r in rows:
        by_seed.setdefault((r["board"], r["seed"]), []).append(r["score_a"])
    pair_means = [sum(v) / len(v) for v in by_seed.values()]
    m = sum(pair_means) / len(pair_means)
    k = len(pair_means)
    # Use the paired seed as the independent sample.  A normal interval based on
    # empirical variance can collapse to zero when a small run happens to have
    # identical outcomes, so use a Wilson interval with fractional successes.
    # This is deliberately conservative for promotion gates.
    z = 1.96
    den = 1.0 + z * z / k
    centre = (m + z * z / (2.0 * k)) / den
    radius = z * math.sqrt((m * (1.0 - m) + z * z / (4.0 * k)) / k) / den
    score_lo = max(0.0, centre - radius)
    score_hi = min(1.0, centre + radius)

    def elo(s: float) -> float:
        s = min(max(s, 1e-3), 1 - 1e-3)
        return -400.0 * math.log10(1.0 / s - 1.0)

    return {
        "n": n, "pairs": k, "W": w, "D": d, "L": l_, "score": m,
        "score_lo": score_lo, "score_hi": score_hi,
        "elo": elo(m), "elo_lo": elo(score_lo), "elo_hi": elo(score_hi),
        "timeouts": sum(r["timeout"] for r in rows), "avg_ticks": sum(r["ticks"] for r in rows) / n,
        "ms_a": sum(r["ms_a"] for r in rows) / n, "ms_b": sum(r["ms_b"] for r in rows) / n,
        "ms_a_max": max(r["ms_a_max"] for r in rows), "ms_b_max": max(r["ms_b_max"] for r in rows),
    }


def format_summary(name: str, s: Dict[str, Any]) -> str:
    if not s.get("n"):
        return f"{name}: no games"
    return (
        f"{name}: n={s['n']} W-D-L {s['W']}-{s['D']}-{s['L']} score {s['score']:.3f} "
        f"Elo {s['elo']:+.0f} [{s['elo_lo']:+.0f}, {s['elo_hi']:+.0f}] "
        f"timeouts {s['timeouts']} avg_ticks {s['avg_ticks']:.1f} "
        f"ms/t A {s['ms_a']:.1f} (max {s['ms_a_max']:.0f}) B {s['ms_b']:.1f} (max {s['ms_b_max']:.0f})"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--board", default="16", help="Comma list of 16,20,26.")
    ap.add_argument("--seeds", type=int, default=20, help="Map seeds per board; each is played in both seats.")
    ap.add_argument("--seed-base", type=int, default=60000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--checkpoint", default=str(REPO_ROOT / "checkpoints" / "galcon_gen8_pure.pt"))
    ap.add_argument("--ckpt-a", default=None, help="Checkpoint for side A only (same as ckpt=PATH in --a).")
    ap.add_argument("--ckpt-b", default=None, help="Checkpoint for side B only (same as ckpt=PATH in --b).")
    ap.add_argument("--out", default=None, help="Optional JSONL path for per-game rows; rerunning with it resumes.")
    ap.add_argument("--summary-json", default=None, help="Optional path for the combined summary as JSON.")
    args = ap.parse_args(argv)
    for side in ("a", "b"):
        ck = getattr(args, f"ckpt_{side}")
        if ck:
            spec = getattr(args, side)
            setattr(args, side, f"{spec}{',' if ':' in spec else ':'}ckpt={ck}")

    boards = [b.strip() for b in args.board.split(",") if b.strip()]
    tasks = [(b, args.seed_base + i, seat) for b in boards for i in range(args.seeds) for seat in (1, 2)]
    rows: List[Dict[str, Any]] = []
    if args.out and Path(args.out).is_file():
        # Resume: keep finished games from an earlier (interrupted) run with the same --out.
        want = set(tasks)
        for line in Path(args.out).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if (r["board"], r["seed"], r["seat_a"]) in want:
                    rows.append(r)
        done = {(r["board"], r["seed"], r["seat_a"]) for r in rows}
        tasks = [t for t in tasks if t not in done]
        print(f"resuming: {len(rows)} games already in {args.out}, {len(tasks)} to play", flush=True)
    t0 = time.time()
    if args.workers <= 1:
        _init_worker(args.a, args.b, args.checkpoint)
        it = map(_run_task, tasks)
    else:
        import multiprocessing as mp

        pool = mp.get_context("spawn").Pool(args.workers, initializer=_init_worker, initargs=(args.a, args.b, args.checkpoint))
        it = pool.imap_unordered(_run_task, tasks)
    out_f = open(args.out, "a") if args.out else None
    for r in it:
        rows.append(r)
        if out_f:
            out_f.write(json.dumps(r) + "\n")
            out_f.flush()
    if out_f:
        out_f.close()
    print(f"A={args.a}  B={args.b}  seed_base={args.seed_base}  {time.time() - t0:.0f}s")
    for b in boards:
        print(format_summary(f"{b}p", summarize([r for r in rows if r["board"] == b])))
    if len(boards) > 1:
        print(format_summary("all", summarize(rows)))
    if args.summary_json:
        summ = {"a": args.a, "b": args.b, "seed_base": args.seed_base, "all": summarize(rows),
                "boards": {b: summarize([r for r in rows if r["board"] == b]) for b in boards}}
        Path(args.summary_json).write_text(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
