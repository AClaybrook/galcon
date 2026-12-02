"""Paired, low-noise promotion gate: candidate vs baseline on identical games against a fixed opponent panel.

Every (opponent, map seed, seat) game is played by both the candidate and the baseline, so map/seat variance
cancels in the paired score difference. Results are cached on disk keyed by (bot spec, opponent spec, arena,
seed, seat), so a baseline only has to be played once across gates.

    python -m galcon.gate --arena large24 \\
        --baseline "search:checkpoints/galcon_gen5_w24.pt" \\
        --candidate "search:checkpoints/galcon_gen5_w24.pt?large_checkpoint_path=checkpoints/galcon_gen5_w27_lg.pt" \\
        --seeds 16 --workers 4
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from galcon.tournament import _arena_params, _run_single_game

REPO_ROOT = Path(__file__).resolve().parent.parent

_LUA = "external/GalconModVault/esparano/bots"
DEFAULT_PANELS: Dict[str, List[str]] = {
    "large24": [
        f"lua:{_LUA}/sparky/bot_sparky_v1.6.lua",
        f"lua:{_LUA}/bot_hivemind/mod_botwar_testing.lua::bots_waffle3z_optimized",
        "search:checkpoints/galcon_gen5_w19.pt",
        "search:checkpoints/galcon_gen5_w21.pt",
        "pure:checkpoints/galcon_gen5_w24_pure.pt",
    ],
}
DEFAULT_PANELS["standard16"] = list(DEFAULT_PANELS["large24"])
DEFAULT_PANELS["standard18"] = list(DEFAULT_PANELS["large24"])
DEFAULT_PANELS["standard26"] = list(DEFAULT_PANELS["large24"])
DEFAULT_PANELS["compact6"] = list(DEFAULT_PANELS["large24"])
DEFAULT_SEED_BASE = {
    "compact6": 81000,
    "standard18": 82000,
    "large24": 83000,
    "standard26": 84000,
    "standard16": 85000,
}
_SCORE = {"win": 1.0, "draw": 0.5, "loss": 0.0}


def game_key(spec: str, opp: str, arena: str, seed: int, seat: int) -> str:
    return f"{spec}|{opp}|{arena}|{seed}|{seat}"


def build_tasks(specs: Sequence[str], panel: Sequence[str], arena: str, seeds: int, seed_base: int) -> List[Dict]:
    ap = _arena_params(arena, 0)
    tasks = []
    for spec in specs:
        for opp in panel:
            for k in range(seeds):
                for seat in (1, 2):
                    tasks.append(dict(spec_a=spec, spec_b=opp, seat_a=seat, map_seed=seed_base + k, arena=arena, **ap))
    return tasks


def paired_stats(cand: Sequence[float], base: Sequence[float]) -> Dict[str, float]:
    """Mean paired score difference, its 95% CI, and an Elo-equivalent (delta-method at the pooled score)."""
    n = len(cand)
    assert n == len(base) and n > 0
    d = [c - b for c, b in zip(cand, base)]
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / max(1, n - 1)
    se = math.sqrt(var / n)
    p = min(0.97, max(0.03, (sum(cand) + sum(base)) / (2 * n)))
    k = 400.0 / math.log(10.0) / (p * (1.0 - p))
    return {
        "n": n,
        "cand": sum(cand) / n,
        "base": sum(base) / n,
        "delta": mean,
        "ci95": 1.96 * se,
        "elo": k * mean,
        "elo_ci95": k * 1.96 * se,
        "disagree": sum(1 for x in d if abs(x) > 1e-9) / n,
    }


def _play(task: Dict) -> Tuple[str, str]:
    os.chdir(REPO_ROOT)
    t = {k: v for k, v in task.items() if k != "arena"}
    return game_key(task["spec_a"], task["spec_b"], task["arena"], task["map_seed"], task["seat_a"]), _run_single_game(t)["res_a"]


def run_gate(
    *,
    arena: str,
    baseline: str,
    candidate: str,
    panel: Sequence[str],
    seeds: int,
    seed_base: int,
    workers: int,
    cache_path: Path,
) -> Dict[str, Dict[str, float]]:
    cache: Dict[str, str] = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    tasks = build_tasks([baseline, candidate], panel, arena, seeds, seed_base)
    seen_k = set()
    todo = []
    for t in tasks:
        gk = game_key(t["spec_a"], t["spec_b"], arena, t["map_seed"], t["seat_a"])
        if gk not in cache and gk not in seen_k:
            seen_k.add(gk)
            todo.append(t)
    todo.sort(key=lambda t: ("search:" not in t["spec_b"]))  # slow Search-vs-Search games first
    print(f"[gate {arena}] {len(tasks)} games, {len(tasks) - len(todo)} cached, playing {len(todo)}", flush=True)
    t0 = time.time()
    if todo:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=mp.get_context("spawn")) as ex:
            for i, (key, res) in enumerate(ex.map(_play, todo, chunksize=1), 1):
                cache[key] = res
                if i % 10 == 0 or i == len(todo):
                    tmp = cache_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(cache))
                    tmp.replace(cache_path)
                    print(f"  ... {i}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)

    def scores(spec: str, opp: str) -> List[float]:
        return [_SCORE[cache[game_key(spec, opp, arena, seed_base + k, s)]] for k in range(seeds) for s in (1, 2)]

    out: Dict[str, Dict[str, float]] = {}
    all_c: List[float] = []
    all_b: List[float] = []
    for opp in panel:
        c, b = scores(candidate, opp), scores(baseline, opp)
        out[opp] = paired_stats(c, b)
        all_c += c
        all_b += b
    out["ALL"] = paired_stats(all_c, all_b)
    return out


def format_report(arena: str, stats: Dict[str, Dict[str, float]]) -> str:
    lines = [f"Paired gate [{arena}]  (candidate - baseline; 95% CI)"]
    for opp, s in stats.items():
        name = opp.split("/")[-1].split("::")[-1] if opp != "ALL" else "ALL"
        lines.append(
            f"  {name:34s} n={s['n']:4d}  cand={100*s['cand']:5.1f}%  base={100*s['base']:5.1f}%  "
            f"delta={100*s['delta']:+5.1f}±{100*s['ci95']:4.1f}pts  elo={s['elo']:+6.1f}±{s['elo_ci95']:5.1f}  "
            f"games differing={100*s['disagree']:4.1f}%"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paired candidate-vs-baseline promotion gate on a fixed opponent panel.")
    ap.add_argument("--arena", choices=sorted(DEFAULT_PANELS), required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--panel", nargs="+", default=None, help="Opponent specs (default: per-arena panel).")
    ap.add_argument("--seeds", type=int, default=16, help="Map seeds per opponent (each played from both seats).")
    ap.add_argument("--seed-base", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="outputs/gate_cache.json")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args(argv)
    stats = run_gate(
        arena=a.arena,
        baseline=a.baseline,
        candidate=a.candidate,
        panel=a.panel or DEFAULT_PANELS[a.arena],
        seeds=a.seeds,
        seed_base=a.seed_base if a.seed_base is not None else DEFAULT_SEED_BASE[a.arena],
        workers=a.workers,
        cache_path=REPO_ROOT / a.cache if not Path(a.cache).is_absolute() else Path(a.cache),
    )
    print(format_report(a.arena, stats), flush=True)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
