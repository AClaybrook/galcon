"""Stage 1 (Winner-Filtered Multi-Bot BC + Opening Specialist) & Stage 2 (League PPO) trainer for Gen 6.

Trains ``GalconGen6Transformer`` (joint Planet+Fleet tokens, C99 multi-hop reachability,
target-first coordinated send+redirect selection, and dual opening/main nets) directly on
calibrated Galcon 2 physics (``standard26`` 618x412 & ``standard16`` 480x320).

Examples:
    python3 -m galcon.gen6_train collect --games 140 --workers 2 --out outputs/gen6_bc_data.npz
    python3 -m galcon.gen6_train train_bc --data outputs/gen6_bc_data.npz --epochs 14 --open-epochs 8 --out checkpoints/galcon_gen6_bc.pt
    python3 -m galcon.gen6_train train_ppo --init checkpoints/galcon_gen6_bc.pt --iters 10 --episodes 32 --workers 2 --out checkpoints/galcon_gen6_pure.pt
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import multiprocessing
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from galcon.gen6_model import (
    GEN6_DEFAULT_MIDGAME_HOLD_BIAS,
    GEN6_DEFAULT_REDIR_THRESHOLD,
    GEN6_GLOB_DIM,
    GEN6_MAX_FLEETS,
    GEN6_MAX_PLANETS,
    GEN6_NUM_PCT_BUCKETS,
    GEN6_OPENING_SWAP_T,
    GEN6_SEL_EXTRA_DIM,
    GEN6_TOKEN_DIM,
    EncodedGen6State,
    GalconGen6Agent,
    GalconGen6Transformer,
    build_galcon_gen6_transformer,
    compute_sel_extra,
    decode_gen6_orders,
    extract_gen6_state,
    load_gen6_bundle,
    load_gen6_checkpoint,
    save_gen6_checkpoint,
)
from galcon.sim import GalconSim, Order, Planet, RedirOrder, SendOrder, generate_galcon_map

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARENA_ROOT = REPO_ROOT / "external" / "galcon-bot-arena"


def _resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        dev = device
    elif str(device).lower() in ("dml", "directml"):
        import torch_directml

        if torch_directml.device_count() <= 0:
            raise RuntimeError("Requested device='dml', but no DirectML GPU found.")
        dev = torch_directml.device()
    elif str(device).lower() == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(str(device))
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return dev


def _amp_ctx(dev: torch.device):
    """Enable bfloat16 Tensor Core autocast on supported CUDA GPUs (L4/A100/H100/G4 Blackwell)."""
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _mp_context_for_workers() -> Optional[Any]:
    # Forking after CUDA initialization can deadlock worker processes; use spawn when CUDA is active.
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return multiprocessing.get_context("spawn")
    return None


def _ensure_arena_path(arena_root: Path = DEFAULT_ARENA_ROOT) -> bool:
    if arena_root.is_dir():
        s = str(arena_root)
        if s not in sys.path:
            sys.path.insert(0, s)
        return True
    return False


_BOT_POOL_CACHE: Dict[str, Tuple[Any, Any]] = {}


def _sparring_spec_sig(spec: str) -> Any:
    """Return a cache invalidation signature for file-backed ``gen6`` specs."""
    ckpt_s: Optional[str] = None
    if spec.startswith("gen6:"):
        ckpt_s = spec[5:]
    elif spec.startswith("gen6_search@"):
        _, ckpt_s = spec[12:].split(":", 1)
    elif spec.startswith("gen6_search:"):
        ckpt_s = spec[12:]
    if ckpt_s is not None and os.path.exists(ckpt_s):
        st = os.stat(ckpt_s)
        return (int(st.st_mtime_ns), int(st.st_size))
    return None


def _load_sparring_bot(spec: str, arena_root: Path = DEFAULT_ARENA_ROOT):
    """Load an opponent callable ``(sim, player) -> List[Order]`` (supports ``arena:``, ``ours:``, ``gen6:``)."""
    sig = _sparring_spec_sig(spec)
    cached = _BOT_POOL_CACHE.get(spec)
    if cached is not None and cached[0] == sig:
        return cached[1]
    if spec.startswith("arena:"):
        if not _ensure_arena_path(arena_root):
            raise FileNotFoundError(f"Arena bot {spec!r} requires galcon-bot-arena at {arena_root}")
        import galcon_bot_arena.sim as asim
        from galcon_bot_arena.bots import make_bot as make_arena_bot

        abot = make_arena_bot(spec[6:])

        class _ArenaBotAdapter:
            def reset(self) -> None:
                if hasattr(abot, "reset"):
                    abot.reset()

            def act(self, sim: GalconSim, player: int) -> List[Order]:
                pls = [
                    asim.Planet(p.id, p.owner, float(p.ships), float(p.x), float(p.y), float(p.production), float(p.radius))
                    for p in sim.planets.values()
                ]
                fls = [
                    asim.Fleet(
                        id=f.id,
                        owner=f.owner,
                        ships=float(f.ships),
                        x=float(f.x),
                        y=float(f.y),
                        source=f.source,
                        target=f.target,
                        radius=float(f.radius),
                        num_units=int(f.num_units),
                        units=[list(u) for u in f.units] if f.units is not None else None,
                        unit_headings=[list(h) for h in f.unit_headings] if f.unit_headings is not None else None,
                    )
                    for f in sim.fleets.values()
                ]
                es = asim.GalconSim(
                    pls,
                    fls,
                    width=float(sim.width),
                    height=float(sim.height),
                    fleet_speed=float(sim.fleet_speed),
                    tick_dt=float(sim.tick_dt),
                    max_ticks=int(sim.max_ticks),
                    tick=int(sim.tick),
                    next_fleet_id=int(sim.next_fleet_id),
                    allow_redirect=bool(sim.allow_redirect),
                    physics_substeps=int(sim.physics_substeps),
                    use_cpp=True,
                )
                es.done = bool(sim.done)
                es._winner = int(sim.winner())
                raw_orders = abot.act(es, player)
                out: List[Order] = []
                for o in raw_orders:
                    if isinstance(o, asim.SendOrder):
                        out.append(SendOrder(src_id=int(o.src_id), dst_id=int(o.dst_id), percent=int(o.percent)))
                    elif isinstance(o, asim.RedirOrder):
                        out.append(RedirOrder(fleet_id=int(o.fleet_id), dst_id=int(o.dst_id)))
                return out

        bot = _ArenaBotAdapter()
    elif spec.startswith("ours:"):
        from galcon.gbots_client import load_bot

        fn = load_bot(spec[5:])

        class _FnWrap:
            def reset(self) -> None:
                pass

            def act(self, sim: GalconSim, player: int) -> List[Order]:
                return fn(sim, player)

        bot = _FnWrap()
    elif spec.startswith("gen6:"):
        bot = GalconGen6Agent(spec[5:])
    elif spec.startswith("gen6_search:") or spec.startswith("gen6_search@"):
        from galcon.gen6_model import GalconGen6SearchAgent

        if spec.startswith("gen6_search@"):
            head, ckpt_s = spec[12:].split(":", 1)
            st = float(head)
            bot = GalconGen6SearchAgent(ckpt_s, search_start_t=st, val_weight_open=0.55 if st < 10.0 else 0.75)
        else:
            bot = GalconGen6SearchAgent(spec[12:])
    else:
        raise ValueError(f"Unknown sparring bot spec: {spec!r}")
    if spec.startswith("gen6"):
        # Evict oldest cached model snapshots without touching slow-to-init arena bots.
        gen6_keys = [k for k in _BOT_POOL_CACHE if k.startswith("gen6") and k != spec]
        while len(gen6_keys) >= 12:
            _BOT_POOL_CACHE.pop(gen6_keys.pop(0), None)
    _BOT_POOL_CACHE[spec] = (sig, bot)
    return bot


def _orders_to_gen6_label(
    sim: GalconSim,
    enc: EncodedGen6State,
    orders: Sequence[Order],
) -> Tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Encode a bot's tick orders into target-first Gen 6 supervision labels.

    Returns ``(act_idx, pct_bucket, has_pct, sel_target, sel_extra, legal_sel)`` where
    ``act_idx == 0`` means HOLD and ``act_idx == target_slot + 1`` targets ``planet_ids[target_slot]``.
    """
    p_cnt = len(enc.planet_ids)
    tn = enc.tok.shape[0]
    p_slot = {pid: i for i, pid in enumerate(enc.planet_ids)}
    f_slot = {fid: p_cnt + k for k, fid in enumerate(enc.fleet_ids)}

    if not orders:
        return (
            0,
            9,
            0,
            np.zeros(tn, dtype=np.float32),
            np.zeros((tn, GEN6_SEL_EXTRA_DIM), dtype=np.float32),
            np.zeros(tn, dtype=np.bool_),
        )

    # Group valid orders by target planet and pick the highest ship-mass target cluster
    by_dst: Dict[int, List[Tuple[int, float, Optional[int]]]] = {}
    for o in orders:
        if isinstance(o, SendOrder):
            di = p_slot.get(o.dst_id)
            si = p_slot.get(o.src_id)
            p_src = sim.planets.get(o.src_id)
            if di is None or si is None or di == si or p_src is None or p_src.owner != enc.player:
                continue
            mass = float(min(p_src.ships, math.floor(p_src.ships * max(1, min(100, int(o.percent))) / 100.0 + 0.5)))
            if mass < 1.0:
                continue
            by_dst.setdefault(di, []).append((si, mass, int(o.percent)))
        elif isinstance(o, RedirOrder) and sim.allow_redirect:
            di = p_slot.get(o.dst_id)
            fi = f_slot.get(o.fleet_id)
            fl = sim.fleets.get(o.fleet_id)
            if di is None or fi is None or fl is None or fl.owner != enc.player or fl.target == o.dst_id:
                continue
            by_dst.setdefault(di, []).append((fi, float(fl.ships), None))

    if not by_dst:
        return (
            0,
            9,
            0,
            np.zeros(tn, dtype=np.float32),
            np.zeros((tn, GEN6_SEL_EXTRA_DIM), dtype=np.float32),
            np.zeros(tn, dtype=np.bool_),
        )

    best_dst = max(by_dst.keys(), key=lambda d: sum(m for _, m, _ in by_dst[d]))
    sel_extra, legal_sel = compute_sel_extra(enc, best_dst)
    sel_target = np.zeros(tn, dtype=np.float32)
    pct_num = 0.0
    pct_den = 0.0
    for src_slot, mass, pct in by_dst[best_dst]:
        if legal_sel[src_slot]:
            sel_target[src_slot] = 1.0
            if pct is not None:
                pct_num += mass * float(pct)
                pct_den += mass

    if not np.any(sel_target > 0.5):
        return (
            0,
            9,
            0,
            np.zeros(tn, dtype=np.float32),
            np.zeros((tn, GEN6_SEL_EXTRA_DIM), dtype=np.float32),
            np.zeros(tn, dtype=np.bool_),
        )

    if pct_den > 0.0:
        avg_pct = pct_num / pct_den
        pct_bucket = max(0, min(GEN6_NUM_PCT_BUCKETS - 1, int(round(avg_pct / 5.0)) - 1))
        has_pct = 1
    else:
        pct_bucket = 9
        has_pct = 0

    return best_dst + 1, pct_bucket, has_pct, sel_target, sel_extra, legal_sel


def _pack_fixed(
    enc: EncodedGen6State,
    act_idx: int,
    pct_bucket: int,
    has_pct: int,
    has_policy: int,
    sel_target: np.ndarray,
    sel_extra: np.ndarray,
    legal_sel: np.ndarray,
    wdl_target: int,
    tick: int,
) -> Dict[str, Any]:
    """Pack a single variable-(P, F) transition cleanly into compact numpy arrays."""
    p_cnt = len(enc.planet_ids)
    f_cnt = len(enc.fleet_ids)
    return {
        "p_cnt": np.int16(p_cnt),
        "f_cnt": np.int16(f_cnt),
        "tok": enc.tok.astype(np.float16),
        "coords": enc.coords.astype(np.float16),
        "ftgt": enc.ftgt.astype(np.int16),
        "glob": enc.glob.astype(np.float32),
        "act_idx": np.int16(act_idx),
        "pct_bucket": np.int16(pct_bucket),
        "has_pct": np.int8(has_pct),
        "has_policy": np.int8(has_policy),
        "sel_target": sel_target.astype(np.uint8),
        "sel_extra": sel_extra.astype(np.float16),
        "legal_sel": legal_sel.astype(np.uint8),
        "wdl_target": np.int8(wdl_target),
        "tick": np.int16(tick),
    }


def _collect_game_chunk(task: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    torch.set_num_threads(1)
    rng = random.Random(int(task["rng_seed"]))
    arena_root = Path(task["arena_root"])
    specs = list(task["game_specs"])

    samples: List[Dict[str, Any]] = []
    stats = {
        "games": 0,
        "p1_win": 0,
        "p2_win": 0,
        "draw": 0,
        "oracle_wins": 0,
        "oracle_draws": 0,
        "oracle_losses": 0,
        "policy_ticks": 0,
        "redir_ticks": 0,
        "hold_ticks": 0,
    }

    for gs in specs:
        b1 = _load_sparring_bot(gs["bot1"], arena_root)
        b2 = _load_sparring_bot(gs["bot2"], arena_root)
        b1.reset()
        b2.reset()

        p_raw = generate_galcon_map(
            seed=int(gs["seed"]),
            num_planets=int(gs["num_planets"]),
            width=float(gs["width"]),
            height=float(gs["height"]),
            symmetric=bool(gs["symmetric"]),
        )
        sim = GalconSim(
            p_raw,
            [],
            width=float(gs["width"]),
            height=float(gs["height"]),
            max_ticks=int(gs["max_ticks"]),
            allow_redirect=bool(gs["allow_redirect"]),
            use_cpp=True,
        )

        # Determine consistent per-player canonical mirror once on tick 0
        mirrors: Dict[int, Tuple[bool, bool]] = {}
        for pl in (1, 2):
            best_p = max((p for p in sim.planets.values() if p.owner == pl), key=lambda p: p.production, default=None)
            if best_p is not None:
                mirrors[pl] = (best_p.x > sim.width * 0.5, best_p.y > sim.height * 0.5)
            else:
                mirrors[pl] = (False, False)

        oracle_spec = gs.get("oracle")
        oracle_bot = _load_sparring_bot(oracle_spec, arena_root) if oracle_spec else None
        if oracle_bot is not None:
            oracle_bot.reset()
        policy_seats = set(gs.get("policy_seats", (1, 2)))

        traj: Dict[int, List[Tuple[EncodedGen6State, int, int, int, np.ndarray, np.ndarray, np.ndarray, int]]] = {1: [], 2: []}
        while not sim.done and sim.tick < sim.max_ticks:
            o1 = b1.act(sim, 1)
            o2 = b2.act(sim, 2)
            t_cur = int(sim.tick)
            for pl, ords in ((1, o1), (2, o2)):
                mx, my = mirrors[pl]
                enc = extract_gen6_state(sim, pl, mirror_x=mx, mirror_y=my)
                if pl in policy_seats:
                    lbl_ords = oracle_bot.act(sim, pl) if oracle_bot is not None else ords
                    act_idx, pct_b, has_pct, sel_t, sel_ex, legal_s = _orders_to_gen6_label(sim, enc, lbl_ords)
                else:
                    tn = enc.tok.shape[0]
                    act_idx, pct_b, has_pct = 0, 9, 0
                    sel_t = np.zeros(tn, dtype=np.float32)
                    sel_ex = np.zeros((tn, GEN6_SEL_EXTRA_DIM), dtype=np.float32)
                    legal_s = np.zeros(tn, dtype=np.bool_)
                traj[pl].append((enc, act_idx, pct_b, has_pct, sel_t, sel_ex, legal_s, t_cur))
            sim.step({1: o1, 2: o2})

        win = sim.winner()
        stats["games"] += 1
        if win == 1:
            stats["p1_win"] += 1
        elif win == 2:
            stats["p2_win"] += 1
        else:
            stats["draw"] += 1

        coherent_mode = bool(gs.get("coherent", False))
        win_only_policy = bool(gs.get("win_only_policy", False))
        for pl in (1, 2):
            if win == pl:
                wdl = 2
            elif win == 0:
                wdl = 1
            else:
                wdl = 0
            if pl in policy_seats:
                if win == pl:
                    stats["oracle_wins"] += 1
                elif win == 0:
                    stats["oracle_draws"] += 1
                else:
                    stats["oracle_losses"] += 1
            if coherent_mode:
                keep_policy = (pl in policy_seats) and ((not win_only_policy) or (win == pl) or (win == 0))
            else:
                keep_policy = win == pl

            for enc, act_idx, pct_b, has_pct, sel_t, sel_ex, legal_s, t_cur in traj[pl]:
                # Always retain oracle-seat losing trajectories for WDL calibration (has_policy=0); subsample opponent seats.
                if not keep_policy and (pl not in policy_seats) and rng.random() > 0.30:
                    continue
                if keep_policy:
                    if act_idx == 0:
                        stats["hold_ticks"] += 1
                    else:
                        p_cnt = len(enc.planet_ids)
                        if sel_t.shape[0] > p_cnt and np.any(sel_t[p_cnt:] > 0.5):
                            stats["redir_ticks"] += 1
                    stats["policy_ticks"] += 1
                    samples.append(_pack_fixed(enc, act_idx, pct_b, has_pct, 1, sel_t, sel_ex, legal_s, wdl, t_cur))
                else:
                    tn = enc.tok.shape[0]
                    samples.append(
                        _pack_fixed(
                            enc,
                            0,
                            9,
                            0,
                            0,
                            np.zeros(tn, dtype=np.float32),
                            np.zeros((tn, GEN6_SEL_EXTRA_DIM), dtype=np.float32),
                            np.zeros(tn, dtype=np.bool_),
                            wdl,
                            t_cur,
                        )
                    )
    return samples, stats


def collect_bc_dataset(
    *,
    num_games: int = 150,
    seed_base: int = 50000,
    workers: int = 2,
    out_path: str | Path = "outputs/gen6_bc_data.npz",
    oracle: str = "arena:waffleopt",
    student: Optional[str] = None,
    noredir_frac: float = 0.20,
    s16_frac: float = 0.20,
    win_only_policy: Optional[bool] = None,
    arena_root: Path = DEFAULT_ARENA_ROOT,
) -> Path:
    """Collect coherent single-oracle BC or live-rollout DAgger demonstrations on calibrated G2 physics.

    Partitions games cleanly into ``(1 - noredir_frac - s16_frac)`` standard26 Redir-ON,
    ``noredir_frac`` standard26 Redir-OFF, and ``s16_frac`` standard16 Redir-ON.
    When ``student`` is provided (e.g. ``gen6:checkpoints/galcon_gen6_bc.pt``), the student plays
    live games against diverse arena opponents while ``oracle`` (default ``arena:waffleopt``, an open
    algorithmic C++17 bot) labels every visited student state (DAgger).
    """
    t0 = time.perf_counter()
    has_arena = arena_root.is_dir()
    oracle_spec = oracle if (has_arena and oracle) else "ours:w30_pure_std"
    is_search_ei = oracle_spec.startswith("gen6_search:") or oracle_spec.startswith("gen6_search@")
    use_win_only = (is_search_ei and not student and int(num_games) >= 16) if win_only_policy is None else bool(win_only_policy)
    if has_arena:
        # Diverse opponents against the coherent algorithmic teacher (or live student in DAgger mode)
        opps_on = [
            "arena:waffle",
            "arena:sparkyn",
            "arena:counter",
            "arena:sparky",
            "ours:w30_pure_std",
            "arena:hivemind",
        ]
        if is_search_ei:
            ckpt_s = oracle_spec.split(":", 1)[1]
            self_spec = f"gen6:{ckpt_s}"
            opps_on = ["arena:waffleopt", "arena:waffleopt", "arena:waffle", self_spec, "arena:sparkyn", "arena:counter", "arena:hivemind"]
            opps_16 = ["arena:waffleopt", "arena:waffle", self_spec, "arena:sparkyn", "arena:counter", "arena:hivemind"]
        elif student or oracle_spec != "arena:waffleopt":
            opps_on = ["arena:waffleopt", "arena:waffle", "arena:sparkyn", "arena:counter", "arena:sparky", "arena:hivemind"]
            opps_16 = ["arena:waffleopt", "arena:waffle", "arena:sparkyn", "arena:counter", "ours:w30_pure", "arena:hivemind"]
        else:
            opps_16 = ["arena:waffle", "arena:sparkyn", "arena:counter", "ours:w30_pure", "arena:hivemind"]
        opps_off = ["arena:sparkyn", "arena:waffle", "arena:waffleopt", "ours:w30_pure"] if student else ["arena:sparkyn", "arena:waffle", "ours:w30_pure"]
    else:
        opps_on = ["ours:w24_pure", "ours:easy"]
        opps_16 = ["ours:w24_pure", "ours:easy"]
        opps_off = ["ours:w24_pure"]

    rng = random.Random(seed_base)
    game_specs: List[Dict[str, Any]] = []
    actor_spec = student if student else oracle_spec
    n_tot = int(num_games)
    n_noredir = int(round(n_tot * max(0.0, min(1.0, float(noredir_frac)))))
    n_s16 = int(round(n_tot * max(0.0, min(1.0 - float(noredir_frac), float(s16_frac)))))
    mode_counts = {"nr": 0, "s16": 0, "s26": 0}
    for i in range(n_tot):
        if i < n_noredir:
            mode_k, is_26, allow_redir, pool = "nr", True, False, opps_off
        elif i < n_noredir + n_s16:
            mode_k, is_26, allow_redir, pool = "s16", False, True, opps_16
        else:
            mode_k, is_26, allow_redir, pool = "s26", True, True, opps_on
        m_i = mode_counts[mode_k]
        mode_counts[mode_k] = m_i + 1
        opp_spec = pool[(m_i // 2) % len(pool)]
        seat_a = 1 if (m_i % 2 == 0) else 2
        b1, b2 = (actor_spec, opp_spec) if seat_a == 1 else (opp_spec, actor_spec)
        game_specs.append(
            {
                "seed": seed_base + i,
                "num_planets": 26 if is_26 else 16,
                "width": 618.0 if is_26 else 480.0,
                "height": 412.0 if is_26 else 320.0,
                "symmetric": True,
                "max_ticks": 240,
                "allow_redirect": allow_redir,
                "bot1": b1,
                "bot2": b2,
                "oracle": oracle_spec if student else None,
                "policy_seats": [seat_a],
                "coherent": True,
                "win_only_policy": use_win_only,
            }
        )

    n_chunks = max(1, int(workers) * 4)
    chunks = [game_specs[k::n_chunks] for k in range(n_chunks) if game_specs[k::n_chunks]]
    tasks = [{"game_specs": ch, "rng_seed": seed_base + 7919 * idx, "arena_root": str(arena_root)} for idx, ch in enumerate(chunks)]

    all_samples: List[Dict[str, Any]] = []
    tot = {
        "games": 0,
        "p1_win": 0,
        "p2_win": 0,
        "draw": 0,
        "oracle_wins": 0,
        "oracle_draws": 0,
        "oracle_losses": 0,
        "policy_ticks": 0,
        "redir_ticks": 0,
        "hold_ticks": 0,
    }
    if workers <= 1:
        for t in tasks:
            s_part, st = _collect_game_chunk(t)
            all_samples.extend(s_part)
            for k in tot:
                tot[k] += st[k]
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            futs = [ex.submit(_collect_game_chunk, t) for t in tasks]
            for fut in as_completed(futs):
                s_part, st = fut.result()
                all_samples.extend(s_part)
                for k in tot:
                    tot[k] += st[k]

    rng.shuffle(all_samples)
    n = len(all_samples)
    # Concatenate variable-length arrays with offset index for zero-waste compact .npz storage
    offsets = np.zeros(n + 1, dtype=np.int64)
    for i, s in enumerate(all_samples):
        offsets[i + 1] = offsets[i] + s["tok"].shape[0]
    total_t = int(offsets[-1])

    tok_flat = np.empty((total_t, GEN6_TOKEN_DIM), dtype=np.float16)
    coords_flat = np.empty((total_t, 2), dtype=np.float16)
    ftgt_flat = np.empty((total_t,), dtype=np.int16)
    sel_t_flat = np.empty((total_t,), dtype=np.uint8)
    sel_ex_flat = np.empty((total_t, GEN6_SEL_EXTRA_DIM), dtype=np.float16)
    legal_flat = np.empty((total_t,), dtype=np.uint8)

    p_cnt = np.empty(n, dtype=np.int16)
    f_cnt = np.empty(n, dtype=np.int16)
    glob = np.empty((n, GEN6_GLOB_DIM), dtype=np.float32)
    act_idx = np.empty(n, dtype=np.int16)
    pct_bucket = np.empty(n, dtype=np.int16)
    has_pct = np.empty(n, dtype=np.int8)
    has_policy = np.empty(n, dtype=np.int8)
    wdl_target = np.empty(n, dtype=np.int8)
    ticks = np.empty(n, dtype=np.int16)

    for i, s in enumerate(all_samples):
        a, b = int(offsets[i]), int(offsets[i + 1])
        tok_flat[a:b] = s["tok"]
        coords_flat[a:b] = s["coords"]
        ftgt_flat[a:b] = s["ftgt"]
        sel_t_flat[a:b] = s["sel_target"]
        sel_ex_flat[a:b] = s["sel_extra"]
        legal_flat[a:b] = s["legal_sel"]
        p_cnt[i] = s["p_cnt"]
        f_cnt[i] = s["f_cnt"]
        glob[i] = s["glob"]
        act_idx[i] = s["act_idx"]
        pct_bucket[i] = s["pct_bucket"]
        has_pct[i] = s["has_pct"]
        has_policy[i] = s["has_policy"]
        wdl_target[i] = s["wdl_target"]
        ticks[i] = s["tick"]

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out),
        offsets=offsets,
        p_cnt=p_cnt,
        f_cnt=f_cnt,
        tok_flat=tok_flat,
        coords_flat=coords_flat,
        ftgt_flat=ftgt_flat,
        sel_t_flat=sel_t_flat,
        sel_ex_flat=sel_ex_flat,
        legal_flat=legal_flat,
        glob=glob,
        act_idx=act_idx,
        pct_bucket=pct_bucket,
        has_pct=has_pct,
        has_policy=has_policy,
        wdl_target=wdl_target,
        ticks=ticks,
    )
    elapsed = time.perf_counter() - t0
    ow, od, ol = tot["oracle_wins"], tot["oracle_draws"], tot["oracle_losses"]
    wr_pct = 100.0 * (ow + 0.5 * od) / max(1, ow + od + ol)
    print(
        f"[gen6 collect] {tot['games']}g (oracle {ow}-{od}-{ol} {wr_pct:.1f}%, win_only={use_win_only}) -> {n:,} samples "
        f"({tot['policy_ticks']:,} policy, {tot['redir_ticks']:,} redir, {tot['hold_ticks']:,} hold) in {elapsed:.1f}s -> {out}",
        flush=True,
    )
    return out


class _PackedGen6Dataset:
    """In-memory view over one or more packed Gen 6 ``.npz`` datasets with fast padded minibatch collation."""

    def __init__(self, path: str | Path | Sequence[str | Path]) -> None:
        paths = [path] if isinstance(path, (str, Path)) else list(path)
        if len(paths) == 1 and isinstance(paths[0], str) and "," in paths[0]:
            paths = [p.strip() for p in paths[0].split(",") if p.strip()]
        offs_list: List[np.ndarray] = []
        base_off = 0
        fields = [
            "p_cnt", "f_cnt", "tok_flat", "coords_flat", "ftgt_flat",
            "sel_t_flat", "sel_ex_flat", "legal_flat", "glob", "act_idx",
            "pct_bucket", "has_pct", "has_policy", "wdl_target", "ticks",
        ]
        buckets: Dict[str, List[np.ndarray]] = {k: [] for k in fields}
        for p in paths:
            with np.load(str(p)) as d:
                off = d["offsets"].astype(np.int64)
                offs_list.append((off[:-1] if offs_list else off[:-1]) + base_off)
                base_off += int(off[-1])
                for k in fields:
                    buckets[k].append(d[k])
        offs_list.append(np.array([base_off], dtype=np.int64))
        self.offsets = np.concatenate(offs_list, axis=0)
        for k in fields:
            setattr(self, k, np.concatenate(buckets[k], axis=0))
        self.n = int(len(self.p_cnt))

    def collate(self, indices: Sequence[int]) -> Dict[str, torch.Tensor]:
        B = len(indices)
        max_p = int(max(self.p_cnt[i] for i in indices))
        max_f = int(max(self.f_cnt[i] for i in indices))
        max_t = max_p + max_f

        tok = np.zeros((B, max_t, GEN6_TOKEN_DIM), dtype=np.float32)
        coords = np.zeros((B, max_t, 2), dtype=np.float32)
        ftgt = np.full((B, max_t), -1, dtype=np.int64)
        tok_mask = np.zeros((B, max_t), dtype=np.bool_)
        planet_mask = np.zeros((B, max_p), dtype=np.bool_)
        sel_t = np.zeros((B, max_t), dtype=np.float32)
        sel_ex = np.zeros((B, max_t, GEN6_SEL_EXTRA_DIM), dtype=np.float32)
        legal_s = np.zeros((B, max_t), dtype=np.bool_)

        idx_arr = np.asarray(indices, dtype=np.int64)
        for row, i in enumerate(indices):
            a = int(self.offsets[i])
            pc = int(self.p_cnt[i])
            fc = int(self.f_cnt[i])
            # Place planets in [0..pc-1] and fleets in [max_p..max_p+fc-1] so ftgt indices remain exact
            tok[row, :pc] = self.tok_flat[a : a + pc]
            coords[row, :pc] = self.coords_flat[a : a + pc]
            tok_mask[row, :pc] = True
            planet_mask[row, :pc] = True
            sel_t[row, :pc] = self.sel_t_flat[a : a + pc]
            sel_ex[row, :pc] = self.sel_ex_flat[a : a + pc]
            legal_s[row, :pc] = self.legal_flat[a : a + pc].astype(np.bool_)
            if fc > 0:
                fa = a + pc
                tok[row, max_p : max_p + fc] = self.tok_flat[fa : fa + fc]
                coords[row, max_p : max_p + fc] = self.coords_flat[fa : fa + fc]
                ftgt[row, max_p : max_p + fc] = self.ftgt_flat[fa : fa + fc]
                tok_mask[row, max_p : max_p + fc] = True
                sel_t[row, max_p : max_p + fc] = self.sel_t_flat[fa : fa + fc]
                sel_ex[row, max_p : max_p + fc] = self.sel_ex_flat[fa : fa + fc]
                legal_s[row, max_p : max_p + fc] = self.legal_flat[fa : fa + fc].astype(np.bool_)

        return {
            "tok": torch.from_numpy(tok),
            "coords": torch.from_numpy(coords),
            "ftgt": torch.from_numpy(ftgt),
            "tok_mask": torch.from_numpy(tok_mask),
            "planet_mask": torch.from_numpy(planet_mask),
            "glob": torch.from_numpy(self.glob[idx_arr]),
            "act_idx": torch.from_numpy(self.act_idx[idx_arr].astype(np.int64)),
            "pct_bucket": torch.from_numpy(self.pct_bucket[idx_arr].astype(np.int64)),
            "has_pct": torch.from_numpy(self.has_pct[idx_arr].astype(np.bool_)),
            "has_policy": torch.from_numpy(self.has_policy[idx_arr].astype(np.bool_)),
            "sel_t": torch.from_numpy(sel_t),
            "sel_ex": torch.from_numpy(sel_ex),
            "legal_s": torch.from_numpy(legal_s),
            "wdl": torch.from_numpy(self.wdl_target[idx_arr].astype(np.int64)),
        }


def _make_length_bucketed_batches(
    indices: Sequence[int],
    lengths: np.ndarray,
    batch_size: int,
    rng: random.Random,
) -> List[List[int]]:
    """Group similar token-count samples within shuffled megabatches to minimize attention padding."""
    idxs = list(indices)
    rng.shuffle(idxs)
    mega = max(batch_size * 16, batch_size)
    batches: List[List[int]] = []
    for s in range(0, len(idxs), mega):
        chunk = idxs[s : s + mega]
        chunk.sort(key=lambda i: int(lengths[i]))
        for b in range(0, len(chunk), batch_size):
            batches.append(chunk[b : b + batch_size])
    rng.shuffle(batches)
    return batches


_GEN6_MIDGAME_HOLD_BIAS = float(GEN6_DEFAULT_MIDGAME_HOLD_BIAS)
_GEN6_REDIR_LOGIT_BIAS = -math.log(
    max(1e-4, float(GEN6_DEFAULT_REDIR_THRESHOLD)) / max(1e-4, 1.0 - float(GEN6_DEFAULT_REDIR_THRESHOLD))
)


def _apply_gen6_act_calib(act_logits: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
    """Match GalconGen6Agent midgame_hold_bias on Redir-ON ticks >= opening_swap_t."""
    if _GEN6_MIDGAME_HOLD_BIAS == 0.0:
        return act_logits
    mid_rdr = (glob[:, 2] > 0.5) & (glob[:, 1] < 0.5)
    if not mid_rdr.any():
        return act_logits
    out = act_logits.clone()
    out[mid_rdr, 0] = out[mid_rdr, 0] + _GEN6_MIDGAME_HOLD_BIAS
    return out


def _apply_gen6_sel_calib(sel_logits: torch.Tensor, glob: torch.Tensor, max_p: int) -> torch.Tensor:
    """Match GalconGen6Agent redir_threshold logit shift on fleet tokens."""
    if sel_logits.shape[1] <= max_p or _GEN6_REDIR_LOGIT_BIAS == 0.0:
        return sel_logits
    rdr = glob[:, 2] > 0.5
    if not rdr.any():
        return sel_logits
    out = sel_logits.clone()
    out[rdr, max_p:] = out[rdr, max_p:] + _GEN6_REDIR_LOGIT_BIAS
    return out


def _train_bc_phase(
    model: GalconGen6Transformer,
    ds: _PackedGen6Dataset,
    train_indices: Sequence[int],
    val_indices: Sequence[int],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    tag: str,
    seed: int = 42,
    device: str | torch.device = "cpu",
    ref_model: Optional[GalconGen6Transformer] = None,
    kl_coef: float = 0.0,
    wdl_coef: float = 0.5,
    detach_val_input: bool = False,
    select_on_policy: bool = False,
    use_eval_mode: bool = False,
    on_best: Optional[Any] = None,
) -> Dict[str, float]:
    dev = _resolve_device(device)
    if dev.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 2))
    model.to(dev)
    use_kl = (ref_model is not None) and (float(kl_coef) > 0.0)
    use_wdl = float(wdl_coef) > 0.0
    if use_kl and ref_model is not None:
        ref_model.to(dev).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)
    rng = random.Random(seed)
    best_val = 1e9
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    last_metrics: Dict[str, float] = {}
    zero = torch.tensor(0.0, device=dev)
    non_block = dev.type == "cuda"

    lengths = ds.p_cnt.astype(np.int32) + ds.f_cnt.astype(np.int32)
    # Inverse-frequency WDL class weights for populated classes (>=2% of ticks); keep rare draws at 1.0
    # so a single draw in 480 games does not clamp w_draw=4.0 and distort label_smoothing=0.05 calibration.
    wdl_tr = ds.wdl_target[np.asarray(train_indices, dtype=np.int64)]
    counts = np.bincount(wdl_tr, minlength=3).astype(np.float64)
    min_bal = max(1.0, 0.02 * float(len(wdl_tr)))
    bal_mask = counts >= min_bal
    w_arr = np.ones(3, dtype=np.float32)
    if np.any(bal_mask):
        mean_c = counts[bal_mask].mean()
        w_arr[bal_mask] = np.clip(mean_c / counts[bal_mask], 0.25, 4.0).astype(np.float32)
    wdl_weight = torch.from_numpy(w_arr).to(dev)

    val_batches = _make_length_bucketed_batches(val_indices, lengths, batch_size, random.Random(seed + 999))

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        # Disable dropout during warm-start KL-anchored fine-tuning so ref_model.eval() KL measures true weight shift.
        model.eval() if use_eval_mode else model.train()
        batches = _make_length_bucketed_batches(train_indices, lengths, batch_size, rng)
        tr_loss = tr_tgt = tr_sel = tr_wdl = tr_kl = 0.0
        n_batches = 0

        for b_idxs in batches:
            b = {k: v.to(dev, non_blocking=non_block) for k, v in ds.collate(b_idxs).items()}
            with _amp_ctx(dev):
                h, g = model.encode(b["tok"], b["coords"], b["ftgt"], b["glob"], b["tok_mask"])
                if use_wdl:
                    act_logits, wdl_logits, _ = model.decode_target_and_value(
                        h, g, b["tok_mask"], b["planet_mask"], detach_val_input=detach_val_input
                    )
                else:
                    act_logits = model.decode_target_only(h, g, b["tok_mask"], b["planet_mask"])
                    wdl_logits = None
            act_logits = _apply_gen6_act_calib(act_logits.float(), b["glob"])
            loss_wdl = (
                F.cross_entropy(wdl_logits.float(), b["wdl"], weight=wdl_weight, label_smoothing=0.05)
                if (use_wdl and wdl_logits is not None)
                else zero
            )
            pol_m = b["has_policy"]
            loss_kl = zero
            if pol_m.any():
                act_pol = act_logits[pol_m]
                loss_tgt = F.cross_entropy(act_pol, b["act_idx"][pol_m])
                rh = rg = None
                if use_kl and ref_model is not None:
                    with torch.inference_mode(), _amp_ctx(dev):
                        rh, rg = ref_model.encode(
                            b["tok"][pol_m], b["coords"][pol_m], b["ftgt"][pol_m], b["glob"][pol_m], b["tok_mask"][pol_m]
                        )
                        ref_act = ref_model.decode_target_only(rh, rg, b["tok_mask"][pol_m], b["planet_mask"][pol_m])
                    ref_act = _apply_gen6_act_calib(ref_act.float(), b["glob"][pol_m])
                    p_act = F.softmax(act_pol, dim=-1)
                    loss_kl = (p_act * (F.log_softmax(act_pol, dim=-1) - F.log_softmax(ref_act, dim=-1)).clamp(-20.0, 20.0)).sum(dim=-1).mean()

                active_m = pol_m & (b["act_idx"] > 0)
                if active_m.any():
                    max_p = int(b["planet_mask"].shape[1])
                    tslot = (b["act_idx"][active_m] - 1).clamp(min=0)
                    with _amp_ctx(dev):
                        pct_logits, sel_logits = model.decode_pct_and_sources(
                            h[active_m], g[active_m], tslot, b["sel_ex"][active_m], b["legal_s"][active_m]
                        )
                    pct_logits = pct_logits.float()
                    sel_logits = _apply_gen6_sel_calib(sel_logits.float(), b["glob"][active_m], max_p)
                    pct_m = b["has_pct"][active_m]
                    loss_pct = F.cross_entropy(pct_logits[pct_m], b["pct_bucket"][active_m][pct_m]) if pct_m.any() else zero
                    lm = b["legal_s"][active_m]
                    if lm.any():
                        loss_sel = F.binary_cross_entropy_with_logits(sel_logits[lm], b["sel_t"][active_m][lm])
                    else:
                        loss_sel = zero
                    if use_kl and ref_model is not None and rh is not None and rg is not None:
                        act_sub = b["act_idx"][pol_m] > 0
                        with torch.inference_mode(), _amp_ctx(dev):
                            ref_pct, ref_sel = ref_model.decode_pct_and_sources(
                                rh[act_sub], rg[act_sub], tslot, b["sel_ex"][active_m], b["legal_s"][active_m]
                            )
                        ref_pct = ref_pct.float()
                        ref_sel = _apply_gen6_sel_calib(ref_sel.float(), b["glob"][active_m], max_p)
                        p_pct = F.softmax(pct_logits, dim=-1)
                        kl_pct = (p_pct * (F.log_softmax(pct_logits, dim=-1) - F.log_softmax(ref_pct, dim=-1)).clamp(-20.0, 20.0)).sum(dim=-1).mean()
                        lm_f = lm.float()
                        lm_cnt = lm_f.sum(dim=-1).clamp(min=1.0)
                        sp = torch.sigmoid(sel_logits).clamp(1e-5, 1.0 - 1e-5)
                        rsp = torch.sigmoid(ref_sel).clamp(1e-5, 1.0 - 1e-5)
                        kl_sel = (((sp * (sp / rsp).log() + (1.0 - sp) * ((1.0 - sp) / (1.0 - rsp)).log()) * lm_f).sum(dim=-1) / lm_cnt).mean()
                        loss_kl = loss_kl + 0.25 * kl_pct + 2.0 * kl_sel
                else:
                    loss_pct = zero
                    loss_sel = zero
            else:
                loss_tgt = zero
                loss_pct = zero
                loss_sel = zero

            loss = loss_tgt + 0.35 * loss_pct + 2.0 * loss_sel + float(wdl_coef) * loss_wdl + float(kl_coef) * loss_kl
            if not loss.requires_grad:
                continue
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()

            tr_loss += float(loss.item())
            tr_tgt += float(loss_tgt.item())
            tr_sel += float(loss_sel.item())
            tr_wdl += float(loss_wdl.item())
            tr_kl += float(loss_kl.item())
            n_batches += 1

        sched.step()

        # Validation
        model.eval()
        val_loss = val_pol_sum = val_pol_n = val_acc = val_cnt = val_sel_sum = val_sel_n = 0.0
        with torch.inference_mode():
            for b_idxs in val_batches:
                b = {k: v.to(dev, non_blocking=non_block) for k, v in ds.collate(b_idxs).items()}
                with _amp_ctx(dev):
                    h, g = model.encode(b["tok"], b["coords"], b["ftgt"], b["glob"], b["tok_mask"])
                    if use_wdl:
                        act_logits, wdl_logits, _ = model.decode_target_and_value(h, g, b["tok_mask"], b["planet_mask"])
                    else:
                        act_logits = model.decode_target_only(h, g, b["tok_mask"], b["planet_mask"])
                        wdl_logits = None
                act_logits = _apply_gen6_act_calib(act_logits.float(), b["glob"])
                lw = (
                    F.cross_entropy(wdl_logits.float(), b["wdl"], weight=wdl_weight, label_smoothing=0.05)
                    if (use_wdl and wdl_logits is not None)
                    else zero
                )
                pm = b["has_policy"]
                if pm.any():
                    lt = F.cross_entropy(act_logits[pm], b["act_idx"][pm])
                    preds = act_logits[pm].argmax(dim=-1)
                    pm_n = float(pm.sum().item())
                    val_acc += float((preds == b["act_idx"][pm]).float().sum().item())
                    val_cnt += pm_n
                    am = pm & (b["act_idx"] > 0)
                    if am.any():
                        tslot = (b["act_idx"][am] - 1).clamp(min=0)
                        with _amp_ctx(dev):
                            _, sl = model.decode_pct_and_sources(h[am], g[am], tslot, b["sel_ex"][am], b["legal_s"][am])
                        sl = _apply_gen6_sel_calib(sl.float(), b["glob"][am], int(b["planet_mask"].shape[1]))
                        lm = b["legal_s"][am]
                        ls = F.binary_cross_entropy_with_logits(sl[lm], b["sel_t"][am][lm]) if lm.any() else zero
                        val_sel_sum += float(ls.item())
                        val_sel_n += 1.0
                    else:
                        ls = zero
                    pol_l = float((lt + 2.0 * ls).item())
                    val_pol_sum += pol_l * pm_n
                    val_pol_n += pm_n
                    val_loss += (pol_l + float(wdl_coef) * float(lw.item())) * len(b["wdl"])
                else:
                    val_loss += float(wdl_coef) * float(lw.item()) * len(b["wdl"])
        val_loss /= max(1, len(val_indices))
        val_pol = val_pol_sum / max(1.0, val_pol_n)
        val_acc = val_acc / max(1.0, val_cnt)
        val_sel = val_sel_sum / max(1.0, val_sel_n)
        score_loss = val_pol if (select_on_policy and val_pol_n > 0.0) else val_loss
        dt = time.perf_counter() - t0
        last_metrics = {
            "val_loss": round(val_loss, 4),
            "val_pol_loss": round(val_pol, 4),
            "val_tgt_acc": round(val_acc * 100.0, 1),
            "val_sel_bce": round(val_sel, 4),
            "train_loss": round(tr_loss / max(1, n_batches), 4),
            "train_kl": round(tr_kl / max(1, n_batches), 4),
        }
        if score_loss < best_val:
            best_val = score_loss
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if on_best is not None:
                on_best(model, last_metrics)
        kl_s = f" kl={tr_kl/max(1,n_batches):.3f}" if use_kl else ""
        print(
            f"  [{tag} ep {ep:2d}/{epochs}] tr={tr_loss/max(1,n_batches):.3f} "
            f"(tgt={tr_tgt/max(1,n_batches):.3f} sel={tr_sel/max(1,n_batches):.3f} wdl={tr_wdl/max(1,n_batches):.3f}{kl_s}) "
            f"val={val_loss:.3f} val_pol={val_pol:.3f} tgt_acc={val_acc*100:4.1f}% sel={val_sel:.3f} ({dt:.1f}s)",
            flush=True,
        )

    model.load_state_dict(best_sd)
    return last_metrics


def train_bc(
    *,
    data_path: str | Path,
    out_path: str | Path = "checkpoints/galcon_gen6_bc.pt",
    init_ckpt: Optional[str | Path] = None,
    noredir_from: Optional[str | Path] = None,
    d_model: int = 96,
    n_heads: int = 4,
    n_layers: int = 2,
    dim_ff: int = 192,
    epochs: int = 12,
    open_epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    kl_coef: float = 0.0,
    wdl_coef: float = 0.5,
    seed: int = 42,
    device: str | torch.device = "auto",
) -> Path:
    """Train (or warm-start DAgger fine-tune) Gen 6 main network + dedicated opening specialist (``tick < 40``)."""
    torch.manual_seed(seed)
    dev = _resolve_device(device)
    ds = _PackedGen6Dataset(data_path)
    perm = list(range(ds.n))
    random.Random(seed).shuffle(perm)
    split = int(ds.n * 0.90)
    tr_all = perm[:split]
    va_all = perm[split:]

    is_warm = bool(init_ckpt)
    if init_ckpt:
        main_model, prev_open, prev_noredir, _, _ = load_gen6_bundle(init_ckpt, device="cpu")
        n_layers = main_model.n_layers
        d_model = main_model.d_model
    else:
        main_model = build_galcon_gen6_transformer(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, dim_ff=dim_ff, dropout=0.05
        )
        prev_open = None
        prev_noredir = None
    if noredir_from:
        src_main, _, src_nr, _, _ = load_gen6_bundle(noredir_from, device="cpu")
        prev_noredir = src_nr if src_nr is not None else src_main
    n_params = sum(p.numel() for p in main_model.parameters())
    print(
        f"[gen6 train_bc] {ds.n:,} samples | L={n_layers} D={d_model} ({n_params:,} params) | "
        f"device={dev} | kl_coef={kl_coef:.3g} wdl_coef={wdl_coef:.3g} warm={is_warm} | noredir_bundled={prev_noredir is not None}",
        flush=True,
    )

    stage_name = "dagger" if is_warm else "bc"
    m_main_best: Dict[str, float] = {}

    def _save_main_cb(m: GalconGen6Transformer, met: Dict[str, float]) -> None:
        m_main_best.clear()
        m_main_best.update(met)
        save_gen6_checkpoint(
            out_path,
            m,
            opening_model=prev_open,
            noredir_model=prev_noredir,
            opening_swap_t=GEN6_OPENING_SWAP_T,
            meta={"stage": stage_name, "main_metrics": dict(m_main_best), "samples": ds.n},
        )

    main_ref = copy.deepcopy(main_model).eval() if (is_warm and float(kl_coef) > 0.0) else None
    m_main = _train_bc_phase(
        main_model,
        ds,
        tr_all,
        va_all,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        tag="main",
        seed=seed,
        device=dev,
        ref_model=main_ref,
        kl_coef=float(kl_coef) if is_warm else 0.0,
        wdl_coef=float(wdl_coef),
        detach_val_input=is_warm,
        select_on_policy=is_warm,
        use_eval_mode=is_warm,
        on_best=_save_main_cb,
    )

    # Fine-tune dedicated opening specialist on policy ticks < 40 (t < 10.0s); skip unused opening WDL head.
    tr_open = [i for i in tr_all if int(ds.ticks[i]) < 40 and int(ds.has_policy[i]) == 1]
    va_open = [i for i in va_all if int(ds.ticks[i]) < 40 and int(ds.has_policy[i]) == 1]
    opening_model: Optional[GalconGen6Transformer] = prev_open
    m_open: Dict[str, float] = {}
    if open_epochs > 0 and len(tr_open) >= 64 and len(va_open) >= 16:
        opening_model = copy.deepcopy(prev_open) if prev_open is not None else copy.deepcopy(main_model)
        open_ref = copy.deepcopy(opening_model).eval() if (prev_open is not None and float(kl_coef) > 0.0) else None
        print(
            f"[gen6 train_bc] Fine-tuning opening net (tick < 40, warm_open={prev_open is not None}): "
            f"{len(tr_open):,} train / {len(va_open):,} val",
            flush=True,
        )

        def _save_open_cb(om: GalconGen6Transformer, met: Dict[str, float]) -> None:
            save_gen6_checkpoint(
                out_path,
                main_model,
                opening_model=om,
                noredir_model=prev_noredir,
                opening_swap_t=GEN6_OPENING_SWAP_T,
                meta={"stage": stage_name, "main_metrics": dict(m_main_best or m_main), "open_metrics": dict(met), "samples": ds.n},
            )

        m_open = _train_bc_phase(
            opening_model,
            ds,
            tr_open,
            va_open,
            epochs=open_epochs,
            batch_size=batch_size,
            lr=lr * 0.35,
            tag="open",
            seed=seed + 1,
            device=dev,
            ref_model=open_ref,
            kl_coef=float(kl_coef) if prev_open is not None else 0.0,
            wdl_coef=0.0,
            detach_val_input=True,
            select_on_policy=True,
            use_eval_mode=(prev_open is not None),
            on_best=_save_open_cb,
        )

    main_model.eval()
    if opening_model is not None:
        opening_model.eval()
    return save_gen6_checkpoint(
        out_path,
        main_model,
        opening_model=opening_model,
        noredir_model=prev_noredir,
        opening_swap_t=GEN6_OPENING_SWAP_T,
        meta={"stage": stage_name, "main_metrics": m_main, "open_metrics": m_open, "samples": ds.n},
    )


# ---------------------------------------------------------------------------
# Stage 2: Teacher-Free League Self-Play + Live Arena Sparring PPO
# ---------------------------------------------------------------------------


def _potential(sim: GalconSim, player: int) -> float:
    opp = 2 if player == 1 else 1
    ms = sim.total_ships(player)
    es = sim.total_ships(opp)
    mp = sim.total_production(player)
    ep = sim.total_production(opp)
    sa = (ms - es) / max(30.0, ms + es)
    pa = (mp - ep) / max(40.0, mp + ep)
    return 0.5 * sa + 0.5 * pa


def _ppo_rollout_worker(task: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run parallel PPO episodes collecting exact joint-policy transitions and GAE returns."""
    torch.set_num_threads(1)
    rng = random.Random(int(task["rng_seed"]))
    arena_root = Path(task["arena_root"])
    main_model, open_model, swap_t, _ = load_gen6_checkpoint(task["ckpt_path"], device="cpu")
    temp = float(task.get("temperature", 1.0))
    gamma = float(task.get("gamma", 0.99))
    lam = float(task.get("gae_lambda", 0.95))

    transitions: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {"games": 0, "wins": 0, "draws": 0, "losses": 0, "redirs": 0, "sends": 0, "by_opp": {}}

    for ep in task["episodes"]:
        opp_spec = str(ep["opp_spec"])
        opp_bot = _load_sparring_bot(opp_spec, arena_root)
        opp_bot.reset()
        seat = int(ep["seat"])
        allow_redir = bool(ep["allow_redirect"])

        p_raw = generate_galcon_map(
            seed=int(ep["seed"]),
            num_planets=int(ep["num_planets"]),
            width=float(ep["width"]),
            height=float(ep["height"]),
            symmetric=True,
        )
        sim = GalconSim(
            p_raw,
            [],
            width=float(ep["width"]),
            height=float(ep["height"]),
            max_ticks=int(ep["max_ticks"]),
            allow_redirect=allow_redir,
            use_cpp=True,
        )
        best_p = max((p for p in sim.planets.values() if p.owner == seat), key=lambda p: p.production, default=None)
        mx = (best_p.x > sim.width * 0.5) if best_p is not None else False
        my = (best_p.y > sim.height * 0.5) if best_p is not None else False

        ep_steps: List[Dict[str, Any]] = []
        phi_prev = _potential(sim, seat)

        while not sim.done and sim.tick < sim.max_ticks:
            t_cur = int(sim.tick)
            opp_seat = 2 if seat == 1 else 1
            opp_orders = opp_bot.act(sim, opp_seat)

            enc = extract_gen6_state(sim, seat, mirror_x=mx, mirror_y=my)
            p_cnt = len(enc.planet_ids)
            tn = enc.tok.shape[0]
            if p_cnt == 0 or not np.any(enc.sel_mask):
                my_orders: List[Order] = []
                sim.step({seat: my_orders, opp_seat: opp_orders})
                continue

            is_open = 1 if (open_model is not None and (t_cur * sim.tick_dt) < swap_t) else 0
            net = open_model if is_open else main_model

            with torch.inference_mode():
                tok_t = torch.from_numpy(enc.tok).unsqueeze(0)
                coords_t = torch.from_numpy(enc.coords).unsqueeze(0)
                ftgt_t = torch.from_numpy(enc.ftgt.astype(np.int64)).unsqueeze(0)
                glob_t = torch.from_numpy(enc.glob).unsqueeze(0)
                tmask = torch.ones((1, tn), dtype=torch.bool)
                pmask = torch.ones((1, p_cnt), dtype=torch.bool)

                if is_open:
                    h, g = net.encode(tok_t, coords_t, ftgt_t, glob_t, tmask)
                    act_logits = net.decode_target_only(h, g, tmask, pmask)
                    # Evaluate GAE critic strictly with main_model to avoid tick=40 value jumps from uncalibrated opening WDL.
                    hm, gm = main_model.encode(tok_t, coords_t, ftgt_t, glob_t, tmask)
                    val_t = main_model.decode_value_only(hm, gm, tmask)
                else:
                    h, g = main_model.encode(tok_t, coords_t, ftgt_t, glob_t, tmask)
                    act_logits, _, val_t = main_model.decode_target_and_value(h, g, tmask, pmask)
                act_logits = _apply_gen6_act_calib(act_logits, glob_t)
                act_dist = torch.distributions.Categorical(logits=act_logits[0] / temp)
                act_idx = int(act_dist.sample().item())
                old_lp_act = float(act_dist.log_prob(torch.tensor(act_idx)).item())
                old_lp_pct = 0.0
                old_lp_sel = np.zeros(tn, dtype=np.float16)
                val = float(val_t[0].item())

                if act_idx == 0:
                    pct_b = 9
                    has_pct = 0
                    sel_bits = np.zeros(tn, dtype=np.bool_)
                    sel_ex = np.zeros((tn, GEN6_SEL_EXTRA_DIM), dtype=np.float32)
                    legal_sel = np.zeros(tn, dtype=np.bool_)
                    my_orders = []
                else:
                    tslot = act_idx - 1
                    sel_ex, legal_sel = compute_sel_extra(enc, tslot)
                    if not np.any(legal_sel):
                        act_idx = 0
                        old_lp_act = float(act_dist.log_prob(torch.tensor(0)).item())
                        pct_b = 9
                        has_pct = 0
                        sel_bits = np.zeros(tn, dtype=np.bool_)
                        my_orders = []
                    else:
                        pct_logits, sel_logits = net.decode_pct_and_sources(
                            h,
                            g,
                            torch.tensor([tslot], dtype=torch.long),
                            torch.from_numpy(sel_ex).unsqueeze(0),
                            torch.from_numpy(legal_sel).unsqueeze(0),
                        )
                        sel_logits = _apply_gen6_sel_calib(sel_logits, glob_t, p_cnt)
                        pct_dist = torch.distributions.Categorical(logits=pct_logits[0] / temp)
                        pct_b = int(pct_dist.sample().item())
                        sel_probs = torch.sigmoid(sel_logits[0] / temp)
                        sel_dist = torch.distributions.Bernoulli(probs=sel_probs.clamp(1e-5, 1.0 - 1e-5))
                        sel_sample = sel_dist.sample()
                        sel_bits = legal_sel & (sel_sample.numpy() > 0.5)
                        if not np.any(sel_bits):
                            masked_p = np.where(legal_sel, sel_probs.numpy(), -1.0)
                            best_i = int(np.argmax(masked_p))
                            sel_bits[best_i] = True
                            sel_sample[best_i] = 1.0
                        has_send = bool(np.any(sel_bits[:p_cnt]))
                        has_pct = 1 if has_send else 0
                        old_lp_pct = float(pct_dist.log_prob(torch.tensor(pct_b)).item()) if has_send else 0.0
                        lp_sel_vec = sel_dist.log_prob(sel_sample).numpy()
                        old_lp_sel = np.where(legal_sel, lp_sel_vec, 0.0).astype(np.float16)
                        my_orders = decode_gen6_orders(sim, enc, tslot, pct_b, sel_bits)

            stats["sends"] += sum(1 for o in my_orders if isinstance(o, SendOrder))
            stats["redirs"] += sum(1 for o in my_orders if isinstance(o, RedirOrder))
            sim.step({seat: my_orders, opp_seat: opp_orders})
            phi_next = _potential(sim, seat)
            step_r = 0.12 * (phi_next - phi_prev)
            phi_prev = phi_next

            ep_steps.append(
                {
                    "p_cnt": p_cnt,
                    "f_cnt": len(enc.fleet_ids),
                    "tok": enc.tok.astype(np.float16),
                    "coords": enc.coords.astype(np.float16),
                    "ftgt": enc.ftgt.astype(np.int16),
                    "glob": enc.glob.astype(np.float32),
                    "act_idx": act_idx,
                    "pct_bucket": pct_b,
                    "has_pct": has_pct,
                    "sel_t": sel_bits.astype(np.uint8),
                    "sel_ex": sel_ex.astype(np.float16),
                    "legal_s": legal_sel.astype(np.uint8),
                    "old_lp_act": old_lp_act,
                    "old_lp_pct": old_lp_pct,
                    "old_lp_sel": old_lp_sel,
                    "val": val,
                    "reward": step_r,
                    "is_open": is_open,
                    "is_s16": 1 if int(ep["num_planets"]) <= 16 else 0,
                    "opp_spec": opp_spec,
                }
            )

        win = sim.winner()
        stats["games"] += 1
        bo = stats["by_opp"].setdefault(opp_spec, [0, 0, 0])
        if win == seat:
            term_r, wdl_t = 1.0, 2
            stats["wins"] += 1
            bo[0] += 1
        elif win == 0:
            term_r, wdl_t = 0.0, 1
            stats["draws"] += 1
            bo[1] += 1
        else:
            term_r, wdl_t = -1.0, 0
            stats["losses"] += 1
            bo[2] += 1

        if ep_steps:
            ep_steps[-1]["reward"] += term_r
            gae = 0.0
            next_v = 0.0
            for idx in range(len(ep_steps) - 1, -1, -1):
                st = ep_steps[idx]
                delta = st["reward"] + gamma * next_v - st["val"]
                gae = delta + gamma * lam * gae
                st["adv"] = float(gae)
                st["ret"] = float(gae + st["val"])
                st["wdl"] = wdl_t
                next_v = st["val"]
            transitions.extend(ep_steps)

    return transitions, stats


def _collate_ppo_batch(items: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    B = len(items)
    max_p = max(int(s["p_cnt"]) for s in items)
    max_f = max(int(s["f_cnt"]) for s in items)
    max_t = max_p + max_f

    tok = np.zeros((B, max_t, GEN6_TOKEN_DIM), dtype=np.float32)
    coords = np.zeros((B, max_t, 2), dtype=np.float32)
    ftgt = np.full((B, max_t), -1, dtype=np.int64)
    tok_mask = np.zeros((B, max_t), dtype=np.bool_)
    planet_mask = np.zeros((B, max_p), dtype=np.bool_)
    sel_t = np.zeros((B, max_t), dtype=np.float32)
    sel_ex = np.zeros((B, max_t, GEN6_SEL_EXTRA_DIM), dtype=np.float32)
    legal_s = np.zeros((B, max_t), dtype=np.bool_)
    old_lp_sel = np.zeros((B, max_t), dtype=np.float32)

    for row, s in enumerate(items):
        pc = int(s["p_cnt"])
        fc = int(s["f_cnt"])
        tok[row, :pc] = s["tok"][:pc]
        coords[row, :pc] = s["coords"][:pc]
        tok_mask[row, :pc] = True
        planet_mask[row, :pc] = True
        sel_t[row, :pc] = s["sel_t"][:pc]
        sel_ex[row, :pc] = s["sel_ex"][:pc]
        legal_s[row, :pc] = s["legal_s"][:pc].astype(np.bool_)
        old_lp_sel[row, :pc] = s["old_lp_sel"][:pc]
        if fc > 0:
            tok[row, max_p : max_p + fc] = s["tok"][pc : pc + fc]
            coords[row, max_p : max_p + fc] = s["coords"][pc : pc + fc]
            ftgt[row, max_p : max_p + fc] = s["ftgt"][pc : pc + fc]
            tok_mask[row, max_p : max_p + fc] = True
            sel_t[row, max_p : max_p + fc] = s["sel_t"][pc : pc + fc]
            sel_ex[row, max_p : max_p + fc] = s["sel_ex"][pc : pc + fc]
            legal_s[row, max_p : max_p + fc] = s["legal_s"][pc : pc + fc].astype(np.bool_)
            old_lp_sel[row, max_p : max_p + fc] = s["old_lp_sel"][pc : pc + fc]

    return {
        "tok": torch.from_numpy(tok),
        "coords": torch.from_numpy(coords),
        "ftgt": torch.from_numpy(ftgt),
        "tok_mask": torch.from_numpy(tok_mask),
        "planet_mask": torch.from_numpy(planet_mask),
        "glob": torch.from_numpy(np.stack([s["glob"] for s in items]).astype(np.float32)),
        "act_idx": torch.tensor([int(s["act_idx"]) for s in items], dtype=torch.long),
        "pct_bucket": torch.tensor([int(s["pct_bucket"]) for s in items], dtype=torch.long),
        "has_pct": torch.tensor([bool(s["has_pct"]) for s in items], dtype=torch.bool),
        "sel_t": torch.from_numpy(sel_t),
        "sel_ex": torch.from_numpy(sel_ex),
        "legal_s": torch.from_numpy(legal_s),
        "old_lp_act": torch.tensor([float(s["old_lp_act"]) for s in items], dtype=torch.float32),
        "old_lp_pct": torch.tensor([float(s["old_lp_pct"]) for s in items], dtype=torch.float32),
        "old_lp_sel": torch.from_numpy(old_lp_sel),
        "adv": torch.tensor([float(s["adv"]) for s in items], dtype=torch.float32),
        "wdl": torch.tensor([int(s["wdl"]) for s in items], dtype=torch.long),
    }


def _ppo_update_model(
    model: GalconGen6Transformer,
    ref_model: GalconGen6Transformer,
    opt: torch.optim.Optimizer,
    samples: List[Dict[str, Any]],
    *,
    ppo_epochs: int = 2,
    batch_size: int = 64,
    clip_eps: float = 0.2,
    kl_coef: float = 0.03,
    ent_coef: float = 0.0015,
    wdl_coef: float = 0.5,
    detach_val_input: bool = True,
    wdl_extra_samples: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.75,
    device: Optional[str | torch.device] = None,
) -> Dict[str, float]:
    if len(samples) < 16:
        return {"n": len(samples), "pol": 0.0, "kl": 0.0, "clip": 0.0}
    dev = _resolve_device(device) if device is not None else next(model.parameters()).device
    if dev.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 2))
    non_block = dev.type == "cuda"
    use_wdl = float(wdl_coef) > 0.0
    zero = torch.tensor(0.0, device=dev)
    # Keep dropout off during PPO updates to match eval-mode rollouts (LayerNorm-only net;
    # dropout noise amplified by 1/temp otherwise causes ~18% ratio clipping before weights move).
    model.eval()
    ref_model.eval()

    # Opponent-and-mode-stratified advantage centering prevents strong opponents or s16/s26 WR gaps
    # from assigning uniform negative advantage to good moves across mixed sparring batches.
    raw_advs = np.array([float(s["adv"]) for s in samples], dtype=np.float32)
    by_mode_opp: Dict[Tuple[str, int], List[int]] = {}
    by_opp_idx: Dict[str, List[int]] = {}
    for idx, s in enumerate(samples):
        opp_k = str(s.get("opp_spec", ""))
        mode_k = int(s.get("is_s16", 0))
        by_mode_opp.setdefault((opp_k, mode_k), []).append(idx)
        by_opp_idx.setdefault(opp_k, []).append(idx)
    centered = raw_advs.copy()
    global_mean = float(raw_advs.mean())
    opp_means = {
        k: (float(raw_advs[np.asarray(v, dtype=np.int64)].mean()) if len(v) >= 32 else global_mean)
        for k, v in by_opp_idx.items()
    }
    for (opp_k, _), idxs in by_mode_opp.items():
        arr_i = np.asarray(idxs, dtype=np.int64)
        if len(idxs) >= 32:
            centered[arr_i] = raw_advs[arr_i] - float(raw_advs[arr_i].mean())
        else:
            centered[arr_i] = raw_advs[arr_i] - opp_means[opp_k]
    adv_std = float(centered.std()) + 1e-6
    for idx, s in enumerate(samples):
        s["adv"] = float(centered[idx] / adv_std)

    lengths = np.array([int(s["p_cnt"]) + int(s["f_cnt"]) for s in samples], dtype=np.int32)
    all_idx = list(range(len(samples)))
    eff_bs = min(int(batch_size), max(64, len(samples) // 8))
    rng = random.Random(len(samples))
    pol_sum = kl_sum = wdl_sum = clip_sum = 0.0
    n_b = 0
    inv_t = 1.0 / max(0.1, float(temperature))

    for _ in range(max(1, int(ppo_epochs))):
        batches = _make_length_bucketed_batches(all_idx, lengths, eff_bs, rng)
        for b_idxs in batches:
            if len(b_idxs) < 4:
                continue
            chunk = [samples[i] for i in b_idxs]
            b = {k: v.to(dev, non_blocking=non_block) for k, v in _collate_ppo_batch(chunk).items()}
            with _amp_ctx(dev):
                h, g = model.encode(b["tok"], b["coords"], b["ftgt"], b["glob"], b["tok_mask"])
                if use_wdl:
                    act_logits, wdl_logits, _ = model.decode_target_and_value(
                        h, g, b["tok_mask"], b["planet_mask"], detach_val_input=detach_val_input
                    )
                else:
                    act_logits = model.decode_target_only(h, g, b["tok_mask"], b["planet_mask"])
                    wdl_logits = None
            act_logits = _apply_gen6_act_calib(act_logits.float(), b["glob"])
            with torch.inference_mode(), _amp_ctx(dev):
                rh, rg = ref_model.encode(b["tok"], b["coords"], b["ftgt"], b["glob"], b["tok_mask"])
                ref_act_logits = ref_model.decode_target_only(rh, rg, b["tok_mask"], b["planet_mask"])
            ref_act_logits = _apply_gen6_act_calib(ref_act_logits.float(), b["glob"])

            adv = b["adv"]
            logp_act_all = F.log_softmax(act_logits * inv_t, dim=-1)
            p_act_all = logp_act_all.exp()
            lp_act = logp_act_all.gather(1, b["act_idx"].unsqueeze(1)).squeeze(1)
            ent = -(p_act_all * logp_act_all.clamp(min=-30.0)).sum(dim=-1)

            r_act = torch.exp((lp_act - b["old_lp_act"]).clamp(-10.0, 10.0))
            loss_pol = -torch.min(r_act * adv, torch.clamp(r_act, 1.0 - clip_eps, 1.0 + clip_eps) * adv).mean()

            p_act_raw = F.softmax(act_logits, dim=-1)
            logp_act_raw = F.log_softmax(act_logits, dim=-1)
            ref_logp_act = F.log_softmax(ref_act_logits, dim=-1)
            kl = (p_act_raw * (logp_act_raw - ref_logp_act).clamp(-20.0, 20.0)).sum(dim=-1).mean()

            am = b["act_idx"] > 0
            if am.any():
                max_p = int(b["planet_mask"].shape[1])
                tslot = (b["act_idx"][am] - 1).clamp(min=0)
                with _amp_ctx(dev):
                    pct_logits, sel_logits = model.decode_pct_and_sources(h[am], g[am], tslot, b["sel_ex"][am], b["legal_s"][am])
                pct_logits = pct_logits.float()
                sel_logits = _apply_gen6_sel_calib(sel_logits.float(), b["glob"][am], max_p)
                with torch.inference_mode(), _amp_ctx(dev):
                    ref_pct_logits, ref_sel_logits = ref_model.decode_pct_and_sources(
                        rh[am], rg[am], tslot, b["sel_ex"][am], b["legal_s"][am]
                    )
                ref_pct_logits = ref_pct_logits.float()
                ref_sel_logits = _apply_gen6_sel_calib(ref_sel_logits.float(), b["glob"][am], max_p)

                adv_am = adv[am]
                hp_am = b["has_pct"][am]
                if hp_am.any():
                    logp_pct_all = F.log_softmax(pct_logits[hp_am] * inv_t, dim=-1)
                    lp_pct = logp_pct_all.gather(1, b["pct_bucket"][am][hp_am].unsqueeze(1)).squeeze(1)
                    r_pct = torch.exp((lp_pct - b["old_lp_pct"][am][hp_am]).clamp(-10.0, 10.0))
                    a_p = adv_am[hp_am]
                    loss_pct = -torch.min(r_pct * a_p, torch.clamp(r_pct, 1.0 - clip_eps, 1.0 + clip_eps) * a_p).mean()
                    loss_pol = loss_pol + 0.35 * loss_pct

                # Per-token clipped Bernoulli trust region prevents 30+ sources from saturating ratio clipping
                sel_lp = -F.binary_cross_entropy_with_logits(sel_logits * inv_t, b["sel_t"][am], reduction="none")
                lm_f = b["legal_s"][am].float()
                lm_cnt = lm_f.sum(dim=-1).clamp(min=1.0)
                r_sel = torch.exp((sel_lp - b["old_lp_sel"][am]).clamp(-10.0, 10.0))
                a_s = adv_am.unsqueeze(1)
                surr_sel = torch.min(r_sel * a_s, torch.clamp(r_sel, 1.0 - clip_eps, 1.0 + clip_eps) * a_s)
                loss_sel = -((surr_sel * lm_f).sum(dim=-1) / lm_cnt).mean()
                loss_pol = loss_pol + 1.0 * loss_sel

                sp_t = torch.sigmoid(sel_logits * inv_t).clamp(1e-5, 1.0 - 1e-5)
                sel_ent = (-(sp_t * sp_t.log() + (1.0 - sp_t) * (1.0 - sp_t).log()) * lm_f).sum(dim=-1) / lm_cnt
                add_ent = torch.zeros_like(ent)
                add_ent[am] = sel_ent
                ent = ent + add_ent

                p_pct = F.softmax(pct_logits, dim=-1)
                kl_pct = (p_pct * (F.log_softmax(pct_logits, dim=-1) - F.log_softmax(ref_pct_logits, dim=-1)).clamp(-20.0, 20.0)).sum(dim=-1).mean()
                sp = torch.sigmoid(sel_logits).clamp(1e-5, 1.0 - 1e-5)
                rsp = torch.sigmoid(ref_sel_logits).clamp(1e-5, 1.0 - 1e-5)
                kl_sel_elem = sp * (sp / rsp).log() + (1.0 - sp) * ((1.0 - sp) / (1.0 - rsp)).log()
                kl_sel = ((kl_sel_elem * lm_f).sum(dim=-1) / lm_cnt).mean()
                kl = kl + 0.25 * kl_pct + 2.0 * kl_sel

            loss_wdl = (
                F.cross_entropy(wdl_logits.float(), b["wdl"], label_smoothing=0.05)
                if (use_wdl and wdl_logits is not None)
                else zero
            )
            loss = loss_pol + float(wdl_coef) * loss_wdl + kl_coef * kl - ent_coef * ent.mean()

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            pol_sum += float(loss_pol.item())
            kl_sum += float(kl.item())
            wdl_sum += float(loss_wdl.item())
            clip_sum += float(((r_act - 1.0).abs() > clip_eps).float().mean().item())
            n_b += 1

    # Calibrate main_model's detached WDL head on opening states too (used for t<10s search leaves & GAE)
    if use_wdl and wdl_extra_samples and len(wdl_extra_samples) >= 16:
        ex_lengths = np.array([int(s["p_cnt"]) + int(s["f_cnt"]) for s in wdl_extra_samples], dtype=np.int32)
        ex_idx = list(range(len(wdl_extra_samples)))
        eff_bs_ex = min(int(batch_size), max(64, len(wdl_extra_samples) // 8))
        for b_idxs in _make_length_bucketed_batches(ex_idx, ex_lengths, eff_bs_ex, rng):
            if len(b_idxs) < 4:
                continue
            chunk = [wdl_extra_samples[i] for i in b_idxs]
            b = {k: v.to(dev, non_blocking=non_block) for k, v in _collate_ppo_batch(chunk).items()}
            with torch.no_grad(), _amp_ctx(dev):
                hx, gx = model.encode(b["tok"], b["coords"], b["ftgt"], b["glob"], b["tok_mask"])
            with _amp_ctx(dev):
                wdl_ex = model.decode_wdl_logits(hx.detach(), gx.detach(), b["tok_mask"])
            loss_ex = float(wdl_coef) * F.cross_entropy(wdl_ex.float(), b["wdl"], label_smoothing=0.05)
            opt.zero_grad()
            loss_ex.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    return {
        "n": len(samples),
        "pol": round(pol_sum / max(1, n_b), 4),
        "kl": round(kl_sum / max(1, n_b), 4),
        "wdl": round(wdl_sum / max(1, n_b), 4),
        "clip": round(clip_sum / max(1, n_b), 3),
    }


def _ppo_greedy_eval_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Run deterministic greedy mini-eval episodes for stable PPO checkpoint gating."""
    torch.set_num_threads(1)
    arena_root = Path(task["arena_root"])
    agent = GalconGen6Agent(task["ckpt_path"], device="cpu")
    w = d = l = 0
    by_opp: Dict[str, List[int]] = {}
    for ep in task["episodes"]:
        opp_spec = str(ep["opp_spec"])
        opp_bot = _load_sparring_bot(opp_spec, arena_root)
        agent.reset()
        opp_bot.reset()
        seat = int(ep["seat"])
        opp_seat = 2 if seat == 1 else 1
        p_raw = generate_galcon_map(
            seed=int(ep["seed"]),
            num_planets=int(ep["num_planets"]),
            width=float(ep["width"]),
            height=float(ep["height"]),
            symmetric=True,
        )
        sim = GalconSim(
            p_raw,
            [],
            width=float(ep["width"]),
            height=float(ep["height"]),
            max_ticks=int(ep["max_ticks"]),
            allow_redirect=bool(ep["allow_redirect"]),
            use_cpp=True,
        )
        while not sim.done and sim.tick < sim.max_ticks:
            o1 = agent.act(sim, 1) if seat == 1 else opp_bot.act(sim, 1)
            o2 = opp_bot.act(sim, 2) if seat == 1 else agent.act(sim, 2)
            sim.step({1: o1, 2: o2})
        win = sim.winner()
        tag = str(ep["tag"])
        bo = by_opp.setdefault(tag, [0, 0, 0])
        if win == seat:
            w += 1; bo[0] += 1
        elif win == 0:
            d += 1; bo[1] += 1
        else:
            l += 1; bo[2] += 1
    return {"w": w, "d": d, "l": l, "by_opp": by_opp}


def _build_ppo_greedy_eval_episodes(
    *,
    has_arena: bool,
    eval_seed_base: int = 35000,
    noredir_only: bool = False,
) -> List[Dict[str, Any]]:
    """Construct the deterministic ladder-aligned validation episode panel for EI/PPO gating."""
    eps: List[Dict[str, Any]] = []
    if has_arena and noredir_only:
        # 40 balanced Redir-OFF games (5 paired seeds x 4 ladder opponents)
        specs = [
            ("arena:sparky", 26, 618.0, 412.0, False, "spky", [0, 1, 2, 3, 4]),
            ("arena:waffle", 26, 618.0, 412.0, False, "waf", [0, 1, 2, 3, 4]),
            ("arena:waffleopt", 26, 618.0, 412.0, False, "wopt", [0, 1, 2, 3, 4]),
            ("arena:sparkyn", 26, 618.0, 412.0, False, "spkn", [0, 1, 2, 3, 4]),
        ]
    elif has_arena:
        # 96 ladder-aligned games: 68 standard26 Redir-ON (70.8%) + 28 standard16 Redir-ON (29.2%, incl. hiv16/spk16)
        specs = [
            ("arena:wafflenn", 26, 618.0, 412.0, True, "wn26", list(range(6))),
            ("arena:waffleopt", 26, 618.0, 412.0, True, "opt26", list(range(10))),
            ("arena:waffle", 26, 618.0, 412.0, True, "waf26", list(range(8))),
            ("arena:sparkyn", 26, 618.0, 412.0, True, "spk26", list(range(6))),
            ("arena:counter", 26, 618.0, 412.0, True, "cnt26", list(range(4))),
            ("arena:waffle", 16, 480.0, 320.0, True, "waf16", [20, 21, 22, 23]),
            ("arena:waffleopt", 16, 480.0, 320.0, True, "opt16", [20, 21, 22, 23]),
            ("arena:hivemind", 16, 480.0, 320.0, True, "hiv16", [20, 21, 22]),
            ("arena:sparkyn", 16, 480.0, 320.0, True, "spk16", [20, 21, 22]),
        ]
    else:
        specs = [("ours:w30_pure_std", 26, 618.0, 412.0, not noredir_only, "w30", [0, 1, 2])]

    for opp_spec, np_n, w_m, h_m, rdr, tag, offs in specs:
        for off in offs:
            for seat in (1, 2):
                eps.append(
                    {
                        "seed": int(eval_seed_base) + off,
                        "seat": seat,
                        "opp_spec": opp_spec,
                        "num_planets": np_n,
                        "width": w_m,
                        "height": h_m,
                        "max_ticks": 240,
                        "allow_redirect": rdr,
                        "tag": tag,
                    }
                )
    return eps


def _run_ppo_greedy_eval(
    ckpt_path: Path,
    *,
    workers: int,
    has_arena: bool,
    arena_root: Path,
    eval_seed_base: int = 35000,
    noredir_only: bool = False,
    executor: Optional[ProcessPoolExecutor] = None,
) -> Tuple[float, str]:
    """Evaluate a PPO checkpoint deterministically on a ladder-aligned multi-mode validation panel."""
    eps = _build_ppo_greedy_eval_episodes(
        has_arena=has_arena,
        eval_seed_base=eval_seed_base,
        noredir_only=noredir_only,
    )
    n_w = max(1, int(workers))
    chunks = [eps[c::n_w] for c in range(n_w) if eps[c::n_w]]
    tasks = [{"ckpt_path": str(ckpt_path), "episodes": ch, "arena_root": str(arena_root)} for ch in chunks]
    tw = td = tl = 0
    by: Dict[str, List[int]] = {}
    if n_w <= 1:
        outs = [_ppo_greedy_eval_worker(tk) for tk in tasks]
    elif executor is not None:
        outs = [f.result() for f in as_completed([executor.submit(_ppo_greedy_eval_worker, tk) for tk in tasks])]
    else:
        with ProcessPoolExecutor(max_workers=n_w, mp_context=_mp_context_for_workers()) as ex:
            outs = [f.result() for f in as_completed([ex.submit(_ppo_greedy_eval_worker, tk) for tk in tasks])]
    for r in outs:
        tw += r["w"]; td += r["d"]; tl += r["l"]
        for k, v in r["by_opp"].items():
            acc = by.setdefault(k, [0, 0, 0])
            acc[0] += v[0]; acc[1] += v[1]; acc[2] += v[2]
    sc = (tw + 0.5 * td) / max(1, tw + td + tl)
    detail = " ".join(f"{k}:{v[0]}-{v[2]}" for k, v in sorted(by.items()))
    return sc, f"{tw}-{td}-{tl} ({sc*100:4.1f}%) [{detail}]"


def train_ppo(
    *,
    init_ckpt: str | Path,
    out_path: str | Path = "checkpoints/galcon_gen6_pure.pt",
    ref_ckpt: Optional[str | Path] = None,
    iters: int = 8,
    episodes_per_iter: int = 32,
    workers: int = 2,
    lr: float = 3.5e-5,
    open_lr_scale: float = 0.0,
    ppo_epochs: int = 1,
    batch_size: int = 64,
    kl_coef: float = 0.12,
    target_kl: float = 0.15,
    max_kl: float = 0.40,
    patience: int = 5,
    temperature: float = 0.60,
    noredir_frac: float = 0.15,
    s16_frac: float = 0.15,
    opponents: Optional[Sequence[str]] = None,
    seed_base: int = 70000,
    eval_seed_base: int = 35000,
    arena_root: Path = DEFAULT_ARENA_ROOT,
    device: str | torch.device = "auto",
) -> Path:
    """Run Stage 2 Teacher-Free League Self-Play + Arena Sparring PPO with deterministic greedy eval gating."""
    dev = _resolve_device(device)
    main_model, open_model, noredir_model, swap_t, meta = load_gen6_bundle(init_ckpt, device="cpu")
    noredir_only = float(noredir_frac) >= 0.90
    if noredir_only:
        # Train a unified Redir-OFF specialist cleanly without Redir-ON opening swap
        open_model = None
        noredir_model = None
    if ref_ckpt:
        ref_main, ref_open, _, _, _ = load_gen6_bundle(ref_ckpt, device="cpu")
        ref_main.eval()
        if ref_open is not None and not noredir_only:
            ref_open.eval()
        else:
            ref_open = None
    else:
        ref_main = copy.deepcopy(main_model).eval()
        ref_open = copy.deepcopy(open_model).eval() if open_model is not None else None

    main_model.to(dev)
    ref_main.to(dev)
    train_open = (open_model is not None) and (float(open_lr_scale) > 0.0)
    if train_open and open_model is not None:
        open_model.to(dev)
        if ref_open is not None:
            ref_open.to(dev)

    opt_main = torch.optim.AdamW(main_model.parameters(), lr=lr, weight_decay=1e-4)
    opt_open = (
        torch.optim.AdamW(open_model.parameters(), lr=lr * float(open_lr_scale), weight_decay=1e-4)
        if (train_open and open_model is not None)
        else None
    )
    sched_main = torch.optim.lr_scheduler.CosineAnnealingLR(opt_main, T_max=max(1, int(iters)), eta_min=lr * 0.25)
    sched_open = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt_open, T_max=max(1, int(iters)), eta_min=lr * float(open_lr_scale) * 0.25)
        if opt_open is not None
        else None
    )

    work_dir = Path("outputs/gen6_ppo_tmp")
    work_dir.mkdir(parents=True, exist_ok=True)
    cur_ckpt = work_dir / "cur.pt"
    latest_ckpt = work_dir / "latest.pt"
    snap_pool: List[str] = []
    has_arena = arena_root.is_dir()

    if opponents:
        arena_opps = [o if ":" in o else f"arena:{o}" for o in opponents]
    elif has_arena:
        arena_opps = ["arena:sparkyn", "arena:waffle", "arena:waffleopt", "arena:hivemind", "arena:wafflenn_main"]
    else:
        arena_opps = ["ours:w30_pure_std", "ours:w24_pure"]

    out_p = Path(out_path)
    n_w = max(1, int(workers))

    # Reuse one warm worker pool across INIT eval, rollouts, and per-iter greedy evals to avoid repeated spawn overhead
    with contextlib.ExitStack() as pool_stack:
        pool_ex: Optional[ProcessPoolExecutor] = (
            pool_stack.enter_context(ProcessPoolExecutor(max_workers=n_w, mp_context=_mp_context_for_workers()))
            if n_w > 1
            else None
        )

        save_gen6_checkpoint(cur_ckpt, main_model, opening_model=open_model, noredir_model=noredir_model, opening_swap_t=swap_t)
        t_e0 = time.perf_counter()
        best_eval, eval0_str = _run_ppo_greedy_eval(
            cur_ckpt,
            workers=n_w,
            has_arena=has_arena,
            arena_root=arena_root,
            eval_seed_base=eval_seed_base,
            noredir_only=noredir_only,
            executor=pool_ex,
        )
        init_eval = float(best_eval)
        print(
            f"[gen6 ppo  0/{iters}] device={dev} open_lr_scale={open_lr_scale:.2f} ppo_ep={ppo_epochs} "
            f"kl_c={kl_coef:.2f} tgt_kl={target_kl:.3f} max_kl={max_kl:.2f} patience={patience} "
            f"eval_sb={eval_seed_base} | INIT greedy_eval={eval0_str} ({time.perf_counter()-t_e0:.1f}s)",
            flush=True,
        )
        save_gen6_checkpoint(
            out_p,
            main_model,
            opening_model=open_model,
            noredir_model=noredir_model,
            opening_swap_t=swap_t,
            meta={
                **meta,
                "stage": "ppo_init",
                "init_greedy_eval": round(init_eval, 4),
                "best_greedy_eval": round(best_eval, 4),
                "greedy_eval": round(best_eval, 4),
                "eval_seed_base": int(eval_seed_base),
            },
        )

        cur_kl_coef = float(kl_coef)
        high_kl_streak = 0
        no_improve_streak = 0
        ext_cursors = {"nr": 0, "s16": 0, "s26": 0}
        for it in range(1, int(iters) + 1):
            t0 = time.perf_counter()
            save_gen6_checkpoint(cur_ckpt, main_model, opening_model=open_model, noredir_model=noredir_model, opening_swap_t=swap_t)
            if it == 1 or it % 3 == 0:
                snap_p = work_dir / f"snap_{it}.pt"
                save_gen6_checkpoint(snap_p, main_model, opening_model=open_model, noredir_model=noredir_model, opening_swap_t=swap_t)
                snap_pool.append(f"gen6:{snap_p}")
                if len(snap_pool) > 4:
                    snap_pool.pop(0)

            # Paired-seat schedule: 25% self-play snapshots + 75% evenly cycled arena opponents per mode
            ep_list: List[Dict[str, Any]] = []
            rng = random.Random(seed_base + it * 1009)
            n_pairs = max(1, (int(episodes_per_iter) + 1) // 2)
            n_nr_p = int(round(n_pairs * max(0.0, min(1.0, float(noredir_frac)))))
            n_16_p = int(round(n_pairs * max(0.0, min(1.0 - float(noredir_frac), float(s16_frac)))))
            for pair_i in range(n_pairs):
                if pair_i < n_nr_p:
                    mode_k, np_n, w_m, h_m, allow_redir = "nr", 26, 618.0, 412.0, False
                elif pair_i < n_nr_p + n_16_p:
                    mode_k, np_n, w_m, h_m, allow_redir = "s16", 16, 480.0, 320.0, True
                else:
                    mode_k, np_n, w_m, h_m, allow_redir = "s26", 26, 618.0, 412.0, True
                use_self = (pair_i % 4 == 0) and len(snap_pool) > 0
                if use_self:
                    opp_spec = rng.choice(snap_pool)
                else:
                    opp_spec = arena_opps[ext_cursors[mode_k] % len(arena_opps)]
                    ext_cursors[mode_k] += 1
                sd = seed_base + it * 1000 + pair_i
                for seat in (1, 2):
                    if len(ep_list) >= int(episodes_per_iter):
                        break
                    ep_list.append(
                        {
                            "seed": sd,
                            "seat": seat,
                            "opp_spec": opp_spec,
                            "num_planets": np_n,
                            "width": w_m,
                            "height": h_m,
                            "max_ticks": 240,
                            "allow_redirect": allow_redir,
                        }
                    )

            chunks = [ep_list[c::n_w] for c in range(n_w) if ep_list[c::n_w]]
            tasks = [
                {
                    "ckpt_path": str(cur_ckpt),
                    "episodes": ch,
                    "rng_seed": seed_base + it * 97 + c,
                    "arena_root": str(arena_root),
                    "temperature": float(temperature),
                }
                for c, ch in enumerate(chunks)
            ]

            all_tr: List[Dict[str, Any]] = []
            tot_w = tot_d = tot_l = tot_r = tot_s = 0
            by_opp: Dict[str, List[int]] = {}
            if pool_ex is None:
                rollout_outs = [_ppo_rollout_worker(tk) for tk in tasks]
            else:
                rollout_outs = [f.result() for f in as_completed([pool_ex.submit(_ppo_rollout_worker, tk) for tk in tasks])]
            for tr, st in rollout_outs:
                all_tr.extend(tr)
                tot_w += st["wins"]
                tot_d += st["draws"]
                tot_l += st["losses"]
                tot_r += st["redirs"]
                tot_s += st["sends"]
                for k_o, v_o in st["by_opp"].items():
                    acc = by_opp.setdefault(k_o, [0, 0, 0])
                    acc[0] += v_o[0]; acc[1] += v_o[1]; acc[2] += v_o[2]

            main_tr = [s for s in all_tr if s["is_open"] == 0]
            open_tr = [s for s in all_tr if s["is_open"] == 1]
            um = _ppo_update_model(
                main_model,
                ref_main,
                opt_main,
                main_tr,
                ppo_epochs=ppo_epochs,
                batch_size=batch_size,
                kl_coef=cur_kl_coef,
                wdl_coef=0.5,
                detach_val_input=True,
                wdl_extra_samples=open_tr if open_model is not None else None,
                temperature=temperature,
                device=dev,
            )
            uo = (
                _ppo_update_model(
                    open_model,
                    ref_open,
                    opt_open,
                    open_tr,
                    ppo_epochs=ppo_epochs,
                    batch_size=batch_size,
                    kl_coef=cur_kl_coef * 1.5,
                    wdl_coef=0.0,
                    detach_val_input=True,
                    temperature=temperature,
                    device=dev,
                )
                if (train_open and open_model is not None and ref_open is not None and opt_open is not None)
                else {"n": 0, "kl": 0.0, "clip": 0.0}
            )

            iter_p = work_dir / f"iter_{it}.pt"
            save_gen6_checkpoint(
                iter_p,
                main_model,
                opening_model=open_model,
                noredir_model=noredir_model,
                opening_swap_t=swap_t,
                meta={"stage": "ppo", "iter": it},
            )
            save_gen6_checkpoint(
                latest_ckpt,
                main_model,
                opening_model=open_model,
                noredir_model=noredir_model,
                opening_swap_t=swap_t,
                meta={"stage": "ppo", "iter": it},
            )
            ev_sc, ev_str = _run_ppo_greedy_eval(
                iter_p,
                workers=n_w,
                has_arena=has_arena,
                arena_root=arena_root,
                eval_seed_base=eval_seed_base,
                noredir_only=noredir_only,
                executor=pool_ex,
            )

            tot_g = max(1, tot_w + tot_d + tot_l)
            ext_w = sum(v[0] for k_o, v in by_opp.items() if not k_o.startswith("gen6:"))
            ext_d = sum(v[1] for k_o, v in by_opp.items() if not k_o.startswith("gen6:"))
            ext_l = sum(v[2] for k_o, v in by_opp.items() if not k_o.startswith("gen6:"))
            ext_sc = (ext_w + 0.5 * ext_d) / max(1, ext_w + ext_d + ext_l)
            promoted = ""
            if ev_sc > best_eval:
                best_eval = ev_sc
                no_improve_streak = 0
                promoted = " *BEST*"
                save_gen6_checkpoint(
                    out_p,
                    main_model,
                    opening_model=open_model,
                    noredir_model=noredir_model,
                    opening_swap_t=swap_t,
                    meta={
                        **meta,
                        "stage": "ppo",
                        "iter": it,
                        "init_greedy_eval": round(init_eval, 4),
                        "best_greedy_eval": round(best_eval, 4),
                        "greedy_eval": round(best_eval, 4),
                        "eval_seed_base": int(eval_seed_base),
                        "rollout_ext": round(ext_sc, 4),
                    },
                )
            else:
                no_improve_streak += 1
            dt = time.perf_counter() - t0
            cur_lr = float(opt_main.param_groups[0]["lr"])
            print(
                f"[gen6 ppo {it:2d}/{iters}] roll={tot_w:2d}-{tot_d:2d}-{tot_l:2d} (ext={ext_sc*100:4.1f}%) "
                f"snd={tot_s/tot_g:5.1f} rdr={tot_r/tot_g:5.1f} | "
                f"main(kl={um['kl']:.3f},cl={um['clip']:.2f},kl_c={cur_kl_coef:.2f},lr={cur_lr:.1e}) open(kl={uo['kl']:.3f}) | "
                f"eval={ev_str}{promoted} ({dt:.1f}s)",
                flush=True,
            )
            sched_main.step()
            if sched_open is not None:
                sched_open.step()

            if int(patience) > 0 and it >= max(4, int(patience)) and no_improve_streak >= int(patience):
                print(
                    f"[gen6 ppo] Early-stopping at iter {it}: no greedy_eval gain for {no_improve_streak} iters (best={best_eval*100:.1f}%)",
                    flush=True,
                )
                break

            kl_val = float(um["kl"])
            if float(target_kl) > 0.0:
                if kl_val > float(target_kl) * 1.5:
                    cur_kl_coef = min(2.0, cur_kl_coef * 1.5)
                elif kl_val < float(target_kl) * 0.5:
                    cur_kl_coef = max(0.05, cur_kl_coef / 1.3)
            if float(max_kl) > 0.0:
                if kl_val > float(max_kl) * 1.5:
                    print(
                        f"[gen6 ppo] Early-stopping round at iter {it}: kl={kl_val:.3f} > 1.5*max_kl ({max_kl:.2f})",
                        flush=True,
                    )
                    break
                if kl_val > float(max_kl):
                    high_kl_streak += 1
                    if high_kl_streak >= 2:
                        print(
                            f"[gen6 ppo] Early-stopping round at iter {it}: kl={kl_val:.3f} > max_kl ({max_kl:.2f}) for 2 iters",
                            flush=True,
                        )
                        break
                else:
                    high_kl_streak = 0

    print(f"[gen6 ppo] Finished -> {out_p} (best greedy eval: {best_eval*100:.1f}%)", flush=True)
    return out_p


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train Gen 6 Joint Planet+Fleet Relational Transformer.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c_col = sub.add_parser("collect", help="Collect coherent single-oracle BC or live-rollout DAgger data.")
    c_col.add_argument("--games", type=int, default=150)
    c_col.add_argument("--seed-base", type=int, default=50000)
    c_col.add_argument("--workers", type=int, default=2)
    c_col.add_argument("--out", default="outputs/gen6_bc_data.npz")
    c_col.add_argument("--oracle", default="arena:waffleopt")
    c_col.add_argument("--student", default="")
    c_col.add_argument("--noredir-frac", type=float, default=0.20)
    c_col.add_argument("--s16-frac", type=float, default=0.20)
    c_col.add_argument("--win-only-policy", action="store_true", help="Filter policy supervision to non-losing oracle games (keeping losses for WDL).")
    c_col.add_argument("--all-games-policy", action="store_true", help="Include losing oracle games in policy supervision (disables auto win-only for gen6_search EI).")
    c_col.add_argument("--arena-root", default=str(DEFAULT_ARENA_ROOT))

    c_bc = sub.add_parser("train_bc", help="Train or DAgger fine-tune main + opening specialist nets.")
    c_bc.add_argument("--data", required=True, help="Path or comma-separated paths of .npz datasets.")
    c_bc.add_argument("--out", default="checkpoints/galcon_gen6_bc.pt")
    c_bc.add_argument("--init", default="", help="Optional existing Gen 6 checkpoint to warm-start from.")
    c_bc.add_argument("--noredir-from", default="", help="Optional Gen 6 checkpoint whose noredir specialist to bundle.")
    c_bc.add_argument("--d-model", type=int, default=128)
    c_bc.add_argument("--n-heads", type=int, default=4)
    c_bc.add_argument("--n-layers", type=int, default=3)
    c_bc.add_argument("--dim-ff", type=int, default=256)
    c_bc.add_argument("--epochs", type=int, default=12)
    c_bc.add_argument("--open-epochs", type=int, default=6)
    c_bc.add_argument("--batch-size", type=int, default=128)
    c_bc.add_argument("--lr", type=float, default=1.5e-3)
    c_bc.add_argument("--kl-coef", type=float, default=0.0, help="KL anchor weight toward --init checkpoint during warm-start EI/DAgger.")
    c_bc.add_argument("--wdl-coef", type=float, default=0.5, help="WDL value loss weight on main net.")
    c_bc.add_argument("--seed", type=int, default=42)
    c_bc.add_argument("--device", default="auto", help="Training device: auto, cpu, or cuda.")

    c_ppo = sub.add_parser("train_ppo", help="Run Stage 2 League Self-Play + Arena Sparring PPO.")
    c_ppo.add_argument("--init", required=True)
    c_ppo.add_argument("--ref-ckpt", default="", help="Optional KL reference checkpoint (defaults to --init).")
    c_ppo.add_argument("--out", default="checkpoints/galcon_gen6_pure.pt")
    c_ppo.add_argument("--iters", type=int, default=8)
    c_ppo.add_argument("--episodes", type=int, default=32)
    c_ppo.add_argument("--workers", type=int, default=2)
    c_ppo.add_argument("--lr", type=float, default=3.5e-5)
    c_ppo.add_argument("--open-lr-scale", type=float, default=0.0, help="Opening net LR multiplier (0.0 freezes opening net).")
    c_ppo.add_argument("--ppo-epochs", type=int, default=1)
    c_ppo.add_argument("--batch-size", type=int, default=64)
    c_ppo.add_argument("--kl-coef", type=float, default=0.12)
    c_ppo.add_argument("--target-kl", type=float, default=0.15, help="Adaptive KL target (0 disables).")
    c_ppo.add_argument("--max-kl", type=float, default=0.40, help="Early-stop round when KL exceeds threshold (0 disables).")
    c_ppo.add_argument("--patience", type=int, default=5, help="Early-stop round after N iters without greedy_eval gain (0 disables).")
    c_ppo.add_argument("--temperature", type=float, default=0.60)
    c_ppo.add_argument("--noredir-frac", type=float, default=0.15)
    c_ppo.add_argument("--s16-frac", type=float, default=0.15)
    c_ppo.add_argument("--opponents", default="", help="Comma-separated sparring opponents (e.g. sparkyn,waffle,waffleopt,hivemind,wafflenn_main).")
    c_ppo.add_argument("--seed-base", type=int, default=70000)
    c_ppo.add_argument("--eval-seed-base", type=int, default=35000)
    c_ppo.add_argument("--arena-root", default=str(DEFAULT_ARENA_ROOT))
    c_ppo.add_argument("--device", default="auto", help="Training device: auto, cpu, or cuda.")

    c_eg = sub.add_parser("eval_greedy", help="Run the 96-game deterministic greedy panel on a checkpoint.")
    c_eg.add_argument("--ckpt", required=True)
    c_eg.add_argument("--workers", type=int, default=2)
    c_eg.add_argument("--eval-seed-base", type=int, default=35000)
    c_eg.add_argument("--noredir-only", action="store_true")
    c_eg.add_argument("--arena-root", default=str(DEFAULT_ARENA_ROOT))
    c_eg.add_argument("--json-out", default="")

    args = ap.parse_args(argv)
    if args.cmd == "collect":
        wop: Optional[bool] = True if args.win_only_policy else (False if args.all_games_policy else None)
        collect_bc_dataset(
            num_games=args.games,
            seed_base=args.seed_base,
            workers=args.workers,
            out_path=args.out,
            oracle=args.oracle,
            student=args.student or None,
            noredir_frac=args.noredir_frac,
            s16_frac=args.s16_frac,
            win_only_policy=wop,
            arena_root=Path(args.arena_root),
        )
    elif args.cmd == "train_bc":
        train_bc(
            data_path=args.data,
            out_path=args.out,
            init_ckpt=args.init or None,
            noredir_from=args.noredir_from or None,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            dim_ff=args.dim_ff,
            epochs=args.epochs,
            open_epochs=args.open_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            kl_coef=args.kl_coef,
            wdl_coef=args.wdl_coef,
            seed=args.seed,
            device=args.device,
        )
    elif args.cmd == "train_ppo":
        opps = [o.strip() for o in args.opponents.split(",") if o.strip()] if args.opponents else None
        train_ppo(
            init_ckpt=args.init,
            ref_ckpt=args.ref_ckpt or None,
            out_path=args.out,
            iters=args.iters,
            episodes_per_iter=args.episodes,
            workers=args.workers,
            lr=args.lr,
            open_lr_scale=args.open_lr_scale,
            ppo_epochs=args.ppo_epochs,
            batch_size=args.batch_size,
            kl_coef=args.kl_coef,
            target_kl=args.target_kl,
            max_kl=args.max_kl,
            patience=args.patience,
            temperature=args.temperature,
            noredir_frac=args.noredir_frac,
            s16_frac=args.s16_frac,
            opponents=opps,
            seed_base=args.seed_base,
            eval_seed_base=args.eval_seed_base,
            arena_root=Path(args.arena_root),
            device=args.device,
        )
    elif args.cmd == "eval_greedy":
        ar = Path(args.arena_root)
        sc, summary_str = _run_ppo_greedy_eval(
            Path(args.ckpt),
            workers=args.workers,
            has_arena=ar.is_dir(),
            arena_root=ar,
            eval_seed_base=args.eval_seed_base,
            noredir_only=bool(args.noredir_only),
        )
        print(f"[gen6 eval_greedy] {args.ckpt}: {summary_str}", flush=True)
        if args.json_out:
            jp = Path(args.json_out)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps({"ckpt": str(args.ckpt), "score": round(float(sc), 6), "summary": summary_str}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
