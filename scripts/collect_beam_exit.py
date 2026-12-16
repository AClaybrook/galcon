#!/usr/bin/env python3
"""Collect 100% pure self-play Beam-Search Expert Iteration (ExIt) trajectories for Gen 8 / Hydra.

Plays our reactive 4-ply beam search agent (``GalconGen8BeamSearchAgent``) across a balanced
25% standard16 / 25% standard20 / 50% standard26 map mix against a pure self-play opponent mix:
  - 60% beam vs beam (both seats recorded, mild opening tie-break jitter on 25% for line diversity)
  - 20% beam vs search (beam seat recorded)
  - 20% beam vs stochastic pure policy T=0.75 (beam seat recorded; exposes off-policy punishes)

Each shard is saved via ``Gen8TensorBuffer`` fields into a compressed ``.npz`` file so collection
is crash-safe and resumable across runs.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_WORKER_STATE: Dict[str, Any] = {}


def _get_worker_agents(ckpt_path: str, league_dir: str = "") -> Dict[str, Any]:
    key = (ckpt_path, league_dir)
    if _WORKER_STATE.get("key") != key:
        import torch

        torch.set_num_threads(1)
        from galcon.gen8_mcts import GalconGen8BeamSearchAgent
        from galcon.gen8_model import GalconGen8Agent, GalconGen8SearchAgent
        from galcon.heuristic_bot import GalconMacroBot, GalconRusherBot, GalconTacticalBot

        beam_a = GalconGen8BeamSearchAgent(ckpt_path, device="cpu")
        model = beam_a.main_model
        # Share read-only weights in CPU RAM across all local pure-self-play agents
        beam_b = GalconGen8BeamSearchAgent(model=model, device="cpu")
        search_opp = GalconGen8SearchAgent(model=model, device="cpu")
        pure_opp = GalconGen8Agent(model=model, device="cpu")

        league_agents: Dict[str, Any] = {
            "tactical": GalconTacticalBot(),
            "rusher": GalconRusherBot(),
            "macro": GalconMacroBot(),
        }
        if league_dir:
            ld = Path(league_dir)
            specs = [
                ("g86_soup4_beam", ld / "g86_soup4.pt", "beam"),
                ("g86_b44_search", ld / "g86_b44.pt", "search"),
                ("g85_b29_search", ld / "g85_b29.pt", "search"),
                ("val_ep1_beam", ld / "val_ep1.pt", "beam"),
            ]
            for name, pth, mode in specs:
                if pth.is_file():
                    if mode == "beam":
                        league_agents[name] = GalconGen8BeamSearchAgent(str(pth), device="cpu")
                    else:
                        league_agents[name] = GalconGen8SearchAgent(str(pth), device="cpu")

        _WORKER_STATE.clear()
        _WORKER_STATE.update(
            key=key,
            ckpt=ckpt_path,
            model=model,
            beam_a=beam_a,
            beam_b=beam_b,
            search_opp=search_opp,
            pure_opp=pure_opp,
            league_agents=league_agents,
        )
    return _WORKER_STATE


def _sampled_pure_act(agent: Any, sim: Any, player: int, temperature: float, rng: random.Random) -> list:
    """Stochastic pure-self-play opponent action (temperature-scaled target sampling at k=0)."""
    import torch
    import torch.nn.functional as F
    from galcon.gen8_model import (
        _enc7_to_batch_tensors,
        _extract_gen8_cpp_one,
        augment_gen8_batch,
        compute_dynamic_legal_targets,
        decode_gen8_suborders_to_orders,
        _legal_target_fraction,
    )

    if not any(p.owner == player for p in sim.planets.values()) and not any(
        fl.owner == player for fl in sim.fleets.values()
    ):
        return []
    mx, my = agent._get_mirror(sim, player)
    enc = _extract_gen8_cpp_one(sim, player, mx, my)
    p_cnt = len(enc.planet_ids)
    if p_cnt == 0 or not np.any(enc.legal_targets):
        return []

    net = agent.active_model(sim)
    match_t = float(sim.tick) * float(sim.tick_dt)
    k_max = agent.opening_k_max if match_t < agent.opening_swap_t else agent.midgame_k_max
    with torch.no_grad():
        batch = _enc7_to_batch_tensors([enc], agent.device)
        tok8, glob8, pair_feat = augment_gen8_batch(
            batch["tok"], batch["coords"], batch["ftgt"], batch["glob"],
            batch["tok_mask"], batch["planet_mask"], batch["raw_ships"],
            batch["raw_x"], batch["raw_y"], batch["raw_p_rad"], batch["raw_p_ships"],
            batch["raw_p_own_sign"], batch["map_diag"], batch["fleet_speed"],
        )
        h_cls, h_ent = net.encode(tok8, pair_feat, glob8, batch["tok_mask"])
        T = int(tok8.shape[1])
        used_tgt = torch.zeros((1, p_cnt), dtype=torch.bool)
        used_fl = torch.zeros((1, T), dtype=torch.bool)
        comm = torch.zeros((1, p_cnt), dtype=torch.float32)
        lt0 = compute_dynamic_legal_targets(
            batch["planet_mask"], batch["sel_mask"], batch["raw_ships"], used_tgt, used_fl, batch["ftgt"], p_cnt
        )
        if not bool(lt0.any()):
            return []
        step_sum0 = torch.stack(
            [
                torch.ones(1, dtype=torch.float32),
                torch.zeros(1, dtype=torch.float32),
                _legal_target_fraction(lt0),
                torch.exp(-batch["glob"][:, 0] * 6.0),
            ],
            dim=-1,
        )
        h_cls0 = net.make_step_cls(h_cls, 0, step_sum0)
        g0, t0 = net.decode_gate_and_target(h_cls0, h_ent, batch["planet_mask"], lt0, 0, committed_to_tgt=comm, used_tgt=used_tgt)
        p_act = float(torch.sigmoid(g0[0] / max(0.25, temperature)).item())
        if rng.random() >= p_act:
            return []
        probs = F.softmax(t0[0] / max(0.25, temperature), dim=-1).cpu().numpy()
        probs = np.where(enc.legal_targets, probs, 0.0)
        s = float(probs.sum())
        if s <= 1e-12:
            return []
        probs = probs / s
        r = rng.random()
        cdf = 0.0
        chosen_t = int(np.argmax(probs))
        for ti, pv in enumerate(probs):
            cdf += float(pv)
            if r <= cdf:
                chosen_t = ti
                break
        subs, _, _, _ = agent._decode_ar_suborders(
            enc, h_cls, h_ent, tok8, batch, k_max=k_max, force_first_target=chosen_t, model=net
        )
        return decode_gen8_suborders_to_orders(sim, enc, subs) if subs else []


def _choose_primary(sel_bits: np.ndarray, raw_ships: np.ndarray) -> int:
    sel_idx = np.flatnonzero(sel_bits)
    if sel_idx.size == 0:
        return -1
    return int(sel_idx[int(np.argmax(raw_ships[sel_idx]))])


def _play_one_game(job: Tuple[str, str, int, str, str, int, float, bool]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    ckpt_path, league_dir, seed, board, opp_kind, beam_seat, override_weight, record_both_val = job
    from galcon.gen7_vec_env import make_env_spec
    from galcon.gen8_model import (
        GEN8_AUX_HORIZONS,
        GEN8_MARGIN_HORIZONS,
        GEN8_MAX_SUBORDERS,
        GEN8_MIDGAME_K_MAX,
        GEN8_OPENING_K_MAX,
        GEN8_OPENING_SWAP_T,
        _extract_gen8_cpp_one,
        orders_to_gen8_suborders,
    )
    from galcon.gen8_train import _margin_from_glob
    from galcon.sim import GalconSim, generate_galcon_map

    ws = _get_worker_agents(ckpt_path, league_dir)
    beam_a = ws["beam_a"]
    beam_b = ws["beam_b"]
    search_opp = ws["search_opp"]
    pure_opp = ws["pure_opp"]
    league_agents = ws["league_agents"]
    rng = random.Random(seed * 1315423911 + 17)

    is_mirror = opp_kind in ("beam", "div_beam")
    # Mild opening gate diversity on 25% of mirror games across ALL board sizes so lines stay varied
    beam_a.gate_bias = 0.0
    beam_b.gate_bias = rng.choice((-0.08, 0.08)) if (is_mirror and rng.random() < 0.25) else 0.0

    bkw = {"16p": {"is_s16": True}, "20p": {"is_s20": True}, "26p": {}}[board]
    spec = make_env_spec(seed, **bkw)
    planets = generate_galcon_map(
        seed=spec.seed, num_planets=spec.num_planets, width=spec.width, height=spec.height,
        symmetric=spec.symmetric, neutral_ships_max=spec.neutral_ships_max,
    )
    sim = GalconSim(
        planets, [], width=spec.width, height=spec.height,
        max_ticks=spec.max_ticks, allow_redirect=True, use_cpp=True,
    )
    beam_a.reset()
    beam_b.reset()
    search_opp.reset()
    pure_opp.reset()
    opp_agent = league_agents.get(opp_kind)
    if opp_agent is not None and hasattr(opp_agent, "reset"):
        opp_agent.reset()

    # In diverse-league mode (record_both_val=True), record BOTH seats for exact 50/50 unbiased value & aux,
    # while strictly masking has_policy=0 on non-Hydra opponent seats so we NEVER imitate weaker bots!
    record_seats = (1, 2) if (is_mirror or record_both_val) else (beam_seat,)
    policy_seats = (1, 2) if is_mirror else (beam_seat,)
    mirrors: Dict[int, Tuple[bool, bool]] = {}
    for s in (1, 2):
        best_p, bx, by = -1.0, 0.0, 0.0
        for p in sim.planets.values():
            if p.owner == s and p.production > best_p:
                best_p, bx, by = float(p.production), float(p.x), float(p.y)
        mirrors[s] = (bx > float(sim.width) * 0.5, by > float(sim.height) * 0.5)

    ep_steps: Dict[int, List[Dict[str, Any]]] = {s: [] for s in record_seats}
    ep_own_cls: Dict[int, List[np.ndarray]] = {s: [] for s in record_seats}
    ep_prod_share: Dict[int, List[float]] = {s: [] for s in record_seats}
    ep_margin: Dict[int, List[np.ndarray]] = {s: [] for s in record_seats}

    km = GEN8_MAX_SUBORDERS
    n_h = len(GEN8_AUX_HORIZONS)
    n_mh = len(GEN8_MARGIN_HORIZONS)
    eff_mid_km = int(ws["model"].config.get("midgame_k_max", GEN8_MIDGAME_K_MAX))

    overrides = 0
    stage2_ticks = 0
    total_rec_ticks = 0

    while not sim.done and sim.tick < sim.max_ticks:
        match_t = float(sim.tick) * float(sim.tick_dt)
        seat_km = GEN8_OPENING_K_MAX if match_t < GEN8_OPENING_SWAP_T else eff_mid_km
        orders_by_seat: Dict[int, list] = {}
        stats_by_seat: Dict[int, Dict[str, Any]] = {}
        encs_by_seat: Dict[int, Any] = {}
        rand_open_tick = (opp_kind == "div_beam" and sim.tick < 2)

        for s in record_seats:
            mx, my = mirrors[s]
            encs_by_seat[s] = _extract_gen8_cpp_one(sim, s, mx, my)

        if is_mirror:
            if rand_open_tick:
                # 2-tick stochastic opening exploration so beam mirrors cover diverse opening lines
                orders_by_seat[1] = _sampled_pure_act(pure_opp, sim, 1, 1.05, rng)
                orders_by_seat[2] = _sampled_pure_act(pure_opp, sim, 2, 1.05, rng)
            else:
                beam_a.last_stats = {}
                orders_by_seat[1] = beam_a.act(sim, 1)
                stats_by_seat[1] = dict(beam_a.last_stats)
                beam_b.last_stats = {}
                orders_by_seat[2] = beam_b.act(sim, 2)
                stats_by_seat[2] = dict(beam_b.last_stats)
        else:
            opp_seat = 3 - beam_seat
            beam_a.last_stats = {}
            orders_by_seat[beam_seat] = beam_a.act(sim, beam_seat)
            stats_by_seat[beam_seat] = dict(beam_a.last_stats)
            if opp_agent is not None:
                orders_by_seat[opp_seat] = opp_agent.act(sim, opp_seat)
            elif opp_kind == "search":
                orders_by_seat[opp_seat] = search_opp.act(sim, opp_seat)
            else:
                orders_by_seat[opp_seat] = _sampled_pure_act(pure_opp, sim, opp_seat, 0.85, rng)

        for s in record_seats:
            enc = encs_by_seat[s]
            p_cnt = len(enc.planet_ids)
            f_cnt = len(enc.fleet_ids)
            tn = p_cnt + f_cnt
            own_c = np.where(enc.tok[:p_cnt, 2] > 0.5, 0, np.where(enc.tok[:p_cnt, 3] > 0.5, 1, 2)).astype(np.int8)
            ep_own_cls[s].append(own_c)
            ep_prod_share[s].append(float(enc.glob[10]))
            ep_margin[s].append(_margin_from_glob(enc.glob))

            is_pol_seat = (s in policy_seats) and (not rand_open_tick)
            kt = np.full(km, -1, dtype=np.int16)
            kp = np.full(km, 9, dtype=np.int8)
            kpr = np.full(km, -1, dtype=np.int16)
            ksel = np.zeros((km, tn), dtype=np.uint8)
            if is_pol_seat:
                subs = orders_to_gen8_suborders(enc, orders_by_seat[s], k_max=seat_km)
                for k_i, (ts, pb, sb) in enumerate(subs[:km]):
                    kt[k_i] = int(ts)
                    kp[k_i] = int(pb)
                    kpr[k_i] = _choose_primary(sb, enc.raw_ships)
                    ksel[k_i, :tn] = sb[:tn].astype(np.uint8)

            st_b = stats_by_seat.get(s, {})
            is_s2 = bool(st_b.get("stage2", False))
            was_ovr = int(is_pol_seat and st_b.get("pick", 0) != 0)
            # Use backed-up 4-ply beam value ONLY on Hydra's beam seat; opponent seat uses pure exact game outcome!
            allow_ev = is_pol_seat and (is_mirror or record_both_val)
            has_ev = (1 if (allow_ev and "best_val" in st_b and np.isfinite(float(st_b["best_val"]))) else 0)
            ev_val = float(np.clip(float(st_b["best_val"]), -1.0, 1.0)) if has_ev else 0.0
            if is_pol_seat:
                if is_s2:
                    stage2_ticks += 1
                if was_ovr:
                    overrides += 1
                total_rec_ticks += 1

            ep_steps[s].append(
                {
                    "p_cnt": p_cnt,
                    "f_cnt": f_cnt,
                    "tok": enc.tok.astype(np.float16),
                    "coords": enc.coords.astype(np.float16),
                    "ftgt": enc.ftgt.astype(np.int16),
                    "legal_tgt": enc.legal_targets.astype(np.uint8),
                    "sel_mask": enc.sel_mask.astype(np.uint8),
                    "glob": enc.glob.astype(np.float32),
                    "raw_ships": enc.raw_ships.astype(np.float16),
                    "raw_x": enc.raw_x.astype(np.float16),
                    "raw_y": enc.raw_y.astype(np.float16),
                    "raw_p_rad": enc.raw_p_rad.astype(np.float16),
                    "raw_p_ships": enc.raw_p_ships.astype(np.float16),
                    "raw_p_own_sign": np.round(enc.raw_p_own_sign).astype(np.int8),
                    "map_diag": float(enc.map_diag),
                    "fleet_speed": float(enc.fleet_speed),
                    "k_tgt": kt,
                    "k_pct": kp,
                    "k_prim": kpr,
                    "k_sel": ksel,
                    "old_lp_gate": np.zeros(km, dtype=np.float32),
                    "old_lp_tgt": np.zeros(km, dtype=np.float32),
                    "old_lp_prim": np.zeros(km, dtype=np.float32),
                    "old_lp_pct": np.zeros(km, dtype=np.float32),
                    "old_lp_sec": np.zeros((km, tn), dtype=np.float16),
                    "has_policy": 1 if (is_pol_seat and np.any(enc.legal_targets)) else 0,
                    "has_exit": 1 if is_pol_seat else 0,
                    "exit_weight": float(override_weight if was_ovr else 1.0),
                    "has_exit_val": has_ev,
                    "exit_val": ev_val,
                    "adv": 0.0,
                    "stream_group": f"beam:{opp_kind}",
                }
            )

        sim.step(orders_by_seat)

    win = sim.winner()
    out_steps: List[Dict[str, Any]] = []
    for s in record_seats:
        steps_s = ep_steps[s]
        if not steps_s:
            continue
        if win == s:
            wdl_t, z_term = 2, 1.0
        elif win == 0:
            wdl_t, z_term = 1, 0.0
        else:
            wdl_t, z_term = 0, -1.0

        aux_len = len(ep_own_cls[s])
        # Value head trains on balanced 50/50 pairs (either mirror games OR both-seat diverse league games!)
        val_ok = 1 if (is_mirror or record_both_val) else 0
        for idx_s, st in enumerate(steps_s):
            st["ret"] = float(z_term)
            st["wdl"] = int(wdl_t)
            st["has_wdl"] = val_ok
            pc_s = int(st["p_cnt"])
            a_own = np.full((pc_s, n_h), -1, dtype=np.int8)
            a_prod = np.zeros(n_h, dtype=np.float32)
            a_val = np.zeros(n_h, dtype=np.bool_)
            for hi, dh in enumerate(GEN8_AUX_HORIZONS):
                fi = idx_s + dh
                if fi < aux_len and len(ep_own_cls[s][fi]) == pc_s:
                    a_own[:, hi] = ep_own_cls[s][fi]
                    a_prod[hi] = ep_prod_share[s][fi]
                    a_val[hi] = True
            a_mar = np.zeros((n_mh, 2), dtype=np.float32)
            a_mv = np.ones(n_mh, dtype=np.bool_)
            for mi, dh in enumerate(GEN8_MARGIN_HORIZONS):
                fi = idx_s + dh
                if fi < aux_len:
                    a_mar[mi] = ep_margin[s][fi]
                else:
                    a_mar[mi] = np.array([z_term, z_term], dtype=np.float32)
            st["aux_own"] = a_own
            st["aux_prod"] = a_prod
            st["aux_valid"] = a_val
            st["aux_margin"] = a_mar
            st["aux_margin_valid"] = a_mv
            out_steps.append(st)

    beam_won = 1 if ((not is_mirror) and win == beam_seat) else 0
    beam_lost = 1 if ((not is_mirror) and win == 3 - beam_seat) else 0
    return out_steps, {
        "games": 1,
        "ticks": total_rec_ticks,
        "stage2": stage2_ticks,
        "overrides": overrides,
        "asym_w": beam_won,
        "asym_l": beam_lost,
        "asym_g": 0 if is_mirror else 1,
    }


def _save_shard(path: Path, steps: List[Dict[str, Any]]) -> int:
    from galcon.gen8_train import _pack_episode_steps_to_buffer

    buf = _pack_episode_steps_to_buffer(steps)
    if buf is None:
        return 0
    # Drop unused PPO old_lp arrays to keep shards compact on disk
    arrays = {
        "max_p": np.int32(buf.max_p),
        "tok": buf.tok,
        "coords": buf.coords,
        "ftgt": buf.ftgt,
        "tok_mask": buf.tok_mask,
        "planet_mask": buf.planet_mask,
        "legal_tgt": buf.legal_tgt,
        "sel_mask": buf.sel_mask,
        "glob": buf.glob,
        "raw_ships": buf.raw_ships,
        "raw_x": buf.raw_x,
        "raw_y": buf.raw_y,
        "raw_p_rad": buf.raw_p_rad,
        "raw_p_ships": buf.raw_p_ships,
        "raw_p_own_sign": buf.raw_p_own_sign,
        "map_diag": buf.map_diag,
        "fleet_speed": buf.fleet_speed,
        "k_tgt": buf.k_tgt,
        "k_pct": buf.k_pct,
        "k_prim": buf.k_prim,
        "k_sel": buf.k_sel,
        "has_policy": buf.has_policy,
        "has_exit": buf.has_exit,
        "exit_weight": buf.exit_weight,
        "has_exit_val": buf.has_exit_val,
        "exit_val": buf.exit_val,
        "ret": buf.ret,
        "wdl": buf.wdl,
        "has_wdl": buf.has_wdl,
        "aux_own": buf.aux_own,
        "aux_prod": buf.aux_prod,
        "aux_valid": buf.aux_valid,
        "aux_margin": buf.aux_margin,
        "aux_margin_valid": buf.aux_margin_valid,
    }
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return len(buf)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=str(REPO_ROOT / "checkpoints" / "galcon_gen8_pure.pt"))
    ap.add_argument("--league-dir", default="", help="Optional directory containing pure self-play league checkpoints (g86_soup4.pt, g86_b44.pt, g85_b29.pt, val_ep1.pt)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--games", type=int, default=720)
    ap.add_argument("--seed-base", type=int, default=700000)
    ap.add_argument("--shard-games", type=int, default=60)
    ap.add_argument("--override-weight", type=float, default=2.5)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    board_cycle = ("16p", "26p", "20p", "26p")
    use_league = bool(args.league_dir)
    if use_league:
        # 21-game cycle (coprime to 4 -> exact 25/25/50 board balance per opponent!) spanning
        # 7 pure-self-play + built-in heuristic styles & 3 distinct architectures (2L, 4L, 6L).
        opp_cycle = (
            "g86_soup4_beam", "g86_soup4_beam", "g86_soup4_beam", "g86_soup4_beam",
            "g86_b44_search", "g86_b44_search", "g86_b44_search",
            "g85_b29_search", "g85_b29_search", "g85_b29_search",
            "val_ep1_beam", "val_ep1_beam", "val_ep1_beam",
            "div_beam", "div_beam", "div_beam",
            "pure", "pure",
            "tactical", "rusher", "macro",
        )
    else:
        opp_cycle = ("beam", "beam", "beam", "search", "pure")
    n_shards = (args.games + args.shard_games - 1) // args.shard_games

    t0 = time.time()
    tot_games = tot_ticks = tot_s2 = tot_ovr = tot_aw = tot_al = tot_ag = 0
    print(f"=== Collecting {args.games} Beam-ExIt games ({n_shards} shards x {args.shard_games}g, {args.workers} workers, league={use_league}) ===", flush=True)
    print(f"Checkpoint: {args.checkpoint} | out: {out_dir}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for si in range(n_shards):
            shard_path = out_dir / f"shard_{si:04d}.npz"
            g_start = si * args.shard_games
            g_end = min(args.games, g_start + args.shard_games)
            if shard_path.is_file():
                print(f"  shard {si:04d}: already exists, skipping", flush=True)
                continue
            jobs = []
            for g in range(g_start, g_end):
                seed = args.seed_base + g
                board = board_cycle[g % len(board_cycle)]
                opp_kind = opp_cycle[g % len(opp_cycle)]
                beam_seat = 1 if ((g // 4) % 2 == 0) else 2
                jobs.append((str(args.checkpoint), str(args.league_dir), seed, board, opp_kind, beam_seat, float(args.override_weight), use_league))
            ts = time.time()
            shard_steps: List[Dict[str, Any]] = []
            s_ovr = s_s2 = s_tk = s_aw = s_al = s_ag = 0
            for steps_g, st_g in ex.map(_play_one_game, jobs):
                shard_steps.extend(steps_g)
                s_tk += st_g["ticks"]
                s_s2 += st_g["stage2"]
                s_ovr += st_g["overrides"]
                s_aw += st_g["asym_w"]
                s_al += st_g["asym_l"]
                s_ag += st_g["asym_g"]
            n_saved = _save_shard(shard_path, shard_steps)
            dt_s = time.time() - ts
            tot_games += len(jobs)
            tot_ticks += s_tk
            tot_s2 += s_s2
            tot_ovr += s_ovr
            tot_aw += s_aw
            tot_al += s_al
            tot_ag += s_ag
            elapsed = time.time() - t0
            gph = 3600.0 * tot_games / max(1.0, elapsed)
            mb = shard_path.stat().st_size / 1e6
            print(
                f"  shard {si:04d}/{n_shards:04d}: +{len(jobs)}g ({n_saved} pos, {mb:.1f} MB) in {dt_s:.0f}s | "
                f"tot={tot_games}/{args.games}g ({gph:.0f} g/hr) | ovr={100*tot_ovr/max(1,tot_ticks):.1f}% "
                f"s2={100*tot_s2/max(1,tot_ticks):.1f}% | asym={tot_aw}-{tot_ag-tot_aw-tot_al}-{tot_al}",
                flush=True,
            )
    print(f"DONE collecting {tot_games} games ({tot_ticks} pos) in {(time.time()-t0)/60:.1f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
