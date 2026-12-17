"""Unit tests for Galcon Gen 8 (AR multi-target edge-bias transformer, vec env, ExIt+PPO, watchdog)."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pytest
import torch

from galcon.gbots_client import list_bots, load_bot
from galcon.gen7_model import extract_gen7_state
from galcon.gen8_model import (
    GEN8_GLOB_DIM,
    GEN8_MAX_SUBORDERS,
    GEN8_PAIR_DIM,
    GEN8_SEL_EXTRA_DIM,
    GEN8_TOKEN_DIM,
    GalconGen8Agent,
    GalconGen8SearchAgent,
    augment_gen8_batch,
    build_galcon_gen8_transformer,
    compute_dynamic_legal_targets,
    compute_gen8_sel_extra_batch,
    decode_gen8_suborders_to_orders,
    is_gen8_checkpoint,
    load_gen8_bundle,
    load_gen8_full_bundle,
    orders_to_gen8_suborders,
    save_gen8_checkpoint,
)
from galcon.gen8_train import (
    Gen8LeaguePool,
    _batched_gen8_act,
    _build_exit_candidates_for_seats,
    _pbrs_opening_weight,
    _resolve_gen8_anchors,
    gen8_ppo_exit_update,
    select_gen8_machine_profile,
    train_opening_gen8,
    train_selfplay_gen8,
)
from galcon.gen8_vec_env import Gen8VecEnv, make_env_spec
from galcon.gen8_watchdog import check_opening_deadlocks_gen8, run_gen8_watchdog
from galcon.sim import GalconSim, RedirOrder, SendOrder, generate_galcon_map


def _make_sim(seed: int = 8001, num_planets: int = 16, max_ticks: int = 80) -> GalconSim:
    w, h = (480.0, 320.0) if num_planets <= 16 else (618.0, 412.0)
    return GalconSim(
        generate_galcon_map(seed=seed, num_planets=num_planets, width=w, height=h, symmetric=True),
        [],
        width=w,
        height=h,
        max_ticks=max_ticks,
        allow_redirect=True,
        use_cpp=False,
    )


def test_gen8_physics_augmentation_and_model_forward() -> None:
    torch.manual_seed(0)
    with Gen8VecEnv(4, n_threads=1, use_cpp=False) as env:
        env.reset_all([make_env_spec(9000 + i, is_s16=(i % 2 == 1)) for i in range(4)])
        obs = env.extract_both_seats()

    B = obs["tok"].shape[0]
    T = int(obs["cur_t"])
    P = obs["planet_mask"].shape[1]

    tok8, glob8, pair_feat = augment_gen8_batch(
        torch.from_numpy(obs["tok"]),
        torch.from_numpy(obs["coords"]),
        torch.from_numpy(obs["ftgt"].astype(np.int64)),
        torch.from_numpy(obs["glob"]),
        torch.from_numpy(obs["tok_mask"]),
        torch.from_numpy(obs["planet_mask"]),
        torch.from_numpy(obs["raw_ships"]),
        torch.from_numpy(obs["raw_x"]),
        torch.from_numpy(obs["raw_y"]),
        torch.from_numpy(obs["raw_p_rad"]),
        torch.from_numpy(obs["raw_p_ships"]),
        torch.from_numpy(obs["raw_p_own_sign"]),
        torch.from_numpy(obs["map_diag"]),
        torch.from_numpy(obs["fleet_speed"]),
    )
    from galcon.gen8_model import GEN86_PAIR_DIM
    assert tok8.shape == (B, T, GEN8_TOKEN_DIM)
    assert glob8.shape == (B, GEN8_GLOB_DIM)
    assert pair_feat.shape == (B, T, T, GEN86_PAIR_DIM)
    assert torch.isfinite(tok8).all() and torch.isfinite(glob8).all() and torch.isfinite(pair_feat).all()

    model = build_galcon_gen8_transformer(d_model=64, n_heads=4, n_layers=2, dim_ff=128)
    tmask = torch.from_numpy(obs["tok_mask"])
    pmask = torch.from_numpy(obs["planet_mask"])
    ltgt = torch.from_numpy(obs["legal_tgt"])
    h_cls, h_ent = model.encode(tok8, pair_feat, glob8, tmask)
    assert h_cls.shape == (B, 64)
    assert h_ent.shape == (B, T, 64)

    step_sum = torch.zeros((B, 4), dtype=torch.float32)
    h_cls0 = model.make_step_cls(h_cls, 0, step_sum)
    h_cls1 = model.make_step_cls(h_cls, 1, step_sum)
    g0, tgt_l = model.decode_gate_and_target(h_cls0, h_ent, pmask, ltgt, 0)
    g1, _ = model.decode_gate_and_target(h_cls1, h_ent, pmask, ltgt, 1)
    assert g0.shape == (B,) and g1.shape == (B,)
    assert float(g0.mean()) > float(g1.mean()), "step_k=0 gate bias should exceed step_k=1 bias at init"
    assert tgt_l.shape == (B, P)
    tslot = tgt_l.argmax(dim=-1)

    ex, leg = compute_gen8_sel_extra_batch(
        tslot,
        torch.from_numpy(obs["raw_ships"]),
        torch.from_numpy(obs["raw_ships"]),
        torch.from_numpy(obs["raw_x"]),
        torch.from_numpy(obs["raw_y"]),
        torch.from_numpy(obs["raw_p_rad"]),
        torch.from_numpy(obs["raw_p_ships"]),
        torch.from_numpy(obs["raw_p_own_sign"]),
        torch.from_numpy(obs["ftgt"].astype(np.int64)),
        torch.from_numpy(obs["sel_mask"]),
        torch.zeros((B, T), dtype=torch.bool),
        tok8,
        torch.zeros((B, P), dtype=torch.float32),
        torch.from_numpy(obs["map_diag"]),
        torch.from_numpy(obs["fleet_speed"]),
        P,
    )
    assert ex.shape == (B, T, GEN8_SEL_EXTRA_DIM)
    assert leg.shape == (B, T) and leg.any(dim=-1).all()

    prim_l, sec_l = model.decode_sources(h_cls0, h_ent, tslot, ex, leg, P)
    assert prim_l.shape == (B, T) and sec_l.shape == (B, T)
    prim_i = prim_l.argmax(dim=-1)
    pct_l = model.decode_pct(h_cls0, h_ent, tslot, prim_i, ex)
    assert pct_l.shape == (B, 20)

    wdl = model.decode_wdl_logits(h_cls, h_ent, tmask)
    val = model.decode_value_only(h_cls, h_ent, tmask)
    own_l, prod_l, margin_l = model.decode_aux(h_cls, h_ent, P)
    assert wdl.shape == (B, 3) and val.shape == (B,)
    assert own_l.shape == (B, P, 3, 3) and prod_l.shape == (B, 3) and margin_l.shape == (B, 4, 2)
    assert float(val.min()) >= -1.0 and float(val.max()) <= 1.0


def test_gen8_decoupled_fleet_bias_and_ar_roundtrip(tmp_path: Path) -> None:
    model = build_galcon_gen8_transformer(d_model=64, n_heads=4, n_layers=2, dim_ff=128)
    # Verify separate fleet redirect bias is strongly negative relative to planets
    assert float(model.sec_fleet_bias.item()) < 0.0
    assert float(model.sec_head[-1].bias.item()) < 0.0

    ckpt = tmp_path / "gen8_test.pt"
    save_gen8_checkpoint(ckpt, model, meta={"iter": 7}, include_aux=False)
    assert is_gen8_checkpoint(ckpt)
    loaded, meta = load_gen8_bundle(ckpt, device="cpu")
    assert meta["iter"] == 7

    # Test order <-> suborder lossless roundtrip on multi-target orders
    sim = _make_sim(seed=8010, num_planets=16)
    enc = extract_gen7_state(sim, 1)
    mine = [p.id for p in sim.planets.values() if p.owner == 1]
    neut = [p.id for p in sim.planets.values() if p.owner == 0][:2]
    orig_orders = [
        SendOrder(src_id=mine[0], dst_id=neut[0], percent=35),
        SendOrder(src_id=mine[0], dst_id=neut[1], percent=50),
    ]
    subs = orders_to_gen8_suborders(enc, orig_orders, k_max=GEN8_MAX_SUBORDERS)
    assert len(subs) == 2
    decoded = decode_gen8_suborders_to_orders(sim, enc, subs)
    assert len(decoded) == 2
    assert {o.dst_id for o in decoded} == {neut[0], neut[1]}

    # Pure & Search agents execute cleanly without errors
    pure_ag = GalconGen8Agent(model=loaded, device="cpu")
    search_ag = GalconGen8SearchAgent(model=loaded, device="cpu", max_candidates=5)
    o_p = pure_ag.act(sim, 1)
    o_s = search_ag.act(sim, 1)
    assert isinstance(o_p, list) and isinstance(o_s, list)


def test_gen8_vec_env_sequential_multi_step_and_lookahead() -> None:
    with Gen8VecEnv(3, n_threads=1, use_cpp=False) as env:
        env.reset_all([make_env_spec(8100 + i, is_s16=(i == 0), max_ticks=50) for i in range(3)])
        obs = env.extract_both_seats()
        cur_t = int(obs["cur_t"])

        p1_t = np.full((3, 3), -1, dtype=np.int32)
        p1_pc = np.full((3, 3), 9, dtype=np.int32)  # 50% each
        p1_s = np.zeros((3, 3, cur_t), dtype=np.uint8)
        p2_t = np.full((3, 3), -1, dtype=np.int32)
        p2_pc = np.full((3, 3), 9, dtype=np.int32)
        p2_s = np.zeros((3, 3, cur_t), dtype=np.uint8)

        for i in range(3):
            m1 = np.flatnonzero(obs["sel_mask"][i, :26])
            l1 = np.flatnonzero(obs["legal_tgt"][i])
            p1_t[i, 0], p1_t[i, 1] = l1[0], l1[1]
            p1_s[i, 0, m1[0]] = 1
            p1_s[i, 1, m1[0]] = 1
            m2 = np.flatnonzero(obs["sel_mask"][3 + i, :26])
            l2 = np.flatnonzero(obs["legal_tgt"][3 + i])
            p2_t[i, 0] = l2[0]
            p2_s[i, 0, m2[0]] = 1

        # batch_lookahead must NOT mutate live envs
        la = env.batch_lookahead(
            [0, 1, 2], [1, 1, 1],
            p1_t, p1_pc, p1_s, obs["f_ids"][:3], obs["f_cnts"][:3],
            p2_t, p2_pc, p2_s, obs["f_ids"][3:], obs["f_cnts"][3:],
            [5, 5, 5],
        )
        assert np.all(env.tick == 0)
        assert la["tok"].shape[0] == 3 and np.all(np.isfinite(la["heur"]))

        # Multi-order step deducts sequentially: 100 -> 50 -> 25 ships remaining (+1 tick prod)
        st = env.step_both_seats_multi(
            p1_t, p1_pc, p1_s, obs["f_ids"][:3], obs["f_cnts"][:3],
            p2_t, p2_pc, p2_s, obs["f_ids"][3:], obs["f_cnts"][3:],
        )
        assert np.all(st["sends_p1"] == 2)
        assert np.all(st["sends_p2"] == 1)
        assert np.all(env.tick == 1)
        obs2 = env.extract_both_seats()
        assert np.all(obs2["f_cnts"][:3] >= 3)


def test_gen8_pbrs_decay_and_machine_tiers_and_anchors() -> None:
    assert _pbrs_opening_weight(0) == 1.0
    assert _pbrs_opening_weight(60) == 1.0
    assert 0.45 <= _pbrs_opening_weight(70) <= 0.55
    assert _pbrs_opening_weight(80) == 0.0
    assert _pbrs_opening_weight(160) == 0.0

    for gname, vram, cpus, tier in (
        ("CPU", 0.0, 2, "cpu"),
        ("T4", 15.0, 2, "t4"),
        ("L4", 24.0, 12, "l4"),
        ("A100", 40.0, 12, "a100"),
        ("G4", 102.0, 16, "g4_shared"),
        ("G4", 102.0, 28, "g4_shared_wide"),
        ("G4", 102.0, 48, "g4_solo"),
    ):
        p = select_gen8_machine_profile(gname, vram, cpus)
        assert p["tier"] == tier

    anchors = _resolve_gen8_anchors()
    assert all("wafflenn" not in a.lower() for a in anchors)


def test_gen8_selfplay_exit_ppo_resume_watchdog_and_gbots(tmp_path: Path) -> None:
    save_p = tmp_path / "gen8_work.pt"
    state_p = tmp_path / "trainer_state.pt"
    pool_d = tmp_path / "pool"

    meta1 = train_selfplay_gen8(
        save_path=save_p,
        state_path=state_p,
        pool_dir=pool_d,
        d_model=64,
        n_heads=4,
        n_layers=2,
        dim_ff=128,
        iters=1,
        n_envs=4,
        exit_envs=2,
        exit_mid_prob=0.25,
        exit_horizon_open=6,
        exit_horizon_mid=4,
        max_ticks=32,
        anchor_episodes=0,
        ppo_epochs=1,
        batch_size=32,
        snap_every=1,
        cpp_threads=1,
        device_str="cpu",
    )
    assert meta1["iter"] == 1 and save_p.is_file() and state_p.is_file()

    # Resume seamlessly from trainer_state.pt
    meta2 = train_selfplay_gen8(
        save_path=save_p,
        state_path=state_p,
        pool_dir=pool_d,
        d_model=64,
        n_heads=4,
        n_layers=2,
        dim_ff=128,
        iters=1,
        n_envs=4,
        exit_envs=2,
        max_ticks=32,
        anchor_episodes=0,
        ppo_epochs=1,
        batch_size=32,
        snap_every=1,
        cpp_threads=1,
        device_str="cpu",
    )
    assert meta2["iter"] == 2 and meta2["total_games"] > meta1["total_games"]

    # Check weights stay finite after ExIt + PPO updates
    m, _ = load_gen8_bundle(save_p, device="cpu")
    for name, p in m.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite parameter after Gen 8 update: {name}"

    # Watchdog runs cleanly
    rep = run_gen8_watchdog(
        save_p,
        state_path=state_p,
        tape_path=tmp_path / "tape.npz",
        seeds=(40000, 40001),
        tape_seeds=(60000,),
        save_json=tmp_path / "wd.json",
    )
    assert rep["health"]["n_states"] > 0
    assert (tmp_path / "wd.json").is_file()

    # gbots_client registration
    bots = list_bots()
    assert "gen8" in bots and "gen8_pure" in bots and "gen8_search" in bots
    for alias in ("hydra", "hydra_pure", "hydra_search", "hydra_mcts"):
        assert alias in bots
    sim = _make_sim(seed=8020, num_planets=16)
    assert isinstance(load_bot("gen8", checkpoint=str(save_p))(sim, 1), list)
    assert isinstance(load_bot("gen8_search", checkpoint=str(save_p))(sim, 1), list)
    assert isinstance(load_bot("hydra_pure", checkpoint=str(save_p))(sim, 1), list)
    assert isinstance(load_bot("hydra_mcts", checkpoint=str(save_p))(sim, 1), list)


def test_gen85_dual_net_opening_specialist_and_fast_search(tmp_path: Path) -> None:
    torch.manual_seed(11)
    main_m = build_galcon_gen8_transformer(d_model=64, n_heads=4, n_layers=2, dim_ff=128)
    main_ckpt = tmp_path / "gen8_main.pt"
    save_gen8_checkpoint(main_ckpt, main_m, meta={"total_games": 100})

    dual_ckpt = tmp_path / "gen8_dual.pt"
    op_state = tmp_path / "opening_state.pt"
    op_pool = tmp_path / "opening_pool"

    # Stage 2 Opening Specialist: Block 1 + atomic resume Block 2
    m1 = train_opening_gen8(
        main_ckpt=main_ckpt,
        save_path=dual_ckpt,
        state_path=op_state,
        pool_dir=op_pool,
        opening_swap_t=4.0,
        iters=1,
        n_envs=4,
        max_ticks=32,
        anchor_episodes=0,
        ppo_epochs=1,
        batch_size=32,
        snap_every=1,
        cpp_threads=1,
        device_str="cpu",
    )
    assert m1["iter"] == 1 and dual_ckpt.is_file() and op_state.is_file()

    m2 = train_opening_gen8(
        main_ckpt=main_ckpt,
        save_path=dual_ckpt,
        state_path=op_state,
        pool_dir=op_pool,
        opening_swap_t=4.0,
        iters=1,
        n_envs=4,
        exit_envs=2,
        exit_horizon_open=4,
        exit_pol_coef=0.2,
        max_ticks=32,
        anchor_episodes=0,
        ppo_epochs=1,
        batch_size=32,
        snap_every=1,
        cpp_threads=1,
        device_str="cpu",
    )
    assert m2["iter"] == 2 and m2["total_games"] > m1["total_games"]

    # Verify v2 dual-net checkpoint loads both main & opening nets and routes cleanly by match_t
    assert is_gen8_checkpoint(dual_ckpt)
    loaded_main, loaded_open, swap_t, meta = load_gen8_full_bundle(dual_ckpt, device="cpu")
    assert loaded_open is not None and abs(swap_t - 4.0) < 1e-6
    assert meta["stage"] == "gen8_opening_specialist"

    ag_pure = GalconGen8Agent(dual_ckpt, device="cpu")
    ag_search = GalconGen8SearchAgent(dual_ckpt, device="cpu")
    assert ag_search.enable_2ply_tiebreak is True
    ag_search_2ply = GalconGen8SearchAgent(dual_ckpt, device="cpu", tiebreak_margin=10.0)
    sim_open = _make_sim(seed=8030, num_planets=16)
    assert ag_pure.active_model(sim_open) is ag_pure.opening_model
    sim_open.tick = 20  # 5.0s >= 4.0s
    assert ag_pure.active_model(sim_open) is ag_pure.main_model
    assert isinstance(ag_pure.act(sim_open, 1), list)
    assert isinstance(ag_search.act(sim_open, 1), list)
    assert isinstance(ag_search_2ply.act(sim_open, 1), list)

    # Watchdog handles dual-net v2 checkpoint cleanly
    wd = run_gen8_watchdog(
        dual_ckpt,
        state_path=op_state,
        tape_path=tmp_path / "dual_tape.npz",
        seeds=(40000, 40001),
        tape_seeds=(60000,),
    )
    assert wd["health"]["n_states"] > 0


def test_gen8_exit_symmetric_redirect_candidate() -> None:
    torch.manual_seed(7)
    model = build_galcon_gen8_transformer(d_model=64, n_heads=4, n_layers=2, dim_ff=128)
    model.eval()
    with Gen8VecEnv(2, n_threads=1, use_cpp=False) as env:
        env.reset_all([make_env_spec(8200 + i, is_s16=True, max_ticks=60) for i in range(2)])
        # Launch a large overkill fleet toward a tiny neutral so a surplus divertable fleet exists
        obs0 = env.extract_both_seats()
        cur_t0 = int(obs0["cur_t"])
        p1_t = np.full((2, 3), -1, dtype=np.int32)
        p1_pc = np.full((2, 3), 15, dtype=np.int32)  # 80% send -> big overkill fleet
        p1_s = np.zeros((2, 3, cur_t0), dtype=np.uint8)
        p2_t = np.full((2, 3), -1, dtype=np.int32)
        p2_pc = np.full((2, 3), 9, dtype=np.int32)
        p2_s = np.zeros((2, 3, cur_t0), dtype=np.uint8)
        for i in range(2):
            mine = np.flatnonzero(obs0["sel_mask"][i, :26])
            neuts = np.flatnonzero(obs0["planet_mask"][i] & (np.abs(obs0["raw_p_own_sign"][i]) < 0.5))
            # Pick smallest-ship neutral to guarantee heavy overkill surplus
            tgt = int(neuts[np.argmin(obs0["raw_p_ships"][i, neuts])])
            p1_t[i, 0] = tgt
            p1_s[i, 0, mine[0]] = 1
        env.step_both_seats_multi(
            p1_t, p1_pc, p1_s, obs0["f_ids"][:2], obs0["f_cnts"][:2],
            p2_t, p2_pc, p2_s, obs0["f_ids"][2:], obs0["f_cnts"][2:],
        )
        obs = env.extract_both_seats()
        rows = np.array([0, 1], dtype=np.int64)
        pol_out = _batched_gen8_act(
            model, obs, rows, torch.device("cpu"), max_p=26,
            temperature=1.0, greedy=True, need_value=False, return_cache=True,
        )
        cand_tgt, cand_pct, cand_prim, cand_sel = _build_exit_candidates_for_seats(
            model,
            pol_out["_cache"],
            np.array([0, 1], dtype=np.int64),
            pol_out["k_tgt"],
            pol_out["k_pct"],
            pol_out["k_prim"],
            pol_out["k_sel"],
            np.array([20, 20], dtype=np.int32),
            max_p=26,
            device=torch.device("cpu"),
        )
        assert cand_tgt.shape[1] == 7
        assert cand_sel[:, 6, :, 26:].any(), "c6 should propose redirecting a surplus own fleet"
        # Every redirected fleet in c6 must be selectable and not already targeting the chosen target
        for ei in range(2):
            for k in range(cand_tgt.shape[2]):
                t_k = int(cand_tgt[ei, 6, k])
                if t_k < 0:
                    continue
                fl_idxs = np.flatnonzero(cand_sel[ei, 6, k, 26:])
                for fi in fl_idxs:
                    assert bool(obs["sel_mask"][ei, 26 + fi])
                    assert int(obs["ftgt"][ei, 26 + fi]) != t_k


def test_gen8_search_v3_pinned_ar_and_reactive_2ply() -> None:
    """Verify Search v3 pins ar_orders at slot 0, avoids HOLD override bias, and verifies challengers via 2-ply."""
    torch.manual_seed(99)
    model = build_galcon_gen8_transformer(d_model=64, n_heads=4, n_layers=1, dim_ff=128)
    model.eval()
    sim = _make_sim(seed=8040, num_planets=16)
    sim.tick = 20  # 5.0s >= search_start_t
    ag_pure = GalconGen8Agent(model=model, device="cpu")
    ag_v3 = GalconGen8SearchAgent(
        model=model,
        device="cpu",
        conf_skip_prob=1.0,
        override_margin_1ply=0.0,
        override_margin_2ply=0.0,
    )
    assert ag_v3.val_weight >= 0.94 and ag_v3.val_weight_open >= 0.85
    assert ag_v3.rollout_horizon_open == 10 and ag_v3.rollout_horizon_mid == 8
    # High override margin must always preserve pure AR decision identically
    ag_strict = GalconGen8SearchAgent(
        model=model,
        device="cpu",
        conf_skip_prob=1.0,
        override_margin_1ply=10.0,
    )
    pure_ords = ag_pure.act(sim, 1)
    strict_ords = ag_strict.act(sim, 1)
    assert len(strict_ords) == len(pure_ords)
    # Zero-margin search exercises full 1-ply + reactive 2-ply verification path cleanly
    v3_ords = ag_v3.act(sim, 1)
    assert isinstance(v3_ords, list)


def test_gen8_purity_kl_prior_and_search_redir_candidates() -> None:
    """Verify default anchor purity, KL-to-prior sec_fleet regularizer, dampened sec_fleet_bias, and Search redir candidates."""
    from galcon.gen8_model import RedirOrder, _enc7_to_batch_tensors, _extract_gen8_cpp_one, _make_tactical_redirect_candidate, augment_gen8_batch
    from galcon.gen8_train import _build_gen8_optimizer, _resolve_gen8_anchors, gen8_ppo_exit_update

    # 1. Purity guard: default anchors must contain ZERO external arena bots and ZERO gen6_pure
    anc_default = _resolve_gen8_anchors(include_own_models=True)
    assert not any(a.startswith("arena:") for a in anc_default)
    assert not any("gen6" in a for a in anc_default)
    assert not any("wafflenn" in a.lower() for a in anc_default)

    # 2. Optimizer puts sec_fleet_bias in its own 0.1x LR group
    model = build_galcon_gen8_transformer(d_model=64, n_heads=4, n_layers=1, dim_ff=128)
    opt = _build_gen8_optimizer(model, lr=1e-4)
    assert len(opt.param_groups) == 2
    assert abs(opt.param_groups[1]["lr"] - 1e-5) < 1e-12
    assert opt.param_groups[1]["lr_mult"] == 0.1

    # 3. Search v3 tactical redirect candidate generates legal RedirOrders on surplus fleets
    sim = _make_sim(seed=8055, num_planets=16)
    p1_home = next(p for p in sim.planets.values() if p.owner == 1)
    neuts = sorted((p for p in sim.planets.values() if p.owner == 0), key=lambda p: p.ships)
    sim.step({1: [SendOrder(src_id=p1_home.id, dst_id=neuts[0].id, percent=80)], 2: []})
    enc = _extract_gen8_cpp_one(sim, 1, False, False)
    bt = _enc7_to_batch_tensors([enc], torch.device("cpu"))
    tok8, _, _ = augment_gen8_batch(
        bt["tok"], bt["coords"], bt["ftgt"], bt["glob"],
        bt["tok_mask"], bt["planet_mask"], bt["raw_ships"],
        bt["raw_x"], bt["raw_y"], bt["raw_p_rad"], bt["raw_p_ships"],
        bt["raw_p_own_sign"], bt["map_diag"], bt["fleet_speed"],
    )
    c6_ords = _make_tactical_redirect_candidate(sim, 1, [], enc, tok8, int(bt["max_p"]))
    assert any(isinstance(o, RedirOrder) for o in c6_ords), "Search tactical redirect should redirect overkill fleet"
    for o in c6_ords:
        if isinstance(o, RedirOrder):
            assert o.fleet_id in sim.fleets and sim.fleets[o.fleet_id].owner == 1
            assert o.dst_id != sim.fleets[o.fleet_id].target

    # 4. FP32 raw buffers preserve exact raw coordinates/ships in Gen8TensorBuffer
    from galcon.gen8_train import _pack_episode_steps_to_buffer
    step = {
        "p_cnt": len(enc.planet_ids),
        "f_cnt": len(enc.fleet_ids),
        "tok": enc.tok.astype(np.float16),
        "coords": enc.coords.astype(np.float16),
        "ftgt": enc.ftgt.astype(np.int16),
        "legal_tgt": enc.legal_targets.astype(np.uint8),
        "sel_mask": enc.sel_mask.astype(np.uint8),
        "glob": enc.glob.astype(np.float32),
        "raw_ships": enc.raw_ships.astype(np.float32),
        "raw_x": enc.raw_x.astype(np.float32),
        "raw_y": enc.raw_y.astype(np.float32),
        "raw_p_rad": enc.raw_p_rad.astype(np.float32),
        "raw_p_ships": enc.raw_p_ships.astype(np.float32),
        "raw_p_own_sign": np.round(enc.raw_p_own_sign).astype(np.int8),
        "map_diag": float(enc.map_diag),
        "fleet_speed": float(enc.fleet_speed),
        "k_tgt": np.array([-1, -1, -1], dtype=np.int16),
        "k_pct": np.array([9, 9, 9], dtype=np.int8),
        "k_prim": np.array([-1, -1, -1], dtype=np.int16),
        "k_sel": np.zeros((3, len(enc.planet_ids) + len(enc.fleet_ids)), dtype=np.uint8),
        "old_lp_gate": np.zeros(3, dtype=np.float32),
        "old_lp_tgt": np.zeros(3, dtype=np.float32),
        "old_lp_prim": np.zeros(3, dtype=np.float32),
        "old_lp_pct": np.zeros(3, dtype=np.float32),
        "old_lp_sec": np.zeros((3, len(enc.planet_ids) + len(enc.fleet_ids)), dtype=np.float16),
        "has_policy": 1,
        "has_exit": 0,
        "exit_weight": 0.0,
        "has_exit_val": 0,
        "exit_val": 0.0,
        "adv": 0.5,
        "ret": 0.5,
        "has_wdl": 1,
        "wdl": 2,
        "aux_own": np.zeros((len(enc.planet_ids), 3), dtype=np.int8),
        "aux_prod": np.zeros(3, dtype=np.float32),
        "aux_valid": 0,
        "aux_margin": np.zeros((4, 2), dtype=np.float32),
        "aux_margin_valid": 0,
    }
    buf = _pack_episode_steps_to_buffer([step], max_p=26, k_max=3)
    assert buf is not None and buf.raw_x.dtype == np.float32 and buf.raw_ships.dtype == np.float32
    upd = gen8_ppo_exit_update(
        model, opt, buf, torch.device("cpu"),
        epochs=1, batch_size=4, sec_fleet_ent_coef=0.003, sec_fleet_prior_p=0.06,
    )
    assert np.isfinite(upd["loss"])


def test_gen86_4l128_per_layer_pair_bias_and_20p_map() -> None:
    """Verify Gen 8.6 (4L/D=128, pair_dim=10, per_layer_pair_bias, K_mid=3) + 20p spec + Gen 8.5 backward compat."""
    from galcon.gen8_model import GEN86_PAIR_DIM, load_gen8_bundle, save_gen8_checkpoint
    from galcon.gen8_vec_env import make_env_spec

    sp20 = make_env_spec(42, is_s20=True)
    assert sp20.num_planets == 20 and sp20.width == 542.0 and sp20.height == 361.0

    m86 = build_galcon_gen8_transformer(
        d_model=128, n_heads=4, n_layers=4, dim_ff=256,
        pair_dim=GEN86_PAIR_DIM, per_layer_pair_bias=True, midgame_k_max=3,
    ).eval()
    n_params = sum(p.numel() for p in m86.parameters())
    assert 1_000_000 <= n_params <= 1_600_000, f"Unexpected Gen 8.6 param count: {n_params}"

    sim = _make_sim(seed=8066, num_planets=20)
    sim.tick = 48  # midgame
    ag86 = GalconGen8Agent(model=m86, device="cpu")
    assert ag86.midgame_k_max == 3
    ords = ag86.act(sim, 1)
    assert isinstance(ords, list)

    # Round-trip save/load preserves Gen 8.6 config & weights
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "gen86.pt"
        save_gen8_checkpoint(p, m86)
        m_rel, _ = load_gen8_bundle(p, device="cpu")
        assert m_rel.per_layer_pair_bias is True and m_rel.pair_dim == 10 and m_rel.midgame_k_max == 3

        # Legacy Gen 8.5 Lean shape (2L/D=96, pair_dim=8) still saves, loads & acts cleanly!
        m85 = build_galcon_gen8_transformer(
            d_model=96, n_heads=4, n_layers=2, dim_ff=192,
            pair_dim=8, per_layer_pair_bias=False, midgame_k_max=2,
        )
        p85 = Path(td) / "g85.pt"
        save_gen8_checkpoint(p85, m85)
        ag85 = GalconGen8Agent(p85, device="cpu")
        assert ag85.main_model.pair_dim == 8 and ag85.main_model.per_layer_pair_bias is False
        assert ag85.midgame_k_max == 2
        assert isinstance(ag85.act(sim, 1), list)

    # Active promoted checkpoint on main loads & acts cleanly (supports Gen 8.5 or Gen 8.6)
    ckpt_main = Path(__file__).resolve().parents[1] / "checkpoints" / "galcon_gen8_pure.pt"
    if ckpt_main.is_file():
        ag_main = GalconGen8Agent(ckpt_main, device="cpu")
        assert ag_main.midgame_k_max == ag_main.main_model.midgame_k_max
        assert isinstance(ag_main.act(sim, 1), list)




@pytest.mark.parametrize("trainer", [train_selfplay_gen8, train_opening_gen8])
@pytest.mark.parametrize("s16,s20,size", [(0, 1, 20), (1, 0, 16), (0, 0, 26)])
def test_vector_training_map_mix(trainer, s16, s20, size, tmp_path, monkeypatch):
    """Check the actual specs passed to both vector trainers before the first rollout."""
    main = tmp_path / "main.pt"
    model = build_galcon_gen8_transformer(d_model=32, n_heads=4, n_layers=1, dim_ff=64)
    save_gen8_checkpoint(main, model)
    kwargs = {"main_ckpt": main} if trainer is train_opening_gen8 else {"init_ckpt": main}

    class ResetChecked(Exception):
        pass

    def check_reset(env, specs):
        assert len(specs) == env.n_envs
        assert all(sp.num_planets == size and sp.max_ticks == 24 for sp in specs)
        raise ResetChecked

    monkeypatch.setattr(Gen8VecEnv, "reset_all", check_reset)
    with pytest.raises(ResetChecked):
        trainer(
            **kwargs, save_path=tmp_path / "out.pt", pool_dir=tmp_path / "pool",
            s16_frac=s16, s20_frac=s20, iters=1, n_envs=4, max_ticks=24,
            anchor_episodes=0, cpp_threads=1, device_str="cpu", seed=70,
        )


@pytest.mark.parametrize("max_p,max_f", [(32, 64), (16, 4)])
def test_compact_gen8_features_match_training(max_p, max_f, monkeypatch):
    from galcon.gen8_model import _extract_gen8_cpp_one
    from galcon.gen8_train import _make_ar_step_summary

    with Gen8VecEnv(1, max_p=max_p, max_f=max_f, n_threads=1, use_cpp=False) as env:
        env.reset_all([make_env_spec(70, is_s16=True)])
        sim = env._py_sims[0]
        enemy = next(p.id for p in sim.planets.values() if p.owner == 2)
        target = next(p.id for p in sim.planets.values() if p.owner == 1)
        sim.step({2: [SendOrder(enemy, target, 50)]})
        obs = env.extract_both_seats()
        mx, my = bool(env.mirror_x[0, 0]), bool(env.mirror_y[0, 0])
        # Enable native extraction on the same state used by the Python vector fallback.
        sim = sim.clone(use_cpp=True)
        root = _extract_gen8_cpp_one(sim, 1, mx, my)
        fallback = extract_gen7_state(sim, 1, mirror_x=mx, mirror_y=my)
        assert root.glob[11] == 1 / 64
        np.testing.assert_allclose(root.glob, fallback.glob, atol=1e-6)
        np.testing.assert_allclose(root.glob, obs["glob"][0], atol=1e-6)

        model = build_galcon_gen8_transformer(d_model=32, n_heads=4, n_layers=1, dim_ff=64)
        summaries = []
        make_step_cls = model.make_step_cls

        def capture(h_cls, k, step_sum):
            summaries.append(step_sum)
            return make_step_cls(h_cls, k, step_sum)

        monkeypatch.setattr(model, "make_step_cls", capture)
        GalconGen8Agent(model=model).act(sim, 1)
        legal = torch.from_numpy(obs["legal_tgt"][:1])
        ships = torch.from_numpy(obs["raw_ships"][:1])
        owners = torch.from_numpy(obs["raw_p_own_sign"][:1])
        init = (ships[:, :max_p] * (owners > 0.5)).sum(dim=1)
        training = _make_ar_step_summary(
            ships, owners, init, torch.zeros_like(owners), legal,
            torch.exp(-torch.from_numpy(obs["glob"][:1, 0]) * 6.0), max_p,
        )
        assert summaries[0][0, 2].item() == 15 / 32
        torch.testing.assert_close(summaries[0], training)


def test_surplus_flag_preserves_five_ship_tie_on_replay():
    """15 ships + 16 production + 15 friendly arrivals - 26 enemy - 15 diverted = 5."""
    from galcon.gen7_model import GEN7_GLOB_DIM, GEN7_TOKEN_DIM

    tok = torch.zeros(3, 2, GEN7_TOKEN_DIM)
    tok[:, 0, [0, 2, 7]] = 1.0
    tok[:, 0, 20], tok[:, 0, 24] = 0.15, 0.26
    tok[:, 1, [1, 2]] = 1.0
    tok[1:] = tok[1:].half().float()  # replay the tie, then a one-ship surplus
    tok[2, 0, 24] = 0.25
    ones = torch.ones(3, 1)
    tok8, _, _ = augment_gen8_batch(
        tok, torch.zeros(3, 2, 2), torch.tensor([[-1, 0]]).expand(3, -1),
        torch.zeros(3, GEN7_GLOB_DIM), torch.ones(3, 2, dtype=torch.bool), ones.bool(),
        torch.full((3, 2), 15.0), torch.zeros(3, 2), torch.zeros(3, 2),
        ones, 15 * ones, ones, torch.full((3,), 600.0), torch.full((3,), 40.0),
    )
    assert tok8[:, 1, 41].tolist() == [0.0, 0.0, 1.0]


@pytest.mark.parametrize("case", ["four_targets", "mixed_pct", "exact"])
def test_search_filters_lossy_merged_orders(case, monkeypatch):
    """The v3/v4 root may only score merged moves it can execute unchanged."""
    sim = _make_sim()
    sim.tick = 20
    a = next(p for p in sim.planets.values() if p.owner == 1)
    b, *targets = [p for p in sim.planets.values() if p.owner == 0]
    b.owner, b.ships = 1, a.ships
    x, y, z, w = [p.id for p in targets[:4]]
    if case == "four_targets":
        primary = [SendOrder(a.id, dst, 25) for dst in (x, y, z)]
        other = [SendOrder(b.id, w, 100)]
    else:
        primary = [SendOrder(a.id, x, 50)]
        other = [SendOrder(b.id, x if case == "mixed_pct" else y, 100)]

    model = build_galcon_gen8_transformer(d_model=32, n_heads=4, n_layers=1, dim_ff=64)
    agent = GalconGen8SearchAgent(model=model, conf_skip_prob=1.0, top_k=2, enable_opp_reply=False)

    def decode(enc, *args, force_first_target=None, **kwargs):
        ix, iy = enc.planet_ids.index(x), enc.planet_ids.index(y)
        logits = torch.zeros(1, len(enc.planet_ids))
        logits[0, ix], logits[0, iy] = 2, 1
        orders = other if force_first_target == iy else primary
        return orders_to_gen8_suborders(enc, orders), 0.0, torch.zeros(1), logits

    monkeypatch.setattr(agent, "_decode_ar_suborders", decode)
    _, ctx = agent._search_root(sim, 1)
    candidates = [orders for orders, _ in ctx["ordered"]]
    assert candidates[:2] == [primary, []]
    assert other in candidates
    assert (primary + other in candidates) == (case == "exact")
    for orders in candidates:
        subs = orders_to_gen8_suborders(ctx["enc"], orders)
        assert decode_gen8_suborders_to_orders(sim, ctx["enc"], subs) == orders


def test_s20_train_maps_match_standard20_eval_preset() -> None:
    """20p self-play maps must use the same generator params as eval_arena_elo's standard20 preset."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_arena_elo", Path(__file__).resolve().parents[1] / "scripts" / "eval_arena_elo.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    for name, flags in (("standard20", {"is_s20": True}), ("standard16", {"is_s16": True}), ("standard26", {})):
        cfg = ev.ARENA_CONFIGS[name]
        sp = make_env_spec(1, **flags)
        assert (sp.num_planets, sp.width, sp.height) == (cfg["num_planets"], cfg["width"], cfg["height"]), name
        assert sp.neutral_ships_max == cfg["neutral_ships_max"], name
        assert "noredir" in cfg["ladder_noredir"] and "noredir" not in cfg["ladder_redir"], name

    # Plumbing: the vec env must actually generate 20p maps with the 35-ship neutral cap.
    hi = 0.0
    with Gen8VecEnv(8, n_threads=1, use_cpp=False) as env:
        env.reset_all([make_env_spec(100 + i, is_s20=True) for i in range(8)])
        for sim in env._py_sims:
            hi = max(hi, max(float(p.ships) for p in sim.planets.values() if p.owner == 0))
    assert 30.0 < hi <= 35.0, f"max neutral ships {hi} outside standard20's ns0-35 range"


def test_soup_gen8_checkpoints_weighted_and_mismatch(tmp_path: Path) -> None:
    """Checkpoint souping must compute exact weighted averages and reject architecture mismatches."""
    import importlib.util
    import pytest

    spec = importlib.util.spec_from_file_location(
        "soup_gen8_checkpoints",
        Path(__file__).resolve().parents[1] / "scripts" / "soup_gen8_checkpoints.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    torch.manual_seed(11)
    m1 = build_galcon_gen8_transformer(d_model=64, n_heads=4, n_layers=2, dim_ff=128, pair_dim=10, per_layer_pair_bias=True, midgame_k_max=3)
    torch.manual_seed(22)
    m2 = build_galcon_gen8_transformer(d_model=64, n_heads=4, n_layers=2, dim_ff=128, pair_dim=10, per_layer_pair_bias=True, midgame_k_max=3)
    m_bad = build_galcon_gen8_transformer(d_model=96, n_heads=4, n_layers=2, dim_ff=192)

    p1 = save_gen8_checkpoint(tmp_path / "m1.pt", m1)
    p2 = save_gen8_checkpoint(tmp_path / "m2.pt", m2)
    p_bad = save_gen8_checkpoint(tmp_path / "m_bad.pt", m_bad)
    p_out = tmp_path / "soup.pt"

    mod.soup_gen8_checkpoints([p1, p2], p_out, weights=[1.0, 3.0], verify=True)
    m_soup, _, _, meta = mod.load_gen8_full_bundle(p_out, device="cpu")
    assert meta["soup_weights"] == [0.25, 0.75]

    sd1, sd2, sds = m1.state_dict(), m2.state_dict(), m_soup.state_dict()
    for k, v in sds.items():
        if v.is_floating_point() and not k.startswith("aux_"):
            expected = 0.25 * sd1[k].double() + 0.75 * sd2[k].double()
            assert torch.allclose(v.double(), expected, atol=1e-5, rtol=1e-5), k

    with pytest.raises(ValueError, match="Config mismatch"):
        mod.soup_gen8_checkpoints([p1, p_bad], tmp_path / "bad_soup.pt")



def test_gen8_opt_in_upgrades_end_to_end(tmp_path: Path) -> None:
    """joint_scalar PPO + soft ExIt (2 replies) + league exploiters run cleanly; exploiters land pinned in the pool."""
    common = dict(
        d_model=64, n_heads=4, n_layers=2, dim_ff=128, n_envs=4, max_ticks=32, anchor_episodes=0,
        ppo_epochs=1, batch_size=32, cpp_threads=1, device_str="cpu",
        ppo_ratio_mode="joint_scalar", exit_soft_tau=0.05, exit_opp_replies=2,
    )
    save_p = tmp_path / "sp.pt"
    state_p = tmp_path / "sp_state.pt"
    meta = train_selfplay_gen8(
        save_path=save_p, state_path=state_p, pool_dir=tmp_path / "pool", iters=2,
        exit_envs=2, exit_mid_prob=0.5, exit_horizon_open=6, exit_horizon_mid=4, snap_every=0,
        exploiter_every=2, exploiter_iters=1, exploiter_envs=4, **common,
    )
    assert meta["iter"] == 2
    st = torch.load(str(state_p), map_location="cpu", weights_only=False)
    exps = [e for e in st["league_pool"]["entries"] if str(e["tag"]).startswith("exploiter_")]
    assert len(exps) == 1 and exps[0]["pinned"] and Path(exps[0]["path"]).is_file()
    m, _ = load_gen8_bundle(save_p, device="cpu")
    assert all(torch.isfinite(p).all() for p in m.parameters())

    from galcon.gen8_train import train_opening_gen8

    train_opening_gen8(
        main_ckpt=save_p, save_path=tmp_path / "op.pt", pool_dir=tmp_path / "pool_op",
        iters=1, exit_envs=2, **{k: v for k, v in common.items() if k not in ("d_model", "n_heads", "n_layers", "dim_ff")},
    )
    assert (tmp_path / "op.pt").is_file()

    with pytest.raises(ValueError):
        from galcon.gen8_train import Gen8TensorBuffer, gen8_ppo_exit_update  # noqa: F401

        gen8_ppo_exit_update(m, torch.optim.AdamW(m.parameters()), _NonEmpty(), torch.device("cpu"), ppo_ratio_mode="joint")


class _NonEmpty:
    def __len__(self) -> int:
        return 1


def test_maybe_compile_gen8_matches_eager() -> None:
    import copy

    from galcon.gen8_train import maybe_compile_gen8

    torch.manual_seed(0)
    m = build_galcon_gen8_transformer(d_model=64, n_heads=4, n_layers=2, dim_ff=128).eval()
    ref = copy.deepcopy(m)
    keys = list(m.state_dict().keys())
    assert maybe_compile_gen8(m, torch.device("cpu"), False) is False
    assert maybe_compile_gen8(m, torch.device("cpu"), True) is False  # CPU skipped unless allow_cpu
    if not maybe_compile_gen8(m, torch.device("cpu"), True, allow_cpu=True):
        pytest.skip("torch.compile unavailable in this environment")
    assert list(m.state_dict().keys()) == keys
    B, T = 3, 30
    x = (torch.randn(B, T, 48), torch.randn(B, T, T, m.pair_dim), torch.randn(B, 16), torch.ones(B, T, dtype=torch.bool))
    with torch.no_grad():
        for a, b in zip(m.encode(*x), ref.encode(*x)):
            assert torch.allclose(a, b, atol=1e-4)


def test_expand_gen8_depth_parity_and_gradients(tmp_path: Path) -> None:
    from scripts.expand_gen8_depth import (
        expand_gen8_checkpoint,
        expand_gen8_depth,
        verify_depth_expansion_parity,
    )

    torch.manual_seed(7)
    src = build_galcon_gen8_transformer(
        d_model=64,
        n_heads=4,
        n_layers=4,
        dim_ff=128,
        pair_dim=10,
        per_layer_pair_bias=True,
        midgame_k_max=3,
    ).eval()

    for mode in ("copy_tail", "fresh"):
        dst = expand_gen8_depth(src, target_layers=6, init_mode=mode).eval()
        assert dst.n_layers == 6
        assert dst.d_model == 64
        diffs = verify_depth_expansion_parity(src, dst, atol=1e-6)
        assert diffs["max"] <= 1e-6

    # Verify non-zero, symmetry-broken gradients reach both appended layers on Step 1
    dst_g = expand_gen8_depth(src, target_layers=6, init_mode="copy_tail").train()
    B, T = 2, 26
    tok8 = torch.randn(B, T, 48)
    pair_feat = torch.randn(B, T, T, 10)
    glob8 = torch.randn(B, 16)
    tok_mask = torch.ones(B, T, dtype=torch.bool)
    h_cls, h_ent = dst_g.encode(tok8, pair_feat, glob8, tok_mask)
    val = dst_g.decode_value_only(h_cls, h_ent, tok_mask)
    (val.pow(2).mean()).backward()

    g4_attn = dst_g.layers[4].out_proj.weight.grad
    g5_attn = dst_g.layers[5].out_proj.weight.grad
    g4_ffn = dst_g.layers[4].ffn.w_down.weight.grad
    g5_ffn = dst_g.layers[5].ffn.w_down.weight.grad
    assert g4_attn is not None and g4_attn.abs().max().item() > 0.0
    assert g5_attn is not None and g5_attn.abs().max().item() > 0.0
    assert g4_ffn is not None and g4_ffn.abs().max().item() > 0.0
    assert g5_ffn is not None and g5_ffn.abs().max().item() > 0.0
    assert not torch.allclose(g4_attn, g5_attn)
    assert not torch.allclose(g4_ffn, g5_ffn)

    # Round-trip checkpoint expansion on disk
    src_p = tmp_path / "src_4l.pt"
    dst_p = tmp_path / "dst_6l.pt"
    save_gen8_checkpoint(src_p, src, meta={"total_games": 475560, "iter": 1410}, include_aux=False)
    out_p, diffs_rt = expand_gen8_checkpoint(src_p, dst_p, target_layers=6, reset_games=True)
    assert out_p == dst_p and dst_p.is_file()
    assert diffs_rt["max"] <= 1e-6
    loaded, meta = load_gen8_bundle(dst_p, device="cpu")
    assert loaded.n_layers == 6
    assert meta["total_games"] == 0
    assert meta["warm_start_source_games"] == 475560
    assert verify_depth_expansion_parity(src, loaded, atol=1e-6)["max"] <= 1e-6


def test_gen8_directml_attn_bias_parity() -> None:
    try:
        import torch_directml
    except ImportError:
        pytest.skip("torch_directml not installed")

    dml = torch_directml.device()
    torch.manual_seed(123)
    B, T = 3, 20
    tok = torch.randn(B, T, 48)
    pair = torch.randn(B, T, T, 10)
    glob = torch.randn(B, 16)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[:, -3:] = False

    for per_layer in (True, False):
        m_cpu = build_galcon_gen8_transformer(
            d_model=64,
            n_heads=4,
            n_layers=2,
            dim_ff=128,
            pair_dim=10,
            per_layer_pair_bias=per_layer,
        ).eval()
        # Ensure non-zero CLS biases so dropped column writes are always caught
        with torch.no_grad():
            m_cpu.w_cls_to_ent.uniform_(-0.5, 0.5)
            m_cpu.w_ent_to_cls.uniform_(-0.5, 0.5)

        m_dml = build_galcon_gen8_transformer(
            d_model=64,
            n_heads=4,
            n_layers=2,
            dim_ff=128,
            pair_dim=10,
            per_layer_pair_bias=per_layer,
        ).to(dml).eval()
        m_dml.load_state_dict(m_cpu.state_dict())

        with torch.no_grad():
            fb_cpu = m_cpu._build_attn_bias(pair, mask)
            fb_dml = m_dml._build_attn_bias(pair.to(dml), mask.to(dml)).cpu()
            assert (fb_cpu - fb_dml).abs().max().item() < 1e-4

            hc_cpu, he_cpu = m_cpu.encode(tok, pair, glob, mask)
            hc_dml, he_dml = m_dml.encode(tok.to(dml), pair.to(dml), glob.to(dml), mask.to(dml))
            assert (hc_cpu - hc_dml.cpu()).abs().max().item() < 1e-4
            assert ((he_cpu - he_dml.cpu()).abs() * mask.unsqueeze(-1)).max().item() < 1e-4


