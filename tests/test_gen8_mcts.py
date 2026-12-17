"""Tests for Search v4 (``galcon.gen8_mcts``)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import hashlib

import numpy as np
import pytest
import torch

from galcon.fast_sim_cpp import HAS_FAST_SIM_CPP, FastGalconCppSim
from galcon.gbots_client import list_bots
from galcon.gen7_vec_env import make_env_spec
from galcon.gen8_mcts import GalconGen8BeamSearchAgent, GalconGen8MCTSAgent, _Node, board_step_ticks
from galcon.gen8_model import GalconGen8Agent, _extract_gen8_cpp_one, build_galcon_gen8_transformer
from galcon.sim import GalconSim, RedirOrder, SendOrder, generate_galcon_map

pytestmark = pytest.mark.skipif(not HAS_FAST_SIM_CPP, reason="Search v4 needs the C++ sim")


def _board_sim(board: str, seed: int, max_ticks: int = 240) -> GalconSim:
    flags = {"16": {"is_s16": True}, "20": {"is_s20": True}, "26": {}}[board]
    sp = make_env_spec(seed, **flags)
    planets = generate_galcon_map(
        seed=sp.seed, num_planets=sp.num_planets, width=sp.width, height=sp.height,
        symmetric=True, neutral_ships_max=sp.neutral_ships_max,
    )
    return GalconSim(planets, [], width=sp.width, height=sp.height, max_ticks=max_ticks, use_cpp=True)


@pytest.fixture(scope="module")
def small_model():
    torch.manual_seed(5)
    return build_galcon_gen8_transformer(d_model=64, n_heads=4, n_layers=2, dim_ff=128, pair_dim=10,
                                         per_layer_pair_bias=True, midgame_k_max=3).eval()


def _agent(model, **kw) -> GalconGen8MCTSAgent:
    base = dict(model=model, device="cpu", search_start_t=0.0, conf_skip_prob=1.0, gate_bias=2.0,
                sims=12, leaf_batch=4)
    base.update(kw)
    return GalconGen8MCTSAgent(**base)


def test_board_step_ticks_scale_with_crossing_time() -> None:
    got = {b: board_step_ticks(_board_sim(b, 1).width, _board_sim(b, 1).height, 40.0, 0.25) for b in ("16", "20", "26")}
    assert got == {"16": 4, "20": 5, "26": 6}


def test_tree_transition_matches_galcon_sim(small_model) -> None:
    """A tree edge (slot-form joint action + step ticks in C++) must equal GalconSim.step on the same orders."""
    sim = _board_sim("16", 70001)
    pure = GalconGen8Agent(model=small_model, device="cpu", gate_bias=2.0)
    for _ in range(30):
        sim.step({1: pure.act(sim, 1), 2: pure.act(sim, 2)})
    ag = _agent(small_model)
    mx, my = ag._get_mirror(sim, 1)
    enc1 = _extract_gen8_cpp_one(sim, 1, mx, my)
    enc2 = _extract_gen8_cpp_one(sim, 2, *ag._get_mirror(sim, 2))
    mine = [p.id for p in sim.planets.values() if p.owner == 1]
    others = [p.id for p in sim.planets.values() if p.owner != 1]
    o1 = [SendOrder(src_id=mine[0], dst_id=others[0], percent=55)]
    my_fleets = [f for f in sim.fleets.values() if f.owner == 1 and f.target != others[1]]
    if my_fleets:
        o1.append(RedirOrder(fleet_id=my_fleets[0].id, dst_id=others[1]))
    o2 = pure.act(sim, 2)
    mp = len(enc1.planet_ids)
    step = 4

    root = _Node(FastGalconCppSim.from_sim(sim), 0, 0.0)
    root.set_actions([ag._orders_to_action(enc1, o1, mp)], np.ones(1), [ag._orders_to_action(enc2, o2, mp)], np.ones(1))
    try:
        h = ag._step_children([root], [(0, 0)], mp, 1, step)[0]
        got = h.to_sim(use_cpp=True)
        h.close()
    finally:
        root.close()

    ref = sim.clone()
    ref.step({1: o1, 2: o2})
    for _ in range(step - 1):
        ref.step({})
    assert got.tick == ref.tick
    for pid, p in ref.planets.items():
        assert got.planets[pid].owner == p.owner
        assert got.planets[pid].ships == pytest.approx(p.ships, abs=1e-6)
    assert sorted(got.fleets) == sorted(ref.fleets)
    for fid, f in ref.fleets.items():
        assert got.fleets[fid].target == f.target
        assert got.fleets[fid].ships == pytest.approx(f.ships, abs=1e-6)


@pytest.mark.parametrize("opp_mode,interior_hold", [("argmax", False), ("decoupled", True)])
def test_mcts_agent_plays_deterministically(small_model, opp_mode: str, interior_hold: bool) -> None:
    def run() -> tuple[str, list]:
        ag = _agent(small_model, opp_mode=opp_mode, interior_hold=interior_hold)
        opp = GalconGen8Agent(model=small_model, device="cpu", gate_bias=2.0)
        sim = _board_sim("16", 70002, max_ticks=40)
        h = hashlib.sha256()
        stats = []
        while not sim.done:
            ag.last_stats = {}
            oa = ag.act(sim, 1)
            if ag.last_stats:
                stats.append(dict(ag.last_stats))
            ob = opp.act(sim, 2)
            assert isinstance(oa, list)
            h.update(repr(oa).encode())
            sim.step({1: oa, 2: ob})
        return h.hexdigest(), stats

    d1, s1 = run()
    d2, _ = run()
    assert d1 == d2
    assert s1, "search never ran"
    for st in s1:
        assert st["sims"] <= max(12, len(st["n"]))  # the root batch covers every candidate
        assert sum(st["n"]) == st["sims"]
        assert st["step_ticks"] == 4


def test_mcts_uses_v3_above_planet_cap(small_model) -> None:
    """26p boards fall back to Search v3: identical moves, no v4 search stats."""
    from galcon.gen8_model import GalconGen8SearchAgent

    kw = dict(model=small_model, device="cpu", search_start_t=0.0, conf_skip_prob=1.0, gate_bias=2.0)
    v4 = GalconGen8MCTSAgent(**kw)
    v3 = GalconGen8SearchAgent(**kw)
    sim = _board_sim("26", 70003, max_ticks=24)
    while not sim.done:
        v4.last_stats = {}
        o4, o3 = v4.act(sim, 1), v3.act(sim, 1)
        assert repr(o4) == repr(o3)
        assert not v4.last_stats
        sim.step({1: o4, 2: v3.act(sim, 2)})


def test_mcts_rejects_unknown_opp_mode(small_model) -> None:
    with pytest.raises(ValueError):
        _agent(small_model, opp_mode="minimax")


def test_gen8_mcts_alias_registered_without_touching_existing() -> None:
    bots = list_bots()
    for k in ("gen8", "gen8_pure", "gen8_search", "gen8_mcts", "gen8_beam",
              "hydra", "hydra_pure", "hydra_search", "hydra_mcts", "hydra_beam"):
        assert k in bots


def test_mcts_v5_state_key_parity_and_interior_branching(small_model) -> None:
    from galcon.gen8_mcts import _cpp_state_key, _sim_state_key

    sim = _board_sim("20", 70010, max_ticks=60)
    pure = GalconGen8Agent(model=small_model, device="cpu", gate_bias=2.0)
    for _ in range(12):
        sim.step({1: pure.act(sim, 1), 2: pure.act(sim, 2)})

    h = FastGalconCppSim.from_sim(sim)
    try:
        assert _sim_state_key(sim, 1) == _cpp_state_key(h, 1)
        assert _sim_state_key(sim, 2) == _cpp_state_key(h, 2)
    finally:
        h.close()

    # Interior branching must expand >1 action when policy spreads mass across targets
    ag = _agent(
        small_model,
        sims=24,
        leaf_batch=6,
        interior_my_k=3,
        interior_op_k=2,
        min_branch_prob=0.01,
        min_opp_branch_prob=0.01,
        v3_above_planets=0,
    )
    leaf = _Node(FastGalconCppSim.from_sim(sim), 1, float(sim.tick) * float(sim.tick_dt))
    try:
        mp = len(sim.planets)
        mirrors = (ag._get_mirror(sim, 1), ag._get_mirror(sim, 2))
        ag._expand_leaves([leaf], 1, mirrors, mp, float(np.hypot(sim.width, sim.height)), float(sim.fleet_speed), small_model)
        assert len(leaf.my_acts) >= 2
        assert len(leaf.op_acts) >= 2
        assert float(leaf.my_P.sum()) == pytest.approx(1.0, abs=1e-6)
        assert float(leaf.op_P.sum()) == pytest.approx(1.0, abs=1e-6)
    finally:
        leaf.close()


def test_mcts_v5_branching_determinism_and_subtree_reuse(small_model) -> None:
    def run_once(reuse: bool) -> tuple[str, list]:
        ag = _agent(
            small_model,
            sims=24,
            leaf_batch=6,
            step_ticks=1,
            interior_my_k=3,
            interior_op_k=2,
            min_branch_prob=0.02,
            min_opp_branch_prob=0.05,
            reuse_subtree=reuse,
            v3_above_planets=0,
        )
        opp = GalconGen8Agent(model=small_model, device="cpu", gate_bias=2.0)
        sim = _board_sim("16", 70011, max_ticks=25)
        h = hashlib.sha256()
        stats = []
        while not sim.done:
            ag.last_stats = {}
            oa = ag.act(sim, 1)
            if ag.last_stats:
                stats.append(dict(ag.last_stats))
            ob = opp.act(sim, 2)
            h.update(repr(oa).encode())
            sim.step({1: oa, 2: ob})
        ag.reset()
        assert len(ag._tree_cache) == 0
        return h.hexdigest(), stats

    d1, s1 = run_once(reuse=True)
    d2, _ = run_once(reuse=True)
    assert d1 == d2
    assert s1, "v5 search never ran"
    assert any(st.get("reused", 0) > 0 for st in s1), f"expected exact-state subtree reuse with step_ticks=1, got {s1}"
    assert any(st.get("root_op_acts", 1) >= 2 for st in s1), f"expected root opponent branching, got {s1}"


@pytest.mark.parametrize("board,exp_horizon", [("16", 14), ("20", 15), ("26", 16)])
def test_beam_search_progressive_4ply_determinism_and_horizon(small_model, board: str, exp_horizon: int) -> None:
    def run_once() -> tuple[str, list]:
        ag = GalconGen8BeamSearchAgent(
            model=small_model, device="cpu", search_start_t=0.0, conf_skip_prob=1.0, gate_bias=2.0,
            min_opp_branch_prob=0.02,
        )
        opp = GalconGen8Agent(model=small_model, device="cpu", gate_bias=2.0)
        sim = _board_sim(board, 70020, max_ticks=16)
        h = hashlib.sha256()
        stats = []
        while not sim.done:
            ag.last_stats = {}
            oa = ag.act(sim, 1)
            if ag.last_stats:
                stats.append(dict(ag.last_stats))
            ob = opp.act(sim, 2)
            assert isinstance(oa, list)
            h.update(repr(oa).encode())
            sim.step({1: oa, 2: ob})
        ag.reset()
        return h.hexdigest(), stats

    d1, s1 = run_once()
    d2, _ = run_once()
    assert d1 == d2
    st2 = [st for st in s1 if st.get("stage2")]
    assert st2, f"beam stage2 never ran on {board}p"
    assert all(st["horizon_ticks"] == exp_horizon for st in st2)
    assert all(st["finalists"] <= 2 for st in st2)
    assert any(st["root_op_acts"] >= 2 for st in st2)
    assert all("best_val" in st for st in st2)


def test_cpp_augment_gen8_batch_parity() -> None:
    from galcon.gen8_model import augment_gen8_batch

    torch.manual_seed(17)
    B, P, F = 4, 16, 12
    T = P + F
    tok = torch.rand(B, T, 40)
    tok[:, :P, 0], tok[:, :P, 1] = 1.0, 0.0
    tok[:, P:, 0], tok[:, P:, 1] = 0.0, 1.0
    own = torch.randint(0, 3, (B, P))
    tok[:, :P, 2] = (own == 1).float()
    tok[:, :P, 3] = (own == 2).float()
    tok[:, :P, 4] = (own == 0).float()
    fown = torch.randint(0, 2, (B, F))
    tok[:, P:, 2] = (fown == 0).float()
    tok[:, P:, 3] = (fown == 1).float()
    coords = torch.rand(B, T, 2)
    ftgt = torch.full((B, T), -1, dtype=torch.long)
    ftgt[:, P:] = torch.randint(0, P, (B, F))
    ftgt[:, -1] = -1
    glob = torch.rand(B, 12)
    tok_mask = torch.ones(B, T, dtype=torch.bool)
    tok_mask[:, -2:] = False
    planet_mask = torch.ones(B, P, dtype=torch.bool)
    planet_mask[:, -1] = False
    raw_ships = torch.rand(B, T) * 60.0
    raw_x = torch.rand(B, T) * 500.0
    raw_y = torch.rand(B, T) * 350.0
    raw_p_rad = 10.0 + torch.rand(B, P) * 14.0
    raw_p_ships = raw_ships[:, :P].clone()
    raw_p_own_sign = tok[:, :P, 2] - tok[:, :P, 3]
    map_diag = torch.full((B,), 650.0)
    fleet_speed = torch.full((B,), 40.0)
    args = (
        tok, coords, ftgt, glob, tok_mask, planet_mask,
        raw_ships, raw_x, raw_y, raw_p_rad, raw_p_ships, raw_p_own_sign, map_diag, fleet_speed,
    )
    with torch.enable_grad():
        ref_t, ref_g, ref_p = augment_gen8_batch(*args)
    with torch.no_grad():
        cpp_t, cpp_g, cpp_p = augment_gen8_batch(*args)
    assert (ref_t - cpp_t).abs().max().item() < 1e-5
    assert (ref_g - cpp_g).abs().max().item() < 1e-6
    assert (ref_p - cpp_p).abs().max().item() < 1e-5


def test_batched_search_root_and_chunked_attn_bias_parity(small_model) -> None:
    sim = _board_sim("16", 70025, max_ticks=30)
    opp = GalconGen8Agent(model=small_model, device="cpu", gate_bias=1.5)
    for _ in range(6):
        sim.step({1: opp.act(sim, 1), 2: opp.act(sim, 2)})

    ag_fast = GalconGen8BeamSearchAgent(model=small_model, device="cpu", search_start_t=0.0, conf_skip_prob=1.0, gate_bias=1.5)
    ag_seq = GalconGen8BeamSearchAgent(model=small_model, device="cpu", search_start_t=0.0, conf_skip_prob=1.0, gate_bias=1.5)
    # Trigger sequential fallback via instance attribute wrap
    orig_dec = ag_seq._decode_ar_suborders
    ag_seq._decode_ar_suborders = lambda *a, **kw: orig_dec(*a, **kw)  # type: ignore[method-assign]

    e_fast, c_fast = ag_fast._search_root(sim, 1)
    e_seq, c_seq = ag_seq._search_root(sim, 1)
    assert e_fast == e_seq
    assert (c_fast is None) == (c_seq is None)
    if c_fast is not None and c_seq is not None:
        assert [o for o, _ in c_fast["ordered"]] == [o for o, _ in c_seq["ordered"]]
        assert c_fast["opp_orders"] == c_seq["opp_orders"]

    # Verify L2-cache chunked _build_attn_bias matches unchunked path bit-for-bit
    torch.manual_seed(3)
    B, T = 16, 32  # B*T*T = 16384 > 12000
    pf = torch.randn(B, T, T, small_model.pair_dim)
    tm = torch.ones(B, T, dtype=torch.bool)
    tm[:, -3:] = False
    with torch.enable_grad():
        ref_ab = small_model._build_attn_bias(pf, tm).detach()
    with torch.no_grad():
        fast_ab = small_model._build_attn_bias(pf, tm)
    assert (ref_ab - fast_ab).abs().max().item() == 0.0


def test_official_prod_first_timeout_rule_py_and_cpp():
    """Verify official Galcon timeout scoring (production-first, ship tiebreak) in Python and C++."""
    from galcon.sim import GalconSim, Planet

    # Case 1: P1 has higher production (105 vs 100) despite far fewer ships (20 vs 500) -> P1 wins
    for use_cpp in (False, True):
        planets = [
            Planet(id=1, owner=1, ships=20.0, x=80.0, y=100.0, production=105.0, radius=24.0),
            Planet(id=2, owner=2, ships=500.0, x=320.0, y=100.0, production=100.0, radius=24.0),
        ]
        sim = GalconSim(planets, [], width=400.0, height=200.0, max_ticks=1, use_cpp=use_cpp)
        sim.step({})
        assert sim.done and sim.winner() == 1, f"use_cpp={use_cpp} got winner={sim.winner()}"

    # Case 2: Equal production (100 vs 100), P2 has more ships (120 vs 100) -> P2 wins
    for use_cpp in (False, True):
        planets = [
            Planet(id=1, owner=1, ships=100.0, x=80.0, y=100.0, production=100.0, radius=24.0),
            Planet(id=2, owner=2, ships=120.0, x=320.0, y=100.0, production=100.0, radius=24.0),
        ]
        sim = GalconSim(planets, [], width=400.0, height=200.0, max_ticks=1, use_cpp=use_cpp)
        sim.step({})
        assert sim.done and sim.winner() == 2, f"use_cpp={use_cpp} got winner={sim.winner()}"

    # Case 3: Exact tie in production and ships -> draw (0)
    for use_cpp in (False, True):
        planets = [
            Planet(id=1, owner=1, ships=100.0, x=80.0, y=100.0, production=100.0, radius=24.0),
            Planet(id=2, owner=2, ships=100.0, x=320.0, y=100.0, production=100.0, radius=24.0),
        ]
        sim = GalconSim(planets, [], width=400.0, height=200.0, max_ticks=1, use_cpp=use_cpp)
        sim.step({})
        assert sim.done and sim.winner() == 0, f"use_cpp={use_cpp} got winner={sim.winner()}"


def test_beam_search_board_aware_root_pct_variants(small_model):
    """Beam search enables root send-sizing/trim variants on <=16p and keeps >16p untouched."""
    ag = GalconGen8BeamSearchAgent(model=small_model, device="cpu", search_start_t=0.0, conf_skip_prob=1.0)
    assert ag.root_pct_variants is True
    assert ag.root_pct_max_planets == 16
    assert ag._aug_max_candidates == 10

    sim16 = _board_sim("16", 77)
    sim20 = _board_sim("20", 77)
    o16 = ag.act(sim16, 1)
    o20 = ag.act(sim20, 1)
    assert isinstance(o16, list) and isinstance(o20, list)

    # On 20p (> root_pct_max_planets=16), default beam must match root_pct_variants=False bit-for-bit
    ag_off = GalconGen8BeamSearchAgent(
        model=small_model, device="cpu", search_start_t=0.0, conf_skip_prob=1.0, root_pct_variants=False
    )
    assert ag_off.act(sim20, 1) == o20



