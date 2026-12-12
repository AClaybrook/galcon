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
from galcon.gen8_mcts import GalconGen8MCTSAgent, _Node, board_step_ticks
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
    assert "gen8_mcts" in bots
    for k in ("gen8", "gen8_pure", "gen8_search"):
        assert k in bots
