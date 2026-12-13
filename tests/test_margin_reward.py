import math
from pathlib import Path

import numpy as np
import pytest
import torch

from galcon.gen7_vec_env import make_env_spec
from galcon.gen8_train import _score_margin_reward, _score_margin_reward_from_glob, train_selfplay_gen8
from galcon.gen8_vec_env import Gen8VecEnv
from galcon.gen8_model import load_gen8_bundle


def test_score_margin_reward_values():
    assert _score_margin_reward(100, 50, 100, 100, 0.0, 50.0) == 0.0
    # 50-ship lead at equal production -> coef * tanh(1)
    assert _score_margin_reward(100, 50, 100, 100, 0.1, 50.0) == pytest.approx(0.1 * math.tanh(1.0))
    # production counts as 12 s of output: +50 production = +12 score
    assert _score_margin_reward(0, 0, 150, 100, 0.1, 12.0) == pytest.approx(0.1 * math.tanh(1.0))
    assert _score_margin_reward(50, 100, 100, 100, 0.1, 50.0) == pytest.approx(-0.1 * math.tanh(1.0))
    # bounded by coef however lopsided
    assert abs(_score_margin_reward(1e6, 0, 0, 0, 0.15, 50.0)) <= 0.15


def _run_noop(env, n):
    k = 1
    while not env.done[:n].all():
        act = np.flatnonzero(env.done[:n] == 0)
        K = len(act)
        noop_t = np.full((K, k), -1, dtype=np.int32)
        noop_p = np.zeros((K, k), dtype=np.int32)
        noop_s = np.zeros((K, k, 1), dtype=np.uint8)
        fids = np.full((K, env.max_f), -1, dtype=np.int32)
        fcnt = np.zeros(K, dtype=np.int32)
        env.step_both_seats_multi(noop_t, noop_p, noop_s, fids, fcnt, noop_t, noop_p, noop_s, fids, fcnt,
                                  active_indices=act)


def test_final_glob_after_done_matches_python_sim():
    """The trainer reads end-of-game ships/production from finished C++ envs; they must match the Python sim."""
    specs = [make_env_spec(9100 + i, is_s16=(i == 1), max_ticks=12) for i in range(2)]
    globs = {}
    for use_cpp in (True, False):
        with Gen8VecEnv(2, n_threads=1, use_cpp=use_cpp) as env:
            env.reset_all(specs)
            _run_noop(env, 2)
            globs[use_cpp] = env.extract_both_seats(active_indices=np.arange(2))["glob"]
            if not use_cpp:
                sims = list(env._py_sims)
    np.testing.assert_allclose(globs[True][:, 3:7], globs[False][:, 3:7], atol=1e-4)
    for e, sim in enumerate(sims):
        for s_i, seat in ((0, 1), (1, 2)):
            want = _score_margin_reward(sim.total_ships(seat), sim.total_ships(3 - seat), sim.total_production(seat),
                                        sim.total_production(3 - seat), 0.2, 5.0)
            got = _score_margin_reward_from_glob(globs[True][e + 2 * s_i], 0.2, 5.0)
            assert got == pytest.approx(want, abs=1e-4)
    # after 12 no-op ticks each home has grown above its 100 starting ships
    assert (globs[True][:, 3] * 500.0 > 100.0).all()


def test_selfplay_runs_with_margin_reward(tmp_path: Path, monkeypatch) -> None:
    import galcon.gen8_train as T

    calls = []
    orig = T._score_margin_reward_from_glob
    monkeypatch.setattr(T, "_score_margin_reward_from_glob", lambda *a: calls.append(orig(*a)) or calls[-1])
    torch.manual_seed(0)
    meta = train_selfplay_gen8(
        save_path=tmp_path / "m.pt", state_path=tmp_path / "m_state.pt", pool_dir=tmp_path / "pool", iters=1,
        d_model=64, n_heads=4, n_layers=2, dim_ff=128, n_envs=4, exit_envs=0, max_ticks=32, anchor_episodes=0,
        ppo_epochs=1, batch_size=32, cpp_threads=1, device_str="cpu", snap_every=0,
        margin_reward_coef=0.1, margin_reward_scale=50.0,
    )
    assert meta["iter"] == 1
    # one terminal bonus per learner seat: both seats in live self-play envs, one seat in pool envs
    assert 4 <= len(calls) <= 8
    assert all(abs(c) <= 0.1 for c in calls) and any(c != 0.0 for c in calls)
    m, _ = load_gen8_bundle(tmp_path / "m.pt", device="cpu")
    assert all(torch.isfinite(p).all() for p in m.parameters())
