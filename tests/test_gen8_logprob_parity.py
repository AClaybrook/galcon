"""Rollout/replay log-prob parity for Gen 8 PPO.

The log-probs recorded at rollout time (``_batched_gen8_act``) must equal the ones the PPO
update recomputes by replaying the same actions (``_eval_gen8_ar_minibatch``) with unchanged
weights, i.e. the importance ratio is exactly 1 before the first gradient step. Any mismatch
(mask drift, sequential-deduction drift, temperature handling) silently biases every update.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
import torch

from galcon.gen8_model import augment_gen8_batch, build_galcon_gen8_transformer
from galcon.gen8_train import _batched_gen8_act, _eval_gen8_ar_minibatch, _obs_slice_to_tensors
from galcon.gen8_vec_env import Gen8VecEnv, make_env_spec

_BUFFER_FP16_KEYS = ("tok", "coords", "raw_ships", "raw_x", "raw_y", "raw_p_rad", "raw_p_ships", "raw_p_own_sign")
_LP_KEYS = ("gate", "tgt", "prim", "pct", "sec")


def _collect_rollout(
    model: torch.nn.Module, n_envs: int, n_ticks: int, temperature: float, seed: int
) -> List[Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]]:
    """Play ``n_ticks`` of model-vs-model self-play, keeping (obs, rows, act_out) per tick."""
    torch.manual_seed(seed)
    out = []
    dev = torch.device("cpu")
    specs = [make_env_spec(seed + i, is_s16=(i % 3 == 1), is_s20=(i % 3 == 2), max_ticks=200) for i in range(n_envs)]
    with Gen8VecEnv(n_envs, n_threads=1, use_cpp=False) as env:
        env.reset_all(specs)
        max_p = env.max_p
        for _ in range(n_ticks):
            obs = env.extract_both_seats()
            rows = np.arange(2 * n_envs)
            act = _batched_gen8_act(model, obs, rows, dev, max_p, temperature=temperature, need_value=False)
            out.append((obs, rows, act))
            K = n_envs
            env.step_both_seats_multi(
                act["k_tgt"][:K], act["k_pct"][:K], act["k_sel"][:K], obs["f_ids"][:K], obs["f_cnts"][:K],
                act["k_tgt"][K:], act["k_pct"][K:], act["k_sel"][K:], obs["f_ids"][K:], obs["f_cnts"][K:],
            )
    return out


def _replay(
    model: torch.nn.Module,
    obs: Dict[str, np.ndarray],
    rows: np.ndarray,
    act: Dict[str, np.ndarray],
    max_p: int,
    temperature: float,
    fp16_obs: bool = False,
) -> Dict[str, torch.Tensor]:
    bt = _obs_slice_to_tensors(obs, rows, torch.device("cpu"))
    if fp16_obs:  # mimic Gen8TensorBuffer storage
        for k in _BUFFER_FP16_KEYS:
            bt[k] = bt[k].half().float()
    with torch.no_grad():
        tok8, glob8, pair = augment_gen8_batch(
            bt["tok"], bt["coords"], bt["ftgt"], bt["glob"], bt["tok_mask"], bt["planet_mask"],
            bt["raw_ships"], bt["raw_x"], bt["raw_y"], bt["raw_p_rad"], bt["raw_p_ships"],
            bt["raw_p_own_sign"], bt["map_diag"], bt["fleet_speed"],
        )
        h_cls, h_ent = model.encode(tok8, pair, glob8, bt["tok_mask"])
        return _eval_gen8_ar_minibatch(
            model, h_cls, h_ent, tok8, bt,
            torch.from_numpy(act["k_tgt"].astype(np.int64)),
            torch.from_numpy(act["k_pct"].astype(np.int64)),
            torch.from_numpy(act["k_prim"].astype(np.int64)),
            torch.from_numpy(act["k_sel"].astype(np.bool_)),
            max_p=max_p,
            temperature=temperature,
        )


def _max_abs_diffs(
    model, rollout, temperature: float, fp16_obs: bool = False
) -> Tuple[Dict[str, float], int]:
    diffs = {k: 0.0 for k in _LP_KEYS}
    n_orders = 0
    for obs, rows, act in rollout:
        max_p = int(obs["planet_mask"].shape[1])
        ev = _replay(model, obs, rows, act, max_p, temperature, fp16_obs=fp16_obs)
        n_orders += int((act["k_tgt"] >= 0).sum())
        for k in _LP_KEYS:
            old = torch.from_numpy(act[f"lp_{k}"])
            new = ev[f"new_lp_{k}"].float()
            if k == "sec":
                t = min(old.shape[-1], new.shape[-1])
                old, new = old[..., :t], new[..., :t]
            diffs[k] = max(diffs[k], float((new - old).abs().max()))
    return diffs, n_orders


_ACTIVE_CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "galcon_gen8_pure.pt"


@pytest.fixture(scope="module", params=["active_ckpt", "lean_random"])
def lean_model(request) -> torch.nn.Module:
    """The promoted checkpoint on main (currently Gen 8.6 g86_b44: 4L/D=128, per-layer pair bias,
    K_mid=3), plus a random Gen 8.5 Lean-shaped net (2L/D=96, pair_dim=8, K_mid=2) for the legacy path."""
    if request.param == "active_ckpt":
        if not _ACTIVE_CKPT.is_file():
            pytest.skip("promoted checkpoint not present")
        from galcon.gen8_model import load_gen8_bundle

        m, _ = load_gen8_bundle(_ACTIVE_CKPT, device="cpu")
        return m.eval()
    torch.manual_seed(0)
    return build_galcon_gen8_transformer(d_model=96, n_heads=4, n_layers=2, dim_ff=192).eval()


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_gen8_rollout_replay_logprob_parity(lean_model, temperature: float) -> None:
    rollout = _collect_rollout(lean_model, n_envs=3, n_ticks=24, temperature=temperature, seed=8500)
    diffs, n_orders = _max_abs_diffs(lean_model, rollout, temperature)
    assert n_orders > 20, f"rollout produced too few orders ({n_orders}) to exercise the AR heads"
    bad = {k: v for k, v in diffs.items() if v > 1e-4}
    assert not bad, f"rollout vs replay log-prob mismatch (max |Δlogp| per head): {diffs}"


def test_gen8_fp16_buffer_logprob_drift_is_small(lean_model) -> None:
    """Gen8TensorBuffer stores observations as fp16; the replay drift this causes must stay well inside the PPO clip.

    Checked on the distribution, not the max: a rare row sitting on a near-tie can drift a lot from
    fp16 rounding alone (g86_b54: max 1.66 on ``prim`` but p99 0.03, 0.2% of rows above clip_eps).
    If the tail grows, store observations in fp32 like the log-probs.
    """
    per_key: Dict[str, List[np.ndarray]] = {k: [] for k in _LP_KEYS}
    for seed in (8600, 8601):
        for obs, rows, act in _collect_rollout(lean_model, n_envs=3, n_ticks=24, temperature=1.0, seed=seed):
            ev = _replay(lean_model, obs, rows, act, int(obs["planet_mask"].shape[1]), 1.0, fp16_obs=True)
            for k in _LP_KEYS:
                old = torch.from_numpy(act[f"lp_{k}"])
                new = ev[f"new_lp_{k}"].float()
                if k == "sec":
                    t = min(old.shape[-1], new.shape[-1])
                    old, new = old[..., :t], new[..., :t]
                d = (new - old).abs().flatten().numpy()
                per_key[k].append(d[np.isfinite(d) & (old.flatten().numpy() != 0)])
    stats = {}
    for k, parts in per_key.items():
        d = np.concatenate(parts) if parts else np.zeros(0)
        if d.size:
            stats[k] = (float(np.quantile(d, 0.99)), float(np.mean(d > 0.2)))
    assert stats, "rollout produced no log-probs to compare"
    bad = {k: v for k, v in stats.items() if v[0] > 0.05 or v[1] > 0.01}
    assert not bad, f"fp16 observation storage drifts replay log-probs too much (p99, frac>clip) per head: {stats}"


@pytest.mark.parametrize("raw_dtype", [np.float32, np.float16], ids=["selfplay_raw32", "opening_raw16"])
def test_gen8_recorded_buffer_logprob_parity(lean_model, raw_dtype) -> None:
    """Rollout -> _compact_learner_step -> _pack_episode_steps_to_buffer -> _slice_buffer_to_gpu -> replay.

    Stored old log-probs must equal the rollout's exactly (no lossy dtype on the way in), and the
    replay on stored (partly fp16) observations must stay within the fp16 drift bound.
    """
    from galcon.gen8_model import GEN8_AUX_HORIZONS, GEN8_MARGIN_HORIZONS
    from galcon.gen8_train import _compact_learner_step, _pack_episode_steps_to_buffer, _slice_buffer_to_gpu

    rollout = _collect_rollout(lean_model, n_envs=3, n_ticks=24, temperature=1.0, seed=8700)
    n_h, n_mh = len(GEN8_AUX_HORIZONS), len(GEN8_MARGIN_HORIZONS)
    steps, expect = [], []
    for obs, rows, act in rollout:
        max_p = int(obs["planet_mask"].shape[1])
        for li, r in enumerate(rows):
            if not act["has_policy"][li]:
                continue
            pc, fc = int(obs["p_cnts"][r]), int(obs["f_cnts"][r])
            st = _compact_learner_step(
                obs, int(r), li, pc, fc, max_p,
                act["k_tgt"], act["k_pct"], act["k_prim"], act["k_sel"], act, raw_dtype=raw_dtype,
                reward=0.0, has_policy=1, has_exit=0, exit_weight=0.0, has_exit_val=0, exit_val=0.0,
                stream_group="live",
            )
            st.update(
                adv=0.0, ret=0.0, wdl=1,
                aux_own=np.full((pc, n_h), -1, dtype=np.int8), aux_prod=np.zeros(n_h, dtype=np.float32),
                aux_valid=np.zeros(n_h, dtype=np.bool_), aux_margin=np.zeros((n_mh, 2), dtype=np.float32),
                aux_margin_valid=np.zeros(n_mh, dtype=np.bool_),
            )
            steps.append(st)
            expect.append({k: act[f"lp_{k}"][li] for k in _LP_KEYS})
    max_p = int(rollout[0][0]["planet_mask"].shape[1])
    buf = _pack_episode_steps_to_buffer(steps, max_p=max_p, k_max=rollout[0][2]["k_tgt"].shape[1])
    mb, _ = _slice_buffer_to_gpu(buf, np.arange(len(buf)), torch.device("cpu"))

    for i, exp in enumerate(expect):
        for k in ("gate", "tgt", "prim", "pct"):
            np.testing.assert_array_equal(mb[f"old_lp_{k}"][i].numpy(), exp[k], err_msg=f"old_lp_{k} row {i}")
        got = np.sort(mb["old_lp_sec"][i].numpy().ravel())
        want = np.sort(exp["sec"].ravel())
        np.testing.assert_array_equal(got[got != 0], want[want != 0], err_msg=f"old_lp_sec row {i}")

    with torch.no_grad():
        tok8, glob8, pair = augment_gen8_batch(
            mb["tok"], mb["coords"], mb["ftgt"], mb["glob"], mb["tok_mask"], mb["planet_mask"],
            mb["raw_ships"], mb["raw_x"], mb["raw_y"], mb["raw_p_rad"], mb["raw_p_ships"],
            mb["raw_p_own_sign"], mb["map_diag"], mb["fleet_speed"],
        )
        h_cls, h_ent = lean_model.encode(tok8, pair, glob8, mb["tok_mask"])
        ev = _eval_gen8_ar_minibatch(
            lean_model, h_cls, h_ent, tok8, mb, mb["k_tgt"], mb["k_pct"], mb["k_prim"], mb["k_sel"], max_p=max_p,
        )
    worst = {k: float((ev[f"new_lp_{k}"] - mb[f"old_lp_{k}"]).abs().max()) for k in _LP_KEYS}
    assert max(worst.values()) < 0.1, f"stored-buffer replay drift too large: {worst}"
