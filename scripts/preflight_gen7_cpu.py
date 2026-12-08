"""Low-CPU end-to-end pre-flight smoke test for the Colab Gen 7.5 runner.

Runs locally on 1-2 CPU cores (hard-capped at <= 8 cores) in ~25-35s to verify
the Colab notebook, machine-tier scaling, one-time Gen 7.5 migration, cross-block
resume, async CPU anchor workers, Live Flight Recorder watchdog, and plateau A/B
sweeper before shipping PRs or Colab sessions.

Example:
    python scripts/preflight_gen7_cpu.py --cores 2
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(args: Sequence[str], *, cwd: Path = REPO_ROOT) -> str:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT)
    p = subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    out = (p.stdout or "") + (p.stderr or "")
    if p.returncode != 0:
        print(f"FAILED ({p.returncode}): {' '.join(args)}\n{out}", flush=True)
        raise SystemExit(p.returncode)
    return out


def run_preflight(*, cores: int = 2) -> int:
    n_cores = max(1, min(8, int(cores)))
    torch.set_num_threads(n_cores)
    t0 = time.perf_counter()

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from galcon.gen7_model import load_gen7_bundle, save_gen7_checkpoint
    from galcon.gen7_train import (
        _anchor_rollout_worker,
        _pack_dict_transitions_to_buffer,
        select_gen7_machine_profile,
        select_stratified_league_entries,
    )
    from galcon.gen7_watchdog import check_opening_deadlocks, run_live_ab_sweep

    tmp_dir = Path(tempfile.mkdtemp(prefix="galcon_gen7_preflight_"))
    try:
        # 1. Notebook AST + dials + 7 machine profiles
        nb_p = REPO_ROOT / "notebooks" / "train_gen7_colab.ipynb"
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        for i, c in enumerate(code_cells):
            ast.parse("".join(c.get("source", [])), filename=f"cell_{i}")
        setup_src = "".join(code_cells[1].get("source", []))
        assert "sys.path.insert(0," in setup_src and "importlib.invalidate_caches()" in setup_src, (
            "Setup cell must add WORK_ROOT to sys.path and invalidate import caches for non-IPython/combo runners"
        )
        dials = json.loads((REPO_ROOT / "configs" / "colab_gen7_dials.json").read_text(encoding="utf-8"))
        sp = dials["selfplay"]
        arch = dials["arch"]

        profiles = {}
        for tier_exp, gpu, vram, cpus in (
            ("t4", "Tesla T4", 15.0, 2),
            ("l4", "NVIDIA L4", 24.0, 12),
            ("a100", "NVIDIA A100-SXM4-40GB", 40.0, 12),
            ("g4_shared", "NVIDIA RTX PRO 6000", 102.0, 12),
            ("g4_shared_wide", "NVIDIA RTX PRO 6000", 102.0, 28),
            ("g4_solo", "NVIDIA RTX PRO 6000", 102.0, 48),
            ("cpu", "CPU", 0.0, n_cores),
        ):
            pr = select_gen7_machine_profile(gpu, vram, cpus, sp)
            assert pr["tier"] == tier_exp, f"Expected tier {tier_exp}, got {pr['tier']}"
            assert pr["envs"] > 0 and pr["batch_size"] > 0 and pr["lr"] > pr["lr_end"] > 0
            profiles[tier_exp] = pr
        print(f"[1/7 OK] Notebook ({len(code_cells)} code cells AST clean) + 7/7 machine profiles verified")

        # 2. Extract real git seed snaps + freeze scan on intact repo checkpoint
        seed_dir = tmp_dir / "seed_snaps"
        seed_dir.mkdir()
        seed_paths = []
        for sha in sp.get("seed_git_commits", []):
            try:
                blob = subprocess.check_output(
                    ["git", "show", f"{sha}:checkpoints/galcon_gen7_pure.pt"],
                    cwd=str(REPO_ROOT),
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                continue
            if len(blob) > 100_000:
                dst = seed_dir / f"seed_{sha[:7]}.pt"
                dst.write_bytes(blob)
                seed_paths.append(str(dst))

        repo_ckpt = REPO_ROOT / "checkpoints" / "galcon_gen7_pure.pt"
        assert repo_ckpt.is_file(), f"Missing repo checkpoint: {repo_ckpt}"
        b47_model, _, _, _, b47_meta = load_gen7_bundle(repo_ckpt, device="cpu")
        b47_freeze = check_opening_deadlocks(b47_model, device="cpu")
        assert b47_freeze["tick0_deadlocks"] == 0, f"Deadlocks on repo ckpt: {b47_freeze}"
        b47_hold_bias = float(b47_model.hold_head[-1].bias.item())
        print(
            f"[2/7 OK] Git seed snaps={len(seed_paths)} | repo ckpt ({b47_meta.get('total_games', 0):,}g) "
            f"freeze scan: {b47_freeze['tick0_deadlocks']}/20 deadlocks (tick0_send={b47_freeze['tick0_send_pct']:.0f}%)"
        )

        # 3. Block 1 CLI (warm-start + --migrate-gen75 + --torch-compile + --seed-snaps)
        league_dir = tmp_dir / "league"
        work_ckpt = tmp_dir / "gen7_work.pt"
        tb_dir = tmp_dir / "tb"
        shutil.copy2(repo_ckpt, work_ckpt)

        common_flags = [
            "-m", "galcon.gen7_train", "train_selfplay",
            "--out", str(work_ckpt),
            "--league-dir", str(league_dir),
            "--drop-opening", "--migrate-gen75", "--torch-compile",
            "--n-layers", str(arch["n_layers"]),
            "--d-model", str(arch["d_model"]),
            "--n-heads", str(arch["n_heads"]),
            "--dim-ff", str(arch["dim_ff"]),
            "--phase-games", str(sp["phase_games"]),
            "--schedule-total-iters", str(sp.get("schedule_total_iters", 0)),
            "--max-hours", "0.25",
            "--envs", "4",
            "--rollout-steps", "40",
            "--cpp-threads", str(n_cores),
            "--ppo-epochs", "2",
            "--batch-size", "64",
            "--lr", str(profiles["cpu"]["lr"]),
            "--lr-end", str(profiles["cpu"]["lr_end"]),
            "--ent-start", str(sp["ent_start"]),
            "--ent-end", str(sp["ent_end"]),
            "--sel-ent-weight", str(sp["sel_ent_weight"]),
            "--pct-ent-weight", str(sp["pct_ent_weight"]),
            "--logit-reg-coef", str(sp.get("logit_reg_coef", 1e-4)),
            "--aux-own-coef", str(sp["aux_own_coef"]),
            "--aux-prod-coef", str(sp["aux_prod_coef"]),
            "--aux-warmup-iters", str(sp["aux_warmup_iters"]),
            "--clip-eps", str(sp["clip_eps"]),
            "--target-kl", str(sp["target_kl"]),
            "--val-coef", str(sp["val_coef"]),
            "--gamma", str(sp["gamma"]),
            "--gae-lambda", str(sp["gae_lambda"]),
            "--pbrs-coef", str(sp["pbrs_coef"]),
            "--temperature", str(sp["temperature"]),
            "--opp-temperature", str(sp["opp_temperature"]),
            "--pfsp-greedy-frac", str(sp["pfsp_greedy_frac"]),
            "--selfplay-frac", str(sp["selfplay_frac"]),
            "--pfsp-k-opps", str(sp["pfsp_k_opps"]),
            "--max-pool-size", str(sp["max_pool_size"]),
            "--snap-every", "2",
            "--s16-frac", str(sp["s16_frac"]),
            "--noredir-frac", str(sp["noredir_frac"]),
            "--anchor-episodes", "0",
            "--anchor-every", "3",
            "--anchor-workers", str(n_cores),
            "--tb-dir", str(tb_dir),
            "--device", "cpu",
        ]

        already_migrated = bool(b47_meta.get("gen75_migrated", False))
        b1_extra = ["--init", str(work_ckpt), "--iters", "2"]
        if seed_paths:
            b1_extra.extend(["--seed-snaps", ",".join(seed_paths)])
        out1 = _run_cli([*common_flags, *b1_extra])
        if already_migrated:
            assert "Gen 7.5 migration" not in out1, f"BUG: migration re-fired on already-migrated ckpt!\n{out1}"
            assert f"aux_warmup={int(sp['aux_warmup_iters'])}" in out1, f"Expected fresh aux warmup log:\n{out1}"
        else:
            assert "Gen 7.5 migration" in out1, f"Expected Gen 7.5 migration log:\n{out1}"
            assert f"aux_warmup={int(sp['aux_warmup_iters'])}" in out1

        raw_ckpt = torch.load(str(work_ckpt), map_location="cpu", weights_only=False)
        assert not [k for k in raw_ckpt["model_state_dict"].keys() if k.startswith("aux_")], "Aux keys leaked"
        ts1 = torch.load(str(league_dir / "trainer_state.pt"), map_location="cpu", weights_only=False)
        ts1_meta = ts1.get("meta", {})
        assert ts1_meta.get("gen75_migrated") is True
        assert ts1_meta.get("aux_warmup_rem") == max(0, int(sp["aux_warmup_iters"]) - 2)
        b1_model, _, _, _, b1_meta = load_gen7_bundle(work_ckpt, device="cpu")
        b1_hold_bias = float(b1_model.hold_head[-1].bias.item())
        if already_migrated:
            assert abs(b1_hold_bias - b47_hold_bias) < 0.5, (
                f"Hold bias jumped unexpectedly on migrated ckpt: {b47_hold_bias} -> {b1_hold_bias}"
            )
        else:
            assert b1_hold_bias > b47_hold_bias + 1.5
        print(
            f"[3/7 OK] Block 1 CLI passed (migrated={already_migrated}, aux stripped, "
            f"hold_bias {b47_hold_bias:+.3f}->{b1_hold_bias:+.3f}, "
            f"aux_w {sp['aux_warmup_iters']}->{ts1_meta['aux_warmup_rem']})"
        )

        # 4. Block 2 Resume (NO --init, NO --seed-snaps, WITH --migrate-gen75 still set)
        out2 = _run_cli([*common_flags, "--iters", "1"])
        assert "Gen 7.5 migration" not in out2, f"BUG: migration re-fired on Block 2!\n{out2}"
        assert f"start_iter={int(ts1.get('iter', 0))}" in out2
        ts2 = torch.load(str(league_dir / "trainer_state.pt"), map_location="cpu", weights_only=False)
        ts2_meta = ts2.get("meta", {})
        assert ts2_meta.get("aux_warmup_rem") == max(0, int(ts1_meta["aux_warmup_rem"]) - 1)
        assert int(ts2.get("iter", 0)) == int(ts1.get("iter", 0)) + 1
        b2_model, _, _, _, b2_meta = load_gen7_bundle(work_ckpt, device="cpu")
        b2_hold_bias = float(b2_model.hold_head[-1].bias.item())
        assert abs(b2_hold_bias - b1_hold_bias) < 0.5
        ls_blob = json.loads((league_dir / "league_state.json").read_text(encoding="utf-8"))
        kept = select_stratified_league_entries(ls_blob.get("entries", []), max_snaps=16, hist_slots=6)
        assert len(kept) == len(ls_blob.get("entries", [])) and len(kept) >= 1
        print(
            f"[4/7 OK] Block 2 resume clean (no re-migration, aux_w {ts1_meta['aux_warmup_rem']}->{ts2_meta['aux_warmup_rem']}, "
            f"games {b1_meta['total_games']}->{b2_meta['total_games']}, PFSP pool={len(kept)})"
        )

        # 5. Async CPU anchor worker + buffer packing roundtrip
        anc_ckpt = tmp_dir / "anc_tmp.pt"
        save_gen7_checkpoint(anc_ckpt, b2_model, opening_model=None, opening_swap_t=0)
        anc_opp = "ours:gen6_pure" if (REPO_ROOT / "checkpoints" / "galcon_gen6_pure.pt").is_file() else "tactical"
        anc_tasks = [
            {
                "ckpt_path": str(anc_ckpt),
                "episodes": [
                    {
                        "seed": 91000 + i,
                        "seat": 1 + (i % 2),
                        "opp_spec": anc_opp,
                        "num_planets": 26,
                        "width": 618.0,
                        "height": 412.0,
                        "max_ticks": 10,
                        "allow_redirect": True,
                    }
                ],
                "arena_root": "/tmp/no_arena",
                "temperature": 0.90,
                "gamma": 0.998,
                "gae_lambda": 0.97,
                "pbrs_coef": 0.0,
            }
            for i in range(n_cores)
        ]
        if n_cores > 1:
            with ProcessPoolExecutor(max_workers=n_cores) as ex:
                anc_res = [f.result() for f in [ex.submit(_anchor_rollout_worker, tk) for tk in anc_tasks]]
        else:
            anc_res = [_anchor_rollout_worker(tk) for tk in anc_tasks]
        anc_tr_all = [tr for tr_a, _ in anc_res for tr in tr_a]
        anc_buf = _pack_dict_transitions_to_buffer(anc_tr_all, min_max_p=26)
        assert len(anc_buf) >= 10 and anc_buf.prim_idx.shape[0] == len(anc_buf)
        print(f"[5/7 OK] Async {n_cores}-worker anchor roundtrip passed ({len(anc_buf)} transitions vs {anc_opp})")

        # 6. Watchdog CLI (verifies 0 deadlocks + 0 false-positive red flags on healthy migrated ckpt)
        wd_tape = tmp_dir / "probe_tape.npz"
        wd_md = tmp_dir / "watchdog.md"
        wd_js = tmp_dir / "watchdog.json"
        wd_sum = tmp_dir / "summary.json"
        wd_hist = tmp_dir / "history.json"
        wd_sum.write_text(json.dumps({"pure_26r_avg": 1715.0, "search_26r_avg": 1825.0, "pure_16r_40k": 1620.0}))
        wd_hist.write_text(
            json.dumps(
                [
                    {"tag": "gen7_b58", "pure_26r_avg": 1650.0},
                    {"tag": "gen7_b59", "pure_26r_avg": 1655.0},
                    {"tag": "gen7_b60", "pure_26r_avg": 1645.0},
                ]
            )
        )
        _run_cli(
            [
                "-m", "galcon.gen7_watchdog",
                "--ckpt", str(work_ckpt),
                "--tape", str(wd_tape),
                "--league-dir", str(league_dir),
                "--history-json", str(wd_hist),
                "--summary-json", str(wd_sum),
                "--arena-root", "/tmp/no_arena",
                "--run-ab-on-plateau",
                "--workers", str(n_cores),
                "--out-md", str(wd_md),
                "--out-json", str(wd_js),
            ]
        )
        rep = json.loads(wd_js.read_text(encoding="utf-8"))
        assert rep["freeze"]["tick0_deadlocks"] == 0, f"Tick-0 deadlock: {rep['freeze']}"
        assert not rep["red_flags"], f"Unexpected watchdog red flags: {rep['red_flags']}"
        assert rep["policy_value"]["n_states"] >= 16
        assert rep["pfsp"]["present"] and rep["pfsp"]["obsolete_pinned"] == 0
        print(
            f"[6/7 OK] Watchdog CLI passed (status={rep['status']}, bottleneck={rep['bottleneck']}, "
            f"val_mse={rep['policy_value']['val_mse']:.3f}, sign_acc={rep['policy_value']['val_sign_acc']*100:.1f}%, "
            f"p_hold_mid={rep['policy_value']['p_hold_mid']*100:.1f}%, mid_med={rep['policy_value']['hold_lp_mid_med']:.2f})"
        )

        # 7. Plateau A/B sweeper roundtrip
        ab_rows = run_live_ab_sweep(
            work_ckpt,
            arena_root=Path("/tmp/no_arena"),
            opp_spec="tactical",
            seeds=(40000,),
            workers=n_cores,
            variants=(
                ("baseline", {"hold_bias": 0.0, "margin_hold": True, "sel_threshold": 0.50, "redir_threshold": 0.50}),
                ("patient (+0.45 hold)", {"hold_bias": 0.45, "margin_hold": True, "sel_threshold": 0.50, "redir_threshold": 0.50}),
            ),
        )
        assert len(ab_rows) == 2 and all("delta_wr" in r for r in ab_rows)
        print(f"[7/7 OK] Plateau A/B sweeper {n_cores}-worker roundtrip passed")

        dt = time.perf_counter() - t0
        print(f"\nALL 7/7 PRE-FLIGHT CHECKS PASSED in {dt:.1f}s ({n_cores} CPU core(s))")
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Low-CPU end-to-end pre-flight smoke test for Colab Gen 7.5.")
    ap.add_argument("--cores", type=int, default=2, help="CPU cores to use (clamped to 1..8; default 2).")
    args = ap.parse_args(argv)
    return run_preflight(cores=args.cores)


if __name__ == "__main__":
    raise SystemExit(main())
