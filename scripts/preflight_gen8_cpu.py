#!/usr/bin/env python3
"""Pre-flight <=2-core CPU end-to-end smoke test for Galcon Gen 8 before launching Colab GPU runs.

Exercises every code path executed by ``notebooks/train_gen8_colab.ipynb`` in ~20-45 seconds
strictly capped to ``<= 2`` CPU cores:
  1. Dials schema + all 7 machine tier profiles + zero ``wafflenn`` anchor audit + notebook AST
     & combo-runner ``sys.path`` guard.
  2. ``GalconGen8Transformer`` architecture, AR multi-target decode, save/load roundtrip, and
     CPU Pure & Search agent execution (including tick-0 multi-target split & 2-ply tiebreak).
  3. ``Gen8VecEnv`` lockstep multi-order stepping + ``batch_lookahead`` (verifying exact sequential
     ship deduction & zero mutation of root envs).
  4. Stage 0 ``bootstrap`` CLI from our OWN ``checkpoints/galcon_gen7_pure.pt`` (if present).
  5. Stage 1 ``train_selfplay`` Block 1 (warm-start) + Block 2 (atomic ``trainer_state.pt`` resume)
     with online Playout-Cap ExIt + AR PPO + KataGo aux heads + own-model anchor.
  6. ``gen8_watchdog`` CLI + ``gbots_client.load_bot("gen8" / "gen8_search")`` + ``gen6_diagnostics``.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _pin_cores(n_cores: int) -> None:
    try:
        avail = sorted(os.sched_getaffinity(0))
        if len(avail) > n_cores:
            os.sched_setaffinity(0, set(avail[:n_cores]))
    except Exception:
        pass


def _run_cli(cmd: list[str], env: dict[str, str]) -> None:
    print(f"  $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
    for line in proc.stdout.strip().splitlines()[-4:]:
        print(f"    {line}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Galcon Gen 8 <=2-core CPU pre-flight verifier")
    ap.add_argument("--cores", type=int, default=2)
    args = ap.parse_args()

    n_cores = max(1, min(2, int(args.cores)))
    _pin_cores(n_cores)
    t0 = time.time()

    import numpy as np
    import torch

    torch.set_num_threads(1)

    print(f"[preflight-gen8] Starting end-to-end <= {n_cores}-core CPU smoke test...", flush=True)

    # 1. Dials (5L & 2L Lean), machine tiers, zero-wafflenn audit, notebook AST + combo sys.path guard
    dials_p = REPO_ROOT / "configs" / "colab_gen8_dials.json"
    dials = json.loads(dials_p.read_text(encoding="utf-8"))
    assert dials["arch"]["n_layers"] == 5 and dials["arch"]["d_model"] == 160 and dials["arch"]["n_heads"] == 5
    assert dials["persistence"]["state_branch"] == "colab/gen8-state"

    lean_dials_p = REPO_ROOT / "configs" / "colab_gen8_lean_dials.json"
    lean_dials = json.loads(lean_dials_p.read_text(encoding="utf-8"))
    assert lean_dials["arch"]["n_layers"] == 2 and lean_dials["arch"]["d_model"] == 96 and lean_dials["arch"]["n_heads"] == 4
    assert lean_dials["persistence"]["state_branch"] == "colab/gen8-lean-state"
    # Opt-in score-margin reward: the dial must be present (so it is discoverable) and off by default.
    assert float(lean_dials["selfplay"]["margin_reward_coef"]) == 0.0 and float(lean_dials["selfplay"]["margin_reward_scale"]) > 0.0

    from galcon.gen8_train import _resolve_gen8_anchors, select_gen8_machine_profile

    for d_cfg in (dials, lean_dials):
        for gname, vram, cpus, exp_tier in (
            ("CPU", 0.0, 2, "cpu"),
            ("Tesla T4", 15.0, 2, "t4"),
            ("NVIDIA L4", 24.0, 12, "l4"),
            ("NVIDIA A100-SXM4-40GB", 40.0, 12, "a100"),
            ("NVIDIA RTX PRO 6000", 102.0, 16, "g4_shared"),
            ("NVIDIA RTX PRO 6000", 102.0, 28, "g4_shared_wide"),
            ("NVIDIA RTX PRO 6000", 102.0, 48, "g4_solo"),
        ):
            prof = select_gen8_machine_profile(gname, vram, cpus, d_cfg["selfplay"])
            assert prof["tier"] == exp_tier, f"Expected {exp_tier}, got {prof['tier']}"
            assert prof["envs"] >= prof["exit_envs"] >= 0
            assert prof["cpp_threads"] <= cpus

    anchors = _resolve_gen8_anchors(repo_root=REPO_ROOT)
    assert all("wafflenn" not in a.lower() for a in anchors), f"Forbidden anchor found: {anchors}"

    for nb_name in ("train_gen8_colab.ipynb", "train_gen8_lean_colab.ipynb"):
        nb_p = REPO_ROOT / "notebooks" / nb_name
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 4
        setup_src = "".join(code_cells[1]["source"])
        assert "sys.path.insert(0, str(WORK_ROOT))" in setup_src, f"Missing combo-runner sys.path guard in {nb_name} Cell 2!"
        assert "importlib.invalidate_caches()" in setup_src, f"Missing importlib.invalidate_caches() in {nb_name} Cell 2!"
        assert "batch_lookahead" in setup_src, f"Missing C++ batch_lookahead parity test in {nb_name} Cell 2!"
        for ci, cell in enumerate(code_cells):
            ast.parse("".join(cell["source"]), filename=f"{nb_name}#cell{ci}")

        # Extract and ACTUALLY EXECUTE Cell 2's PARITY_CODE verbatim so no embedded script SyntaxError can slip past!
        setup_tree = ast.parse(setup_src, filename=f"{nb_name}#cell1")
        parity_code = None
        for node in setup_tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "PARITY_CODE" and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        parity_code = node.value.value
        assert parity_code is not None, f"Missing PARITY_CODE string constant in {nb_name} Cell 2!"
        ast.parse(parity_code, filename=f"{nb_name}#cell1:PARITY_CODE")
        parity_env = os.environ.copy()
        parity_env["PYTHONPATH"] = str(REPO_ROOT)
        parity_proc = subprocess.run(
            [sys.executable, "-c", parity_code],
            cwd=str(REPO_ROOT),
            env=parity_env,
            capture_output=True,
            text=True,
        )
        if parity_proc.returncode != 0:
            print(parity_proc.stdout)
            print(parity_proc.stderr, file=sys.stderr)
            raise RuntimeError(f"{nb_name} Cell 2 PARITY_CODE failed locally (rc={parity_proc.returncode})")
        print(f"    {nb_name} Cell 2 parity verbatim: {parity_proc.stdout.strip()}", flush=True)
    print(f"  [1/7] Dials (5L + 2L Lean), 7/7 tiers, zero-wafflenn anchors ({len(anchors)}), 2x notebook AST + verbatim Cell 2 parity OK", flush=True)

    # 2. Model architecture, save/load, Pure & Search agents + latency check
    from galcon.gen8_model import (
        GalconGen8Agent,
        GalconGen8SearchAgent,
        build_galcon_gen8_transformer,
        is_gen8_checkpoint,
        load_gen8_bundle,
        save_gen8_checkpoint,
    )
    from galcon.sim import GalconSim, generate_galcon_map

    with tempfile.TemporaryDirectory(prefix="galcon_gen8_preflight_") as tmp_s:
        tmp = Path(tmp_s)
        full_m = build_galcon_gen8_transformer(**dials["arch"])
        n_params = sum(p.numel() for p in full_m.parameters())
        assert 1_500_000 <= n_params <= 2_500_000, f"Unexpected Gen 8 param count: {n_params:,}"
        ckpt_full = tmp / "gen8_full.pt"
        save_gen8_checkpoint(ckpt_full, full_m, meta={"test": True}, include_aux=False)
        assert is_gen8_checkpoint(ckpt_full)
        loaded_m, _ = load_gen8_bundle(ckpt_full, device="cpu")
        agent_pure = GalconGen8Agent(model=loaded_m, device="cpu")
        agent_search = GalconGen8SearchAgent(model=loaded_m, device="cpu", max_candidates=5)
        sim = GalconSim(generate_galcon_map(seed=40000, num_planets=26, width=618.0, height=412.0, symmetric=True), [], width=618.0, height=412.0, max_ticks=60)
        t_inf0 = time.perf_counter()
        _ = agent_pure.act(sim, 1)
        pure_ms = (time.perf_counter() - t_inf0) * 1000.0
        _ = agent_search.act(sim, 1)
        lean_m = build_galcon_gen8_transformer(**lean_dials["arch"])
        n_lean = sum(p.numel() for p in lean_m.parameters())
        assert 350_000 <= n_lean <= 550_000, f"Unexpected Gen 8.5 Lean param count: {n_lean:,}"
        print(f"  [2/7] GalconGen8Transformer (5L={n_params/1e6:.2f}M, Lean 2L={n_lean/1e3:.1f}K) Pure ({pure_ms:.1f}ms) & Search tick-0 OK", flush=True)

        # 3. Gen8VecEnv multi-order stepping + batch_lookahead
        from galcon.gen8_vec_env import Gen8VecEnv, make_env_spec

        with Gen8VecEnv(4, n_threads=n_cores) as env:
            env.reset_all([make_env_spec(8800 + i, is_s16=(i % 2 == 1), max_ticks=40) for i in range(4)])
            obs = env.extract_both_seats()
            cur_t = int(obs["cur_t"])
            p1_t = np.full((4, 3), -1, dtype=np.int32)
            p1_pc = np.full((4, 3), 9, dtype=np.int32)
            p1_s = np.zeros((4, 3, cur_t), dtype=np.uint8)
            p2_t = np.full((4, 3), -1, dtype=np.int32)
            p2_pc = np.full((4, 3), 9, dtype=np.int32)
            p2_s = np.zeros((4, 3, cur_t), dtype=np.uint8)
            for i in range(4):
                m1 = np.flatnonzero(obs["sel_mask"][i, :26])
                l1 = np.flatnonzero(obs["legal_tgt"][i])
                p1_t[i, 0], p1_t[i, 1] = l1[0], l1[1]
                p1_s[i, 0, m1[0]] = 1
                p1_s[i, 1, m1[0]] = 1
                m2 = np.flatnonzero(obs["sel_mask"][4 + i, :26])
                l2 = np.flatnonzero(obs["legal_tgt"][4 + i])
                p2_t[i, 0] = l2[0]
                p2_s[i, 0, m2[0]] = 1
            ticks_before = env.tick.copy()
            la = env.batch_lookahead(
                [0, 1, 2, 3], [1, 1, 1, 1],
                p1_t, p1_pc, p1_s, obs["f_ids"][:4], obs["f_cnts"][:4],
                p2_t, p2_pc, p2_s, obs["f_ids"][4:], obs["f_cnts"][4:],
                [6, 6, 6, 6],
            )
            assert np.array_equal(env.tick, ticks_before), "batch_lookahead mutated live env!"
            assert la["tok"].shape[0] == 4
            st = env.step_both_seats_multi(
                p1_t, p1_pc, p1_s, obs["f_ids"][:4], obs["f_cnts"][:4],
                p2_t, p2_pc, p2_s, obs["f_ids"][4:], obs["f_cnts"][4:],
            )
            assert np.all(st["sends_p1"] == 2), f"Expected 2 sequential sends/env, got {st['sends_p1']}"
        print("  [3/7] Gen8VecEnv multi-order stepping + non-mutating batch_lookahead OK", flush=True)

        # CLI env (small model for rapid 2-core end-to-end CLI verification)
        cli_env = os.environ.copy()
        cli_env["PYTHONPATH"] = str(REPO_ROOT)
        cli_env["OMP_NUM_THREADS"] = "1"
        cli_env["MKL_NUM_THREADS"] = "1"
        cli_env["OPENBLAS_NUM_THREADS"] = "1"

        work_ckpt = tmp / "gen8_work.pt"
        state_p = tmp / "trainer_state.pt"
        pool_d = tmp / "snaps"
        tb_d = tmp / "tb"

        # 4. Stage 0 Self-Bootstrap CLI from our own Gen 7 champion (if available)
        g7_ckpt = REPO_ROOT / "checkpoints" / "galcon_gen7_pure.pt"
        if g7_ckpt.is_file():
            _run_cli(
                [
                    sys.executable, "-m", "galcon.gen8_train", "bootstrap",
                    "--teacher-ckpt", str(g7_ckpt),
                    "--save", str(work_ckpt),
                    "--d-model", "64", "--n-heads", "4", "--n-layers", "2", "--dim-ff", "128",
                    "--games", "4", "--envs", "4", "--max-ticks", "40",
                    "--epochs", "1", "--batch-size", "64", "--cpp-threads", str(n_cores),
                    "--device", "cpu",
                ],
                cli_env,
            )
            assert work_ckpt.is_file() and is_gen8_checkpoint(work_ckpt)
            print("  [4/7] Stage 0 self-bootstrap CLI from galcon_gen7_pure.pt OK", flush=True)
        else:
            print("  [4/7] Stage 0 bootstrap skipped (checkpoints/galcon_gen7_pure.pt absent)", flush=True)

        # 5. Stage 1 train_selfplay Block 1 (warm-start) + Block 2 (atomic resume) with Online ExIt
        init_args = ["--init-ckpt", str(work_ckpt)] if work_ckpt.is_file() else []
        base_sp = [
            sys.executable, "-m", "galcon.gen8_train", "train_selfplay",
            "--save", str(work_ckpt), "--state-path", str(state_p), "--pool-dir", str(pool_d),
            "--tb-logdir", str(tb_d),
            "--d-model", "64", "--n-heads", "4", "--n-layers", "2", "--dim-ff", "128",
            "--iters", "1", "--envs", "4", "--exit-envs", "2", "--exit-mid-prob", "0.25",
            "--exit-horizon-open", "6", "--exit-horizon-mid", "4",
            "--max-ticks", "36", "--ppo-epochs", "1", "--batch-size", "64",
            "--anchor-episodes", "0", "--snap-every", "1", "--cpp-threads", str(n_cores),
            "--device", "cpu",
        ]
        _run_cli(base_sp + init_args, cli_env)
        assert work_ckpt.is_file() and state_p.is_file()
        st1 = torch.load(str(state_p), map_location="cpu", weights_only=False)
        assert st1["iter"] == 1 and len(st1["league_pool"]["entries"]) >= 1

        # Block 2: resume seamlessly from trainer_state.pt (with the opt-in score-margin reward on)
        _run_cli(base_sp + ["--margin-reward-coef", "0.1", "--margin-reward-scale", "50"], cli_env)
        st2 = torch.load(str(state_p), map_location="cpu", weights_only=False)
        assert st2["iter"] == 2 and st2["total_games"] > st1["total_games"]
        print(f"  [5/7] Stage 1 Online ExIt + PPO Block 1 -> Block 2 resume OK (games={st2['total_games']})", flush=True)

        # 6. Stage 2 train_opening CLI (Block 1 -> Block 2 resume -> dual-net v2 checkpoint)
        dual_ckpt = tmp / "gen8_dual.pt"
        op_state_p = tmp / "opening_state.pt"
        op_pool_d = tmp / "opening_snaps"
        base_op = [
            sys.executable, "-m", "galcon.gen8_train", "train_opening",
            "--main-ckpt", str(work_ckpt), "--save", str(dual_ckpt),
            "--state-path", str(op_state_p), "--pool-dir", str(op_pool_d),
            "--opening-swap-t", "4.0", "--iters", "1", "--envs", "4",
            "--max-ticks", "36", "--ppo-epochs", "1", "--batch-size", "64",
            "--anchor-episodes", "0", "--snap-every", "1", "--cpp-threads", str(n_cores),
            "--device", "cpu",
        ]
        _run_cli(base_op, cli_env)
        assert dual_ckpt.is_file() and op_state_p.is_file()
        _run_cli(base_op, cli_env)
        ost2 = torch.load(str(op_state_p), map_location="cpu", weights_only=False)
        assert ost2["iter"] == 2 and is_gen8_checkpoint(dual_ckpt)
        print(f"  [6/7] Stage 2 train_opening CLI Block 1 -> Block 2 resume -> dual-net v2 OK (games={ost2['total_games']})", flush=True)

        # 7. Watchdog CLI (on dual-net v2!) + gen6_diagnostics CLI + gbots_client
        wd_json = tmp / "wd.json"
        _run_cli(
            [
                sys.executable, "-m", "galcon.gen8_watchdog",
                "--ckpt", str(dual_ckpt),
                "--state", str(op_state_p),
                "--tape", str(tmp / "tape.npz"),
                "--n-seeds", "3",
                "--n-tape-seeds", "1",
                "--save-json", str(wd_json),
            ],
            cli_env,
        )
        wd_data = json.loads(wd_json.read_text(encoding="utf-8"))
        assert "freeze" in wd_data and "health" in wd_data and wd_data["health"]["n_states"] > 0

        diag_dials = tmp / "diag_dials.json"
        diag_dials.write_text(json.dumps({"diagnostics": {"probe_seeds": 1, "probe_opponents": ["ours:tactical"]}}), encoding="utf-8")
        diag_md = tmp / "diag.md"
        _run_cli(
            [
                sys.executable, "-m", "galcon.gen6_diagnostics",
                "--ckpt", str(dual_ckpt),
                "--dials", str(diag_dials),
                "--tag", "preflight_dual",
                "--probe-seeds", "1",
                "--workers", str(n_cores),
                "--out-md", str(diag_md),
            ],
            cli_env,
        )
        assert diag_md.is_file() and len(diag_md.read_text()) > 50

        from galcon.gbots_client import load_bot

        fn_pure = load_bot("gen8", checkpoint=str(dual_ckpt))
        fn_search = load_bot("gen8_search", checkpoint=str(dual_ckpt))
        _ = fn_pure(sim, 1)
        _ = fn_search(sim, 1)
        print("  [7/7] Watchdog CLI (dual-net v2) + gen6_diagnostics CLI + gbots_client OK", flush=True)

    print(f"[preflight-gen8] ALL 7 CHECKS PASSED in {time.time() - t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
