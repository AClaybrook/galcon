import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
CKPT = REPO / "checkpoints" / "galcon_gen8_pure.pt"


@pytest.mark.skipif(not CKPT.is_file(), reason="promoted Gen 8 checkpoint not present")
def test_per_side_checkpoint_and_summary_json(tmp_path):
    import h2h_gen8

    out = tmp_path / "s.json"
    rc = h2h_gen8.main([
        "--a", "pure", "--b", "pure:gate_threshold=0.5", "--ckpt-a", str(CKPT), "--ckpt-b", str(CKPT),
        "--board", "26", "--seeds", "1", "--seed-base", "7", "--workers", "1", "--summary-json", str(out),
    ])
    assert rc == 0
    s = json.loads(out.read_text())
    assert s["a"] == f"pure:ckpt={CKPT}"
    assert s["b"] == f"pure:gate_threshold=0.5,ckpt={CKPT}"
    assert s["all"]["n"] == 2 and s["boards"]["26"]["n"] == 2


def _load_champion_h2h():
    """Pull champion_h2h out of the Lean notebook's helper cell and bind its globals."""
    import ast
    import subprocess

    nb = json.loads((REPO / "notebooks" / "train_gen8_lean_colab.ipynb").read_text())
    src = next("".join(c["source"]) for c in nb["cells"] if "def champion_h2h(" in "".join(c["source"]))
    tree = ast.parse(src)
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "champion_h2h")
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "PROMO_H2H_MAX_GAMES" for t in n.targets))]

    def run(cmd, cwd=None):
        subprocess.run(cmd, shell=True, cwd=cwd or REPO, check=True)

    ns = {"Path": Path, "json": json, "sys": sys, "WORKERS": 1, "run": run}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "nb", "exec"), ns)
    return ns["champion_h2h"]


def test_promo_h2h_gate_defaults_off():
    gate = _load_champion_h2h()
    assert gate(CKPT, "t", {}) is None
    assert gate(CKPT, "t", {"promo_h2h_games": 0}) is None


def test_paired_confidence_interval_does_not_collapse():
    import h2h_gen8

    rows = [
        {"board": "26", "seed": seed, "score_a": 1.0, "timeout": False, "ticks": 10,
         "ms_a": 1.0, "ms_b": 1.0, "ms_a_max": 1.0, "ms_b_max": 1.0}
        for seed in range(12)
    ]
    s = h2h_gen8.summarize(rows)
    assert s["pairs"] == 12
    assert 0.5 < s["score_lo"] < s["score"] == 1.0
    assert s["elo_lo"] < s["elo"]


@pytest.mark.skipif(not CKPT.is_file(), reason="promoted Gen 8 checkpoint not present")
def test_promo_h2h_gate_runs(tmp_path, monkeypatch):
    gate = _load_champion_h2h()
    monkeypatch.chdir(REPO)
    (REPO / "outputs").mkdir(exist_ok=True)
    s = gate(CKPT, "pytest_gate", {"promo_h2h_games": 2, "promo_h2h_champion": str(CKPT), "promo_h2h_seed_base": 7}, 1)
    assert s is not None and s["n"] == 2 and 0.0 <= s["score"] <= 1.0
    assert gate(CKPT, "t", {"promo_h2h_champion": str(tmp_path / "missing.pt"), "promo_h2h_games": 2}) is None
    (REPO / "outputs" / "pytest_gate_promo_h2h.json").unlink(missing_ok=True)
