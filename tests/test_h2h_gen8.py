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
