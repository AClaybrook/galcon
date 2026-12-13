import json
import re
import sys
from pathlib import Path

import pytest

from galcon.replay_viewer import make_game_record, planet_table, render_replay_html, snapshot_frame
from galcon.sim import GalconSim, SendOrder

REPO = Path(__file__).resolve().parent.parent
CKPT = REPO / "checkpoints" / "galcon_gen8_pure.pt"


def _short_game(ticks: int = 6):
    sim = GalconSim.create(seed=3, num_planets=8, width=400, height=300, max_ticks=ticks, symmetric=True)
    sim.planets[1].ships = 49.96  # fractional ships must be floored, not rounded up
    planets, frames = planet_table(sim), [snapshot_frame(sim)]
    while not sim.done:
        orders = {1: [SendOrder(1, 3, 50)], 2: []} if sim.tick == 0 else {}
        sim.step(orders)
        frames.append(snapshot_frame(sim))
    return sim, planets, frames


def test_frames_carry_floored_ships_and_per_ship_units():
    sim, planets, frames = _short_game()
    assert [p["id"] for p in planets] == sorted(sim.planets)
    assert frames[0]["p"][[p["id"] for p in planets].index(1)][1] == 49
    fleets = frames[1]["f"]
    assert fleets, "the tick-0 send should be in flight"
    fid, owner, ships, target, units = fleets[0]
    assert owner == 1 and target == 3 and isinstance(ships, int) and ships == 25
    assert len(units) % 3 == 0 and len(units) // 3 > 1, "each ship is recorded as x, y, heading"
    assert all(-180 <= units[j] <= 180 for j in range(2, len(units), 3))


def test_render_inlines_games_and_escapes_text():
    sim, planets, frames = _short_game()
    rec = make_game_record(sim, planets, frames, players=["ours</script>", "theirs"], focus=1, seed=3, board="t")
    html = render_replay_html([rec], title="A <b> & C", subtitle="x")
    assert html.startswith("<!DOCTYPE html>")
    assert "<title>A &lt;b&gt; &amp; C</title>" in html
    m = re.search(r'<script id="replay-data" type="application/json">(.*?)</script>', html, re.S)
    assert m, "game data must be inlined so the file opens from disk"
    games = json.loads(m.group(1).replace("<\\/", "</"))
    assert games[0]["players"][0] == "ours</script>" and games[0]["winner"] == sim.winner()
    assert len(games[0]["frames"]) == sim.tick + 1
    assert "Math.floor(ships)" in html and "Math.round(ships)" not in html


@pytest.mark.skipif(not CKPT.is_file(), reason="promoted Gen 8 checkpoint not present")
def test_record_script_local_sim(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    import record_replays_gen8

    out, js = tmp_path / "r.html", tmp_path / "r.json"
    rc = record_replays_gen8.main(["--bot", "gen8", "--opponent", "gen8", "--sim", "local", "--arena", "standard16",
                                   "--seeds", "7", "--seats", "2", "--out", str(out), "--json", str(js)])
    assert rc == 0 and out.is_file()
    (g,) = json.loads(js.read_text())
    assert g["focus"] == 2 and g["players"] == ["gen8 #2", "gen8"] and len(g["frames"]) == g["ticks"] + 1
