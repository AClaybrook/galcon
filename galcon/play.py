"""Zero-dependency local browser UI for playing Galcon in real time against any built-in bot.

Runs the exact Galcon 2 20 Hz C++ multi-ship swarm physics engine (``galcon/sim_core.cpp``,
with bit-exact Python fallback when ``g++`` is unavailable) and streams all 5 physics
sub-frames per decision tick to a smooth 60 FPS HTML5 Canvas UI.

Usage:
    python3 -m galcon.play --bot easy
    python3 -m galcon.play --bot random --arena compact6 --port 8765
    python3 -m galcon.play --bot w31_search --arena standard18
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple

from galcon.fast_sim_cpp import HAS_FAST_SIM_CPP, step_physics_cpp
from galcon.gbots_client import BOT_ALIASES, list_bots, load_bot
from galcon.sim import GalconSim, Order, RedirOrder, SendOrder

ARENA_PRESETS: Dict[str, Dict[str, Any]] = {
    "compact6": {"num_planets": 6, "width": 220.0, "height": 220.0, "symmetric": False, "max_ticks": 160},
    "standard16": {"num_planets": 16, "width": 480.0, "height": 320.0, "symmetric": True, "max_ticks": 240},
    "standard18": {"num_planets": 18, "width": 400.0, "height": 240.0, "symmetric": True, "max_ticks": 260},
    "standard26": {"num_planets": 26, "width": 618.0, "height": 412.0, "symmetric": True, "max_ticks": 240},
    "large24": {"num_planets": 24, "width": 560.0, "height": 340.0, "symmetric": False, "max_ticks": 320},
}


class _GalconHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer configured for fast restarts and clean keep-alive shutdown."""

    allow_reuse_address = True
    daemon_threads = True


class PlaySession:
    """Thread-safe human (player 1) vs. bot (player 2) Galcon match controller."""

    def __init__(self, bot_name: str = "easy", arena: str = "standard18", seed: Optional[int] = None) -> None:
        self._lock = threading.Lock()
        self._bot_lock = threading.Lock()
        self._bot_cache: Dict[str, Callable[[GalconSim, int], List[Order]]] = {}
        self.bot_name = bot_name
        self.arena = arena
        self.seed = 0
        self.game_id = 0
        self.sim: GalconSim
        self._pending_human: List[Order] = []
        self._redir_ttl: Dict[int, int] = {}
        self.history: List[List[float]] = []
        self.last_bot_ms: float = 0.0
        self.new_game(bot_name=bot_name, arena=arena, seed=seed)

    def _get_bot(self, name: str) -> Callable[[GalconSim, int], List[Order]]:
        with self._bot_lock:
            if name not in self._bot_cache:
                self._bot_cache[name] = load_bot(name)
            return self._bot_cache[name]

    def new_game(
        self,
        *,
        bot_name: Optional[str] = None,
        arena: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        target_bot = bot_name if bot_name else self.bot_name
        target_arena = arena if arena else self.arena
        if target_bot not in BOT_ALIASES:
            raise ValueError(f"Unknown bot alias {target_bot!r}")
        if target_arena not in ARENA_PRESETS:
            raise ValueError(f"Unknown arena {target_arena!r}")

        # Load the bot BEFORE mutating active match state so any load error (e.g. missing
        # PyTorch/checkpoint) never corrupts the running match.
        self._get_bot(target_bot)

        ap = ARENA_PRESETS[target_arena]
        new_seed = int(seed) if seed is not None else random.randint(1, 999_999)
        new_sim = GalconSim.create(
            seed=new_seed,
            num_planets=int(ap["num_planets"]),
            width=float(ap["width"]),
            height=float(ap["height"]),
            symmetric=bool(ap["symmetric"]),
            max_ticks=int(ap["max_ticks"]),
        )

        with self._lock:
            self.bot_name = target_bot
            self.arena = target_arena
            self.seed = new_seed
            self.game_id += 1
            self.sim = new_sim
            self._pending_human = []
            self._redir_ttl = {}
            self.last_bot_ms = 0.0
            self.history = [[round(new_sim.total_ships(1), 1), round(new_sim.total_ships(2), 1)]]
            sf0 = self._capture_subframe_locked([])
            return self._snapshot_locked(subframes=[sf0])

    def queue_send(self, src_ids: List[int], dst_id: int, percent: int) -> int:
        pct = max(1, min(100, int(percent)))
        added = 0
        with self._lock:
            if self.sim.done:
                return 0
            if int(dst_id) not in self.sim.planets:
                return 0
            seen: set[int] = set()
            for sid in src_ids:
                sid_i = int(sid)
                if sid_i in seen or sid_i == int(dst_id):
                    continue
                seen.add(sid_i)
                p = self.sim.planets.get(sid_i)
                if p is not None and p.owner == 1:
                    self._pending_human.append(SendOrder(sid_i, int(dst_id), pct))
                    added += 1
        return added

    def queue_redir(self, fleet_ids: List[int], dst_id: int) -> int:
        added = 0
        with self._lock:
            if self.sim.done or int(dst_id) not in self.sim.planets:
                return 0
            seen: set[int] = set()
            for fid in fleet_ids:
                fid_i = int(fid)
                if fid_i in seen:
                    continue
                seen.add(fid_i)
                fl = self.sim.fleets.get(fid_i)
                if fl is not None and fl.owner == 1 and fl.target != int(dst_id):
                    self._pending_human.append(RedirOrder(fid_i, int(dst_id)))
                    added += 1
        return added

    def _capture_subframe_locked(self, events: List[List[Any]]) -> Dict[str, Any]:
        s = self.sim
        planets_dyn = [
            [p.id, p.owner, round(p.ships, 1)]
            for p in sorted(s.planets.values(), key=lambda p: p.id)
        ]
        fleets_dyn: List[List[Any]] = []
        for fl in sorted(s.fleets.values(), key=lambda f: f.id):
            units_flat: List[float] = []
            u_list = fl.units
            h_list = fl.unit_headings
            if u_list:
                n_u = len(u_list)
                dst_p = s.planets.get(fl.target)
                for i in range(n_u):
                    ux, uy = u_list[i][0], u_list[i][1]
                    if h_list is not None and i < len(h_list):
                        ang = math.atan2(h_list[i][1], h_list[i][0])
                    elif dst_p is not None:
                        ang = math.atan2(dst_p.y - uy, dst_p.x - ux)
                    else:
                        ang = 0.0
                    units_flat.extend((round(ux, 1), round(uy, 1), round(ang, 2)))
            else:
                dst_p = s.planets.get(fl.target)
                ang = math.atan2(dst_p.y - fl.y, dst_p.x - fl.x) if dst_p is not None else 0.0
                units_flat.extend((round(fl.x, 1), round(fl.y, 1), round(ang, 2)))
            fleets_dyn.append(
                [
                    fl.id,
                    fl.owner,
                    round(fl.ships, 1),
                    fl.target,
                    fl.source,
                    round(fl.x, 1),
                    round(fl.y, 1),
                    1 if self._redir_ttl.get(fl.id, 0) > 0 else 0,
                    units_flat,
                ]
            )
        return {"p": planets_dyn, "f": fleets_dyn, "ev": events}

    def step(self) -> Dict[str, Any]:
        with self._lock:
            s = self.sim
            if s.done:
                return self._snapshot_locked(subframes=[])

            human_orders = self._pending_human
            self._pending_human = []
            bot_name = self.bot_name
            bot_fn = self._get_bot(bot_name)

            t0 = time.perf_counter()
            bot_orders = bot_fn(s, 2)
            self.last_bot_ms = (time.perf_counter() - t0) * 1000.0

            for fid in list(self._redir_ttl.keys()):
                self._redir_ttl[fid] -= 1
                if self._redir_ttl[fid] <= 0 or fid not in s.fleets:
                    del self._redir_ttl[fid]

            prev_next_fid = s.next_fleet_id
            prev_f_tgt = {fid: fl.target for fid, fl in s.fleets.items()}
            prev_p_owner = {pid: p.owner for pid, p in s.planets.items()}
            prev_fl_info: Dict[int, Tuple[int, int, int]] = {
                fid: (fl.owner, fl.target, fl.num_units) for fid, fl in s.fleets.items()
            }

            # Advance exact 20 Hz C++ (or Python) physics one substep at a time so the UI
            # gets all 5 real sub-frames per decision tick with bit-exact GalconSim parity.
            orig_dt = s.tick_dt
            orig_sub = max(1, int(s.physics_substeps))
            orig_tick = s.tick
            sub_dt = orig_dt / float(orig_sub)
            subframes: List[Dict[str, Any]] = []

            try:
                s.tick_dt = sub_dt
                s.physics_substeps = 1
                for sub_idx in range(orig_sub):
                    ev: List[List[Any]] = []
                    if sub_idx == 0:
                        s.step({1: human_orders, 2: bot_orders})
                        # Track launch & redirect events created on this tick
                        seen_launch: set[Tuple[int, int, int]] = set()
                        for fid, fl in s.fleets.items():
                            if fid >= prev_next_fid:
                                key = (fl.source, fl.owner, fl.target)
                                if key not in seen_launch:
                                    seen_launch.add(key)
                                    ev.append(["launch", fl.source, fl.owner, fl.target])
                            elif fid in prev_f_tgt and fl.target != prev_f_tgt[fid]:
                                self._redir_ttl[fid] = 6
                                ev.append(["redir", fid, fl.owner, round(fl.x, 1), round(fl.y, 1), fl.target])
                        # Also register newly launched fleets into prev_fl_info so landings on later substeps register
                        for fid, fl in s.fleets.items():
                            if fid >= prev_next_fid and fid not in prev_fl_info:
                                prev_fl_info[fid] = (fl.owner, fl.target, fl.num_units)
                    else:
                        if s.use_cpp and HAS_FAST_SIM_CPP:
                            step_physics_cpp(s)
                        else:
                            s._step_physics_python()

                    # Detect unit arrivals, combat hits, reinforcements & planet captures on this substep
                    landed_on: Dict[int, set[int]] = {}
                    for fid, (f_own, f_tgt, f_cnt) in prev_fl_info.items():
                        cur_fl = s.fleets.get(fid)
                        if cur_fl is None or cur_fl.num_units < f_cnt:
                            landed_on.setdefault(f_tgt, set()).add(f_own)

                    for pid, p in s.planets.items():
                        old_own = prev_p_owner.get(pid, p.owner)
                        if p.owner != old_own:
                            ev.append(["capture", pid, p.owner])
                        elif pid in landed_on:
                            attackers = [o for o in landed_on[pid] if o != p.owner]
                            if attackers:
                                ev.append(["hit", pid, attackers[0]])
                            else:
                                ev.append(["reinforce", pid, p.owner])

                    prev_p_owner = {pid: p.owner for pid, p in s.planets.items()}
                    prev_fl_info = {fid: (fl.owner, fl.target, fl.num_units) for fid, fl in s.fleets.items()}
                    subframes.append(self._capture_subframe_locked(ev))
            finally:
                s.tick_dt = orig_dt
                s.physics_substeps = orig_sub
                s.tick = orig_tick + 1
                s.done = False
                s._winner = 0
                s._check_terminal()

            self.history.append([round(s.total_ships(1), 1), round(s.total_ships(2), 1)])
            return self._snapshot_locked(subframes=subframes)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return self._snapshot_locked(subframes=[self._capture_subframe_locked([])])

    def _snapshot_locked(self, subframes: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        s = self.sim
        planets = [
            {
                "id": p.id,
                "owner": p.owner,
                "ships": round(p.ships, 1),
                "x": round(p.x, 2),
                "y": round(p.y, 2),
                "prod": round(p.production, 1),
                "r": round(p.radius, 2),
            }
            for p in sorted(s.planets.values(), key=lambda p: p.id)
        ]
        fleets = []
        for fl in sorted(s.fleets.values(), key=lambda f: f.id):
            u_out: List[List[float]] = []
            if fl.units:
                h_list = fl.unit_headings
                dst_p = s.planets.get(fl.target)
                for i, u in enumerate(fl.units):
                    if h_list is not None and i < len(h_list):
                        ang = math.atan2(h_list[i][1], h_list[i][0])
                    elif dst_p is not None:
                        ang = math.atan2(dst_p.y - u[1], dst_p.x - u[0])
                    else:
                        ang = 0.0
                    u_out.append([round(u[0], 1), round(u[1], 1), round(ang, 2)])
            fleets.append(
                {
                    "id": fl.id,
                    "owner": fl.owner,
                    "ships": round(fl.ships, 1),
                    "x": round(fl.x, 2),
                    "y": round(fl.y, 2),
                    "src": fl.source,
                    "dst": fl.target,
                    "redir": 1 if self._redir_ttl.get(fl.id, 0) > 0 else 0,
                    "units": u_out,
                }
            )
        return {
            "game_id": self.game_id,
            "engine": "C++ 20Hz" if (s.use_cpp and HAS_FAST_SIM_CPP) else "Python 20Hz",
            "bot": self.bot_name,
            "arena": self.arena,
            "seed": self.seed,
            "tick": s.tick,
            "max_ticks": s.max_ticks,
            "width": s.width,
            "height": s.height,
            "done": s.done,
            "winner": s.winner() if s.done else 0,
            "bot_ms": round(self.last_bot_ms, 1),
            "p1_ships": round(s.total_ships(1), 1),
            "p2_ships": round(s.total_ships(2), 1),
            "p1_prod": round(s.total_production(1), 0),
            "p2_prod": round(s.total_production(2), 0),
            "p1_planets": sum(1 for p in s.planets.values() if p.owner == 1),
            "p2_planets": sum(1 for p in s.planets.values() if p.owner == 2),
            "planets": planets,
            "fleets": fleets,
            "subframes": subframes if subframes is not None else [],
            "history": self.history[-260:],
            "bots": list_bots(),
        }


_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Galcon AI — Real-Time Swarm Physics Arena</title>
<style>
  :root {
    --bg: #070c17; --card: #0f172a; --card2: #111c33; --border: #1e293b;
    --text: #f1f5f9; --muted: #94a3b8;
    --p1: #38bdf8; --p2: #fb7185; --neu: #64748b; --ok: #34d399; --warn: #fbbf24; --redir: #c084fc;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.4;
  }
  .wrap { max-width: 1220px; margin: 0 auto; padding: 14px 16px 28px; }
  header {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
    padding-bottom: 12px; border-bottom: 1px solid var(--border); margin-bottom: 14px;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .title { font-size: 18px; font-weight: 700; letter-spacing: -0.02em; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px; border-radius: 999px;
    font-size: 11px; font-weight: 600; background: var(--card); border: 1px solid var(--border); color: var(--muted);
  }
  .pill .dot { width: 7px; height: 7px; border-radius: 999px; background: var(--ok); }
  .pill.paused .dot { background: var(--warn); }
  .pill.err .dot { background: var(--p2); }
  .pill.loading .dot { background: var(--p1); animation: pulse 0.9s infinite alternate; }
  @keyframes pulse { from { opacity: 0.35; } to { opacity: 1; } }

  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .between { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; }
  select, button, input[type=range] { font: inherit; font-size: 12px; }
  select, button {
    padding: 6px 10px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--card); color: var(--text); cursor: pointer; font-weight: 600;
  }
  select:hover, button:hover { border-color: #334155; }
  button.primary { background: #0284c7; border-color: #0284c7; color: #fff; }
  button.primary:hover { background: #0369a1; }
  button.active { border-color: var(--p1); color: var(--p1); background: rgba(56,189,248,0.12); }
  .pct-group { display: inline-flex; gap: 3px; padding: 2px; background: var(--bg); border: 1px solid var(--border); border-radius: 8px; }
  .pct-btn { border: none; background: transparent; color: var(--muted); padding: 4px 7px; border-radius: 6px; font-size: 11.5px; }
  .pct-btn.active { background: #0284c7; color: #fff; }

  .layout { display: grid; grid-template-columns: minmax(0, 1.95fr) minmax(275px, 0.9fr); gap: 14px; align-items: start; }
  @media (max-width: 920px) { .layout { grid-template-columns: 1fr; } }

  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px; }
  .stack { display: flex; flex-direction: column; gap: 12px; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; }

  .legend-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding: 7px 10px; border-radius: 8px; background: var(--bg);
    border: 1px solid var(--border); font-size: 11.5px; margin-bottom: 10px;
  }
  .chip { display: inline-flex; align-items: center; gap: 5px; color: var(--muted); }
  .swatch { width: 9px; height: 9px; border-radius: 999px; display: inline-block; }

  .stage {
    position: relative; width: 100%; aspect-ratio: 16 / 10; min-height: 360px;
    border-radius: 10px; overflow: hidden; border: 1px solid var(--border); background: #040711;
    user-select: none; -webkit-user-select: none;
  }
  canvas#cv { width: 100%; height: 100%; display: block; cursor: crosshair; touch-action: none; }

  .float-pill {
    display: none; position: absolute; top: 10px; left: 50%; transform: translateX(-50%);
    padding: 5px 14px; border-radius: 999px; font-size: 12px; font-weight: 700;
    background: rgba(15, 23, 42, 0.88); color: var(--warn); border: 1px solid rgba(251,191,36,0.45);
    pointer-events: none; letter-spacing: 0.02em;
  }
  .float-pill.show { display: block; }

  .banner {
    position: absolute; inset: 0; display: none; align-items: center; justify-content: center;
    background: rgba(4, 7, 17, 0.72); backdrop-filter: blur(3px);
    flex-direction: column; gap: 10px; text-align: center; padding: 20px;
  }
  .banner.show { display: flex; }
  .banner h2 { margin: 0; font-size: 30px; letter-spacing: -0.02em; }
  .banner p { margin: 0; font-size: 13px; color: var(--muted); }

  .coach {
    margin-top: 9px; padding: 8px 11px; border-radius: 8px;
    background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.24);
    font-size: 12.5px; color: #e2e8f0; display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }
  .coach strong { color: var(--p1); }
  .toast {
    display: none; margin-top: 8px; padding: 8px 11px; border-radius: 8px; font-size: 12px;
    background: rgba(251, 113, 133, 0.14); border: 1px solid rgba(251, 113, 133, 0.45); color: #fecdd3;
  }
  .toast.show { display: block; }

  .controls {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
    margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border);
  }
  input[type=range] { accent-color: var(--p1); cursor: pointer; width: 92px; }

  .p-card {
    padding: 10px 11px; border-radius: 9px; background: var(--bg); border: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 6px; font-size: 12.5px;
  }
  .bar-bg { width: 100%; height: 6px; border-radius: 999px; background: #1e293b; overflow: hidden; }
  .bar-fg { height: 100%; border-radius: 999px; transition: width 0.12s linear; }
  canvas#spark { width: 100%; height: 112px; display: block; border-radius: 8px; background: var(--bg); border: 1px solid var(--border); }

  .card h3 { margin: 0 0 8px; font-size: 13.5px; font-weight: 700; }
  ul.guide { margin: 0; padding-left: 17px; font-size: 12px; color: var(--muted); }
  ul.guide li { margin: 5px 0; }
  ul.guide strong { color: var(--text); }
  kbd {
    background: #1e293b; border: 1px solid #334155; border-radius: 4px; padding: 1px 5px;
    font-family: ui-monospace, monospace; font-size: 11px; color: var(--text);
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="title">Galcon AI &middot; Real-Time Arena</div>
      <span id="statusPill" class="pill"><span class="dot"></span><span id="statusTxt">Connecting&hellip;</span></span>
      <span id="engPill" class="pill mono">20Hz Swarm</span>
    </div>
    <div class="row">
      <label style="font-size:12px;color:var(--muted)">Bot
        <select id="botSel" style="max-width:290px"></select>
      </label>
      <label style="font-size:12px;color:var(--muted)">Map
        <select id="arenaSel">
          <option value="compact6">Compact (6 planets)</option>
          <option value="standard16">Standard G2 (16p · 480×320)</option>
          <option value="standard18" selected>Standard (18p · 400×240)</option>
          <option value="standard26">Standard G2 (26p · 618×412)</option>
          <option value="large24">Large (24 planets)</option>
        </select>
      </label>
      <button id="newBtn" class="primary">New Match</button>
    </div>
  </header>

  <div class="layout">
    <div class="card">
      <div class="legend-bar">
        <div class="row" style="gap:12px">
          <span class="chip"><span class="swatch" style="background:var(--p1)"></span><strong style="color:var(--p1)">Blue</strong> You</span>
          <span class="chip"><span class="swatch" style="background:var(--p2)"></span><strong style="color:var(--p2)" id="botLegend">Red</strong> Bot</span>
          <span class="chip"><span class="swatch" style="background:var(--neu)"></span>Gray Neutral</span>
          <span class="chip"><span class="swatch" style="background:var(--redir)"></span>Redirected</span>
        </div>
        <span id="midStats" class="mono" style="color:var(--muted)">Tick 0 / 260</span>
      </div>

      <div class="stage">
        <canvas id="cv"></canvas>
        <div id="pausePill" class="float-pill">PAUSED &mdash; Press Space to Resume</div>
        <div id="banner" class="banner">
          <h2 id="bannerTxt">Victory!</h2>
          <p id="bannerSub"></p>
          <button id="againBtn" class="primary" style="padding:8px 18px;font-size:13.5px">Play Again</button>
        </div>
      </div>

      <div id="coachBar" class="coach">
        <span id="coachTxt"><strong>Start:</strong> Drag from your glowing Blue planet to a nearby Gray planet (or click Blue, then click Gray) to capture it!</span>
        <span id="selBadge" class="mono" style="font-size:11.5px;color:var(--muted);white-space:nowrap">0 selected</span>
      </div>
      <div id="toast" class="toast"></div>

      <div class="controls">
        <div class="row">
          <span style="font-size:12px;color:var(--muted)">Send:</span>
          <div class="pct-group" id="pctBtns">
            <button class="pct-btn" data-p="25">25%</button>
            <button class="pct-btn active" data-p="50">50%</button>
            <button class="pct-btn" data-p="75">75%</button>
            <button class="pct-btn" data-p="100">100%</button>
          </div>
          <input id="pctRng" type="range" min="10" max="100" step="5" value="50" />
          <strong id="pctVal" class="mono" style="width:36px;font-size:12px">50%</strong>
          <button id="allBtn">All (<kbd>A</kbd>)</button>
          <button id="clrBtn">Clear</button>
        </div>
        <div class="row">
          <button id="pauseBtn">Pause (<kbd>Space</kbd>)</button>
          <button id="stepBtn">+1 Tick</button>
          <select id="spdSel" title="Simulation speed">
            <option value="625">0.4&times; Learn</option>
            <option value="380">0.65&times; Chill</option>
            <option value="250" selected>1&times; Real-Time</option>
            <option value="155">1.6&times; Fast</option>
          </select>
        </div>
      </div>
    </div>

    <div class="stack">
      <div class="card stack" style="gap:9px">
        <div class="between">
          <h3 style="margin:0">Live Scoreboard</h3>
          <span id="botMsBadge" class="mono" style="font-size:11px;color:var(--muted)">bot 0 ms</span>
        </div>
        <div class="p-card" style="border-left:3px solid var(--p1)">
          <div class="between">
            <strong style="color:var(--p1)">YOU (Blue)</strong>
            <span class="mono"><strong id="p1Ships">100</strong> ships</span>
          </div>
          <div class="bar-bg"><div id="p1Bar" class="bar-fg" style="width:50%;background:var(--p1)"></div></div>
          <div class="between mono" style="font-size:11px;color:var(--muted)">
            <span id="p1Pl">1 planet</span>
            <span id="p1Prod">+2.0 / sec</span>
          </div>
        </div>
        <div class="p-card" style="border-left:3px solid var(--p2)">
          <div class="between">
            <strong style="color:var(--p2)" id="botCardName">BOT (Red)</strong>
            <span class="mono"><strong id="p2Ships">100</strong> ships</span>
          </div>
          <div class="bar-bg"><div id="p2Bar" class="bar-fg" style="width:50%;background:var(--p2)"></div></div>
          <div class="between mono" style="font-size:11px;color:var(--muted)">
            <span id="p2Pl">1 planet</span>
            <span id="p2Prod">+2.0 / sec</span>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="between" style="margin-bottom:8px">
          <h3 style="margin:0">Total Ships Over Time</h3>
          <span style="font-size:11px;color:var(--muted)">Planets + Swarms</span>
        </div>
        <canvas id="spark"></canvas>
      </div>

      <div class="card">
        <h3>How to Play Galcon</h3>
        <ul class="guide">
          <li><strong>Drag to Attack:</strong> Press on your <strong>Blue</strong> planet and drag to any target planet to launch a swarm &mdash; or click Blue, then click target.</li>
          <li><strong>Bigger = Faster Growth:</strong> Numbers inside planets are ships; <span class="mono">+X.X/s</span> below is production. Gray neutrals don&rsquo;t grow until captured.</li>
          <li><strong>Multi-Select:</strong> Drag a box from empty space to select several Blue planets, or press <kbd>A</kbd> / double-click for all.</li>
          <li><strong>Redirect Mid-Flight:</strong> Click a flying Blue swarm, then click a new planet to curve it onto a new target.</li>
          <li><strong>Hotkeys:</strong> Scroll wheel or <kbd>1</kbd>&ndash;<kbd>9</kbd>/<kbd>0</kbd> changes Send %, <kbd>Space</kbd> pauses, right-click sends from selected planets.</li>
        </ul>
      </div>
    </div>
  </div>
</div>

<script>
(() => {
  const cv = document.getElementById("cv");
  const ctx = cv.getContext("2d");
  const spark = document.getElementById("spark");
  const sctx = spark.getContext("2d");

  const botSel = document.getElementById("botSel");
  const arenaSel = document.getElementById("arenaSel");
  const pctRng = document.getElementById("pctRng");
  const pctVal = document.getElementById("pctVal");
  const spdSel = document.getElementById("spdSel");
  const pauseBtn = document.getElementById("pauseBtn");
  const pausePill = document.getElementById("pausePill");
  const banner = document.getElementById("banner");
  const bannerTxt = document.getElementById("bannerTxt");
  const bannerSub = document.getElementById("bannerSub");
  const statusPill = document.getElementById("statusPill");
  const statusTxt = document.getElementById("statusTxt");
  const engPill = document.getElementById("engPill");
  const coachTxt = document.getElementById("coachTxt");
  const selBadge = document.getElementById("selBadge");
  const toastEl = document.getElementById("toast");

  const COL = { 0: "#64748b", 1: "#38bdf8", 2: "#fb7185" };
  const COL_DARK = { 0: "#334155", 1: "#0369a1", 2: "#be123c" };
  const COL_HI = { 0: "#cbd5e1", 1: "#bae6fd", 2: "#fecdd3" };

  let state = null;          // Latest full server snapshot (static planet geometry + stats)
  let planetStatic = new Map(); // pid -> {id, x, y, r, prod}
  let activeGameId = -1;
  let paused = false;
  let loadingNew = false;
  let stepping = false;
  let pumpTimer = null;
  let errBackoffMs = 500;
  let hasSentOnce = false;

  // 20Hz physics subframe buffer for smooth 60fps interpolation
  // Each frame: { p: Map(pid -> {owner, ships}), f: Map(fid -> {id, owner, ships, dst, src, cx, cy, redir, units: [{x,y,a}]}), ev: [...] }
  let subQueue = [];
  let playCursor = 0;        // Continuous index into subQueue
  let lastEvApplied = -1;    // Highest subQueue index whose particle events have fired

  // 60fps visual effects
  let rings = [];            // {x, y, r0, r1, col, age, dur, lw}
  let sparks = [];           // {x, y, vx, vy, col, age, dur, sz}
  let orderBeams = [];       // {x0, y0, x1, y1, col, age, dur}

  // Input & selection state
  let sendPct = 50;
  let selPlanets = new Set();
  let selFleets = new Set();
  let pointerDown = null;    // {x, y, hitP, hitF}
  let pointerCur = null;
  let hoverPos = null;

  // Offscreen cached deep-space starfield
  let bgCanvas = null;
  let bgW = 0, bgH = 0;

  function showToast(msg) {
    if (!msg) { toastEl.classList.remove("show"); toastEl.textContent = ""; return; }
    toastEl.textContent = msg;
    toastEl.classList.add("show");
  }

  function setStatus(mode, text) {
    statusPill.className = "pill" + (mode ? " " + mode : "");
    statusTxt.textContent = text;
  }

  function setPct(v) {
    sendPct = Math.max(10, Math.min(100, Math.round(v / 5) * 5));
    pctRng.value = sendPct;
    pctVal.textContent = sendPct + "%";
    document.querySelectorAll(".pct-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.p) === sendPct);
    });
    updateCoach();
  }
  pctRng.oninput = () => setPct(Number(pctRng.value));
  document.querySelectorAll(".pct-btn").forEach((b) => {
    b.onclick = () => { b.blur(); setPct(Number(b.dataset.p)); };
  });

  function ensureCanvasSize() {
    const rect = cv.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(480, Math.floor(rect.width));
    const h = Math.max(300, Math.floor(rect.height));
    if (cv.width !== Math.floor(w * dpr) || cv.height !== Math.floor(h * dpr)) {
      cv.width = Math.floor(w * dpr);
      cv.height = Math.floor(h * dpr);
    }
    return { w, h, dpr };
  }

  function ensureStarfield(w, h) {
    if (bgCanvas && bgW === w && bgH === h) return;
    bgW = w; bgH = h;
    bgCanvas = document.createElement("canvas");
    bgCanvas.width = w; bgCanvas.height = h;
    const g = bgCanvas.getContext("2d");
    const grad = g.createRadialGradient(w * 0.5, h * 0.48, 20, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
    grad.addColorStop(0, "#0e1a33");
    grad.addColorStop(0.55, "#070d1c");
    grad.addColorStop(1, "#03060f");
    g.fillStyle = grad;
    g.fillRect(0, 0, w, h);

    // Subtle colored nebula clouds
    const neb = [
      [w * 0.24, h * 0.30, Math.min(w, h) * 0.42, "rgba(56,189,248,0.045)"],
      [w * 0.76, h * 0.70, Math.min(w, h) * 0.44, "rgba(251,113,133,0.04)"],
      [w * 0.52, h * 0.52, Math.min(w, h) * 0.36, "rgba(129,140,248,0.03)"],
    ];
    for (const [nx, ny, nr, col] of neb) {
      const ng = g.createRadialGradient(nx, ny, 0, nx, ny, nr);
      ng.addColorStop(0, col);
      ng.addColorStop(1, "rgba(0,0,0,0)");
      g.fillStyle = ng;
      g.fillRect(0, 0, w, h);
    }

    // Deterministic procedural starfield
    let seed = 133791;
    const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
    for (let i = 0; i < 140; i++) {
      const sx = rnd() * w, sy = rnd() * h;
      const sr = 0.45 + rnd() * 1.15;
      const alpha = 0.16 + rnd() * 0.45;
      g.fillStyle = i % 9 === 0 ? `rgba(186,230,253,${alpha})` : `rgba(226,232,240,${alpha})`;
      g.beginPath(); g.arc(sx, sy, sr, 0, Math.PI * 2); g.fill();
    }
  }

  function getTransform(w, h) {
    if (!state) return { s: 1, ox: 0, oy: 0 };
    const pad = 26;
    const sx = (w - pad * 2) / state.width;
    const sy = (h - pad * 2) / state.height;
    const s = Math.min(sx, sy);
    const ox = (w - state.width * s) * 0.5;
    const oy = (h - state.height * s) * 0.5;
    return { s, ox, oy };
  }

  function eventCanvasPos(ev) {
    const r = cv.getBoundingClientRect();
    return { x: ev.clientX - r.left, y: ev.clientY - r.top, w: r.width, h: r.height };
  }

  function parseSubframe(raw) {
    const pMap = new Map();
    for (const row of raw.p) pMap.set(row[0], { owner: row[1], ships: row[2] });
    const fMap = new Map();
    for (const row of raw.f) {
      const flat = row[8] || [];
      const units = [];
      for (let i = 0; i + 2 < flat.length; i += 3) {
        units.push({ x: flat[i], y: flat[i + 1], a: flat[i + 2] });
      }
      fMap.set(row[0], {
        id: row[0], owner: row[1], ships: row[2], dst: row[3], src: row[4],
        cx: row[5], cy: row[6], redir: row[7], units,
      });
    }
    return { p: pMap, f: fMap, ev: raw.ev || [] };
  }

  function populateBots(botsMap, curBot) {
    if (botSel.options.length > 0) { botSel.value = curBot; return; }
    const groups = [
      ["Difficulty Presets", ["random", "easy", "medium", "hard", "expert"]],
      ["Named Models", ["w31_search", "w25_search", "w19_search", "w30_pure", "w24_pure", "w29_pure_c6", "w30_pure_std", "w28_pure_lg", "gen3_pure", "gen4_pure"]],
      ["Heuristics", ["classic", "tactical", "macro", "rusher"]],
    ];
    for (const [gLabel, names] of groups) {
      const og = document.createElement("optgroup");
      og.label = gLabel;
      for (const n of names) {
        if (!botsMap[n]) continue;
        const opt = document.createElement("option");
        opt.value = n;
        opt.textContent = n + " — " + botsMap[n];
        og.appendChild(opt);
      }
      botSel.appendChild(og);
    }
    botSel.value = curBot;
  }

  function spawnEffectsForEvents(evList) {
    for (const e of evList) {
      const kind = e[0];
      if (kind === "launch") {
        const sp = planetStatic.get(e[1]);
        if (sp) rings.push({ x: sp.x, y: sp.y, r0: sp.r * 0.9, r1: sp.r + 16, col: COL[e[2]] || "#fff", age: 0, dur: 0.34, lw: 2.0 });
      } else if (kind === "capture") {
        const tp = planetStatic.get(e[1]);
        if (tp) {
          const col = COL[e[2]] || "#fff";
          rings.push({ x: tp.x, y: tp.y, r0: tp.r * 0.7, r1: tp.r + 30, col, age: 0, dur: 0.55, lw: 3.0 });
          rings.push({ x: tp.x, y: tp.y, r0: tp.r * 0.5, r1: tp.r + 18, col: "#ffffff", age: 0, dur: 0.35, lw: 1.6 });
          for (let i = 0; i < 14; i++) {
            const ang = (Math.PI * 2 * i) / 14 + Math.random() * 0.25;
            const spd = 28 + Math.random() * 44;
            sparks.push({ x: tp.x + Math.cos(ang) * tp.r, y: tp.y + Math.sin(ang) * tp.r, vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd, col, age: 0, dur: 0.35 + Math.random() * 0.2, sz: 2.1 });
          }
        }
      } else if (kind === "hit") {
        const tp = planetStatic.get(e[1]);
        if (tp) {
          const col = COL[e[2]] || "#fff";
          rings.push({ x: tp.x, y: tp.y, r0: tp.r, r1: tp.r + 9, col, age: 0, dur: 0.20, lw: 1.5 });
          for (let i = 0; i < 4; i++) {
            const ang = Math.random() * Math.PI * 2;
            const spd = 18 + Math.random() * 30;
            sparks.push({ x: tp.x + Math.cos(ang) * tp.r, y: tp.y + Math.sin(ang) * tp.r, vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd, col, age: 0, dur: 0.22 + Math.random() * 0.14, sz: 1.6 });
          }
        }
      } else if (kind === "reinforce") {
        const tp = planetStatic.get(e[1]);
        if (tp) rings.push({ x: tp.x, y: tp.y, r0: tp.r + 5, r1: tp.r * 0.85, col: COL[e[2]] || "#fff", age: 0, dur: 0.24, lw: 1.4 });
      } else if (kind === "redir") {
        rings.push({ x: e[3], y: e[4], r0: 2, r1: 16, col: "#c084fc", age: 0, dur: 0.32, lw: 2.0 });
      }
    }
  }

  function applyState(st, isReset = false) {
    if (!st || !Array.isArray(st.planets)) return;
    if (!isReset && activeGameId !== -1 && st.game_id !== activeGameId) return; // Drop stale tick from old match

    const gameChanged = isReset || st.game_id !== activeGameId;
    activeGameId = st.game_id;
    state = st;

    if (gameChanged) {
      planetStatic = new Map();
      for (const p of st.planets) planetStatic.set(p.id, { id: p.id, x: p.x, y: p.y, r: p.r, prod: p.prod });
      subQueue = [];
      playCursor = 0;
      lastEvApplied = -1;
      rings = [];
      sparks = [];
      orderBeams = [];
      hasSentOnce = false;
      selPlanets.clear();
      selFleets.clear();
    }

    if (Array.isArray(st.subframes) && st.subframes.length > 0) {
      for (const rawSf of st.subframes) subQueue.push(parseSubframe(rawSf));
      // Trim already-consumed old frames to keep queue small
      const trim = Math.max(0, Math.floor(playCursor) - 1);
      if (trim > 0 && subQueue.length - trim >= 2) {
        subQueue.splice(0, trim);
        playCursor -= trim;
        lastEvApplied = Math.max(-1, lastEvApplied - trim);
      }
      // Cap backlog if tab was backgrounded
      if (subQueue.length > 14) {
        const drop = subQueue.length - 6;
        subQueue.splice(0, drop);
        playCursor = Math.max(0, playCursor - drop);
        lastEvApplied = Math.max(-1, lastEvApplied - drop);
      }
    }

    populateBots(st.bots, st.bot);
    arenaSel.value = st.arena;
    engPill.textContent = `${st.engine || "20Hz"} · 60fps`;

    // Prune selections no longer owned by human
    const myP = new Set(st.planets.filter((p) => p.owner === 1).map((p) => p.id));
    const myF = new Set(st.fleets.filter((f) => f.owner === 1).map((f) => f.id));
    for (const id of [...selPlanets]) if (!myP.has(id)) selPlanets.delete(id);
    for (const id of [...selFleets]) if (!myF.has(id)) selFleets.delete(id);

    // Update scoreboard HUD
    const totSh = Math.max(1, st.p1_ships + st.p2_ships);
    document.getElementById("p1Ships").textContent = Math.floor(st.p1_ships);
    document.getElementById("p2Ships").textContent = Math.floor(st.p2_ships);
    document.getElementById("p1Bar").style.width = `${Math.round((st.p1_ships / totSh) * 100)}%`;
    document.getElementById("p2Bar").style.width = `${Math.round((st.p2_ships / totSh) * 100)}%`;
    document.getElementById("p1Pl").textContent = `${st.p1_planets} planet${st.p1_planets === 1 ? "" : "s"}`;
    document.getElementById("p2Pl").textContent = `${st.p2_planets} planet${st.p2_planets === 1 ? "" : "s"}`;
    document.getElementById("p1Prod").textContent = `+${(st.p1_prod / 50).toFixed(1)} / sec`;
    document.getElementById("p2Prod").textContent = `+${(st.p2_prod / 50).toFixed(1)} / sec`;
    document.getElementById("botCardName").textContent = `${st.bot.toUpperCase()} (Red)`;
    document.getElementById("botLegend").textContent = `Red (${st.bot})`;
    document.getElementById("botMsBadge").textContent = `bot ${st.bot_ms} ms`;
    document.getElementById("midStats").textContent = `Tick ${st.tick} / ${st.max_ticks} (${(st.tick * 0.25).toFixed(1)}s)`;

    if (st.done) {
      banner.classList.add("show");
      bannerTxt.textContent = st.winner === 1 ? "You Win!" : (st.winner === 2 ? `${st.bot} Wins` : "Draw");
      bannerTxt.style.color = st.winner === 1 ? "var(--ok)" : (st.winner === 2 ? "var(--p2)" : "var(--text)");
      bannerSub.textContent = `Final ships: You ${Math.floor(st.p1_ships)} (${st.p1_planets}pl) vs. ${st.bot} ${Math.floor(st.p2_ships)} (${st.p2_planets}pl) in ${(st.tick * 0.25).toFixed(1)}s`;
      setStatus("", "Match Complete");
    } else {
      banner.classList.remove("show");
      if (!loadingNew) setStatus(paused ? "paused" : "", paused ? "Paused" : "Live");
    }

    drawSparkline();
    updateCoach();
  }

  function updateCoach() {
    const nSel = selPlanets.size + selFleets.size;
    selBadge.textContent = selFleets.size > 0
      ? `${selFleets.size} swarm${selFleets.size === 1 ? "" : "s"} selected`
      : `${selPlanets.size} planet${selPlanets.size === 1 ? "" : "s"} selected`;

    if (state && state.done) {
      coachTxt.innerHTML = `<strong>Match finished!</strong> Click <strong>Play Again</strong> or pick a different bot above.`;
    } else if (paused) {
      coachTxt.innerHTML = `<strong>Paused:</strong> You can still select planets and queue orders &mdash; press <kbd>Space</kbd> to resume.`;
    } else if (selFleets.size > 0) {
      coachTxt.innerHTML = `<strong>Redirect ready:</strong> Click any planet to curve your selected Blue swarm onto a new target.`;
    } else if (selPlanets.size > 0) {
      coachTxt.innerHTML = `<strong>Launch ready:</strong> Click any Gray or Red planet (or right-click) to send <strong>${sendPct}%</strong> of ships from ${selPlanets.size} planet${selPlanets.size === 1 ? "" : "s"}.`;
    } else if (!hasSentOnce) {
      coachTxt.innerHTML = `<strong>Start:</strong> <strong>Drag</strong> from your glowing Blue planet to a nearby Gray planet (or click Blue, then click Gray) to capture it!`;
    } else {
      coachTxt.innerHTML = `<strong>Tip:</strong> Capture bigger Gray planets (higher <span class="mono">+X.X/s</span>) to out-produce the bot. Press <kbd>A</kbd> to select all your planets.`;
    }
  }

  function drawSparkline() {
    if (!state || !state.history || state.history.length < 1) return;
    const rect = spark.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(200, Math.floor(rect.width)), h = Math.max(96, Math.floor(rect.height));
    if (spark.width !== Math.floor(w * dpr) || spark.height !== Math.floor(h * dpr)) {
      spark.width = Math.floor(w * dpr); spark.height = Math.floor(h * dpr);
    }
    sctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    sctx.clearRect(0, 0, w, h);

    const hist = state.history;
    let maxV = 120;
    for (const pt of hist) { if (pt[0] > maxV) maxV = pt[0]; if (pt[1] > maxV) maxV = pt[1]; }
    const pad = 8;
    const n = hist.length;

    // Subtle horizontal grid
    sctx.strokeStyle = "rgba(148,163,184,0.12)";
    sctx.lineWidth = 1;
    for (let k = 1; k <= 3; k++) {
      const gy = pad + ((h - pad * 2) * k) / 4;
      sctx.beginPath(); sctx.moveTo(pad, gy); sctx.lineTo(w - pad, gy); sctx.stroke();
    }

    const drawSeries = (idx, col, fillCol) => {
      sctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = pad + (n === 1 ? 0 : (i / (n - 1)) * (w - pad * 2));
        const y = h - pad - (hist[i][idx] / maxV) * (h - pad * 2);
        if (i === 0) sctx.moveTo(x, y); else sctx.lineTo(x, y);
      }
      sctx.strokeStyle = col; sctx.lineWidth = 2.0; sctx.stroke();
      if (n > 1) {
        sctx.lineTo(pad + (w - pad * 2), h - pad);
        sctx.lineTo(pad, h - pad);
        sctx.closePath();
        sctx.fillStyle = fillCol;
        sctx.fill();
      }
    };
    drawSeries(1, "#fb7185", "rgba(251,113,133,0.09)");
    drawSeries(0, "#38bdf8", "rgba(56,189,248,0.11)");
  }

  function currentFramePair() {
    if (subQueue.length === 0) return null;
    const i0 = Math.min(subQueue.length - 1, Math.floor(playCursor));
    const i1 = Math.min(subQueue.length - 1, i0 + 1);
    const alpha = Math.max(0, Math.min(1, playCursor - i0));
    return { f0: subQueue[i0], f1: subQueue[i1], alpha, i1 };
  }

  function hitPlanet(cx, cy, w, h) {
    if (!state) return null;
    const tr = getTransform(w, h);
    let best = null, bestD = 1e9;
    const pair = currentFramePair();
    for (const [pid, sp] of planetStatic.entries()) {
      const px = tr.ox + sp.x * tr.s, py = tr.oy + sp.y * tr.s;
      const rad = Math.max(14, sp.r * tr.s + 5);
      const d = Math.hypot(cx - px, cy - py);
      if (d <= rad && d < bestD) {
        const dyn = pair ? (pair.f1.p.get(pid) || pair.f0.p.get(pid)) : null;
        best = { ...sp, owner: dyn ? dyn.owner : 0, ships: dyn ? dyn.ships : 0 };
        bestD = d;
      }
    }
    return best;
  }

  function hitFleet(cx, cy, w, h) {
    const pair = currentFramePair();
    if (!pair) return null;
    const tr = getTransform(w, h);
    let best = null, bestD = 1e9;
    for (const fl of pair.f1.f.values()) {
      if (fl.owner !== 1) continue;
      // Hit test against both centroid and individual physical ships
      let d = Math.hypot(cx - (tr.ox + fl.cx * tr.s), cy - (tr.oy + fl.cy * tr.s));
      for (const u of fl.units) {
        const du = Math.hypot(cx - (tr.ox + u.x * tr.s), cy - (tr.oy + u.y * tr.s));
        if (du < d) d = du;
      }
      if (d <= 18 && d < bestD) { best = fl; bestD = d; }
    }
    return best;
  }

  function rrect(x, y, w, h, r) {
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(x, y, w, h, r);
      return;
    }
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  function lerpAngle(a0, a1, t) {
    let diff = a1 - a0;
    while (diff > Math.PI) diff -= Math.PI * 2;
    while (diff < -Math.PI) diff += Math.PI * 2;
    return a0 + diff * t;
  }

  function drawShipChevron(x, y, ang, owner, redir, scale, alpha) {
    const col = redir ? "#c084fc" : (COL[owner] || "#fff");
    const sz = Math.max(3.6, Math.min(6.4, 2.7 * scale));
    ctx.save();
    ctx.globalAlpha = alpha;
    // Engine wake
    ctx.strokeStyle = redir ? "rgba(192,132,252,0.52)" : (owner === 1 ? "rgba(56,189,248,0.48)" : "rgba(251,113,133,0.48)");
    ctx.lineWidth = Math.max(1.2, sz * 0.34);
    ctx.beginPath();
    ctx.moveTo(x - Math.cos(ang) * sz * 0.4, y - Math.sin(ang) * sz * 0.4);
    ctx.lineTo(x - Math.cos(ang) * sz * 2.5, y - Math.sin(ang) * sz * 2.5);
    ctx.stroke();

    // Fighter hull
    ctx.translate(x, y);
    ctx.rotate(ang);
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.moveTo(sz * 1.15, 0);
    ctx.lineTo(-sz * 0.85, sz * 0.68);
    ctx.lineTo(-sz * 0.42, 0);
    ctx.lineTo(-sz * 0.85, -sz * 0.68);
    ctx.closePath();
    ctx.fill();

    // Bright nose glint
    ctx.fillStyle = "rgba(255,255,255,0.75)";
    ctx.beginPath();
    ctx.arc(sz * 0.35, 0, Math.max(0.7, sz * 0.2), 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  function drawScene(dtSec, nowSec) {
    const { w, h, dpr } = ensureCanvasSize();
    ensureStarfield(w, h);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.drawImage(bgCanvas, 0, 0, w, h);
    if (!state) return;

    const tr = getTransform(w, h);
    const pair = currentFramePair();
    if (!pair) return;
    const { f0, f1, alpha } = pair;

    // 1. Subtle order flash beams (instant feedback when user clicks/drags to send)
    for (let i = orderBeams.length - 1; i >= 0; i--) {
      const b = orderBeams[i];
      b.age += dtSec;
      if (b.age >= b.dur) { orderBeams.splice(i, 1); continue; }
      const p = 1 - b.age / b.dur;
      ctx.save();
      ctx.globalAlpha = p * 0.65;
      ctx.strokeStyle = b.col;
      ctx.lineWidth = 2.2 * p + 0.6;
      ctx.setLineDash([7, 5]);
      ctx.beginPath();
      ctx.moveTo(tr.ox + b.x0 * tr.s, tr.oy + b.y0 * tr.s);
      ctx.lineTo(tr.ox + b.x1 * tr.s, tr.oy + b.y1 * tr.s);
      ctx.stroke();
      ctx.restore();
    }

    // 2. Interactive aim preview (either drag-from-planet OR hover with selection)
    const isPlanetDrag = pointerDown && pointerDown.hitP && pointerDown.hitP.owner === 1 && pointerCur && Math.hypot(pointerCur.x - pointerDown.x, pointerCur.y - pointerDown.y) > 10;
    const aimSources = new Set();
    if (isPlanetDrag) {
      if (selPlanets.has(pointerDown.hitP.id)) {
        for (const sid of selPlanets) aimSources.add(sid);
      } else {
        aimSources.add(pointerDown.hitP.id);
      }
    } else if (!pointerDown && (selPlanets.size > 0 || selFleets.size > 0)) {
      for (const sid of selPlanets) aimSources.add(sid);
    }

    const aimPos = isPlanetDrag ? pointerCur : hoverPos;
    if (aimPos && (aimSources.size > 0 || (!isPlanetDrag && selFleets.size > 0))) {
      const tgt = hitPlanet(aimPos.x, aimPos.y, w, h);
      const tx = tgt ? (tr.ox + tgt.x * tr.s) : aimPos.x;
      const ty = tgt ? (tr.oy + tgt.y * tr.s) : aimPos.y;
      if (tgt || isPlanetDrag) {
        let totalSending = 0;
        ctx.save();
        ctx.setLineDash([6, 5]);
        ctx.lineDashOffset = -nowSec * 36;
        ctx.lineWidth = tgt ? 2.1 : 1.5;
        ctx.strokeStyle = tgt ? "rgba(56,189,248,0.78)" : "rgba(56,189,248,0.42)";
        for (const sid of aimSources) {
          if (tgt && sid === tgt.id) continue;
          const sp = planetStatic.get(sid);
          const sd = f1.p.get(sid) || f0.p.get(sid);
          if (!sp) continue;
          if (sd) totalSending += Math.floor(sd.ships * sendPct / 100);
          ctx.beginPath();
          ctx.moveTo(tr.ox + sp.x * tr.s, tr.oy + sp.y * tr.s);
          ctx.lineTo(tx, ty);
          ctx.stroke();
        }
        if (!isPlanetDrag && tgt && selFleets.size > 0) {
          ctx.strokeStyle = "rgba(192,132,252,0.82)";
          for (const fid of selFleets) {
            const fl = f1.f.get(fid);
            if (!fl) continue;
            ctx.beginPath();
            ctx.moveTo(tr.ox + fl.cx * tr.s, tr.oy + fl.cy * tr.s);
            ctx.lineTo(tx, ty);
            ctx.stroke();
          }
        }
        ctx.restore();

        // Target lock reticle + send count pill
        if (tgt) {
          const trad = Math.max(12, tgt.r * tr.s) + 6;
          ctx.save();
          ctx.strokeStyle = aimSources.size > 0 ? "#38bdf8" : "#c084fc";
          ctx.lineWidth = 2;
          ctx.setLineDash([5, 4]);
          ctx.beginPath(); ctx.arc(tx, ty, trad, nowSec * 1.5, nowSec * 1.5 + Math.PI * 2); ctx.stroke();
          if (totalSending > 0) {
            const lbl = `Send ~${totalSending}`;
            ctx.font = "700 11px ui-monospace, monospace";
            const tw = ctx.measureText(lbl).width + 12;
            ctx.fillStyle = "rgba(7,12,23,0.9)";
            ctx.strokeStyle = "rgba(56,189,248,0.7)";
            ctx.setLineDash([]);
            ctx.lineWidth = 1;
            rrect(tx - tw / 2, ty - trad - 24, tw, 18, 5); ctx.fill(); ctx.stroke();
            ctx.fillStyle = "#bae6fd";
            ctx.textAlign = "center"; ctx.textBaseline = "middle";
            ctx.fillText(lbl, tx, ty - trad - 15);
          }
          ctx.restore();
        }
      }
    }

    // 3. Fleets & REAL physical multi-ship swarms (interpolated smoothly at 60fps from 20Hz subframes!)
    for (const fl1 of f1.f.values()) {
      const fl0 = f0.f.get(fl1.id);
      const dstP = planetStatic.get(fl1.dst);
      const srcP = planetStatic.get(fl1.src);

      // Faint guiding vector from fleet centroid to target
      const cx = fl0 ? fl0.cx + (fl1.cx - fl0.cx) * alpha : fl1.cx;
      const cy = fl0 ? fl0.cy + (fl1.cy - fl0.cy) * alpha : fl1.cy;
      if (dstP) {
        ctx.save();
        ctx.strokeStyle = fl1.redir
          ? "rgba(192,132,252,0.34)"
          : (fl1.owner === 1 ? "rgba(56,189,248,0.12)" : "rgba(251,113,133,0.11)");
        ctx.lineWidth = fl1.redir ? 1.8 : 1.0;
        ctx.beginPath();
        ctx.moveTo(tr.ox + cx * tr.s, tr.oy + cy * tr.s);
        ctx.lineTo(tr.ox + dstP.x * tr.s, tr.oy + dstP.y * tr.s);
        ctx.stroke();
        ctx.restore();
      }

      if (selFleets.has(fl1.id)) {
        ctx.save();
        ctx.strokeStyle = "#c084fc";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.arc(tr.ox + cx * tr.s, tr.oy + cy * tr.s, Math.max(14, 10 + Math.sqrt(fl1.units.length) * 3.5), 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }

      const u1 = fl1.units;
      if (fl0 && fl0.units.length === u1.length) {
        // 1-to-1 smooth interpolation for every physical ship!
        for (let i = 0; i < u1.length; i++) {
          const a = fl0.units[i], b = u1[i];
          const ux = a.x + (b.x - a.x) * alpha;
          const uy = a.y + (b.y - a.y) * alpha;
          const ua = lerpAngle(a.a, b.a, alpha);
          drawShipChevron(tr.ox + ux * tr.s, tr.oy + uy * tr.s, ua, fl1.owner, fl1.redir, tr.s, 1.0);
        }
      } else if (fl0 && fl0.units.length > u1.length) {
        // Gradual landing substep: nearest-neighbor match surviving units; fade landing front units into planet rim!
        const used = new Uint8Array(fl0.units.length);
        for (let i = 0; i < u1.length; i++) {
          const b = u1[i];
          let bestJ = -1, bestD2 = 160;
          for (let j = 0; j < fl0.units.length; j++) {
            if (used[j]) continue;
            const dx = b.x - fl0.units[j].x, dy = b.y - fl0.units[j].y;
            const d2 = dx * dx + dy * dy;
            if (d2 < bestD2) { bestD2 = d2; bestJ = j; }
          }
          if (bestJ >= 0) {
            used[bestJ] = 1;
            const a = fl0.units[bestJ];
            drawShipChevron(
              tr.ox + (a.x + (b.x - a.x) * alpha) * tr.s,
              tr.oy + (a.y + (b.y - a.y) * alpha) * tr.s,
              lerpAngle(a.a, b.a, alpha), fl1.owner, fl1.redir, tr.s, 1.0
            );
          } else {
            drawShipChevron(tr.ox + b.x * tr.s, tr.oy + b.y * tr.s, b.a, fl1.owner, fl1.redir, tr.s, 1.0);
          }
        }
        for (let j = 0; j < fl0.units.length; j++) {
          if (used[j]) continue;
          const a = fl0.units[j];
          const lx = a.x + Math.cos(a.a) * 2.2 * alpha;
          const ly = a.y + Math.sin(a.a) * 2.2 * alpha;
          drawShipChevron(tr.ox + lx * tr.s, tr.oy + ly * tr.s, a.a, fl1.owner, fl1.redir, tr.s, Math.max(0.05, 1.0 - alpha));
        }
      } else {
        // Newly launched fleet emerging smoothly from source planet edge
        for (let i = 0; i < u1.length; i++) {
          const b = u1[i];
          let ux = b.x, uy = b.y;
          if (srcP && alpha < 1) {
            const dx = b.x - srcP.x, dy = b.y - srcP.y, d = Math.hypot(dx, dy) || 1;
            const sx = srcP.x + (dx / d) * srcP.r, sy = srcP.y + (dy / d) * srcP.r;
            ux = sx + (b.x - sx) * alpha;
            uy = sy + (b.y - sy) * alpha;
          }
          drawShipChevron(tr.ox + ux * tr.s, tr.oy + uy * tr.s, b.a, fl1.owner, fl1.redir, tr.s, Math.min(1, 0.35 + alpha * 0.65));
        }
      }

      // Crisp small fleet-strength pill near centroid
      if (fl1.ships >= 2) {
        const fx = tr.ox + cx * tr.s, fy = tr.oy + cy * tr.s - 12;
        const txt = String(Math.round(fl1.ships));
        ctx.save();
        ctx.font = "700 10px ui-monospace, monospace";
        const tw = ctx.measureText(txt).width + 8;
        ctx.fillStyle = "rgba(4,7,17,0.78)";
        ctx.strokeStyle = fl1.redir ? "rgba(192,132,252,0.8)" : (fl1.owner === 1 ? "rgba(56,189,248,0.65)" : "rgba(251,113,133,0.65)");
        ctx.lineWidth = 1;
        rrect(fx - tw / 2, fy - 7, tw, 14, 4); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#f8fafc";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(txt, fx, fy + 0.5);
        ctx.restore();
      }
    }

    // Also render disappearing fleets (last units landing on this substep!)
    for (const fl0 of f0.f.values()) {
      if (f1.f.has(fl0.id)) continue;
      for (const a of fl0.units) {
        const lx = a.x + Math.cos(a.a) * 2.2 * alpha;
        const ly = a.y + Math.sin(a.a) * 2.2 * alpha;
        drawShipChevron(tr.ox + lx * tr.s, tr.oy + ly * tr.s, a.a, fl0.owner, fl0.redir, tr.s, Math.max(0.05, 1.0 - alpha));
      }
    }

    // 4. Planets (3D radial glow, production arc, crisp ship count + growth rate)
    for (const [pid, sp] of planetStatic.entries()) {
      const d0 = f0.p.get(pid), d1 = f1.p.get(pid) || d0;
      if (!d1) continue;
      const owner = d1.owner;
      const shipsVal = (d0 && d0.owner === d1.owner) ? (d0.ships + (d1.ships - d0.ships) * alpha) : d1.ships;
      const px = tr.ox + sp.x * tr.s, py = tr.oy + sp.y * tr.s;
      const rad = Math.max(12, sp.r * tr.s);
      const col = COL[owner] || "#64748b";

      // Ambient owner glow
      if (owner !== 0) {
        const glow = ctx.createRadialGradient(px, py, rad * 0.75, px, py, rad * 1.72);
        glow.addColorStop(0, owner === 1 ? "rgba(56,189,248,0.28)" : "rgba(251,113,133,0.26)");
        glow.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = glow;
        ctx.beginPath(); ctx.arc(px, py, rad * 1.72, 0, Math.PI * 2); ctx.fill();
      }

      // Pulsing selection halo
      if (selPlanets.has(pid)) {
        const pulseR = rad + 5.5 + Math.sin(nowSec * 6) * 1.2;
        ctx.save();
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2.6;
        ctx.beginPath(); ctx.arc(px, py, pulseR, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }

      // 3D shaded planet sphere
      const sg = ctx.createRadialGradient(px - rad * 0.32, py - rad * 0.34, rad * 0.12, px, py, rad);
      sg.addColorStop(0, COL_HI[owner] || "#cbd5e1");
      sg.addColorStop(0.45, col);
      sg.addColorStop(1, COL_DARK[owner] || "#1e293b");
      ctx.fillStyle = sg;
      ctx.beginPath(); ctx.arc(px, py, rad, 0, Math.PI * 2); ctx.fill();

      // Rim + production arc (visual indicator of growth speed)
      ctx.strokeStyle = owner === 0 ? "rgba(148,163,184,0.65)" : "rgba(255,255,255,0.55)";
      ctx.lineWidth = owner === 0 ? 1.4 : 1.9;
      ctx.stroke();

      const prodFrac = Math.max(0.15, Math.min(1.0, sp.prod / 100.0));
      ctx.save();
      ctx.strokeStyle = owner === 0 ? "rgba(251,191,36,0.42)" : "rgba(255,255,255,0.62)";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.arc(px, py, rad + 2.8, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * prodFrac);
      ctx.stroke();
      ctx.restore();

      // Ship count (bold centered) + production rate below
      ctx.save();
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      const fs = Math.max(11, Math.min(17, Math.round(rad * 0.62)));
      ctx.font = `800 ${fs}px ui-monospace, monospace`;
      ctx.strokeStyle = "rgba(4,7,17,0.75)";
      ctx.lineWidth = 3.2;
      const sTxt = String(Math.floor(shipsVal + 1e-6));
      const yOff = rad >= 19 ? -4 : -1;
      ctx.strokeText(sTxt, px, py + yOff);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(sTxt, px, py + yOff);

      if (rad >= 16) {
        const pTxt = `+${(sp.prod / 50).toFixed(1)}/s`;
        ctx.font = `600 ${Math.max(8.5, Math.min(10.5, rad * 0.36))}px ui-monospace, monospace`;
        ctx.fillStyle = owner === 0 ? "rgba(226,232,240,0.82)" : "rgba(241,245,249,0.9)";
        ctx.fillText(pTxt, px, py + Math.max(8, rad * 0.44));
      }
      ctx.restore();
    }

    // 5. Shockwave rings & combat sparks (60fps!)
    for (let i = rings.length - 1; i >= 0; i--) {
      const rg = rings[i];
      rg.age += dtSec;
      if (rg.age >= rg.dur) { rings.splice(i, 1); continue; }
      const t = rg.age / rg.dur;
      const rCur = (rg.r0 + (rg.r1 - rg.r0) * (1 - Math.pow(1 - t, 2))) * tr.s;
      ctx.save();
      ctx.globalAlpha = Math.max(0, 1 - t);
      ctx.strokeStyle = rg.col;
      ctx.lineWidth = rg.lw * (1 - t * 0.4);
      ctx.beginPath(); ctx.arc(tr.ox + rg.x * tr.s, tr.oy + rg.y * tr.s, Math.max(1, rCur), 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
    }
    for (let i = sparks.length - 1; i >= 0; i--) {
      const sk = sparks[i];
      sk.age += dtSec;
      if (sk.age >= sk.dur) { sparks.splice(i, 1); continue; }
      sk.x += sk.vx * dtSec;
      sk.y += sk.vy * dtSec;
      sk.vx *= 0.94; sk.vy *= 0.94;
      const t = sk.age / sk.dur;
      ctx.save();
      ctx.globalAlpha = Math.max(0, 1 - t);
      ctx.fillStyle = sk.col;
      ctx.beginPath(); ctx.arc(tr.ox + sk.x * tr.s, tr.oy + sk.y * tr.s, sk.sz * (1 - t * 0.5), 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    }

    // 6. Box-selection rectangle (only when dragging from empty space / non-player planet)
    if (pointerDown && pointerCur && !isPlanetDrag) {
      const x = Math.min(pointerDown.x, pointerCur.x), y = Math.min(pointerDown.y, pointerCur.y);
      const bw = Math.abs(pointerCur.x - pointerDown.x), bh = Math.abs(pointerCur.y - pointerDown.y);
      if (bw > 8 || bh > 8) {
        ctx.fillStyle = "rgba(56,189,248,0.14)";
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.4;
        ctx.fillRect(x, y, bw, bh);
        ctx.strokeRect(x, y, bw, bh);
      }
    }
  }

  // Dedicated 60 FPS render & sub-frame playback loop
  let lastRafTs = null;
  function renderLoop(ts) {
    if (lastRafTs === null) lastRafTs = ts;
    const dtSec = Math.min(0.05, Math.max(0.001, (ts - lastRafTs) / 1000));
    lastRafTs = ts;

    if (subQueue.length > 1) {
      const tickMs = Number(spdSel.value) || 250;
      const baseRate = 5000.0 / tickMs; // 5 real 20Hz subframes per tick
      const remaining = (subQueue.length - 1) - playCursor;
      if (remaining > 0.0001) {
        // Gently adapt playback speed so subframes stream seamlessly without stutter or drift
        const rateMult = remaining > 6 ? 1.35 : (remaining < 1.2 ? 0.92 : 1.0);
        playCursor = Math.min(subQueue.length - 1, playCursor + dtSec * baseRate * rateMult);
      }
      const reached = Math.floor(playCursor + 0.35);
      while (lastEvApplied < reached && lastEvApplied + 1 < subQueue.length) {
        lastEvApplied += 1;
        spawnEffectsForEvents(subQueue[lastEvApplied].ev);
      }
    }

    drawScene(dtSec, ts / 1000);
    requestAnimationFrame(renderLoop);
  }

  async function api(path, body, timeoutMs = 8000) {
    const ctrl = new AbortController();
    const tid = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const opts = body !== undefined
        ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: ctrl.signal }
        : { signal: ctrl.signal };
      const r = await fetch(path, opts);
      let data = {};
      try { data = await r.json(); } catch (_) { data = { error: `HTTP ${r.status}` }; }
      if (!r.ok || data.error) {
        throw new Error(data.error || `Server error (${r.status})`);
      }
      return data;
    } finally {
      clearTimeout(tid);
    }
  }

  async function sendOrdersTo(dstId, overrideSrcs = null) {
    if (!state || state.done) return;
    const srcs = overrideSrcs ? [...overrideSrcs] : [...selPlanets];
    const tp = planetStatic.get(dstId);
    try {
      if (srcs.length > 0) {
        // Immediate visual confirmation before the next tick even lands
        if (tp) {
          rings.push({ x: tp.x, y: tp.y, r0: tp.r + 12, r1: tp.r + 2, col: "#38bdf8", age: 0, dur: 0.25, lw: 2.0 });
          for (const sid of srcs) {
            if (sid === dstId) continue;
            const sp = planetStatic.get(sid);
            if (sp) orderBeams.push({ x0: sp.x, y0: sp.y, x1: tp.x, y1: tp.y, col: "#38bdf8", age: 0, dur: 0.26 });
          }
        }
        hasSentOnce = true;
        await api("/api/order", { type: "send", srcs, dst: dstId, percent: sendPct }, 4000);
      }
      if (!overrideSrcs && selFleets.size > 0) {
        if (tp) rings.push({ x: tp.x, y: tp.y, r0: tp.r + 12, r1: tp.r + 2, col: "#c084fc", age: 0, dur: 0.28, lw: 2.2 });
        hasSentOnce = true;
        await api("/api/order", { type: "redir", fleets: [...selFleets], dst: dstId }, 4000);
        selFleets.clear();
      }
      showToast("");
      updateCoach();
    } catch (err) {
      showToast("Order failed: " + (err && err.message ? err.message : String(err)));
    }
  }

  // Pointer controls: supports BOTH Galcon drag-to-send AND click-to-select + click-to-send
  cv.addEventListener("contextmenu", (ev) => {
    ev.preventDefault();
    if (!state || state.done) return;
    const pos = eventCanvasPos(ev);
    const p = hitPlanet(pos.x, pos.y, pos.w, pos.h);
    if (p && (selPlanets.size > 0 || selFleets.size > 0)) {
      sendOrdersTo(p.id);
    }
  });

  cv.addEventListener("mousedown", (ev) => {
    if (ev.button !== 0 || !state) return;
    const pos = eventCanvasPos(ev);
    pointerDown = {
      x: pos.x, y: pos.y, w: pos.w, h: pos.h,
      hitP: hitPlanet(pos.x, pos.y, pos.w, pos.h),
      hitF: hitFleet(pos.x, pos.y, pos.w, pos.h),
    };
    pointerCur = pos;
  });

  cv.addEventListener("mousemove", (ev) => {
    const pos = eventCanvasPos(ev);
    hoverPos = pos;
    if (pointerDown) pointerCur = pos;
  });

  window.addEventListener("mouseup", async (ev) => {
    if (!pointerDown || !state) return;
    const start = pointerDown;
    const end = eventCanvasPos(ev);
    pointerDown = null;
    pointerCur = null;

    const dist = Math.hypot(end.x - start.x, end.y - start.y);

    // Case A: Dragged FROM one of your blue planets -> launch directly to target planet!
    if (dist > 10 && start.hitP && start.hitP.owner === 1) {
      const dst = hitPlanet(end.x, end.y, end.w, end.h);
      if (dst && dst.id !== start.hitP.id) {
        const srcs = selPlanets.has(start.hitP.id) ? [...selPlanets] : [start.hitP.id];
        selPlanets = new Set(srcs);
        selFleets.clear();
        await sendOrdersTo(dst.id, srcs);
      } else {
        selPlanets.clear(); selPlanets.add(start.hitP.id); selFleets.clear();
        updateCoach();
      }
      return;
    }

    // Case B: Dragged box from empty space -> multi-select blue planets (or blue fleets)
    if (dist > 10) {
      const x0 = Math.min(start.x, end.x), y0 = Math.min(start.y, end.y);
      const x1 = Math.max(start.x, end.x), y1 = Math.max(start.y, end.y);
      const tr = getTransform(end.w, end.h);
      const pair = currentFramePair();
      if (!ev.shiftKey) { selPlanets.clear(); selFleets.clear(); }
      if (pair) {
        for (const [pid, sp] of planetStatic.entries()) {
          const d = pair.f1.p.get(pid);
          if (!d || d.owner !== 1) continue;
          const px = tr.ox + sp.x * tr.s, py = tr.oy + sp.y * tr.s;
          if (px >= x0 && px <= x1 && py >= y0 && py <= y1) selPlanets.add(pid);
        }
        if (selPlanets.size === 0) {
          for (const fl of pair.f1.f.values()) {
            if (fl.owner !== 1) continue;
            const fx = tr.ox + fl.cx * tr.s, fy = tr.oy + fl.cy * tr.s;
            if (fx >= x0 && fx <= x1 && fy >= y0 && fy <= y1) selFleets.add(fl.id);
          }
        }
      }
      updateCoach();
      return;
    }

    // Case C: Single click
    const p = hitPlanet(end.x, end.y, end.w, end.h);
    if (p) {
      if (p.owner === 1) {
        if (ev.shiftKey) {
          if (selPlanets.has(p.id)) selPlanets.delete(p.id); else selPlanets.add(p.id);
          selFleets.clear();
        } else if (selFleets.size > 0) {
          await sendOrdersTo(p.id);
        } else if (selPlanets.size > 0 && !selPlanets.has(p.id)) {
          await sendOrdersTo(p.id);
        } else {
          selPlanets.clear(); selPlanets.add(p.id); selFleets.clear();
        }
      } else if (selPlanets.size > 0 || selFleets.size > 0) {
        await sendOrdersTo(p.id);
      }
      updateCoach();
      return;
    }

    const fl = hitFleet(end.x, end.y, end.w, end.h);
    if (fl) {
      if (!ev.shiftKey) { selPlanets.clear(); selFleets.clear(); }
      selFleets.add(fl.id);
      updateCoach();
      return;
    }

    selPlanets.clear(); selFleets.clear();
    updateCoach();
  });

  cv.addEventListener("dblclick", () => {
    const pair = currentFramePair();
    if (!pair) return;
    selPlanets = new Set([...pair.f1.p.entries()].filter(([, d]) => d.owner === 1).map(([id]) => id));
    selFleets.clear();
    updateCoach();
  });

  cv.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    setPct(sendPct + (ev.deltaY < 0 ? 5 : -5));
  }, { passive: false });

  document.addEventListener("keydown", (ev) => {
    if (ev.target && (ev.target.tagName === "SELECT" || ev.target.tagName === "INPUT")) return;
    if (ev.key >= "1" && ev.key <= "9") setPct(Number(ev.key) * 10);
    else if (ev.key === "0") setPct(100);
    else if (ev.key === " ") { ev.preventDefault(); togglePause(); }
    else if (ev.key === "Escape") { selPlanets.clear(); selFleets.clear(); updateCoach(); }
    else if (ev.key.toLowerCase() === "a") {
      const pair = currentFramePair();
      if (!pair) return;
      selPlanets = new Set([...pair.f1.p.entries()].filter(([, d]) => d.owner === 1).map(([id]) => id));
      selFleets.clear();
      updateCoach();
    }
  });

  function setPausedUI(p) {
    paused = p;
    pauseBtn.innerHTML = paused ? 'Resume (<kbd>Space</kbd>)' : 'Pause (<kbd>Space</kbd>)';
    pauseBtn.classList.toggle("active", paused);
    pausePill.classList.toggle("show", paused && state && !state.done);
    if (state && !state.done && !loadingNew) setStatus(paused ? "paused" : "", paused ? "Paused" : "Live");
    updateCoach();
  }

  function togglePause() {
    setPausedUI(!paused);
    if (!paused) scheduleNextTick(20);
  }

  function scheduleNextTick(delayMs = null) {
    if (pumpTimer) { clearTimeout(pumpTimer); pumpTimer = null; }
    if (paused || loadingNew || !state || state.done) return;
    const wait = delayMs !== null ? delayMs : (Number(spdSel.value) || 250);
    pumpTimer = setTimeout(stepPump, wait);
  }

  async function stepOnce(manual = false) {
    if (stepping || loadingNew || !state || state.done) return;
    stepping = true;
    const t0 = performance.now();
    try {
      const st = await api("/api/step", {}, 8000);
      errBackoffMs = 500;
      showToast("");
      applyState(st, false);
    } catch (err) {
      const msg = err && err.name === "AbortError" ? "Step timed out — retrying..." : (err && err.message ? err.message : String(err));
      setStatus("err", "Reconnecting…");
      showToast("Connection hiccup: " + msg);
      if (!manual && !paused && !loadingNew) {
        const retryWait = errBackoffMs;
        errBackoffMs = Math.min(3000, errBackoffMs * 1.5);
        stepping = false;
        scheduleNextTick(retryWait);
        return;
      }
    } finally {
      stepping = false;
    }
    if (!manual && !paused && state && !state.done) {
      const elapsed = performance.now() - t0;
      const targetMs = Number(spdSel.value) || 250;
      scheduleNextTick(Math.max(15, targetMs - elapsed));
    }
  }

  async function stepPump() {
    pumpTimer = null;
    if (paused || loadingNew || !state || state.done) return;
    await stepOnce(false);
  }

  async function startNew() {
    if (loadingNew) return;
    const prevBot = state ? state.bot : botSel.value;
    const prevArena = state ? state.arena : arenaSel.value;
    loadingNew = true;
    if (pumpTimer) { clearTimeout(pumpTimer); pumpTimer = null; }
    setStatus("loading", `Loading ${botSel.value || "bot"}…`);
    showToast("");
    try {
      const st = await api("/api/new", { bot: botSel.value || undefined, arena: arenaSel.value }, 25000);
      setPausedUI(false);
      applyState(st, true);
      setStatus("", "Live");
    } catch (err) {
      // Keep the existing match intact and restore dropdowns cleanly!
      botSel.value = prevBot;
      arenaSel.value = prevArena;
      showToast("Could not switch match: " + (err && err.message ? err.message : String(err)));
      if (state) setStatus(paused ? "paused" : "", paused ? "Paused" : "Live");
    } finally {
      loadingNew = false;
      scheduleNextTick(120);
    }
  }

  document.getElementById("newBtn").onclick = (e) => { e.currentTarget.blur(); startNew(); };
  document.getElementById("againBtn").onclick = (e) => { e.currentTarget.blur(); startNew(); };
  botSel.onchange = () => { botSel.blur(); startNew(); };
  arenaSel.onchange = () => { arenaSel.blur(); startNew(); };
  spdSel.onchange = () => { spdSel.blur(); scheduleNextTick(25); };
  pauseBtn.onclick = (e) => { e.currentTarget.blur(); togglePause(); };
  document.getElementById("stepBtn").onclick = (e) => {
    e.currentTarget.blur();
    setPausedUI(true);
    stepOnce(true);
  };
  document.getElementById("allBtn").onclick = (e) => {
    e.currentTarget.blur();
    const pair = currentFramePair();
    if (!pair) return;
    selPlanets = new Set([...pair.f1.p.entries()].filter(([, d]) => d.owner === 1).map(([id]) => id));
    selFleets.clear();
    updateCoach();
  };
  document.getElementById("clrBtn").onclick = (e) => {
    e.currentTarget.blur();
    selPlanets.clear(); selFleets.clear();
    updateCoach();
  };

  window.addEventListener("resize", () => { drawSparkline(); });

  // Bootstrap initial state + start 60fps render loop
  requestAnimationFrame(renderLoop);
  api("/api/state", undefined, 8000)
    .then((st) => {
      applyState(st, true);
      setStatus("", "Live");
      scheduleNextTick(180);
    })
    .catch((err) => {
      setStatus("err", "Disconnected");
      showToast("Failed to connect to local Galcon server: " + (err && err.message ? err.message : String(err)));
    });
})();
</script>
</body>
</html>
"""


def make_handler(session: PlaySession):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _write_bytes(self, raw: bytes, content_type: str, code: int = HTTPStatus.OK) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if raw:
                    self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_json(self, payload: Dict[str, Any], code: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self._write_bytes(raw, "application/json", code=code)

        def do_GET(self) -> None:  # noqa: N802
            try:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self._write_bytes(_HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if path == "/favicon.ico":
                    self._write_bytes(b"", "image/x-icon", code=HTTPStatus.NO_CONTENT)
                    return
                if path == "/api/state":
                    self._send_json(session.snapshot())
                    return
                self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                print(f"[galcon.play] GET {self.path} error: {exc}", file=sys.stderr, flush=True)
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:  # noqa: N802
            try:
                path = self.path.split("?", 1)[0]
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8") or "{}")
                except json.JSONDecodeError:
                    self._send_json({"error": "invalid json"}, HTTPStatus.BAD_REQUEST)
                    return

                if path == "/api/step":
                    self._send_json(session.step())
                    return
                if path == "/api/new":
                    try:
                        st = session.new_game(
                            bot_name=body.get("bot"),
                            arena=body.get("arena"),
                            seed=body.get("seed"),
                        )
                        self._send_json(st)
                    except (ValueError, FileNotFoundError, ModuleNotFoundError, ImportError) as exc:
                        self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                if path == "/api/order":
                    otype = body.get("type")
                    if otype == "send":
                        n = session.queue_send(
                            body.get("srcs", []),
                            int(body.get("dst", -1)),
                            int(body.get("percent", 50)),
                        )
                        self._send_json({"queued": n})
                        return
                    if otype == "redir":
                        n = session.queue_redir(body.get("fleets", []), int(body.get("dst", -1)))
                        self._send_json({"queued": n})
                        return
                    self._send_json({"error": "unknown order type"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                print(f"[galcon.play] POST {self.path} error: {exc}", file=sys.stderr, flush=True)
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Play Galcon locally in your browser against any built-in bot.")
    ap.add_argument("--bot", choices=list(BOT_ALIASES.keys()), default="easy", help="Initial opponent preset or model alias.")
    ap.add_argument("--arena", choices=list(ARENA_PRESETS.keys()), default="standard18", help="Initial map size preset.")
    ap.add_argument("--seed", type=int, default=None, help="Optional initial map seed.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open the system browser.")
    ap.add_argument("--list-bots", action="store_true", help="Print all available bot presets/aliases and exit.")
    args = ap.parse_args(argv)

    if args.list_bots:
        for name, desc in list_bots().items():
            print(f"  {name:14s}  {desc}")
        return 0

    session = PlaySession(bot_name=args.bot, arena=args.arena, seed=args.seed)
    server = _GalconHTTPServer((args.host, int(args.port)), make_handler(session))
    url = f"http://{args.host}:{args.port}"
    eng = "C++ 20Hz" if (session.sim.use_cpp and HAS_FAST_SIM_CPP) else "Python 20Hz"
    print(f"Galcon Local Play running at {url}  (bot={args.bot}, arena={args.arena}, physics={eng}, Ctrl+C to quit)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
