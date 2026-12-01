"""Zero-dependency local browser UI for playing Galcon in real time against any built-in bot.

Usage:
    python3 -m galcon.play --bot easy
    python3 -m galcon.play --bot random --arena compact6 --port 8765
    python3 -m galcon.play --bot w31_search --arena standard18
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional

from galcon.gbots_client import BOT_ALIASES, list_bots, load_bot
from galcon.sim import GalconSim, Order, RedirOrder, SendOrder

ARENA_PRESETS: Dict[str, Dict[str, Any]] = {
    "compact6": {"num_planets": 6, "width": 220.0, "height": 220.0, "symmetric": False, "max_ticks": 160},
    "standard18": {"num_planets": 18, "width": 400.0, "height": 240.0, "symmetric": True, "max_ticks": 260},
    "large24": {"num_planets": 24, "width": 560.0, "height": 340.0, "symmetric": False, "max_ticks": 320},
}


class PlaySession:
    """Thread-safe human (player 1) vs. bot (player 2) Galcon match controller."""

    def __init__(self, bot_name: str = "easy", arena: str = "standard18", seed: Optional[int] = None) -> None:
        self._lock = threading.Lock()
        self._bot_cache: Dict[str, Callable[[GalconSim, int], List[Order]]] = {}
        self.bot_name = bot_name
        self.arena = arena
        self.seed = 0
        self.sim: GalconSim
        self._pending_human: List[Order] = []
        self.last_bot_ms: float = 0.0
        self.new_game(bot_name=bot_name, arena=arena, seed=seed)

    def _get_bot(self, name: str) -> Callable[[GalconSim, int], List[Order]]:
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
        with self._lock:
            if bot_name:
                if bot_name not in BOT_ALIASES:
                    raise ValueError(f"Unknown bot alias {bot_name!r}")
                self.bot_name = bot_name
            if arena:
                if arena not in ARENA_PRESETS:
                    raise ValueError(f"Unknown arena {arena!r}")
                self.arena = arena
            self.seed = int(seed) if seed is not None else random.randint(1, 999_999)
            ap = ARENA_PRESETS[self.arena]
            self.sim = GalconSim.create(
                seed=self.seed,
                num_planets=int(ap["num_planets"]),
                width=float(ap["width"]),
                height=float(ap["height"]),
                symmetric=bool(ap["symmetric"]),
                max_ticks=int(ap["max_ticks"]),
            )
            self._pending_human = []
            self.last_bot_ms = 0.0
            # Pre-load chosen bot eagerly so tick 0 doesn't stall on weights load
            self._get_bot(self.bot_name)
            return self._snapshot_locked()

    def queue_send(self, src_ids: List[int], dst_id: int, percent: int) -> int:
        pct = max(1, min(100, int(percent)))
        added = 0
        with self._lock:
            if self.sim.done:
                return 0
            if int(dst_id) not in self.sim.planets:
                return 0
            for sid in src_ids:
                p = self.sim.planets.get(int(sid))
                if p is not None and p.owner == 1 and int(sid) != int(dst_id):
                    self._pending_human.append(SendOrder(int(sid), int(dst_id), pct))
                    added += 1
        return added

    def queue_redir(self, fleet_ids: List[int], dst_id: int) -> int:
        added = 0
        with self._lock:
            if self.sim.done or int(dst_id) not in self.sim.planets:
                return 0
            for fid in fleet_ids:
                fl = self.sim.fleets.get(int(fid))
                if fl is not None and fl.owner == 1 and fl.target != int(dst_id):
                    self._pending_human.append(RedirOrder(int(fid), int(dst_id)))
                    added += 1
        return added

    def step(self) -> Dict[str, Any]:
        with self._lock:
            if not self.sim.done:
                human_orders = self._pending_human
                self._pending_human = []
                bot_fn = self._get_bot(self.bot_name)
                t0 = time.perf_counter()
                bot_orders = bot_fn(self.sim, 2)
                self.last_bot_ms = (time.perf_counter() - t0) * 1000.0
                self.sim.step({1: human_orders, 2: bot_orders})
            return self._snapshot_locked()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> Dict[str, Any]:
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
        fleets = [
            {
                "id": fl.id,
                "owner": fl.owner,
                "ships": round(fl.ships, 1),
                "x": round(fl.x, 2),
                "y": round(fl.y, 2),
                "src": fl.source,
                "dst": fl.target,
            }
            for fl in sorted(s.fleets.values(), key=lambda f: f.id)
        ]
        return {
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
            "bots": list_bots(),
        }


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Galcon AI — Local Play</title>
<style>
  :root {
    --bg: #0b1120; --card: #111827; --border: #1f2937; --text: #f1f5f9;
    --muted: #94a3b8; --p1: #38bdf8; --p2: #f87171; --neu: #64748b; --ok: #34d399;
  }
  * { box-sizing: border-box; user-select: none; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
  .wrap { max-width: 1000px; margin: 0 auto; padding: 14px; }
  .bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; margin-bottom: 10px; }
  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .title { font-size: 16px; font-weight: 700; }
  select, button, input[type=range] { font: inherit; font-size: 12.5px; }
  select, button { padding: 6px 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--card); color: var(--text); cursor: pointer; }
  button.primary { background: #0284c7; border-color: #0284c7; font-weight: 600; }
  button.active { border-color: var(--p1); color: var(--p1); }
  .hud { display: grid; grid-template-columns: 1fr auto 1fr; gap: 10px; align-items: center; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 8px 14px; margin-bottom: 10px; font-size: 13px; }
  .p1 { color: var(--p1); font-weight: 700; }
  .p2 { color: var(--p2); font-weight: 700; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; }
  .stage { position: relative; }
  canvas { width: 100%; height: auto; display: block; border-radius: 12px; border: 1px solid var(--border); background: radial-gradient(circle at 50% 50%, #111c33 0%, #070b14 100%); cursor: crosshair; }
  .banner { position: absolute; inset: 0; display: none; align-items: center; justify-content: center; background: rgba(7,11,20,0.68); border-radius: 12px; flex-direction: column; gap: 10px; }
  .banner.show { display: flex; }
  .banner h2 { margin: 0; font-size: 28px; }
  .controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; margin-top: 10px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 8px 12px; font-size: 12.5px; }
  .help { color: var(--muted); font-size: 12px; margin-top: 8px; line-height: 1.5; }
  kbd { background: #1e293b; border: 1px solid #334155; border-radius: 4px; padding: 1px 5px; font-family: monospace; color: var(--text); }
</style>
</head>
<body>
<div class="wrap">
  <div class="bar">
    <div class="title">Galcon AI &middot; Local Play</div>
    <div class="row">
      <label>Bot:
        <select id="botSel"></select>
      </label>
      <label>Map:
        <select id="arenaSel">
          <option value="compact6">Compact 6pl</option>
          <option value="standard18" selected>Standard 18pl</option>
          <option value="large24">Large 24pl</option>
        </select>
      </label>
      <button id="newBtn" class="primary">New Match</button>
    </div>
  </div>

  <div class="hud">
    <div><span class="p1">YOU (Blue)</span> &nbsp;<span id="p1Stats" class="mono"></span></div>
    <div class="mono" style="text-align:center;color:var(--muted)" id="midStats">Tick 0</div>
    <div style="text-align:right"><span id="p2Stats" class="mono"></span> &nbsp;<span class="p2" id="botLbl">BOT (Red)</span></div>
  </div>

  <div class="stage">
    <canvas id="cv" width="960" height="580"></canvas>
    <div id="banner" class="banner">
      <h2 id="bannerTxt">Victory!</h2>
      <button id="againBtn" class="primary">Play Again</button>
    </div>
  </div>

  <div class="controls">
    <div class="row">
      <span>Send %: <strong id="pctVal" class="mono">50%</strong></span>
      <input id="pctRng" type="range" min="10" max="100" step="5" value="50" />
      <button id="allBtn">Select All (<kbd>A</kbd>)</button>
      <button id="clrBtn">Clear (<kbd>Esc</kbd>)</button>
    </div>
    <div class="row">
      <button id="pauseBtn">Pause (<kbd>Space</kbd>)</button>
      <button id="stepBtn">Step</button>
      <label>Speed:
        <select id="spdSel">
          <option value="500">0.5&times; (chill)</option>
          <option value="250" selected>1&times; (real-time)</option>
          <option value="140">1.8&times; (fast)</option>
        </select>
      </label>
    </div>
  </div>

  <div class="help">
    <strong>Controls:</strong> Click a blue planet (or drag a box) to select &middot; Click any target planet to <strong>/SEND</strong> &middot;
    Click a flying blue fleet then click a planet to <strong>/REDIR</strong> &middot;
    Scroll wheel or press <kbd>1</kbd>&ndash;<kbd>9</kbd>/<kbd>0</kbd> to set send % (10%&ndash;100%) &middot; Double-click selects all your planets.
  </div>
</div>

<script>
const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
const botSel = document.getElementById("botSel");
const arenaSel = document.getElementById("arenaSel");
const pctRng = document.getElementById("pctRng");
const pctVal = document.getElementById("pctVal");
const spdSel = document.getElementById("spdSel");
const pauseBtn = document.getElementById("pauseBtn");
const banner = document.getElementById("banner");
const bannerTxt = document.getElementById("bannerTxt");

let state = null;
let paused = false;
let stepping = false;
let timer = null;
let sendPct = 50;
let selPlanets = new Set();
let selFleets = new Set();
let dragStart = null;
let dragCur = null;
let hoverPos = null;

function setPct(v) {
  sendPct = Math.max(10, Math.min(100, Math.round(v / 5) * 5));
  pctRng.value = sendPct;
  pctVal.textContent = sendPct + "%";
}
pctRng.oninput = () => setPct(Number(pctRng.value));

function worldToCanvas(x, y) {
  const pad = 28;
  const sx = (cv.width - pad * 2) / state.width;
  const sy = (cv.height - pad * 2) / state.height;
  const s = Math.min(sx, sy);
  const ox = (cv.width - state.width * s) * 0.5;
  const oy = (cv.height - state.height * s) * 0.5;
  return { x: ox + x * s, y: oy + y * s, s, ox, oy };
}

function canvasToWorld(cx, cy) {
  const pad = 28;
  const sx = (cv.width - pad * 2) / state.width;
  const sy = (cv.height - pad * 2) / state.height;
  const s = Math.min(sx, sy);
  const ox = (cv.width - state.width * s) * 0.5;
  const oy = (cv.height - state.height * s) * 0.5;
  return { x: (cx - ox) / s, y: (cy - oy) / s, s };
}

function eventCanvasPos(ev) {
  const r = cv.getBoundingClientRect();
  return { x: (ev.clientX - r.left) * (cv.width / r.width), y: (ev.clientY - r.top) * (cv.height / r.height) };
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

function applyState(st) {
  state = st;
  populateBots(st.bots, st.bot);
  arenaSel.value = st.arena;
  // Prune selections no longer owned by human
  const myP = new Set(st.planets.filter(p => p.owner === 1).map(p => p.id));
  const myF = new Set(st.fleets.filter(f => f.owner === 1).map(f => f.id));
  for (const id of [...selPlanets]) if (!myP.has(id)) selPlanets.delete(id);
  for (const id of [...selFleets]) if (!myF.has(id)) selFleets.delete(id);

  document.getElementById("p1Stats").textContent = `${st.p1_planets}pl · ${Math.round(st.p1_ships)}sh · ${st.p1_prod}p`;
  document.getElementById("p2Stats").textContent = `${st.p2_planets}pl · ${Math.round(st.p2_ships)}sh · ${st.p2_prod}p`;
  document.getElementById("botLbl").textContent = `${st.bot.toUpperCase()} (Red)`;
  document.getElementById("midStats").textContent = `Tick ${st.tick}/${st.max_ticks} · bot ${st.bot_ms} ms`;

  if (st.done) {
    banner.classList.add("show");
    bannerTxt.textContent = st.winner === 1 ? "You Win!" : (st.winner === 2 ? `${st.bot} Wins` : "Draw");
    bannerTxt.style.color = st.winner === 1 ? "var(--ok)" : (st.winner === 2 ? "var(--p2)" : "var(--text)");
  } else {
    banner.classList.remove("show");
  }
  draw();
}

function draw() {
  if (!state) return;
  ctx.clearRect(0, 0, cv.width, cv.height);
  const byId = new Map(state.planets.map(p => [p.id, p]));

  // Subtle aim preview lines from selected planets/fleets to hovered planet
  if (hoverPos && (selPlanets.size > 0 || selFleets.size > 0)) {
    const tgt = hitPlanet(hoverPos.x, hoverPos.y);
    if (tgt) {
      const tp = worldToCanvas(tgt.x, tgt.y);
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
      for (const sid of selPlanets) {
        if (sid === tgt.id) continue;
        const sp = byId.get(sid);
        if (!sp) continue;
        const sc = worldToCanvas(sp.x, sp.y);
        ctx.beginPath(); ctx.moveTo(sc.x, sc.y); ctx.lineTo(tp.x, tp.y); ctx.stroke();
      }
      ctx.strokeStyle = "rgba(192, 132, 252, 0.7)";
      for (const fid of selFleets) {
        const fl = state.fleets.find(f => f.id === fid);
        if (!fl) continue;
        const fc = worldToCanvas(fl.x, fl.y);
        ctx.beginPath(); ctx.moveTo(fc.x, fc.y); ctx.lineTo(tp.x, tp.y); ctx.stroke();
      }
      ctx.restore();
    }
  }

  // Fleets
  for (const fl of state.fleets) {
    const fc = worldToCanvas(fl.x, fl.y);
    const dst = byId.get(fl.dst);
    const col = fl.owner === 1 ? "#38bdf8" : "#f87171";
    if (dst) {
      const dc = worldToCanvas(dst.x, dst.y);
      ctx.beginPath();
      ctx.moveTo(fc.x, fc.y);
      ctx.lineTo(dc.x, dc.y);
      ctx.strokeStyle = fl.owner === 1 ? "rgba(56,189,248,0.18)" : "rgba(248,113,113,0.18)";
      ctx.lineWidth = 1.1;
      ctx.stroke();
    }
    const r = Math.max(4.5, Math.min(11, 3.2 + Math.sqrt(fl.ships) * 0.85));
    if (selFleets.has(fl.id)) {
      ctx.beginPath(); ctx.arc(fc.x, fc.y, r + 4, 0, Math.PI * 2);
      ctx.strokeStyle = "#c084fc"; ctx.lineWidth = 2; ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(fc.x, fc.y, r, 0, Math.PI * 2);
    ctx.fillStyle = col; ctx.fill();
    ctx.fillStyle = "#0b1120";
    ctx.font = "bold 9px monospace";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(Math.round(fl.ships), fc.x, fc.y + 0.5);
  }

  // Planets
  for (const p of state.planets) {
    const pc = worldToCanvas(p.x, p.y);
    const rad = Math.max(11, p.r * pc.s);
    const col = p.owner === 1 ? "#0284c7" : (p.owner === 2 ? "#dc2626" : "#475569");
    const rim = p.owner === 1 ? "#7dd3fc" : (p.owner === 2 ? "#fca5a5" : "#94a3b8");

    if (selPlanets.has(p.id)) {
      ctx.beginPath(); ctx.arc(pc.x, pc.y, rad + 5.5, 0, Math.PI * 2);
      ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.6; ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(pc.x, pc.y, rad, 0, Math.PI * 2);
    ctx.fillStyle = col; ctx.fill();
    ctx.strokeStyle = rim; ctx.lineWidth = 1.8; ctx.stroke();

    ctx.fillStyle = "#ffffff";
    ctx.font = `bold ${Math.max(11, Math.min(15, rad * 0.68))}px monospace`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(Math.floor(p.ships), pc.x, pc.y - 1);
  }

  // Selection drag box
  if (dragStart && dragCur) {
    const x = Math.min(dragStart.x, dragCur.x), y = Math.min(dragStart.y, dragCur.y);
    const w = Math.abs(dragCur.x - dragStart.x), h = Math.abs(dragCur.y - dragStart.y);
    if (w > 6 || h > 6) {
      ctx.fillStyle = "rgba(56,189,248,0.14)";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.4;
      ctx.fillRect(x, y, w, h);
      ctx.strokeRect(x, y, w, h);
    }
  }
}

function hitPlanet(cx, cy) {
  if (!state) return null;
  let best = null, bestD = 1e9;
  for (const p of state.planets) {
    const pc = worldToCanvas(p.x, p.y);
    const rad = Math.max(13, p.r * pc.s + 4);
    const d = Math.hypot(cx - pc.x, cy - pc.y);
    if (d <= rad && d < bestD) { best = p; bestD = d; }
  }
  return best;
}

function hitFleet(cx, cy) {
  if (!state) return null;
  let best = null, bestD = 1e9;
  for (const fl of state.fleets) {
    if (fl.owner !== 1) continue;
    const fc = worldToCanvas(fl.x, fl.y);
    const d = Math.hypot(cx - fc.x, cy - fc.y);
    if (d <= 14 && d < bestD) { best = fl; bestD = d; }
  }
  return best;
}

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body) } : {});
  return await r.json();
}

async function sendOrdersTo(dstId) {
  if (selPlanets.size > 0) {
    await api("/api/order", { type: "send", srcs: [...selPlanets], dst: dstId, percent: sendPct });
  }
  if (selFleets.size > 0) {
    await api("/api/order", { type: "redir", fleets: [...selFleets], dst: dstId });
    selFleets.clear();
  }
  draw();
}

cv.addEventListener("mousedown", (ev) => {
  if (ev.button !== 0 || !state) return;
  dragStart = eventCanvasPos(ev);
  dragCur = dragStart;
});

cv.addEventListener("mousemove", (ev) => {
  hoverPos = eventCanvasPos(ev);
  if (dragStart) dragCur = hoverPos;
  draw();
});

cv.addEventListener("mouseup", async (ev) => {
  if (!dragStart || !state) return;
  const end = eventCanvasPos(ev);
  const dist = Math.hypot(end.x - dragStart.x, end.y - dragStart.y);
  const box = {
    x0: Math.min(dragStart.x, end.x), y0: Math.min(dragStart.y, end.y),
    x1: Math.max(dragStart.x, end.x), y1: Math.max(dragStart.y, end.y),
  };
  dragStart = null; dragCur = null;

  if (dist > 10) {
    if (!ev.shiftKey) { selPlanets.clear(); selFleets.clear(); }
    for (const p of state.planets) {
      if (p.owner !== 1) continue;
      const pc = worldToCanvas(p.x, p.y);
      if (pc.x >= box.x0 && pc.x <= box.x1 && pc.y >= box.y0 && pc.y <= box.y1) selPlanets.add(p.id);
    }
    if (selPlanets.size === 0) {
      for (const fl of state.fleets) {
        if (fl.owner !== 1) continue;
        const fc = worldToCanvas(fl.x, fl.y);
        if (fc.x >= box.x0 && fc.x <= box.x1 && fc.y >= box.y0 && fc.y <= box.y1) selFleets.add(fl.id);
      }
    }
    draw();
    return;
  }

  const p = hitPlanet(end.x, end.y);
  if (p) {
    if (p.owner === 1) {
      if (ev.shiftKey) {
        if (selPlanets.has(p.id)) selPlanets.delete(p.id); else selPlanets.add(p.id);
      } else if (selPlanets.size > 0 && !selPlanets.has(p.id)) {
        await sendOrdersTo(p.id);
      } else if (selFleets.size > 0) {
        await sendOrdersTo(p.id);
      } else {
        selPlanets.clear(); selPlanets.add(p.id);
      }
    } else if (selPlanets.size > 0 || selFleets.size > 0) {
      await sendOrdersTo(p.id);
    }
    draw();
    return;
  }

  const fl = hitFleet(end.x, end.y);
  if (fl) {
    if (!ev.shiftKey) { selPlanets.clear(); selFleets.clear(); }
    selFleets.add(fl.id);
    draw();
    return;
  }

  selPlanets.clear(); selFleets.clear(); draw();
});

cv.addEventListener("dblclick", () => {
  if (!state) return;
  selPlanets = new Set(state.planets.filter(p => p.owner === 1).map(p => p.id));
  selFleets.clear();
  draw();
});

cv.addEventListener("wheel", (ev) => {
  ev.preventDefault();
  setPct(sendPct + (ev.deltaY < 0 ? 5 : -5));
}, { passive: false });

document.addEventListener("keydown", (ev) => {
  if (ev.key >= "1" && ev.key <= "9") setPct(Number(ev.key) * 10);
  else if (ev.key === "0") setPct(100);
  else if (ev.key === " ") { ev.preventDefault(); togglePause(); }
  else if (ev.key === "Escape") { selPlanets.clear(); selFleets.clear(); draw(); }
  else if (ev.key.toLowerCase() === "a" && state) {
    selPlanets = new Set(state.planets.filter(p => p.owner === 1).map(p => p.id));
    selFleets.clear(); draw();
  }
});

function togglePause() {
  paused = !paused;
  pauseBtn.textContent = paused ? "Resume (Space)" : "Pause (Space)";
  pauseBtn.classList.toggle("active", paused);
}

async function tickOnce() {
  if (stepping || !state || state.done) return;
  stepping = true;
  try {
    const st = await api("/api/step", {});
    applyState(st);
  } finally {
    stepping = false;
  }
}

function restartLoop() {
  if (timer) clearInterval(timer);
  timer = setInterval(() => { if (!paused) tickOnce(); }, Number(spdSel.value));
}

async function startNew() {
  selPlanets.clear(); selFleets.clear();
  const st = await api("/api/new", { bot: botSel.value || undefined, arena: arenaSel.value });
  paused = false;
  pauseBtn.textContent = "Pause (Space)";
  pauseBtn.classList.remove("active");
  applyState(st);
}

document.getElementById("newBtn").onclick = startNew;
document.getElementById("againBtn").onclick = startNew;
botSel.onchange = startNew;
arenaSel.onchange = startNew;
spdSel.onchange = restartLoop;
pauseBtn.onclick = togglePause;
document.getElementById("stepBtn").onclick = () => { paused = true; pauseBtn.textContent = "Resume (Space)"; tickOnce(); };
document.getElementById("allBtn").onclick = () => {
  if (!state) return;
  selPlanets = new Set(state.planets.filter(p => p.owner === 1).map(p => p.id));
  selFleets.clear(); draw();
};
document.getElementById("clrBtn").onclick = () => { selPlanets.clear(); selFleets.clear(); draw(); };

api("/api/state").then((st) => { applyState(st); restartLoop(); });
</script>
</body>
</html>
"""


def make_handler(session: PlaySession):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Dict[str, Any], code: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                raw = _HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/api/state":
                self._send_json(session.snapshot())
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send_json({"error": "invalid json"}, HTTPStatus.BAD_REQUEST)
                return

            if self.path == "/api/step":
                self._send_json(session.step())
                return
            if self.path == "/api/new":
                try:
                    st = session.new_game(
                        bot_name=body.get("bot"),
                        arena=body.get("arena"),
                        seed=body.get("seed"),
                    )
                    self._send_json(st)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            if self.path == "/api/order":
                otype = body.get("type")
                if otype == "send":
                    n = session.queue_send(body.get("srcs", []), int(body.get("dst", -1)), int(body.get("percent", 50)))
                    self._send_json({"queued": n})
                    return
                if otype == "redir":
                    n = session.queue_redir(body.get("fleets", []), int(body.get("dst", -1)))
                    self._send_json({"queued": n})
                    return
                self._send_json({"error": "unknown order type"}, HTTPStatus.BAD_REQUEST)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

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
    server = ThreadingHTTPServer((args.host, int(args.port)), make_handler(session))
    url = f"http://{args.host}:{args.port}"
    print(f"Galcon Local Play running at {url}  (bot={args.bot}, arena={args.arena}, Ctrl+C to quit)", flush=True)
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
