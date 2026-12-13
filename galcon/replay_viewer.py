"""Galcon 2 style replay recording and viewer (glowing planets, triangle ship sprites, smoothed motion).

Works with both the local ``galcon.sim.GalconSim`` and the arena simulator, which share the planet and
fleet attributes used here (fleets carry per-ship ``units`` and ``unit_headings``).

Game record (one dict per game, JSON-serialisable)::

    {"title", "seed", "board", "players": [label_seat1, label_seat2], "focus": seat drawn in blue,
     "winner": 0 | 1 | 2, "ticks", "max_ticks", "width", "height",
     "planets": [{"id", "x", "y", "r", "prod"}],
     "frames": [{"p": [[owner, ships], ...], "f": [[fleet_id, owner, ships, target, [x, y, deg, ...]], ...]}]}

Ship counts are floored, never rounded up. ``render_replay_html`` inlines the games into one
self-contained HTML file, so it opens straight from disk.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Sequence

__all__ = ["planet_table", "snapshot_frame", "make_game_record", "render_replay_html"]


def planet_table(sim: Any) -> List[Dict[str, Any]]:
    """Static planet layout, in planet-id order (the order ``snapshot_frame`` uses)."""
    return [
        {
            "id": int(p.id),
            "x": round(float(p.x), 1),
            "y": round(float(p.y), 1),
            "r": round(float(p.radius), 1),
            "prod": int(round(float(p.production))),
        }
        for p in (sim.planets[i] for i in sorted(sim.planets))
    ]


def _unit_list(fl: Any) -> List[float]:
    units = fl.units or [[fl.x, fl.y]]
    heads = fl.unit_headings or [[1.0, 0.0]] * len(units)
    out: List[float] = []
    for (x, y), (hx, hy) in zip(units, heads):
        out += [round(float(x), 1), round(float(y), 1), int(round(math.degrees(math.atan2(hy, hx))))]
    return out


def snapshot_frame(sim: Any) -> Dict[str, Any]:
    """One tick: planet owners and floored ships, and every fleet with its ships' positions and headings."""
    return {
        "p": [[int(sim.planets[i].owner), int(math.floor(sim.planets[i].ships + 1e-9))] for i in sorted(sim.planets)],
        "f": [
            [int(fl.id), int(fl.owner), int(math.floor(fl.ships + 1e-9)), int(fl.target), _unit_list(fl)]
            for fl in sim.fleets.values()
        ],
    }


def make_game_record(
    sim: Any,
    planets: List[Dict[str, Any]],
    frames: List[Dict[str, Any]],
    *,
    players: Sequence[str],
    focus: int = 1,
    seed: int = 0,
    board: str = "",
    title: str = "",
) -> Dict[str, Any]:
    return {
        "title": str(title),
        "seed": int(seed),
        "board": str(board),
        "players": [str(players[0]), str(players[1])],
        "focus": int(focus),
        "winner": int(sim.winner()),
        "ticks": int(sim.tick),
        "max_ticks": int(sim.max_ticks),
        "width": float(sim.width),
        "height": float(sim.height),
        "planets": planets,
        "frames": frames,
    }


def render_replay_html(games: Sequence[Dict[str, Any]], *, title: str = "Galcon replays", subtitle: str = "") -> str:
    """Self-contained Galcon 2 style viewer for ``games`` (records from ``make_game_record``)."""
    data = json.dumps(list(games), separators=(",", ":")).replace("</", "<\\/")
    esc = lambda s: (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))
    return (
        _TEMPLATE.replace("__TITLE__", esc(title))
        .replace("__SUBTITLE__", esc(subtitle))
        .replace("__DATA__", data)
    )


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:dark;--bg:#080b14;--line:#232a3b;--ink:#e8ecf4;--mut:#93a0b8;--us:#45b8ff;--them:#ff6f5e;--neu:#5b6478}
*{box-sizing:border-box;min-width:0}
html,body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;overflow-x:clip}
main{padding:clamp(16px,3vw,32px) max(4vw,16px)}
.wrap{max-width:1240px;margin:0 auto}
h1{font-size:clamp(24px,3.6vw,38px);line-height:1.1;margin:0 0 6px}
.lede{color:var(--mut);margin:0 0 16px;max-width:75ch}
.games{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px}
.games button{font:inherit;font-size:14px;min-height:44px;padding:8px 14px;border-radius:10px;border:1px solid var(--line);background:#0f1422;color:var(--ink);cursor:pointer;text-align:left}
.games button[aria-pressed=true]{border-color:var(--us);background:#0f2236}
.games b{display:block;font-size:13px}
.games .win{color:#5ee0a0}.games .loss{color:var(--them)}
.stage{display:grid;grid-template-columns:minmax(0,1fr) 260px;gap:14px}
@media(max-width:820px){.stage{grid-template-columns:minmax(0,1fr)}}
.board{border:1px solid var(--line);border-radius:14px;overflow:hidden;background:#000}
canvas{display:block;width:100%;height:auto}
.side{display:grid;gap:10px;align-content:start}
.card{border:1px solid var(--line);border-radius:12px;padding:12px 14px;background:#0d1220}
.card h2{font-size:14px;font-weight:500;line-height:1.2;color:var(--mut);margin:0 0 8px}
.row{display:grid;grid-template-columns:auto 1fr auto;gap:8px;align-items:center;font-variant-numeric:tabular-nums;font-size:15px}
.row span:nth-child(2){overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.sw{width:10px;height:10px;border-radius:50%}
.big{font-weight:700;font-size:24px;line-height:1;font-variant-numeric:tabular-nums}
.bar{height:8px;border-radius:4px;background:var(--them);overflow:hidden;margin-top:6px}
.bar i{display:block;height:100%;background:var(--us)}
.ctrl{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:12px}
.ctrl button,.ctrl select{font:inherit;font-size:16px;min-height:44px;min-width:44px;padding:6px 12px;border-radius:10px;border:1px solid var(--line);background:#0f1422;color:var(--ink);cursor:pointer}
button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--us);outline-offset:2px}
#play{background:#1572b8;border-color:#1572b8;font-weight:600;min-width:84px}
input[type=range]{flex:1 1 200px;accent-color:var(--us);height:44px}
#tick{font-variant-numeric:tabular-nums;color:var(--mut);font-size:14px;min-width:92px}
#strip{display:block;width:100%;height:56px;margin-top:10px;border-radius:8px;background:#0d1220;border:1px solid var(--line)}
</style>
</head>
<body>
<main><div class="wrap">
  <h1>__TITLE__</h1>
  <p class="lede">__SUBTITLE__</p>
  <div class="games" id="games" role="group" aria-label="Choose a game"></div>
  <div class="stage">
    <div>
      <div class="board"><canvas id="cv" width="1236" height="824" role="img" aria-label="Game board: planets coloured by owner with ship counts, and triangle ships flying between them"></canvas></div>
      <div class="ctrl">
        <button id="play" type="button">Play</button>
        <button id="back" type="button" aria-label="Step back">&lsaquo;</button>
        <button id="fwd" type="button" aria-label="Step forward">&rsaquo;</button>
        <select id="speed" aria-label="Playback speed"><option value="4">0.5&times;</option><option value="8" selected>1&times;</option><option value="16">2&times;</option><option value="32">4&times;</option></select>
        <input id="seek" type="range" min="0" max="240" value="0" step="1" aria-label="Tick">
        <span id="tick">tick 0</span>
      </div>
      <canvas id="strip" width="1200" height="112" role="img" aria-label="Share of all ships held by each side over the game"></canvas>
    </div>
    <div class="side">
      <div class="card"><h2>Ships (planets + fleets)</h2>
        <div class="row"><span class="sw" style="background:var(--us)"></span><span id="lU"></span><span class="big" id="sU">0</span></div>
        <div class="row"><span class="sw" style="background:var(--them)"></span><span id="lT"></span><span class="big" id="sT">0</span></div>
        <div class="bar"><i id="sB" style="width:50%"></i></div></div>
      <div class="card"><h2>Production (planets owned)</h2>
        <div class="row"><span class="sw" style="background:var(--us)"></span><span id="nU"></span><span class="big" id="pU">0</span></div>
        <div class="row"><span class="sw" style="background:var(--them)"></span><span id="nT"></span><span class="big" id="pT">0</span></div>
        <div class="bar"><i id="pB" style="width:50%"></i></div></div>
      <div class="card"><h2>Result</h2><div id="res" class="big" style="font-size:20px">-</div><div id="resw" style="color:var(--mut);font-size:14px"></div></div>
    </div>
  </div>
</div></main>
<script id="replay-data" type="application/json">__DATA__</script>
<script>
{
const $ = (id) => document.getElementById(id);
const cv = $('cv'), ctx = cv.getContext('2d'), strip = $('strip'), sctx = strip.getContext('2d');
const css = getComputedStyle(document.documentElement);
const C = {us: css.getPropertyValue('--us').trim(), them: css.getPropertyValue('--them').trim(), neu: css.getPropertyValue('--neu').trim(), ink: '#e8ecf4'};
const games = JSON.parse($('replay-data').textContent);
let g = null, t = 0, playing = false, last = 0, shares = [];

const side = (owner) => owner === 0 ? 'neu' : (owner === g.focus ? 'us' : 'them');
const fmt = (n) => Math.floor(n).toLocaleString();
const label = (seat) => g.players[seat - 1];

function totals(fr) {
  const s = {us: 0, them: 0}, p = {us: 0, them: 0}, n = {us: 0, them: 0};
  fr.p.forEach(([o, ships], i) => { const k = side(o); if (k !== 'neu') { s[k] += ships; p[k] += g.planets[i].prod; n[k]++; } });
  fr.f.forEach(([, o, ships]) => { const k = side(o); if (k !== 'neu') s[k] += ships; });
  return {s, p, n};
}

function pick(i) {
  g = games[i]; planetCache.clear(); if (!g.frames[0].T) buildTracks(g); t = 0; playing = false; $('play').textContent = 'Play';
  document.querySelectorAll('#games button').forEach((b, j) => b.setAttribute('aria-pressed', String(j === i)));
  $('seek').max = g.frames.length - 1;
  shares = g.frames.map((fr) => { const {s} = totals(fr); return s.us / Math.max(1, s.us + s.them); });
  const opp = 3 - g.focus;
  $('lU').textContent = label(g.focus); $('lT').textContent = label(opp);
  $('res').textContent = g.winner === 0 ? 'Draw' : `${label(g.winner)} wins`;
  $('res').style.color = g.winner === g.focus ? '#5ee0a0' : (g.winner === 0 ? C.ink : C.them);
  $('resw').textContent = g.ticks < g.max_ticks ? `eliminated at tick ${g.ticks}` : `on score at the ${g.max_ticks}-tick limit`;
  drawStrip(); render();
}

// Procedural art: seeded value noise for a dim nebula backdrop and per-planet surface textures.
const hash = (x, y, sd) => { let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(sd, 1442695041); h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; };
function vnoise(x, y, sd) {
  const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi, u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
  const a = hash(xi, yi, sd), b = hash(xi + 1, yi, sd), c = hash(xi, yi + 1, sd), d = hash(xi + 1, yi + 1, sd);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
function fbm(x, y, sd, oct) { let f = 0, amp = 0.5, fr = 1; for (let o = 0; o < oct; o++) { f += amp * vnoise(x * fr, y * fr, sd + o * 17); fr *= 2; amp *= 0.5; } return f / (1 - Math.pow(0.5, oct)); }
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

let backdrop = null;
function buildBackdrop(W, H, sd) {
  const c = document.createElement('canvas'); c.width = W; c.height = H; const x = c.getContext('2d');
  const w = Math.ceil(W / 4), h = Math.ceil(H / 4), lo = document.createElement('canvas'); lo.width = w; lo.height = h;
  const lx = lo.getContext('2d'), img = lx.createImageData(w, h), D = img.data;
  const deep = [10, 8, 26], violet = [74, 28, 120], magenta = [150, 40, 140], blue = [30, 50, 130];
  for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) {
    const q = fbm(xx * 0.03, yy * 0.03, sd + 5, 3);
    const n = fbm(xx * 0.022 + 2.2 * q, yy * 0.022 - 1.6 * q, sd, 5), m = fbm(xx * 0.015, yy * 0.015, sd + 9, 3);
    const dens = smooth(0.42, 0.85, n), hot = smooth(0.55, 0.9, n) * smooth(0.45, 0.7, m);
    let col = mix(deep, mix(blue, violet, smooth(0.3, 0.7, m)), dens * 0.7);
    col = mix(col, magenta, hot * 0.5);
    const o = 4 * (yy * w + xx); D[o] = col[0]; D[o + 1] = col[1]; D[o + 2] = col[2]; D[o + 3] = 255;
  }
  lx.putImageData(img, 0, 0);
  x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high'; x.drawImage(lo, 0, 0, W, H);
  for (let i = 0; i < 260; i++) {
    const sx = hash(i, 1, sd) * W, sy = hash(i, 2, sd) * H, sr = 0.5 + hash(i, 3, sd) * 1.3, sa = 0.25 + hash(i, 4, sd) * 0.6;
    x.fillStyle = `rgba(215,225,255,${sa})`; x.beginPath(); x.arc(sx, sy, sr, 0, Math.PI * 2); x.fill();
  }
  return c;
}

const planetCache = new Map();
// A lit sphere: fBm surface, a few seeded craters, owner-tinted palette, soft terminator and limb.
function planetSprite(j, sideKey, rp) {
  const key = `${j}|${sideKey}|${Math.round(rp)}`;
  if (planetCache.has(key)) return planetCache.get(key);
  const S = Math.ceil(rp * 2) + 4, c = document.createElement('canvas'); c.width = c.height = S;
  const x = c.getContext('2d'), img = x.createImageData(S, S), D = img.data, sd = 1000 + j * 31;
  const craters = Array.from({length: 4 + Math.floor(hash(j, 7, 3) * 5)}, (_, i) => [hash(j, i, 11) * 1.4 - 0.7, hash(j, i, 12) * 1.4 - 0.7, 0.08 + hash(j, i, 13) * 0.18]);
  const owned = sideKey !== 'neu', base = rgb(C[sideKey]);
  const dark = owned ? base.map((v) => v * 0.22) : [26, 30, 42], light = owned ? mix(base, [255, 255, 255], 0.55) : [128, 136, 156];
  const L = [-0.5, -0.55, 0.67];
  for (let yy = 0; yy < S; yy++) for (let xx = 0; xx < S; xx++) {
    const nx = (xx + 0.5 - S / 2) / rp, ny = (yy + 0.5 - S / 2) / rp, d2 = nx * nx + ny * ny;
    if (d2 > 1.03) continue;
    const z = Math.sqrt(Math.max(0, 1 - d2)), tx = nx / (0.45 + 0.55 * z), ty = ny / (0.45 + 0.55 * z);
    let tv = fbm(tx * 1.8 + 3, ty * 1.8, sd, 5);
    if (owned) { const rdg = 1 - Math.abs(2 * fbm(tx * 2.6, ty * 2.6, sd + 3, 4) - 1); tv = 0.55 * tv + 0.6 * Math.pow(rdg, 6); }
    let cr = 0;
    for (const [cx, cy, crr] of craters) {
      const dd = Math.hypot(tx - cx, ty - cy) / crr;
      if (dd < 1.25) cr += dd < 1 ? -0.22 * (1 - dd * dd) : 0.12 * (1 - (dd - 1) / 0.25);
    }
    const lam = Math.max(0, nx * L[0] + ny * L[1] + z * L[2]), shade = 0.22 + 0.95 * lam;
    const col = mix(dark, light, Math.min(1, Math.max(0, tv + cr))).map((v) => Math.min(255, v * shade + (owned ? 18 * Math.pow(lam, 8) : 0)));
    const o = 4 * (yy * S + xx); D[o] = col[0]; D[o + 1] = col[1]; D[o + 2] = col[2];
    D[o + 3] = 255 * smooth(1.03, 0.97, d2);
  }
  x.putImageData(img, 0, 0);
  planetCache.set(key, c);
  return c;
}
const sprites = {};
function shipSprite(col) {
  if (sprites[col]) return sprites[col];
  const c = document.createElement('canvas'); c.width = c.height = 48; const x = c.getContext('2d');
  x.translate(24, 24); x.rotate(Math.PI / 2);
  const tri = () => { x.beginPath(); x.moveTo(0, -15); x.lineTo(11, 12); x.lineTo(-11, 12); x.closePath(); };
  x.shadowColor = col; x.shadowBlur = 8; x.strokeStyle = col; x.lineWidth = 4; x.lineJoin = 'miter'; tri(); x.stroke();
  x.shadowBlur = 0; x.strokeStyle = '#ffffffcc'; x.lineWidth = 1.2; tri(); x.stroke();
  return (sprites[col] = c);
}

const STEP = 10; // fleet speed 40 u/s * 0.25 s per tick
// Give every ship a persistent track id by matching it to its predicted spot in the previous frame.
function buildTracks(game) {
  let nextId = 0, prev = null;
  for (const fr of game.frames) {
    const T = new Map(), byFleet = new Map();
    if (prev) for (const [tid, v] of prev) { if (!byFleet.has(v[4])) byFleet.set(v[4], []); byFleet.get(v[4]).push([tid, v]); }
    for (const f of fr.f) {
      const a = f[4], cand = byFleet.get(f[0]) || [], pairs = [];
      for (let j = 0; j < a.length; j += 3)
        cand.forEach(([, v], c) => {
          const r = v[3] * Math.PI / 180, dx = v[1] + Math.cos(r) * STEP - a[j], dy = v[2] + Math.sin(r) * STEP - a[j + 1];
          const d = dx * dx + dy * dy; if (d < 625) pairs.push([d, j, c]);
        });
      pairs.sort((p, q) => p[0] - q[0]);
      const usedJ = new Set(), usedC = new Set(), tidOf = new Map();
      for (const [, j, c] of pairs) if (!usedJ.has(j) && !usedC.has(c)) { usedJ.add(j); usedC.add(c); tidOf.set(j, cand[c][0]); }
      for (let j = 0; j < a.length; j += 3) T.set(tidOf.has(j) ? tidOf.get(j) : nextId++, [f[1], a[j], a[j + 1], a[j + 2], f[0]]);
    }
    fr.T = prev = T;
  }
}

// Catmull-Rom through four frames per ship; heading follows the curve. New ships fade in, finished ones fade out.
function unitsAt(i, u) {
  const F = g.frames, n = F.length - 1, A = F[Math.max(0, i - 1)].T, B = F[i].T, Cc = F[Math.min(n, i + 1)].T, D = F[Math.min(n, i + 2)].T;
  const out = [], dir = (v) => { const r = v[3] * Math.PI / 180; return [Math.cos(r) * STEP, Math.sin(r) * STEP]; };
  const emit = (tid, p1, p2, alpha) => {
    const o = (p1 || p2)[0];
    if (!p1) { const [dx, dy] = dir(p2); p1 = [o, p2[1] - dx, p2[2] - dy, p2[3]]; }
    if (!p2) { const [dx, dy] = dir(p1); p2 = [o, p1[1] + dx, p1[2] + dy, p1[3]]; }
    const p0 = A.get(tid) || [o, 2 * p1[1] - p2[1], 2 * p1[2] - p2[2]];
    const p3 = D.get(tid) || [o, 2 * p2[1] - p1[1], 2 * p2[2] - p1[2]];
    const u2 = u * u, u3 = u2 * u;
    const cr = (k) => 0.5 * (2 * p1[k] + (-p0[k] + p2[k]) * u + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * u2 + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * u3);
    const dr = (k) => 0.5 * ((-p0[k] + p2[k]) + 2 * (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * u + 3 * (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * u2);
    const vx = dr(1), vy = dr(2);
    let ang;
    if (vx * vx + vy * vy > 4) ang = Math.atan2(vy, vx) * 180 / Math.PI;
    else { const d = ((p2[3] - p1[3] + 540) % 360) - 180; ang = p1[3] + d * u; }
    out.push([o, cr(1), cr(2), ang, alpha]);
  };
  for (const [tid, p1] of B) { const p2 = i < n ? Cc.get(tid) : p1; emit(tid, p1, p2, p2 ? 1 : 1 - u); }
  if (i < n && u > 0) for (const [tid, p2] of Cc) if (!B.has(tid)) emit(tid, null, p2, u);
  return out;
}

function render() {
  const i = Math.floor(t), u = t - i, fr = g.frames[i];
  const W = cv.width, H = cv.height, k = Math.min(W / g.width, H / g.height), ox = (W - g.width * k) / 2, oy = (H - g.height * k) / 2;
  const X = (x) => ox + x * k, Y = (y) => oy + y * k;
  if (!backdrop) backdrop = buildBackdrop(W, H, 7);
  ctx.drawImage(backdrop, 0, 0);
  g.planets.forEach((p, j) => {
    const [o, ships] = fr.p[j], col = C[side(o)], r = Math.max(6, p.r * k);
    const px = X(p.x), py = Y(p.y);
    const glow = ctx.createRadialGradient(px, py, r * 0.9, px, py, r * 1.45);
    glow.addColorStop(0, col + (o === 0 ? '24' : '70')); glow.addColorStop(1, col + '00');
    ctx.fillStyle = glow; ctx.beginPath(); ctx.arc(px, py, r * 1.45, 0, Math.PI * 2); ctx.fill();
    ctx.drawImage(planetSprite(j, side(o), r), px - (Math.ceil(r * 2) + 4) / 2, py - (Math.ceil(r * 2) + 4) / 2);
    ctx.beginPath(); ctx.arc(px, py, r + 1, 0, Math.PI * 2);
    if (o === 0) { ctx.strokeStyle = '#c4cce099'; ctx.lineWidth = 1.5; ctx.stroke(); }
    else { ctx.save(); ctx.shadowColor = col; ctx.shadowBlur = 14; ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.stroke(); ctx.restore(); }
    ctx.font = `700 ${Math.max(13, Math.min(24, r * 0.8))}px system-ui, sans-serif`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.lineWidth = 3; ctx.strokeStyle = '#000000aa'; ctx.strokeText(String(Math.floor(ships)), px, py);
    ctx.fillStyle = '#fff'; ctx.fillText(String(Math.floor(ships)), px, py);
  });
  const size = Math.max(16, 11 * k);
  for (const [o, x, y, ang, alpha] of unitsAt(i, u)) {
    const sp = shipSprite(side(o) === 'us' ? C.us : C.them);
    ctx.save(); ctx.globalAlpha = alpha; ctx.translate(X(x), Y(y)); ctx.rotate(ang * Math.PI / 180);
    ctx.drawImage(sp, -size / 2, -size / 2, size, size); ctx.restore();
  }
  const left = Math.max(0, (g.max_ticks - t) * 0.25), mm = Math.floor(left / 60), ss = Math.floor(left % 60);
  ctx.font = `600 ${Math.round(18 + 4 * k)}px system-ui, sans-serif`; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  ctx.lineWidth = 4; ctx.strokeStyle = '#000000aa'; ctx.strokeText(`${mm}:${String(ss).padStart(2, '0')}`, W / 2, 10);
  ctx.fillStyle = '#ffffffe6'; ctx.fillText(`${mm}:${String(ss).padStart(2, '0')}`, W / 2, 10);
  const {s, p, n} = totals(fr);
  $('sU').textContent = fmt(s.us); $('sT').textContent = fmt(s.them);
  $('pU').textContent = fmt(p.us); $('pT').textContent = fmt(p.them);
  $('nU').textContent = `${label(g.focus)} · ${n.us} planets`; $('nT').textContent = `${label(3 - g.focus)} · ${n.them} planets`;
  $('sB').style.width = (100 * s.us / Math.max(1, s.us + s.them)) + '%';
  $('pB').style.width = (100 * p.us / Math.max(1, p.us + p.them)) + '%';
  $('seek').value = i; $('tick').textContent = `tick ${i} / ${g.frames.length - 1}`;
  drawStrip(i);
}

function drawStrip(i) {
  const W = strip.width, H = strip.height, n = Math.max(1, shares.length - 1);
  sctx.clearRect(0, 0, W, H);
  sctx.fillStyle = C.them; sctx.fillRect(0, 0, W, H);
  sctx.fillStyle = C.us; sctx.beginPath(); sctx.moveTo(0, H);
  shares.forEach((v, j) => sctx.lineTo(j / n * W, H - v * H)); sctx.lineTo(W, H); sctx.closePath(); sctx.fill();
  sctx.strokeStyle = '#ffffff55'; sctx.setLineDash([6, 6]); sctx.beginPath(); sctx.moveTo(0, H / 2); sctx.lineTo(W, H / 2); sctx.stroke(); sctx.setLineDash([]);
  if (i !== undefined) { sctx.fillStyle = '#fff'; sctx.fillRect(i / n * W - 2, 0, 4, H); }
}

function loop(ts) {
  if (!playing) return;
  const dt = last ? (ts - last) / 1000 : 0; last = ts;
  t = Math.min(g.frames.length - 1, t + dt * Number($('speed').value));
  if (t >= g.frames.length - 1) { playing = false; $('play').textContent = 'Replay'; }
  render();
  if (playing) requestAnimationFrame(loop);
}

$('play').addEventListener('click', () => {
  if (!g) return;
  if (t >= g.frames.length - 1) t = 0;
  playing = !playing; $('play').textContent = playing ? 'Pause' : 'Play'; last = 0;
  if (playing) requestAnimationFrame(loop);
});
const stop = () => { playing = false; $('play').textContent = 'Play'; };
$('back').addEventListener('click', () => { if (!g) return; stop(); t = Math.max(0, Math.ceil(t) - 1); render(); });
$('fwd').addEventListener('click', () => { if (!g) return; stop(); t = Math.min(g.frames.length - 1, Math.floor(t) + 1); render(); });
$('seek').addEventListener('input', (e) => { if (!g) return; t = Number(e.target.value); render(); });
addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if (e.key === ' ') { e.preventDefault(); $('play').click(); }
  if (e.key === 'ArrowRight') $('fwd').click();
  if (e.key === 'ArrowLeft') $('back').click();
});

games.forEach((x, i) => {
  const b = document.createElement('button'); b.type = 'button'; b.setAttribute('aria-pressed', 'false');
  const head = document.createElement('b'), focusWon = x.winner === x.focus;
  head.className = x.winner !== 0 && !focusWon ? 'loss' : 'win';
  head.textContent = `${x.winner === 0 ? 'Draw' : (focusWon ? 'Win' : 'Loss')} · ${x.ticks < x.max_ticks ? 'elimination' : 'on score'}`;
  b.append(head, x.title || `Map ${x.seed} · ${x.players[x.focus - 1]} as player ${x.focus}`);
  b.addEventListener('click', () => pick(i));
  $('games').append(b);
});
if (games.length) pick(0);
}
</script>
</body>
</html>
"""
