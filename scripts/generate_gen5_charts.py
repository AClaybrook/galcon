"""Generate static SVG charts for the Galcon AI Gen 5 README directly from the official BT ladder JSONs.

Usage:
    python3 scripts/generate_gen5_charts.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS = REPO_ROOT / "docs"

LADDER_FILES = {
    "Compact 6pl": DOCS / "galcon_ladder_compact6.json",
    "Standard 18pl": DOCS / "galcon_unified_ladder.json",
    "Large 24pl": DOCS / "galcon_ladder_large24.json",
}


def load_ladders() -> Tuple[Dict[str, Dict[str, Tuple[float, float]]], Dict[str, Dict[str, float]]]:
    """Return per-arena (elo, std) ratings anchored at bot:classic=1200 and mean ms/tick latencies."""
    ratings: Dict[str, Dict[str, Tuple[float, float]]] = {}
    latencies: Dict[str, Dict[str, float]] = {}
    for arena, path in LADDER_FILES.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        est = data["estimates"]
        classic = float(est["bot:classic"]["elo"])
        shift = 1200.0 - classic
        ratings[arena] = {
            bot: (float(info["elo"]) + shift, float(info["elo_std"]))
            for bot, info in est.items()
        }
        latencies[arena] = {
            bot: (float(s["sum"]) / max(1, int(s["count"])))
            for bot, s in data.get("latency_stats", {}).items()
        }
    return ratings, latencies


def overall_elo(ratings: Dict[str, Dict[str, Tuple[float, float]]], bot: str) -> Tuple[float, float]:
    vals = [ratings[a][bot][0] for a in LADDER_FILES]
    stds = [ratings[a][bot][1] for a in LADDER_FILES]
    mean = sum(vals) / len(vals)
    comb_std = math.sqrt(sum(s * s for s in stds)) / len(stds)
    return mean, comb_std


def build_progression_svg(ratings: Dict[str, Dict[str, Tuple[float, float]]]) -> str:
    W, H = 860, 420
    pad_l, pad_r, pad_t, pad_b = 76, 175, 62, 58
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    ymin, ymax = 1150.0, 2040.0

    def sx(idx: float, n: int) -> float:
        return pad_l + (idx / max(1, n - 1)) * pw

    def sy(elo: float) -> float:
        return pad_t + (ymax - elo) / (ymax - ymin) * ph

    pure_series = [
        ("Gen 3", "gen3_pure"),
        ("Gen 4", "gen4_pure"),
        ("W18", "w18_pure"),
        ("W20", "w20_pure"),
        ("W21", "w21_pure"),
        ("W24", "w24_pure"),
        ("W30\n(3-tier)", "w30_pure"),
    ]
    # Search points aligned on the same wave timeline
    search_x_map = {
        "w14_search": 1.5,
        "w18_search": 2.0,
        "w19_search": 2.6,
        "w20_search": 3.0,
        "w22_search": 4.0,
        "w25_search": 5.0,
    }
    search_labels = {
        "w14_search": ("W14", -8, -12),
        "w18_search": ("W18", -12, -13),
        "w19_search": ("W19", 0, -14),
        "w20_search": ("W20", 12, -14),
        "w22_search": ("W22", 0, -14),
        "w25_search": ("W25", -10, -14),
    }

    # Effective w31_search 3-size mean: Compact w31_search + bit-identical w25_search on Std/Large
    w31_eff = (
        ratings["Compact 6pl"]["w31_search"][0]
        + ratings["Standard 18pl"]["w25_search"][0]
        + ratings["Large 24pl"]["w25_search"][0]
    ) / 3.0

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; }",
        "  .title { font-size: 16px; font-weight: 700; fill: #0f172a; }",
        "  .sub { font-size: 11.5px; fill: #475569; }",
        "  .axis { font-size: 11px; fill: #475569; }",
        "  .lbl { font-size: 10.5px; font-weight: 600; }",
        "  .ref { font-size: 10.5px; font-weight: 600; }",
        "</style>",
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>',
        '<text x="24" y="28" class="title">Galcon AI Progression: Overall Cross-Map Bradley-Terry Elo (Gen 3 &#x2192; Wave 31)</text>',
        '<text x="24" y="46" class="sub">3,976 real-C++ games across Compact 6pl + Standard 18pl + Large 24pl &#xB7; Anchored at bot:classic = 1200</text>',
    ]

    # Gridlines & Y labels
    for tick in range(1200, 2050, 100):
        y = sy(float(tick))
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end" class="axis">{tick}</text>')

    # X axis baseline
    lines.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="#cbd5e1" stroke-width="1.2"/>')

    # Reference Lua boss lines
    refs = [
        ("bot:sparky", "Sparky v1.6", "#dc2626"),
        ("bot:waffle", "Waffle3z-GA", "#d97706"),
        ("bot:esparan", "EsparanBot v0.2", "#7c3aed"),
        ("bot:classic", "Classic", "#64748b"),
    ]
    for bot_id, name, color in refs:
        elo, _ = overall_elo(ratings, bot_id)
        y = sy(elo)
        lines.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W - pad_r}" y2="{y:.1f}" '
            f'stroke="{color}" stroke-width="1.3" stroke-dasharray="5,4" opacity="0.72"/>'
        )
        lines.append(
            f'<text x="{W - pad_r + 8}" y="{y + 4:.1f}" class="ref" fill="{color}">{name} ({elo:.0f})</text>'
        )

    n_pts = len(pure_series)
    # X ticks for Pure wave slots
    for i, (lbl, _) in enumerate(pure_series):
        x = sx(i, n_pts)
        lines.append(f'<line x1="{x:.1f}" y1="{H - pad_b}" x2="{x:.1f}" y2="{H - pad_b + 5}" stroke="#94a3b8"/>')
        parts = lbl.split("\n")
        lines.append(f'<text x="{x:.1f}" y="{H - pad_b + 19}" text-anchor="middle" class="axis">{parts[0]}</text>')
        if len(parts) > 1:
            lines.append(f'<text x="{x:.1f}" y="{H - pad_b + 32}" text-anchor="middle" class="axis">{parts[1]}</text>')

    # Pure polyline & points (labels cleanly below line so they never touch Search labels above)
    pure_xy = []
    for i, (_, bot_id) in enumerate(pure_series):
        elo, _ = overall_elo(ratings, bot_id)
        pure_xy.append((sx(i, n_pts), sy(elo), elo, bot_id))
    p_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pure_xy)
    lines.append(f'<polyline fill="none" stroke="#0284c7" stroke-width="2.8" points="{p_pts}"/>')
    for idx_p, (x, y, elo, bot_id) in enumerate(pure_xy):
        r = 5.5 if bot_id == "w30_pure" else 4.2
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="#0284c7" stroke="#ffffff" stroke-width="1.5"/>')
        dy = -11 if idx_p == 0 else 18
        lines.append(f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" class="lbl" fill="#0369a1">{elo:.0f}</text>')

    # Search polyline & points
    search_xy = []
    for bot_id, xi in search_x_map.items():
        elo, _ = overall_elo(ratings, bot_id)
        search_xy.append((sx(xi, n_pts), sy(elo), elo, bot_id))
    # Append effective w31_search at x=6 (dashed extension showing Compact +44 Elo upgrade)
    x_w31, y_w31 = sx(6.0, n_pts), sy(w31_eff)
    s_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in search_xy)
    lines.append(f'<polyline fill="none" stroke="#059669" stroke-width="2.8" points="{s_pts}"/>')
    lines.append(
        f'<line x1="{search_xy[-1][0]:.1f}" y1="{search_xy[-1][1]:.1f}" x2="{x_w31:.1f}" y2="{y_w31:.1f}" '
        f'stroke="#059669" stroke-width="2.4" stroke-dasharray="4,3"/>'
    )
    for x, y, elo, bot_id in search_xy:
        tag, dx, dy = search_labels[bot_id]
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#059669" stroke="#ffffff" stroke-width="1.5"/>')
        lines.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="middle" class="lbl" fill="#047857">{tag}: {elo:.0f}</text>')

    lines.append(f'<circle cx="{x_w31:.1f}" cy="{y_w31:.1f}" r="5.8" fill="#059669" stroke="#ffffff" stroke-width="1.8"/>')
    lines.append(
        f'<text x="{x_w31 - 6:.1f}" y="{y_w31 - 12:.1f}" text-anchor="middle" class="lbl" fill="#047857">W31*: {w31_eff:.0f}</text>'
    )

    # Legend box (top-left inside chart)
    lx, ly = pad_l + 12, pad_t + 10
    lines.append(f'<rect x="{lx}" y="{ly}" width="250" height="46" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>')
    lines.append(f'<line x1="{lx + 10}" y1="{ly + 16}" x2="{lx + 34}" y2="{ly + 16}" stroke="#059669" stroke-width="2.8"/>')
    lines.append(f'<circle cx="{lx + 22}" cy="{ly + 16}" r="3.5" fill="#059669"/>')
    lines.append(f'<text x="{lx + 42}" y="{ly + 20}" class="lbl" fill="#0f172a">Search (--bot search, 18–114 ms/t)</text>')
    lines.append(f'<line x1="{lx + 10}" y1="{ly + 34}" x2="{lx + 34}" y2="{ly + 34}" stroke="#0284c7" stroke-width="2.8"/>')
    lines.append(f'<circle cx="{lx + 22}" cy="{ly + 34}" r="3.5" fill="#0284c7"/>')
    lines.append(f'<text x="{lx + 42}" y="{ly + 38}" class="lbl" fill="#0f172a">Zero-Search Pure (5.5–9.2 ms/t)</text>')

    # Footnote for W31*
    lines.append(
        f'<text x="{pad_l}" y="{H - 10}" class="sub">*W31 Search = w31_search on Compact 6pl (1990.2, #1) + bit-identical w25_search on Std 18pl (1984.4, #1) &amp; Large 24pl (1789.7).</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_3size_svg(
    ratings: Dict[str, Dict[str, Tuple[float, float]]],
    latencies: Dict[str, Dict[str, float]],
) -> str:
    W, H = 860, 410
    pad_l, pad_r, pad_t, pad_b = 64, 24, 72, 68
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    ymin, ymax = 1050.0, 2120.0

    def sy(elo: float) -> float:
        return pad_t + (ymax - elo) / (ymax - ymin) * ph

    arenas = ["Compact 6pl", "Standard 18pl", "Large 24pl"]
    # (label, color, per-arena bot_id lookup)
    bots = [
        ("w31_search (Default Search)", "#059669", lambda a: "w31_search" if a == "Compact 6pl" else "w25_search"),
        ("w30_pure (3-Tier Pure)", "#0284c7", lambda a: "w30_pure"),
        ("w24_pure (1-Model Pure)", "#38bdf8", lambda a: "w24_pure"),
        ("Sparky v1.6 (Lua)", "#dc2626", lambda a: "bot:sparky"),
        ("Waffle3z-GA (Lua)", "#d97706", lambda a: "bot:waffle"),
        ("EsparanBot v0.2 (Lua)", "#7c3aed", lambda a: "bot:esparan"),
    ]

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; }",
        "  .title { font-size: 16px; font-weight: 700; fill: #0f172a; }",
        "  .sub { font-size: 11.5px; fill: #475569; }",
        "  .axis { font-size: 11px; fill: #475569; }",
        "  .group { font-size: 12.5px; font-weight: 700; fill: #0f172a; }",
        "  .val { font-size: 9.5px; font-weight: 600; fill: #1e293b; }",
        "  .leg { font-size: 10.5px; font-weight: 600; fill: #0f172a; }",
        "</style>",
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>',
        '<text x="24" y="28" class="title">Gen 5 Champions vs. Unmodified Lua Bosses Across All 3 Map Sizes</text>',
        '<text x="24" y="46" class="sub">Bradley-Terry Elo (bot:classic = 1200) with &#xB1;1 Std error bars &#xB7; Real Galcon 2 C++ multi-ship physics</text>',
    ]

    # Top horizontal legend
    lx = 24
    for idx_b, (name, color, _) in enumerate(bots):
        row = idx_b // 3
        col = idx_b % 3
        x = lx + col * 276
        y = 56 + row * 16
        lines.append(f'<rect x="{x}" y="{y - 8}" width="10" height="10" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{x + 15}" y="{y + 1}" class="leg">{name}</text>')

    # Adjust plot top slightly below 2-row legend
    pad_t = 92
    ph = H - pad_t - pad_b

    def sy2(elo: float) -> float:
        return pad_t + (ymax - elo) / (ymax - ymin) * ph

    for tick in range(1100, 2150, 200):
        y = sy2(float(tick))
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" class="axis">{tick}</text>')

    y_classic = sy2(1200.0)
    lines.append(
        f'<line x1="{pad_l}" y1="{y_classic:.1f}" x2="{W - pad_r}" y2="{y_classic:.1f}" '
        f'stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,4"/>'
    )
    lines.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="#cbd5e1" stroke-width="1.2"/>')

    gw = pw / len(arenas)
    n_b = len(bots)
    bar_gap = 6.0
    group_inner = gw - 36.0
    bw = (group_inner - bar_gap * (n_b - 1)) / n_b

    for g_i, arena in enumerate(arenas):
        gx0 = pad_l + g_i * gw + 18.0
        gcx = pad_l + (g_i + 0.5) * gw
        s_ms = latencies[arena]["w31_search" if arena == "Compact 6pl" else "w25_search"]
        p_ms = latencies[arena]["w30_pure"]
        lines.append(f'<text x="{gcx:.1f}" y="{H - pad_b + 22}" text-anchor="middle" class="group">{arena}</text>')
        lines.append(
            f'<text x="{gcx:.1f}" y="{H - pad_b + 38}" text-anchor="middle" class="axis">'
            f'Search {s_ms:.0f} ms/t &#xB7; Pure {p_ms:.1f} ms/t</text>'
        )

        for b_i, (_, color, fn) in enumerate(bots):
            bid = fn(arena)
            elo, std = ratings[arena][bid]
            x = gx0 + b_i * (bw + bar_gap)
            y = sy2(elo)
            bh = max(2.0, (H - pad_b) - y)
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{color}" opacity="0.92"/>')
            # Error bar (±1 std)
            ex = x + bw * 0.5
            y_hi = max(pad_t + 2.0, sy2(elo + std))
            y_lo = min(H - pad_b - 2.0, sy2(elo - std))
            lines.append(f'<line x1="{ex:.1f}" y1="{y_hi:.1f}" x2="{ex:.1f}" y2="{y_lo:.1f}" stroke="#0f172a" stroke-width="1.2" opacity="0.65"/>')
            lines.append(f'<line x1="{ex - 3.5:.1f}" y1="{y_hi:.1f}" x2="{ex + 3.5:.1f}" y2="{y_hi:.1f}" stroke="#0f172a" stroke-width="1.2" opacity="0.65"/>')
            lines.append(f'<line x1="{ex - 3.5:.1f}" y1="{y_lo:.1f}" x2="{ex + 3.5:.1f}" y2="{y_lo:.1f}" stroke="#0f172a" stroke-width="1.2" opacity="0.65"/>')
            lines.append(f'<text x="{ex:.1f}" y="{y_hi - 5:.1f}" text-anchor="middle" class="val">{elo:.0f}</text>')

    lines.append(
        f'<text x="{pad_l}" y="{H - 10}" class="sub">Single-threaded CPU timings (OMP_NUM_THREADS=1). Live Galcon 2 / gbots real-time tick budget is 250 ms/tick (4 ticks/sec).</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> int:
    ratings, latencies = load_ladders()
    p_svg = build_progression_svg(ratings)
    s_svg = build_3size_svg(ratings, latencies)
    (DOCS / "galcon_gen5_elo_progression.svg").write_text(p_svg, encoding="utf-8")
    (DOCS / "galcon_gen5_3size_ladders.svg").write_text(s_svg, encoding="utf-8")
    print("Wrote docs/galcon_gen5_elo_progression.svg and docs/galcon_gen5_3size_ladders.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
