"""Compare Search's root opponent-reply prediction with the boss's actual sends (24 games vs Sparky/Waffle).

Usage: python scripts/galcon_opp_model_diag.py [SEARCH_SPEC_OPTIONS]   e.g. "opp_model_path=checkpoints/x.pt&opp_model_threshold=0.5"
"""
import sys, json, numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
REPO = __import__("pathlib").Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

SPARKY = "lua:external/GalconModVault/esparano/bots/sparky/bot_sparky_v1.6.lua"
WAFFLE = "lua:external/GalconModVault/esparano/bots/bot_hivemind/mod_botwar_testing.lua::bots_waffle3z_optimized"

OPTS = sys.argv[1] if len(sys.argv) > 1 else ""


def run(job):
    import os; os.chdir(REPO)
    from galcon.tournament import build_bot
    from galcon.sim import GalconSim, SendOrder
    from galcon.transformer_bot import GalconSearchTransformerAgent
    opp_spec, np_, w, h, sym, mt, seed, seat = job
    from galcon.tournament import _split_spec_kwargs
    _, kw = _split_spec_kwargs("x?" + OPTS) if OPTS else ("", {})
    ag = GalconSearchTransformerAgent("checkpoints/galcon_gen5_w24.pt", use_d4_canonical=True, use_d4_tta=False, **kw)
    boss = build_bot(opp_spec)
    rec = {"pred": None}
    orig = ag._predict_opponent_reply
    def hook(*a, **k):
        out = orig(*a, **k)
        if rec["pred"] is None:
            rec["pred"] = [(o.src_id, o.dst_id, o.percent) for o in out if isinstance(o, SendOrder)]
        return out
    ag._predict_opponent_reply = hook
    sim = GalconSim.create(seed=seed, num_planets=np_, width=w, height=h, max_ticks=mt, symmetric=sym, use_cpp=True)
    me, op = seat, 3 - seat
    preds = {}; actual = defaultdict(list); seen = set(sim.fleets)
    while not sim.done:
        rec["pred"] = None
        mine = ag.act(sim, me)
        if rec["pred"] is not None:
            ships = {p.id: p.ships for p in sim.planets.values()}
            preds[sim.tick] = [(s, d, pct * ships.get(s, 0) / 100.0) for s, d, pct in rec["pred"]]
        theirs = boss.act(sim, op)
        t = sim.tick
        sim.step({me: mine, op: theirs})
        for fid, fl in sim.fleets.items():
            if fid not in seen and fl.owner == op:
                actual[t].append((fl.source, fl.target, fl.ships))
        seen = set(sim.fleets)
    return {"preds": {int(k): v for k, v in preds.items()}, "actual": {int(k): v for k, v in actual.items()}, "winner": sim.winner() == me, "n": np_, "opp": opp_spec[-12:]}

def summarize(res, W):
    rows = defaultdict(lambda: defaultdict(float))
    for r in res:
        key = ("lg" if r["n"] >= 22 else "std") + ":" + ("sparky" if "1.6" in r["opp"] else "waffle")
        A = {int(k): v for k, v in r["actual"].items()}
        for t, pv in r["preds"].items():
            t = int(t)
            act0 = A.get(t, [])
            actW = [x for tt in range(t, t + W) for x in A.get(tt, [])]
            P = {(s, d) for s, d, _ in pv}; A0 = {(s, d) for s, d, _ in act0}; AW = {(s, d) for s, d, _ in actW}
            g = rows[key]
            g["ticks"] += 1; g["pred_sends"] += len(P); g["act_sends_t0"] += len(A0)
            g["pred_ships"] += sum(x[2] for x in pv); g["act_ships_t0"] += sum(x[2] for x in act0); g["act_ships_W"] += sum(x[2] for x in actW)
            g["hit_t0"] += len(P & A0); g["hit_W"] += len(P & AW); g["act_pairs_W"] += len(AW)
            g["pred_idle"] += (len(P) == 0); g["act_idle_t0"] += (len(A0) == 0)
    for k, g in sorted(rows.items()):
        T = g["ticks"]
        print(f"{k:11s} ticks={int(T):5d} | sends/tick pred={g['pred_sends']/T:.2f} actual={g['act_sends_t0']/T:.2f} | ships/tick pred={g['pred_ships']/T:.1f} actual={g['act_ships_t0']/T:.1f} (actual/{W}t={g['act_ships_W']/T:.1f})"
              f" | idle pred={100*g['pred_idle']/T:.0f}% actual={100*g['act_idle_t0']/T:.0f}% | pair precision t0={100*g['hit_t0']/max(1,g['pred_sends']):.0f}% within{W}t={100*g['hit_W']/max(1,g['pred_sends']):.0f}% | recall{W}t={100*g['hit_W']/max(1,g['act_pairs_W']):.0f}%")

if __name__ == "__main__":
    STD = (18, 400.0, 240.0, True, 200); LG = (24, 560.0, 340.0, False, 240)
    jobs = [(o, *a, base + g // 2, 1 + g % 2) for o in (SPARKY, WAFFLE) for a, base in ((STD, 9500), (LG, 39500)) for g in range(6)]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(run, jobs))
    (REPO / "outputs").mkdir(exist_ok=True); json.dump(res, open(REPO / "outputs" / "opp_diag.json", "w"))
    print("wins", sum(r["winner"] for r in res), "/", len(res))
    summarize(res, 10)
