#!/usr/bin/env python3
"""Expansion audit + forced-expansion head-to-head (diagnostic, local C++ sim).

Safe expansion target for player P: a neutral planet whose nearest P planet is at least RATIO times
closer than the nearest opponent planet (and GAP units closer), and whose payback before the game ends
beats MIN_GAIN under the end-of-game score (ships + 12 s of production):
    gain = rate * (t_left - travel) + 12 * rate - (garrison + 1)

    python scripts/expand_probe.py --a pure --board 26 --seeds 100 --seed-base 60000 --out X.json
    EXP_MODE=magic EXP_START=40 python scripts/expand_probe.py --a pure+exp --b pure --board 26 --seeds 50 --out X.json

``pure+exp`` wraps the agent with the expansion rule; env vars pick the variant:
  EXP_MODE  gather (send from planets and redirect fleets), save (hold back one safe planet until it can
            take the target), magic (flip the best target at EXP_START, garrison deducted pro rata from
            our ships; the bot's own orders are untouched), magic_free (flip at no cost; positive control).
  EXP_START first tick the rule may act (default 40). EXP_CAP  magic only: max cost as a fraction of our ships.

Result (Dec 2026, soup4 Pure vs itself, 26p, seeds 60000+, 100 games per cell): magic at full cost loses
108-147 Elo at every start tick (20/40/80/120); capped at 20% of ships it is within noise; magic_free wins
+255 (16 games). Pure is deterministic, so games where the rule never fires replay the baseline exactly.
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

RATIO, GAP, MIN_GAIN, AUDIT_TICK = 2.0, 150.0, 15.0, 40
SPEED, DT, DIV = 40.0, 0.25, 50.0


def safe_targets(sim, me):
    opp = 3 - me
    mine = [p for p in sim.planets.values() if p.owner == me]
    theirs = [p for p in sim.planets.values() if p.owner == opp]
    if not mine or not theirs:
        return []
    t_left = (sim.max_ticks - sim.tick) * DT
    out = []
    for p in sim.planets.values():
        if p.owner != 0:
            continue
        dm, src = min((math.hypot(q.x - p.x, q.y - p.y), q.id) for q in mine)
        do = min(math.hypot(q.x - p.x, q.y - p.y) for q in theirs)
        if do < RATIO * dm or do - dm < GAP:
            continue
        rate = p.production / DIV
        gain = rate * (t_left - dm / SPEED) + 12.0 * rate - (p.ships + 1.0)
        if gain > MIN_GAIN:
            out.append((gain, p.id, dm, src))
    return sorted(out, reverse=True)


EXP_START = int(os.environ.get("EXP_START", "40"))
EXP_MODE = os.environ.get("EXP_MODE", "gather")


class ExpandWrapper:
    """Base agent plus one rule, from tick EXP_START: take the best safe expansion target, one at a time.

    Leaves the base agent's sends alone (skips sources it is sending from this tick) and drops its
    redirects of fleets headed to the expansion target.
    """

    def __init__(self, base):
        self.base = base
        self.fired = 0
        self.target = None

    def reset(self):
        self.fired = 0
        self.target = None
        self.plan = None
        if hasattr(self.base, "reset"):
            self.base.reset()

    def act(self, sim, me):
        from galcon.sim import SendOrder, RedirOrder
        orders = list(self.base.act(sim, me))
        if self.target is not None and sim.planets[self.target].owner != 0:
            self.target = None
        if self.target is not None:
            guard = {f.id for f in sim.fleets.values() if f.owner == me and f.target == self.target}
            orders = [o for o in orders if not (isinstance(o, RedirOrder) and o.fleet_id in guard)]
            if guard:
                return orders
            self.target = None
        if sim.tick < EXP_START:
            return orders
        if EXP_MODE in ("magic", "magic_free"):
            if sim.tick == EXP_START:
                cap = float(os.environ.get("EXP_CAP", "1.0")) * sim.total_ships(me)
                T = [x for x in safe_targets(sim, me) if math.floor(sim.planets[x[1]].ships) + 1.0 <= cap]
                if T:
                    tgt = sim.planets[T[0][1]]
                    cost = math.floor(tgt.ships) + 1.0
                    if EXP_MODE == "magic":
                        tot = sim.total_ships(me)
                        if tot < cost + 5.0:
                            return orders
                        k = (tot - cost) / tot
                        for q in sim.planets.values():
                            if q.owner == me:
                                q.ships *= k
                        for f in sim.fleets.values():
                            if f.owner == me:
                                f.ships *= k
                    tgt.owner = me
                    tgt.ships = 1.0
                    self.fired += 1
            return orders
        if EXP_MODE == "save":
            return self._save(sim, me, orders)
        busy = {o.src_id for o in orders if isinstance(o, SendOrder)}
        redirected = {o.fleet_id for o in orders if isinstance(o, RedirOrder)}
        theirs = [q for q in sim.planets.values() if q.owner == 3 - me]
        for gain, pid, dm, _ in safe_targets(sim, me):
            tgt = sim.planets[pid]
            need = math.floor(tgt.ships) + 2.0
            do = min(math.hypot(r.x - tgt.x, r.y - tgt.y) for r in theirs)
            pool = []
            for q in sim.planets.values():
                if q.owner == me and q.id not in busy and q.ships >= 2.0:
                    d = math.hypot(q.x - tgt.x, q.y - tgt.y)
                    if d < 0.6 * do:
                        pool.append((d, "p", q.id, math.floor(q.ships) - 1.0))
            if getattr(sim, "allow_redirect", True):
                for f in sim.fleets.values():
                    if f.owner == me and f.id not in redirected and sim.planets[f.target].owner != 3 - me:
                        d = math.hypot(f.x - tgt.x, f.y - tgt.y)
                        if d < 0.6 * do:
                            pool.append((d, "f", f.id, f.ships))
            pool.sort()
            got, pick = 0.0, []
            for d, kind, i, sh in pool:
                if got >= need:
                    break
                take = min(sh, need - got + 1.0) if kind == "p" else sh
                pick.append((kind, i, take)); got += take
            if got < need:
                continue
            new = []
            for kind, i, take in pick:
                if kind == "p":
                    q = sim.planets[i]
                    new.append(SendOrder(i, pid, min(100, math.ceil(100.0 * (take + 0.5) / q.ships))))
                else:
                    new.append(RedirOrder(i, pid))
            self.fired += 1
            self.target = pid
            return new + orders
        return orders

    def _save(self, sim, me, orders):
        """Hold back the base agent's sends from one safe planet until it can take the target alone."""
        from galcon.sim import SendOrder
        theirs = [q for q in sim.planets.values() if q.owner == 3 - me]
        plan = getattr(self, "plan", None)
        if plan is not None:
            pid, sid = plan
            if sim.planets[pid].owner != 0 or sim.planets[sid].owner != me:
                self.plan = plan = None
        if plan is None:
            for gain, pid, dm, _ in safe_targets(sim, me):
                tgt = sim.planets[pid]
                best = None
                for q in sim.planets.values():
                    if q.owner != me:
                        continue
                    d = math.hypot(q.x - tgt.x, q.y - tgt.y)
                    d_opp = min(math.hypot(q.x - r.x, q.y - r.y) for r in theirs)
                    if d > 1.5 * dm + 1e-6 or d_opp < RATIO * d:
                        continue
                    if best is None or d < best[0]:
                        best = (d, q.id)
                if best:
                    self.plan = plan = (pid, best[1])
                    break
        if plan is None:
            return orders
        pid, sid = plan
        orders = [o for o in orders if getattr(o, "src_id", None) != sid]
        src, tgt = sim.planets[sid], sim.planets[pid]
        need = math.floor(tgt.ships) + 2.0
        if src.ships >= need + 1.0:
            self.fired += 1
            self.target = pid
            self.plan = None
            return [SendOrder(sid, pid, min(100, math.ceil(100.0 * (need + 0.5) / src.ships)))] + orders
        return orders


_AG = {}


def build(spec, ckpt):
    from h2h_gen8 import build_agent
    base, _, plus = spec.partition("+")
    ag = build_agent(base, ckpt)
    return ExpandWrapper(ag) if plus == "exp" else ag


def init(spec_a, spec_b, ckpt):
    _AG["a"] = build(spec_a, ckpt)
    _AG["b"] = build(spec_b, ckpt)


def play(task):
    board, seed, seat_a = task
    from h2h_gen8 import BOARDS
    from galcon.gen7_vec_env import make_env_spec
    from galcon.sim import GalconSim, generate_galcon_map
    spec = make_env_spec(int(seed), **BOARDS[board])
    planets = generate_galcon_map(seed=spec.seed, num_planets=spec.num_planets, width=spec.width, height=spec.height,
                                  symmetric=spec.symmetric, neutral_ships_max=spec.neutral_ships_max)
    sim = GalconSim(planets, [], width=spec.width, height=spec.height, max_ticks=spec.max_ticks,
                    allow_redirect=spec.allow_redirect, use_cpp=True)
    a, b = _AG["a"], _AG["b"]
    seat_b = 3 - seat_a
    for ag in (a, b):
        if hasattr(ag, "reset"):
            ag.reset()
    audit = {}
    mid_owner = {}
    while not sim.done:
        if sim.tick == AUDIT_TICK:
            for nm, s in (("a", seat_a), ("b", seat_b)):
                audit[nm] = [(round(g, 1), pid) for g, pid, _, _ in safe_targets(sim, s)]
        oa = a.act(sim, seat_a)
        ob = b.act(sim, seat_b)
        sim.step({seat_a: oa, seat_b: ob})
        if sim.tick == 120:
            mid_owner = {pid: p.owner for pid, p in sim.planets.items()}
    w = sim.winner()
    sc = lambda s: sim.total_ships(s) + 12.0 * sim.total_production(s) / DIV
    still = {nm: sum(1 for _, pid in audit.get(nm, []) if mid_owner.get(pid, 0) == 0) for nm in ("a", "b")}
    return {"board": board, "seed": seed, "seat_a": seat_a, "score_a": 1.0 if w == seat_a else 0.0 if w == seat_b else 0.5,
            "ticks": sim.tick, "margin_a": sc(seat_a) - sc(seat_b),
            "planets_a": sum(p.owner == seat_a for p in sim.planets.values()),
            "planets_b": sum(p.owner == seat_b for p in sim.planets.values()),
            "audit": audit, "still_neutral_t120": still,
            "fired_a": getattr(a, "fired", 0), "fired_b": getattr(b, "fired", 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="pure"); ap.add_argument("--b", default="pure")
    ap.add_argument("--board", default="26"); ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=60000); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ckpt", default=os.path.join(REPO_ROOT, "checkpoints", "galcon_gen8_pure.pt"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks = [(a.board, a.seed_base + i, seat) for i in range(a.seeds) for seat in (1, 2)]
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.a, a.b, a.ckpt)) as pool:
        rows = pool.map(play, tasks, chunksize=2)
    json.dump({"a": a.a, "b": a.b, "board": a.board, "seed_base": a.seed_base, "rows": rows}, open(a.out + ".tmp", "w"))
    os.replace(a.out + ".tmp", a.out)
    n = len(rows); s = sum(r["score_a"] for r in rows) / n
    # paired over seeds
    per = {}
    for r in rows:
        per.setdefault(r["seed"], []).append(r["score_a"])
    m = [sum(v) / len(v) for v in per.values()]
    sd = (sum((x - s) ** 2 for x in m) / max(1, len(m) - 1)) ** 0.5
    se = sd / math.sqrt(len(m))
    elo = lambda p: -400 * math.log10(1 / min(max(p, 1e-3), 1 - 1e-3) - 1)
    w = sum(r["score_a"] == 1 for r in rows); d = sum(r["score_a"] == 0.5 for r in rows)
    q = sum(len(r["audit"].get("a", [])) for r in rows) / n
    st = sum(r["still_neutral_t120"]["a"] for r in rows) / n
    print(f"{a.a} vs {a.b} board {a.board}: {w}-{d}-{n - w - d} score {s:.3f} Elo {elo(s):+.0f} "
          f"[{elo(s - 1.96 * se):+.0f}, {elo(s + 1.96 * se):+.0f}] | A safe targets @t40 {q:.2f}/game, "
          f"still neutral @t120 {st:.2f} | fired A {sum(r['fired_a'] for r in rows) / n:.2f}/game | "
          f"planets end A {sum(r['planets_a'] for r in rows) / n:.1f} B {sum(r['planets_b'] for r in rows) / n:.1f} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
