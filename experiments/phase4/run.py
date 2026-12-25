"""Phase 4 experiments: two-layer pipe insulation. Writes one JSON per experiment to results/phase4/.

    python experiments/phase4/run.py            # everything
    python experiments/phase4/run.py b1 b5      # selected ones

Thresholds are those of PREDICTIONS_PHASE4.md. Experiments named follow_* were added afterwards.
Every price is a placeholder.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.polynomial import polynomial as P
from scipy.optimize import brentq

from engopt import Budget, get_solver, verify_kkt
from engopt.models import Insulation, baseline, insulation_lower_bound, insulation_problem, thin_tube_problem
from engopt.models.insulation import WOOL_K, WOOL_T
from engopt.record import environment
from engopt.verify_heat import pipe_by_volumes

OUT = Path(__file__).resolve().parents[2] / "results" / "phase4"
SEED = 2026
FULL = Insulation()
BASE = baseline(FULL)
MODELS = {"baseline": BASE, "surface": replace(BASE, h=None), "full": FULL}
SOLVERS = {"slsqp": lambda: get_solver("scipy-c"), "ipopt": lambda: get_solver("ipopt"), "own sqp": lambda: get_solver("sqp"),
           "trust-constr": lambda: get_solver("scipy-c", method="trust-constr")}


def solve(c, foam=True, **kw):
    """Best design by SLSQP from the default start, checked for feasibility."""
    p = insulation_problem(c, foam=foam, **kw)
    r = get_solver("scipy-c").solve(p, budget=Budget(work=1e5, max_iter=1000))
    if r.violation > 1e-7:
        r = get_solver("ipopt").solve(p)
    return p, r


def volumes(c, t1, t2, table=False):
    """The separate heat model. table=True takes the wool from the data sheet by straight interpolation."""
    wool = (lambda T: np.interp(T, WOOL_T, WOOL_K)) if table else (lambda T: P.polyval(T, c.wool))
    return pipe_by_volumes(c.radius, [(t1, wool), (t2, lambda T: P.polyval(T, c.foam))], c.hot, c.air, c.h, c.emissivity)


def describe(c, t1, t2):
    Ti, Ts, q = (float(v) for v in c.state(t1, t2))
    v = volumes(c, t1, t2)
    Tv = v["interfaces"][0] if v["interfaces"] else v["surface"]
    return dict(wool_mm=t1 * 1e3, foam_mm=t2 * 1e3, interface=Ti, surface=Ts, heat=q, cost=float(c.cost(t1, t2)), material=float(c.material(t1, t2)),
                fv_interface=Tv, fv_heat=v["heat_in"], fv_balance=abs(v["heat_in"] / v["heat_out"] - 1),
                interface_error=abs(Tv - Ti) if t2 > 0 else abs(v["surface"] - Ts), heat_error=abs(v["heat_in"] / q - 1))


def b1():
    """B1 to B4, B6, B7, B9, B10 and G2: the models compared."""
    d = {}
    for k, c in MODELS.items():
        p, r = solve(c)
        v = verify_kkt(p, r.x)
        d[k] = dict(describe(c, r.x[0] * 0.1, r.x[1] * 0.1), kind=v.kind, active=[p.meta["labels"][int(a.split("x")[1]) - 1] for a in v.active], multiplier=v.multipliers[0] if v.multipliers else 0.0)
    B, S, F = d["baseline"], d["surface"], d["full"]
    in_full = {k: describe(FULL, d[k]["wool_mm"] / 1e3, d[k]["foam_mm"] / 1e3) for k in ("baseline", "surface")}

    # B4: conductivities at the mean temperature of each layer, iterated until they fit their own design
    km, seen = replace(FULL, wool=(0.05,), foam=(0.03,)), None
    for _ in range(50):
        _, r = solve(km)
        t1, t2, Ti, Ts = r.x[0] * 0.1, r.x[1] * 0.1, r.x[2] * 100, r.x[3] * 100
        new = (P.polyval((FULL.hot + Ti) / 2, FULL.wool), P.polyval((Ti + Ts) / 2, FULL.foam))
        if seen and max(abs(a - b) for a, b in zip(new, seen)) < 1e-12:
            break
        seen, km = new, replace(km, wool=(float(new[0]),), foam=(float(new[1]),))
    mean = dict(describe(km, t1, t2), conductivities=[float(v) for v in new], in_full=describe(FULL, t1, t2))

    # B6: slope of the optimal cost with respect to the limit, in EUR per K
    e = 0.05
    tight = lambda c: get_solver("sqp", gtol=1e-11, ctol=1e-12).solve(insulation_problem(c)).f * 100
    slope = -(tight(replace(FULL, limit=FULL.limit + e)) - tight(replace(FULL, limit=FULL.limit - e))) / (2 * e)
    price = F["multiplier"]                                    # units: 100 EUR per 100 K

    _, r = solve(FULL, foam=False)
    wool_only = describe(FULL, r.x[0] * 0.1, 0.0)
    env = []
    for s in (0.9, 1.1):
        c = replace(FULL, heat_price=FULL.heat_price * s)
        true = solve(c)[1].f * 100
        env.append(dict(factor=s, true=true, predicted=F["cost"] + (c.watt - FULL.watt) * F["heat"], naive=F["cost"]))
        env[-1]["error"] = abs(env[-1]["predicted"] / true - 1)
    worse = describe(replace(FULL, wool=tuple(1.1 * k for k in FULL.wool)), F["wool_mm"] / 1e3, F["foam_mm"] / 1e3)
    reported = [*d.values(), *in_full.values(), mean, mean["in_full"], wool_only, worse]
    return dict(designs=d, in_full=in_full, mean=mean, wool_only=wool_only, envelope=env, worse_wool=worse, price=price, slope=slope,
                b1=10 <= in_full["baseline"]["interface"] - 120 <= 30,
                b2=max(abs(B["wool_mm"] - S["wool_mm"]), abs(B["foam_mm"] - S["foam_mm"])) < 2 and abs(S["cost"] / B["cost"] - 1) < 0.005,
                b3=F["cost"] / B["cost"] - 1 >= 0.10,
                b4=max(abs(mean["wool_mm"] - F["wool_mm"]), abs(mean["foam_mm"] - F["foam_mm"])) <= 3 and abs(mean["in_full"]["interface"] - 120) <= 2,
                b6=F["active"] == ["interface"] and abs(slope / price - 1) <= 1e-3, b7=wool_only["cost"] / F["cost"] - 1 < 0.05,
                b9=max(r["error"] for r in env) <= 0.005, b10=3 <= worse["interface"] - 120 <= 7,
                worst_interface=max(r["interface_error"] for r in reported), worst_heat=max(r["heat_error"] for r in reported), worst_balance=max(r["fv_balance"] for r in reported),
                g2=max(r["interface_error"] for r in reported) <= 0.1 and max(r["heat_error"] for r in reported) <= 1e-3 and max(r["fv_balance"] for r in reported) <= 1e-6)


def b5():
    """B5 and G1: starts, certified bound, grid."""
    rng, best = np.random.default_rng(SEED), get_solver("sqp", gtol=1e-11, ctol=1e-12).solve(insulation_problem(FULL)).f
    starts, rows = np.exp(rng.uniform(np.log(0.005), np.log(0.4), (100, 2))), []
    for s, new in SOLVERS.items():
        runs = [new().solve(insulation_problem(FULL, start=x), budget=Budget(work=2e4, max_iter=1000)) for x in starts]
        ok = [r.violation <= 1e-6 and abs(r.f / best - 1) <= 1e-6 for r in runs]
        rows.append(dict(solver=s, solved=sum(ok), said_success=sum(r.stop.name == "KKT" for r in runs), median_work=float(np.median([r.work for r in runs])),
                         largest_violation=max(r.violation for r in runs)))
    bounds = []
    for gap in (1e-2, 1e-3, 1e-4):
        t = time.perf_counter()
        b = insulation_lower_bound(FULL, best * 100, gap)
        bounds.append(dict(gap=gap, ratio=b.lower / b.upper, lower=b.lower, boxes=b.boxes, status=b.status, seconds=time.perf_counter() - t))
    t1, t2 = np.meshgrid(np.arange(0, 251) / 1e3, np.arange(0, 201) / 1e3, indexing="ij")
    Ti, _, q = FULL.state(t1, t2)
    C = np.where(Ti <= FULL.limit, FULL.material(t1, t2) + FULL.watt * q, np.inf)
    i, j = np.unravel_index(np.argmin(C), C.shape)
    T = {r["solver"]: r for r in rows}
    return dict(best=best * 100, rows=rows, bounds=bounds, grid=dict(wool_mm=int(i), foam_mm=int(j), cost=float(C[i, j]), excess=float(C[i, j] / (best * 100) - 1), points=int(C.size)),
                b5=T["slsqp"]["solved"] == 100 and T["ipopt"]["solved"] == 100 and bounds[1]["ratio"] >= 0.999,
                g1=best * 100 <= C[i, j] * (1 + 1e-9) and C[i, j] / (best * 100) - 1 <= 1e-3)


def b8():
    """B8: insulation below the critical radius."""
    p = thin_tube_problem()
    out = {}
    for s in ("slsqp", "ipopt", "own sqp"):
        for name, x0 in (("bare", 0.0), ("thick", 5.0)):
            r = SOLVERS[s]().solve(p, np.array([x0]))
            v = verify_kkt(p, r.x)
            out[f"{s} {name}"] = dict(thickness_mm=float(r.x[0] * 10), cost=r.f * 10, kind=v.kind, stop=r.stop.name)
    t = np.linspace(0, 12, 601)
    curve = [float(p.f(np.array([v])) * 10) for v in t]
    stuck = all(out[f"{s} bare"]["thickness_mm"] < 1e-3 and out[f"{s} bare"]["kind"] == "local minimum" for s in ("slsqp", "ipopt"))
    return dict(runs=out, thickness_mm=(t * 10).tolist(), cost=curve, radius_mm=p.meta["radius"] * 1e3, critical_mm=p.meta["critical"] * 1e3,
                holds=stuck and min(curve) < curve[0], saving=1 - min(curve) / curve[0])


def load(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def follow_changes():
    """The nominal design under other conditions, and what a new optimum would look like."""
    F = load("b1")["designs"]["full"]
    t1, t2 = F["wool_mm"] / 1e3, F["foam_mm"] / 1e3
    k = lambda c, s: tuple(s * v for v in c)
    cases = {"nominal": FULL, "wool conducts 10 % more": replace(FULL, wool=k(FULL.wool, 1.1)), "wool conducts 10 % less": replace(FULL, wool=k(FULL.wool, 0.9)),
             "foam conducts 10 % more": replace(FULL, foam=k(FULL.foam, 1.1)), "aged foam, +0.010 W/mK": replace(FULL, foam=(FULL.foam[0] + 0.010, FULL.foam[1])),
             "air at 35 C": replace(FULL, air=35.0), "wind, 25 W/m2K": replace(FULL, h=25.0), "bright metal jacket, 0.2": replace(FULL, emissivity=0.2), "pipe at 260 C": replace(FULL, hot=260.0)}
    rows = []
    for name, c in cases.items():
        _, r = solve(c)
        a = describe(c, t1, t2)
        rows.append(dict(case=name, interface=a["interface"], surface=a["surface"], heat=a["heat"], new_wool_mm=r.x[0] * 100, new_foam_mm=r.x[1] * 100, new_cost=r.f * 100, new_interface=r.x[2] * 100,
                         proven=insulation_lower_bound(c, r.f * 100, 1e-3).lower / (r.f * 100)))
    # a design that keeps the limit with 10 % worse wool, judged at nominal conditions
    r = next(v for v in rows if v["case"] == "wool conducts 10 % more")
    safe = describe(FULL, r["new_wool_mm"] / 1e3, r["new_foam_mm"] / 1e3)
    table = volumes(FULL, t1, t2, table=True)
    return dict(rows=rows, safe=safe, safe_extra=safe["cost"] / F["cost"] - 1, table_interface=table["interfaces"][0], table_heat=table["heat_in"])


def follow_prices():
    """Is the foam worth it? Two local optima compete: a layered design at its temperature limit, and
    wool alone. All prices are placeholders, so the answer is given as a map."""
    def layered(c):
        """The local optimum with foam, or None if it has disappeared."""
        r = solve(c)[1]
        return r if r.x[1] * 100 > 1.0 else None

    def wool(c): return solve(c, foam=False)[1].f * 100
    heat, foam = np.geomspace(0.02, 0.32, 17), np.linspace(200, 800, 25)
    gain = []
    for h in heat:
        c = replace(FULL, heat_price=h)
        w = wool(c)
        rs = [layered(replace(c, foam_price=f)) for f in foam]
        gain.append([None if r is None else 1 - r.f * 100 / w for r in rs])

    def even(c):
        w = wool(c)

        def excess(f):
            r = layered(replace(c, foam_price=f))
            return 0.1 if r is None else r.f * 100 / w - 1
        return brentq(excess, 250, 750, xtol=1e-3)
    line = [dict(heat=h, foam=even(replace(FULL, heat_price=h))) for h in (0.04, 0.08, 0.16)]
    switch, sides = even(FULL), []
    for f in (switch - 10, switch + 10):
        c = replace(FULL, foam_price=f)
        two, one = layered(c), wool(c)
        best = min(two.f * 100, one)
        r = get_solver("scipy-c").solve(insulation_problem(c, start=(0.2, 0.001)))
        sides.append(dict(foam_price=f, layered_cost=two.f * 100, layered_mm=[two.x[0] * 100, two.x[1] * 100], wool_cost=one, other_start=[r.f * 100, r.x[0] * 100, r.x[1] * 100],
                          proven=insulation_lower_bound(c, best, 1e-3).lower / best))
    return dict(heat=heat.tolist(), foam=foam.tolist(), gain=gain, break_even=switch, line=line, sides=sides, wool_mm=solve(FULL, foam=False)[1].x[0] * 100)


EXPERIMENTS = dict(b1=b1, b5=b5, b8=b8, follow_changes=follow_changes, follow_prices=follow_prices)


def main(names=None, out=None):
    global OUT
    OUT = Path(out or OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names or EXPERIMENTS:
        t = time.time()
        res = EXPERIMENTS[name]()
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item()), encoding="utf-8")
        print(f"{name}: {time.time() - t:.1f} s", {k: v for k, v in res.items() if isinstance(v, (bool, np.bool_))}, flush=True)
    (OUT / "environment.json").write_text(json.dumps(environment(), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
