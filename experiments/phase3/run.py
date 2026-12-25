"""Phase 3 experiments: beam and ten-bar truss. Writes one JSON per experiment to results/phase3/.

    python experiments/phase3/run.py            # everything
    python experiments/phase3/run.py s t1       # selected ones

Thresholds are those of PREDICTIONS_PHASE3.md. Experiments named follow_* were added afterwards.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from engopt import Budget, get_solver, truss_lower_bound, verify_bound, verify_kkt
from engopt.bench import wilson
from engopt.models import Cantilever, bay_truss, beam_problem, ten_bar, truss_problem
from engopt.models.truss import A_MIN, DISPLACEMENT, INCH2, STRESS
from engopt.record import environment
from engopt.verify_structures import beam_by_elements, check_truss, lateral_buckling_factor

OUT = Path(__file__).resolve().parents[2] / "results" / "phase3"
SEED, LB, KIP = 2026, 0.45359237, 4448.2216152605
BUDGET = Budget(work=2e4, max_iter=1000)
VARIANTS = {"classical": dict(displacement=DISPLACEMENT), "gravity": dict(displacement=DISPLACEMENT, gravity=True),
            "buckling": dict(displacement=DISPLACEMENT, tube_ratio=10.0), "stress only": dict(displacement=None),
            "loads 150/50": dict(displacement=DISPLACEMENT)}


def truss_of(variant):
    return ten_bar(((2, -150 * KIP), (4, -150 * KIP), (1, 50 * KIP), (3, 50 * KIP))) if variant == "loads 150/50" else ten_bar()


def make(key):
    return {"slsqp": lambda: get_solver("scipy-c"), "trust-constr": lambda: get_solver("scipy-c", method="trust-constr"),
            "own sqp": lambda: get_solver("sqp", hessian="bfgs")}.get(key, lambda: get_solver(key))()


def area_starts(m=100, seed=SEED, n=10):
    """Log-uniform between 1 and 35 square inches, in m^2."""
    return np.exp(np.random.default_rng(seed).uniform(0, np.log(35), (m, n))) * INCH2


# ---------------------------------------------------------------- beam

def beam_report(c, x):
    """A beam design checked with the separate finite-element and buckling models."""
    b, h = np.exp(x)
    I, A, w = b * h**3 / 12, b * h, c.density * c.gravity * b * h
    tip, moment = beam_by_elements(c.load, c.length, c.E, I, w)
    G = c.E / (2 * (1 + c.nu))
    sheared, _ = beam_by_elements(c.load, c.length, c.E, I, w, shear_stiffness=5 / 6 * G * A)
    J = h * b**3 / 3 * (1 - 0.63 * b / h * (1 - (b / h) ** 4 / 12))
    return dict(b_mm=b * 1e3, h_mm=h * 1e3, mass=c.mass(b, h), deflection_mm=tip * 1e3, stress_MPa=moment * h / 2 / I / 1e6,
                deflection_error=abs(tip / c.tip_deflection(b, h) - 1), stress_error=abs(moment * h / 2 / I / c.root_stress(b, h) - 1),
                deflection_with_shear_mm=sheared * 1e3,
                buckling_factor=lateral_buckling_factor(c.load, w * c.length, c.length, c.E * h * b**3 / 12, G * J),
                cautious_factor=1 / c.buckling_use(b, h))


def s():
    """S1 to S5."""
    beams = {"no self-weight": Cantilever(gravity=0), "self-weight": Cantilever(), "buckling formula": Cantilever(max_ratio=None, buckling_safety=2.0)}
    rng, out = np.random.default_rng(SEED), {}
    box = np.log([[0.005, 0.2], [0.005, 0.4]])
    anywhere = rng.uniform(box[:, 0], box[:, 1], (100, 2))
    upright = np.sort(anywhere, axis=1)                  # b <= h: the buckling formula has no meaning for flat sections
    for name, c in beams.items():
        p, starts = beam_problem(c), upright if c.buckling_safety else anywhere
        runs = {k: [make(k).solve(p, x) for x in starts] for k in ("slsqp", "ipopt", "sqp")}
        best = runs["sqp"][0]
        v = verify_kkt(p, best.x)
        same = {k: sum(r.violation <= 1e-6 and abs(r.f / best.f - 1) <= 1e-6 for r in rs) for k, rs in runs.items()}
        out[name] = dict(beam_report(c, best.x), x=best.x.tolist(), same_mass=same, kind=v.kind, claim=v.global_claim, active=[p.meta["labels"][int(a[1:]) - 1] for a in v.active],
                         multipliers=list(v.multipliers))
    m0, m1, m2 = (out[k]["mass"] for k in beams)
    # closed form without self-weight: 4 P L^3 / (E b h^3) = d and h = 3 b
    c = beams["no self-weight"]
    b = (4 * c.load * c.length**3 / (27 * c.E * c.deflection)) ** 0.25
    exact = c.mass(b, 3 * b)
    b = brentq(lambda b: beams["self-weight"].tip_deflection(b, 3 * b) - c.deflection, 0.01, 0.1, xtol=1e-15)
    price, prices = out["self-weight"]["multipliers"][out["self-weight"]["active"].index("deflection")], []
    for t in np.linspace(-0.3, 0.3, 25):
        c = Cantilever(deflection=6e-3 * (1 + t))
        r = get_solver("sqp").solve(beam_problem(c))
        prices.append(dict(change=float(t), mass=r.f, predicted=m1 - price * t))
    # exactly +-10 %, relative to the true mass
    err = []
    for t in (-0.1, 0.1):
        r = get_solver("sqp").solve(beam_problem(Cantilever(deflection=6e-3 * (1 + t))))
        err.append(abs(m1 - price * t - r.f) / r.f)
    return dict(designs=out, increase=m1 / m0 - 1, closed_form_error=abs(m0 / exact - 1), root_error=abs(m1 / beams["self-weight"].mass(b, 3 * b) - 1),
                price=price, prices=prices, price_error=max(err), lighter=1 - m2 / m1,
                s1=0.025 <= m1 / m0 - 1 <= 0.04, s2=all(v == 100 for v in out["self-weight"]["same_mass"].values()), s3=max(err) <= 0.005,
                s4=out["self-weight"]["deflection_error"] <= 1e-6, s5=m2 <= 0.9 * m1)


# ---------------------------------------------------------------- truss

def _run(job):
    solver, variant, form, scaled = job
    t, kw = truss_of(variant), VARIANTS[variant]
    judge = truss_problem(t, **kw)
    rows = []
    for a0 in area_starts():
        p = truss_problem(t, form=form, scaled=scaled, a0=a0, **kw)
        r = make(solver).solve(p, budget=BUDGET)
        a = p.meta["area"](r.x)
        if not np.all(np.isfinite(a)) or np.any(a <= 0):
            rows.append(dict(mass=None, violation=None, stop=r.stop.name, areas=None, work=r.work))
            continue
        # judged on the areas alone, in the units of the scaled problem
        g = np.append(judge.g(a / 1e-2), judge.lower - a / 1e-2)
        rows.append(dict(mass=float(t.mass(a)), violation=float(max(g.max(), 0)), stop=r.stop.name, areas=a.tolist(), work=r.work, iterations=r.iterations))
    return rows


def polish(variant, areas):
    """Tighten a good design with SLSQP from itself, and check it."""
    t, kw = truss_of(variant), VARIANTS[variant]
    p = truss_problem(t, **kw)
    x = np.array(areas) / 1e-2
    for _ in range(3):
        r = get_solver("scipy-c").solve(p, x)
        if r.violation <= 1e-7:
            x = np.maximum(r.x, p.lower)
    return p, x


def t1():
    """T1, T2, T3, T4 and the comparison of formulations."""
    jobs = [("slsqp", "classical", "nested", True), ("ipopt", "classical", "simultaneous", True), ("slsqp", "classical", "nested", False),
            ("own sqp", "classical", "nested", True), ("trust-constr", "classical", "nested", True)]
    jobs += [("slsqp", v, "nested", True) for v in VARIANTS if v != "classical"] + [("ipopt", v, "simultaneous", True) for v in VARIANTS if v != "classical"]
    with ProcessPoolExecutor(max_workers=2) as ex:
        runs = dict(zip(jobs, ex.map(_run, jobs)))
    designs, table = {}, []
    for v in VARIANTS:
        rows = [r for j, rs in runs.items() if j[1] == v for r in rs if r["mass"] and r["violation"] <= 1e-6 and r["stop"] == "KKT"]
        rows.sort(key=lambda r: r["mass"])
        found = []
        for r in rows:                                        # distinct local optima, by mass
            if not found or r["mass"] > found[-1]["mass"] * (1 + 1e-5):
                p, x = polish(v, r["areas"])
                k = verify_kkt(p, x)
                if k.kind != "local minimum" and "undecided" not in k.kind:
                    continue
                t, kw = truss_of(v), VARIANTS[v]
                chk = check_truss(t, x * 1e-2, STRESS, a_min=A_MIN, **kw)
                u, sig = t.analyse(x * 1e-2, kw.get("gravity", False))
                q = chk["forces"][0]
                agree = max(np.abs(q / (x * 1e-2) - sig[:, 0]).max() / np.abs(sig).max(),
                            np.abs(chk["displacements"].ravel()[t.free] - u[:, 0]).max() / np.abs(u).max())
                m = float(t.mass(x * 1e-2))
                if found and abs(m / found[-1]["mass"] - 1) < 1e-5:
                    continue
                lab = p.meta["labels"] + [f"minimum area bar {i + 1}" for i in range(t.m)]
                act = [lab[int(s[1:]) - 1] if s.startswith("g") else lab[len(p.meta["labels"]) + int(s.split("x")[1]) - 1] for s in k.active]
                found.append(dict(mass=m, pounds=m / LB, areas_in2=(x * 1e-2 / INCH2).tolist(), areas=(x * 1e-2).tolist(), kind=k.kind, active=act,
                                  multipliers=list(k.multipliers), raw_active=list(k.active), use=chk["use"], worst=chk["worst"], agreement=float(agree),
                                  compatibility=chk["compatibility_error"], residual=k.residual, licq=k.licq))
        designs[v] = found
    for (s_, v, form, scaled), rows in runs.items():
        near = lambda r, m: r["mass"] is not None and r["violation"] <= 1e-6 and abs(r["mass"] / m - 1) <= 1e-5
        hits = [sum(near(r, d["mass"]) for r in rows) for d in designs[v]]
        any_ = sum(any(near(r, d["mass"]) for d in designs[v]) for r in rows)
        ok = [r["mass"] for r in rows if r["mass"] and r["violation"] <= 1e-6]
        w = [r["work"] for r in rows if any(near(r, d["mass"]) for d in designs[v])]
        table.append(dict(solver=s_, variant=v, form=form, scaled=scaled, best=min(ok, default=None), hits=hits, either=any_, interval=wilson(any_, len(rows)),
                          said_success=sum(r["stop"] == "KKT" for r in rows), median_work=float(np.median(w)) if w else None,
                          false_success=sum(r["stop"] == "KKT" and not any(near(r, d["mass"]) for d in designs[v]) for r in rows)))
    T = {(r["solver"], r["variant"], r["scaled"]): r for r in table}
    base, both = designs["classical"][0]["mass"], (T["slsqp", "classical", True], T["ipopt", "classical", True])
    grav, buck = designs["gravity"][0]["mass"] / base - 1, designs["buckling"][0]["mass"] / base - 1
    tube = check_truss(ten_bar(), designs["classical"][0]["areas"], STRESS, DISPLACEMENT, A_MIN, tube_ratio=10.0)
    return dict(designs=designs, table=table, gravity_increase=grav, buckling_increase=buck, classical_buckling_use=tube["use"]["buckling"],
                t1=all(r["best"] is not None and abs(r["best"] - 2295.6) <= 0.1 for r in both),
                t2=T["slsqp", "classical", False]["either"] < 50 and T["slsqp", "classical", True]["either"] >= 95,
                t3=0.005 <= grav <= 0.04, t4=tube["use"]["buckling"] > 1 and buck > 0.01,
                runs={"|".join(map(str, j)): [{k: v for k, v in r.items() if k != "areas"} for r in rs] for j, rs in runs.items()})


def load(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def t5():
    """Multipliers of the classical optimum against re-solved problems. Needs t1."""
    p, x = polish("classical", load("t1")["designs"]["classical"][0]["areas"])
    k, e, rows = verify_kkt(p, x), 1e-3, []

    def value(label, t):
        if label.startswith("g"):
            i = int(label[1:]) - 1
            shift = np.zeros(len(p.meta["labels"]))
            shift[i] = t
            q = dataclasses.replace(p, g=lambda z: p.g(z) - shift, meta={**p.meta, "g": lambda z: p.g(z) - shift})
        else:
            low = p.lower.copy()
            low[int(label.split("x")[1]) - 1] -= t * low[0]       # relative change of the minimum area
            q = dataclasses.replace(p, lower=low)
        r = get_solver("sqp", hessian="bfgs", gtol=1e-10, ctol=1e-11).solve(q, x, Budget(work=1e5, max_iter=2000))
        return r.f, r.stop.name
    for label, lam in zip(k.active, k.multipliers):
        (up, s1), (dn, s2) = value(label, e), value(label, -e)
        want = lam if label.startswith("g") else lam * p.lower[0]
        slope = -(up - dn) / (2 * e)
        name = p.meta["labels"][int(label[1:]) - 1] if label.startswith("g") else f"minimum area bar {label.split('x')[1]}"
        rows.append(dict(constraint=name, multiplier=want * 1e3, slope=slope * 1e3, relative_error=abs(slope / want - 1), stops=[s1, s2]))
    return dict(rows=rows, holds=max(r["relative_error"] for r in rows) <= 1e-3)


def compliance_bound(t, displacement):
    """The bound of Phase 0: drop compatibility, keep stress limits and the external work limit."""
    import cvxpy as cp
    a, q = cp.Variable(t.m), cp.Variable(t.m)            # areas in 0.01 m^2, forces in units of the load
    Q, f = np.abs(t.f).max(), t.f[:, 0]
    cons = [t.B @ q == f / Q, cp.abs(q) <= STRESS * 1e-2 / Q * a, a >= A_MIN / 1e-2]
    energy = sum(cp.quad_over_lin(np.sqrt(l * Q / (t.E * 1e-2)) * q[e], a[e]) for e, l in enumerate(t.lengths))
    cons.append(energy <= np.abs(f).sum() / Q * displacement)
    pr = cp.Problem(cp.Minimize(t.density * 1e-2 * t.lengths @ a), cons)
    pr.solve(solver=cp.CLARABEL)
    return float(pr.value)


def t6():
    """T6 and G4: certified lower bounds. Needs t1."""
    d, out = load("t1")["designs"], {}
    for v, kw in VARIANTS.items():
        if v == "gravity":
            continue                                     # the load then depends on the areas: not covered
        t, up = truss_of(v), d[v][0]["mass"]
        r = truss_lower_bound(t, up, STRESS, a_min=A_MIN, gap=1e-5, max_seconds=600, **kw)
        out[v] = dict(lower=r.lower, upper=up, ratio=r.lower / up, nodes=r.nodes, seconds=r.seconds, status=r.status,
                      verified=verify_bound(t, json.loads(json.dumps(r.certificate))), history=r.history)
        if v == "classical":
            (OUT / "certificate.json").write_text(json.dumps(r.certificate), encoding="utf-8")
            out[v]["compliance_bound"] = compliance_bound(t, DISPLACEMENT)
    c = out["classical"]
    return dict(bounds=out, holds=c["verified"] >= 0.9 * 2295.6 and c["seconds"] <= 600,
                g4=all(abs(b["verified"] / b["lower"] - 1) <= 1e-9 for b in out.values()))


# ---------------------------------------------------------------- follow-ups

def follow_published():
    """Published designs re-analysed. Areas in square inches as tabulated in arXiv:1306.1454, tables 1 and 2."""
    rows = [("Sedaghati", "classical", 5060.85, [30.5218, .1, 23.1999, 15.2229, .1, .5514, 7.4572, 21.0364, 21.5284, .1]),
            ("Schmit and Miura", "classical", 5076.85, [30.67, .1, 23.76, 14.59, .1, .1, 8.578, 21.07, 20.96, .1]),
            ("arXiv:1306.1454", "classical", 5058.66, [30.5091, .1, 23.2004, 15.1926, .1, .5559, 7.4612, 21.0714, 21.4731, .1]),
            ("Rizzi", "loads 150/50", 4676.92, [23.53, .1, 25.29, 14.37, .1, 1.97, 12.39, 12.83, 20.33, .1]),
            ("arXiv:1306.1454", "loads 150/50", 4675.43, [23.3187, .1, 25.5790, 14.6640, .1, 1.9695, 12.2654, 12.6473, 20.3422, .1])]
    b, out = load("t6")["bounds"], []
    for who, v, pounds, a in rows:
        t, a = truss_of(v), np.array(a) * INCH2
        c = check_truss(t, a, STRESS, DISPLACEMENT, A_MIN)
        out.append(dict(source=who, variant=v, published=pounds, recomputed=float(t.mass(a) / LB), lower_bound=b[v]["verified"] / LB,
                        use_stress=c["use"]["stress"], use_displacement=c["use"]["displacement"]))
    return dict(rows=out)


def follow_units():
    """Which part of the raw SI statement stops SLSQP: the unit of the areas, of the limits or of the mass?"""
    base, rows = truss_problem(ten_bar(), **VARIANTS["classical"]), []
    masses = [d["mass"] for d in load("t1")["designs"]["classical"]]
    size = np.r_[np.full(20, STRESS), np.full(16, DISPLACEMENT)]
    for areas, limits, mass in itertools.product((True, False), repeat=3):      # True: scaled
        p, k, M = base, 1.0, 1.0
        if not limits:                                   # Pa and m instead of fractions of the limit
            p = dataclasses.replace(p, g=lambda x: base.g(x) * size, jac_g=lambda x: base.jac_g(x) * size[:, None])
        if not mass:                                     # kg instead of tonnes
            M = 1e3
            p = dataclasses.replace(p, f=lambda x: 1e3 * base.f(x), grad=lambda x: 1e3 * base.grad(x))
        if not areas:                                    # m^2 instead of 0.01 m^2
            p, k = p.rescaled(100.0), 100.0
        hits, stops = 0, {}
        for a0 in area_starts():
            r = get_solver("scipy-c").solve(p, a0 / 1e-2 / k, BUDGET)
            x = r.x * k
            ok = np.all(x > 0) and max(base.g(x).max(), (base.lower - x).max()) <= 1e-6 and any(abs(r.f / M * 1e3 / m - 1) <= 1e-5 for m in masses)
            hits += bool(ok)
            stops[r.message or r.stop.name] = stops.get(r.message or r.stop.name, 0) + 1
        rows.append(dict(areas_scaled=areas, limits_scaled=limits, mass_scaled=mass, solved=hits, interval=wilson(hits, 100), messages=stops))
    return dict(rows=rows)


def follow_beam():
    """The beam again with SLSQP, once with the mass in kg and once divided by the optimal mass."""
    rows, box = [], np.log([[0.005, 0.2], [0.005, 0.4]])
    for name, c in (("self-weight", Cantilever()), ("no self-weight", Cantilever(gravity=0))):
        p = beam_problem(c)
        best = get_solver("sqp").solve(p).f
        for unit in (1.0, best):
            q = dataclasses.replace(p, f=lambda x: p.f(x) / unit, grad=lambda x: p.grad(x) / unit, hess=lambda x: p.hess(x) / unit)
            runs = [make("slsqp").solve(q, x) for x in np.random.default_rng(SEED).uniform(box[:, 0], box[:, 1], (100, 2))]
            rows.append(dict(beam=name, scaled=unit != 1.0, solved=sum(r.violation <= 1e-6 and abs(r.f * unit / best - 1) <= 1e-6 for r in runs),
                             largest_violation=max(r.violation for r in runs)))
    return dict(rows=rows)


def follow_scaling():
    """Cost of the global bound against the number of redundant forces."""
    rows = []
    for bays in (1, 2, 3, 4):
        t = bay_truss(bays)
        kw = dict(displacement=DISPLACEMENT * bays / 2)
        best = None
        for a0 in area_starts(30, SEED + bays, t.m):
            r = get_solver("scipy-c").solve(truss_problem(t, a0=a0, **kw), budget=BUDGET)
            if r.violation <= 1e-6 and r.stop.name == "KKT" and (best is None or r.f < best):
                best = r.f
        b = truss_lower_bound(t, best * 1e3, STRESS, a_min=A_MIN, gap=1e-3, max_seconds=300, **kw)
        rows.append(dict(bays=bays, bars=t.m, redundant=int(t.redundancy), mass=best * 1e3, ratio=b.lower / b.upper, nodes=b.nodes, seconds=b.seconds,
                         status=b.status, verified=verify_bound(t, b.certificate)))
        print(rows[-1], flush=True)
    return dict(rows=rows)


EXPERIMENTS = dict(s=s, t1=t1, t5=t5, t6=t6, follow_published=follow_published, follow_units=follow_units, follow_beam=follow_beam, follow_scaling=follow_scaling)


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
