"""Phase 5 experiments: energy-aware drone. Writes one JSON per experiment to results/phase5/.

    python experiments/phase5/run.py            # everything, a few minutes on two cores
    python experiments/phase5/run.py d1 d9      # selected ones

Thresholds are those of PREDICTIONS_PHASE5.md. Experiments named follow_* were added afterwards.
Every vehicle number is an assumption.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

from engopt.flight_control import EnergyMPC, Replanner, Tracker, closed_loop, gusts
from engopt.models import Mission, Quadrotor, plan, shortest_around
from engopt.models.drone import EN, LEN, VEL
from engopt.optimal_control import LinearMPC, fastest_transfer, least_effort, riccati
from engopt.record import environment
from engopt.routing import exhaustive, greedy, milp
from engopt.verify_flight import fly

OUT = Path(__file__).resolve().parents[2] / "results" / "phase5"
SEED = 2026
Q = Quadrotor()
FREE, LEG = Mission(zones=()), Mission()


def flown(t, m=LEG, q=Q):
    """A planned trajectory replayed by the separate simulator."""
    z = fly(q, m.start, t.t, t.u, m.wind, zones=m.zones)
    return dict(energy=t.energy, time=float(t.t[-1]), length=t.length, sim_energy=z["energy"], energy_error=abs(z["energy"] / t.energy - 1),
                end_error=float(np.hypot(*(np.array(z["end"]) - m.goal))), clearance=z["clearance"], top_speed=z["top_speed"], thrust=z["thrust"])


def d1():
    """D1 to D3: the checks of the specification."""
    N = [10, 20, 40, 80, 160]
    out = {}
    for rule in ("hold", "trapezoid"):
        e = [least_effort(100.0, 20.0, n, rule)[0] - 15 for n in N]
        out[rule] = dict(steps=N, error=e, slope=float(np.polyfit(np.log(N), np.log(e), 1)[0]), relative_at_40=e[2] / 15)
    fast = fastest_transfer(200.0, 12.0, 3.0, 160)
    # double integrator, 0.5 s steps
    h = 0.5
    A, B, W, R = np.array([[1, h], [0, 1]]), np.array([[h * h / 2], [h]]), np.eye(2), np.array([[1.0]])
    P, K = riccati(A, B, W, R)
    rng, gap = np.random.default_rng(SEED), 0.0
    for n in range(3, 21):
        c = LinearMPC(A, B, W, R, P, n)
        for _ in range(20):
            x = rng.standard_normal(2) * 5
            gap = max(gap, float(np.abs(c(x) + K @ x).max() / max(1, np.abs(K @ x).max())))

    def cost(control):
        x, J = np.array([5.0, 0.0]), 0.0
        for _ in range(400):
            u = np.atleast_1d(control(x))
            J += x @ W @ x + float(u @ R @ u)
            x = A @ x + B @ u
        return float(J)
    best = cost(lambda x: -K @ x)
    short = {n: cost(LinearMPC(A, B, W, R, W, n)) / best - 1 for n in (3, 5, 10, 20)}
    tight = cost(LinearMPC(A, B, W, R, P, 10, limit=1.0)) / best - 1
    hold = out["hold"]
    return dict(effort=out, fastest=fast, exact=200 / 12 + 4, mpc_gap=gap, short=short, limited=tight,
                d1_hold=abs(hold["slope"] + 2) <= 0.1 and hold["relative_at_40"] <= 1e-3,
                d1_trapezoid=abs(out["trapezoid"]["slope"] + 2) <= 0.1 and out["trapezoid"]["relative_at_40"] <= 1e-3,
                d2=abs(fast / (200 / 12 + 4) - 1) <= 1e-3, d3=gap <= 1e-10 and short[3] >= 0.01)


def hamiltonian(t, m, q=Q):
    """P + costate . dynamics at the middle of each step, with costates read off the multipliers."""
    N, nu = len(t.t) - 1, t.record.nu.reshape(-1, 4) * EN / np.array([LEN, LEN, VEL, VEL])
    w = np.array(m.wind)
    d = np.array(q.drag(*(t.v - w).T)).T
    P = q.power(*(t.v - w).T, *t.u.T)
    f = np.hstack([t.v, t.u - d])
    mid = lambda a: (a[1:] + a[:-1]) / 2
    return mid(P) - (nu * mid(f)).sum(axis=1), nu, N


def d4():
    """D4 to D7: planned trajectories, bounds and multipliers."""
    straight = plan(Q, FREE, steps=120)
    low = Q.leg(400.0)
    s = flown(straight, FREE)
    T = 1.6 * s["time"]
    slow = plan(Q, FREE, steps=120, time=T, bends=(60, -60, 100, -100, 150))
    w = flown(slow, FREE)
    zone = LEG.zones[0]
    lengths = {k: shortest_around(LEG.start, LEG.goal, zone, k) for k in (1, -1)}
    bounds = {k: Q.leg(v) for k, v in lengths.items()}
    routes, rng = [], np.random.default_rng(SEED)
    for bend in rng.uniform(-150, 150, 40):
        try:
            t = plan(Q, LEG, steps=60, bends=(float(bend),))
            above = float(np.interp(200.0, t.p[:, 0], t.p[:, 1])) > zone[1]
            routes.append(dict(bend=float(bend), energy=t.energy, left=bool(above), status=t.status))
        except RuntimeError:
            routes.append(dict(bend=float(bend), energy=None, left=None, status="failed"))
    right, left = plan(Q, LEG, steps=120, bends=(-90,)), plan(Q, LEG, steps=120, bends=(90,))
    r, l = flown(right), flown(left)
    H, nu, _ = hamiltonian(right, LEG)
    hover = float(Q.cruise(0.0))
    kinds = {b: sum(1 for x in routes if x["left"] is b) for b in (True, False)}
    spread = max((max(e) - min(e)) / min(e) for e in ([x["energy"] for x in routes if x["left"] is b] for b in (True, False)) if e)
    return dict(straight=s, bound=low, straight_ratio=low / s["energy"], slow=w, slow_time=T, slow_extra=w["energy"] / s["energy"] - 1, slow_length=w["length"] / 400 - 1,
                lengths={str(k): v for k, v in lengths.items()}, bounds={str(k): v for k, v in bounds.items()}, right=r, left=l, routes=routes, spread=spread,
                zone_ratio=min(bounds.values()) / r["energy"], left_excluded=bounds[1] > r["energy"], hamiltonian=(H / hover).tolist(), hover=hover, speeds=Q.best_speeds(),
                paths=dict(right=right.p.tolist(), left=left.p.tolist(), straight=straight.p.tolist(), slow=slow.p.tolist(), speed=np.hypot(*right.v.T).tolist(), t=right.t.tolist(),
                           push=np.hypot(*right.u.T).tolist(), power=[float(v) for v in Q.power(*right.v.T, *right.u.T)], costate=nu.tolist()),
                d4=low >= 0.99 * s["energy"] and s["energy"] >= 0.999 * low, d5=w["energy"] >= 1.2 * s["energy"] and w["length"] >= 1.05 * 400,
                d6=min(kinds.values()) > 0 and min(bounds.values()) >= 0.98 * r["energy"], d7=float(np.abs(H).max()) <= 0.01 * hover)


HOVER_WORK = 60.0                                             # s at each target


def random_mission(rng, targets=8, size=3000.0):
    """Targets uniform in a square of 6 km around the base, priorities 1 to 10."""
    return rng.uniform(-size, size, (targets, 2)), rng.integers(1, 11, targets).astype(float)


def energies(points, q=Q, distance=None):
    """Energy matrix: least leg energy in calm air plus hovering at the target."""
    P = np.vstack([[0, 0], points])
    D = np.linalg.norm(P[:, None] - P[None], axis=2) if distance is None else distance
    E = q.leg(D.ravel()).reshape(D.shape)
    E[:, 1:] += HOVER_WORK * q.cruise(0.0)
    np.fill_diagonal(E, 0.0)
    return E


def d8():
    """D8, and what wind does to these plans."""
    rng, rows = np.random.default_rng(SEED), []
    extra = lambda d: Q.leg(d) - Q.best_speeds()[2] * d
    for _ in range(100):
        pts, pr = random_mission(rng)
        E = energies(pts)
        a, b, c = exhaustive(E, pr, Q.usable), milp(E, pr, Q.usable), greedy(E, pr, Q.usable)
        P = np.vstack([[0, 0], pts])
        stops, worst = [0, *a[2], 0], {}
        for speed in (3.0, 5.0, 8.0):
            tot = []
            for ang in np.arange(0, 360, 45):
                w = speed * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
                e = 0.0
                for i, j in zip(stops[:-1], stops[1:]):
                    d = P[j] - P[i]
                    D = float(np.linalg.norm(d))
                    e += Q.ground_cost(w[0], w[1], *(d / D))[0] * D + extra(D)
                    e += HOVER_WORK * float(Q.cruise(speed)) if j else 0.0
                tot.append(e)
            worst[str(speed)] = [min(tot), max(tot)]
        rows.append(dict(best=a[0], best_energy=a[1], tour=a[2], milp=b[0], milp_energy=b[1], greedy=c[0], visited=len(a[2]), total=float(pr.sum()), wind=worst))
    same = sum(abs(r["best"] - r["milp"]) < 1e-9 and r["milp_energy"] <= Q.usable * (1 + 1e-6) for r in rows)
    same_energy = sum(abs(r["best_energy"] / r["milp_energy"] - 1) < 1e-6 for r in rows)
    ratio = np.array([r["greedy"] / r["best"] for r in rows])
    return dict(rows=rows, same=same, same_energy=same_energy, greedy_worse=int((ratio < 1 - 1e-9).sum()), greedy_mean=float(ratio.mean()), greedy_min=float(ratio.min()), budget=Q.usable, battery=Q.battery,
                d8=same == 100 and (ratio < 1 - 1e-9).sum() >= 20 and ratio.min() <= 0.85)


CONTROLLERS = {"track calm plan": lambda p: Tracker(p, Q, LEG), "mpc 8 s": lambda p: EnergyMPC(Q, LEG, 8.0), "mpc 8 s, straight": lambda p: EnergyMPC(Q, LEG, 8.0, cost_to_go="straight"),
               "replan": lambda p: Replanner(Q, LEG)}


def _trial(k):
    calm = plan(Q, LEG, steps=60, bends=(-90,))
    rng = np.random.default_rng([SEED, k])
    a = rng.uniform(0, 2 * np.pi)
    w = gusts(121, (5 * np.cos(a), 5 * np.sin(a)), 1.5, rng)
    row = dict(angle=float(np.degrees(a)))
    for name, new in CONTROLLERS.items():
        r = closed_loop(new(calm), Q, LEG, w)
        path = r.pop("path")
        row[name] = dict(r, arrived=bool(r["arrived"]))
        if k < 3:
            row[name]["path"] = path[::5, :2].tolist()
    if k < 10:
        r = closed_loop(EnergyMPC(Q, LEG, 8.0, cost_to_go=None), Q, LEG, w)
        r.pop("path")
        row["no cost-to-go"] = dict(r, arrived=bool(r["arrived"]))
    return row


def d9():
    """D9 to D11: paired wind trials. 5 m/s mean wind from a random direction, gusts of 1.5 m/s."""
    with ProcessPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(_trial, range(40)))
    E = {n: np.array([r[n]["energy"] for r in rows]) for n in CONTROLLERS}
    m, t, r = E["mpc 8 s"], E["track calm plan"], E["replan"]
    rng = np.random.default_rng(SEED)

    def compare(a, b):
        boot = [float((a[i].mean() / b[i].mean())) for i in rng.integers(0, len(a), (4000, len(a)))]
        return dict(ratio=float(a.mean() / b.mean()), interval=[float(v) for v in np.percentile(boot, [2.5, 97.5])], better=int((a < b).sum()),
                    p=float(wilcoxon(a, b).pvalue), p_sign=float(binomtest(int((a < b).sum()), len(a)).pvalue))
    out = {"mpc against tracking": compare(m, t), "mpc against replanning": compare(m, r), "straight cost-to-go against tracking": compare(E["mpc 8 s, straight"], t),
           "mpc against straight cost-to-go": compare(m, E["mpc 8 s, straight"])}
    summary = {n: dict(mean=float(E[n].mean()), arrived=sum(x[n]["arrived"] for x in rows), worst_clearance=min(x[n]["clearance"] for x in rows), entered=sum(x[n]["clearance"] < 0 for x in rows),
                       solve_ms=float(np.median([x[n]["solve_ms"] for x in rows])), worst_ms=max(x[n]["worst_ms"] for x in rows), fails=sum(x[n]["fails"] for x in rows),
                       time=float(np.mean([x[n]["time"] for x in rows]))) for n in CONTROLLERS}
    none = [x["no cost-to-go"] for x in rows if "no cost-to-go" in x]
    a = out["mpc against tracking"]
    return dict(rows=rows, summary=summary, tests=out, none_arrived=sum(x["arrived"] for x in none), none_n=len(none),
                d9=a["ratio"] < 1 and a["p"] < 0.05 and out["mpc against replanning"]["ratio"] <= 1.03, d10=summary["mpc 8 s"]["worst_clearance"] >= -0.5, d11=not any(x["arrived"] for x in none))


def d12():
    """D12 and the follow-up: horizon length against the quality of the cost-to-go, calm air."""
    rows = []
    for ctg in ("around", "straight"):
        for H in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0):
            r = closed_loop(EnergyMPC(Q, LEG, H, cost_to_go=ctg), Q, LEG)
            rows.append(dict(cost_to_go=ctg, horizon=H, energy=r["energy"], arrived=bool(r["arrived"]), solve_ms=r["solve_ms"], clearance=r["clearance"], length=r["length"]))
    r = closed_loop(Replanner(Q, LEG), Q, LEG)
    at = lambda c, H: next(x["energy"] for x in rows if x["cost_to_go"] == c and x["horizon"] == H)
    return dict(rows=rows, replan=r["energy"], extra=at("around", 2.0) / at("around", 8.0) - 1, extra_straight=at("straight", 2.0) / at("straight", 8.0) - 1,
                d12=at("around", 2.0) >= 1.03 * at("around", 8.0))


def d13():
    """A whole mission around a large no-fly zone."""
    rng, out = np.random.default_rng(SEED), []
    zone = (1200.0, 600.0, 400.0)
    while len(out) < 5:
        pts, pr = random_mission(rng)
        if min(np.hypot(pts[:, 0] - zone[0], pts[:, 1] - zone[1])) < zone[2] + 50:
            continue
        P = np.vstack([[0, 0], pts])
        n = len(P)
        D = np.array([[0.0 if i == j else min(shortest_around(P[i], P[j], zone, s) for s in (1, -1)) for j in range(n)] for i in range(n)])
        E, naive = energies(pts, distance=D), energies(pts)
        value, planned, tour = milp(E, pr, Q.usable)
        _, _, blind = milp(naive, pr, Q.usable)
        legs, total, ok = [], 0.0, []
        for i, j in zip([0, *tour], [*tour, 0]):
            m = Mission(tuple(P[i]), tuple(P[j]), (zone,))
            side = min((1, -1), key=lambda s: shortest_around(P[i], P[j], zone, s))
            straight = D[i, j] < np.linalg.norm(P[i] - P[j]) * (1 + 1e-9)
            t = plan(Q, m, steps=max(60, int(D[i, j] / 12)), bends=(0.0,) if straight else (side * 450.0, side * 300.0))
            z = flown(t, m)
            legs.append(dict(z, start=list(map(float, P[i])), goal=list(map(float, P[j])), path=t.p[::2].tolist(), formula=float(Q.leg(D[i, j])), detour=float(D[i, j] - np.linalg.norm(P[i] - P[j]))))
            total += z["sim_energy"] + (HOVER_WORK * float(Q.cruise(0.0)) if j else 0.0)
        out.append(dict(value=value, planned=planned, flown=total, ratio=total / planned, tour=tour, legs=legs, targets=pts.tolist(), priority=pr.tolist(), zone=zone,
                        left=1 - total / Q.battery, blind_tour=blind, detours=sum(x["detour"] > 1 for x in legs)))
    return dict(missions=out, reserve=Q.reserve, d13=all(abs(m["ratio"] - 1) <= 0.03 for m in out), detours=sum(m["detours"] for m in out))


def follow_time():
    """Energy against a prescribed flight time."""
    rows = []
    for T in (26, 26.5, 27.5, 29.2, 32, 36, 40, 45, 50, 60, 70):
        t = plan(Q, FREE, steps=80, time=float(T), bends=(0.0, 60, -100, 150, 200))
        rows.append(dict(time=T, energy=t.energy, length=t.length, status=t.status, mean_speed=t.length / T))
    return dict(rows=rows)


def follow_vehicle():
    """What the assumed vehicle numbers do to the result, one at a time, and no energy back from braking."""
    base = Q.leg(400.0)
    cases = {"nominal": Q, "mass +20 %": replace(Q, mass=3.0), "drag area +20 %": replace(Q, drag_area=0.036), "profile power +20 %": replace(Q, profile=86.4), "induced factor +20 %": replace(Q, induced_factor=1.38),
             "efficiency 0.65": replace(Q, efficiency=0.65)}
    rows = [dict(case=k, energy=float(q.leg(400.0)), change=float(q.leg(400.0) / base - 1), range_speed=q.best_speeds()[1], hover=float(q.cruise(0.0))) for k, q in cases.items()]
    q0 = replace(Q, recovery=0.0)
    t, n = plan(q0, FREE, steps=120), plan(Q, FREE, steps=120)
    old = fly(q0, (0, 0), n.t, n.u)["energy"]
    return dict(rows=rows, no_recovery=dict(energy=t.energy, time=float(t.t[-1]), change=t.energy / n.energy - 1, old_plan=old, old_plan_extra=old / t.energy - 1), lowest_power=float(Q.power(*n.v.T, *n.u.T).min()))


def follow_costate():
    """Does the Hamiltonian go to zero on finer grids, and where is it largest?"""
    rows = []
    for N in (60, 120, 240, 480):
        t = plan(Q, LEG, steps=N, bends=(-90,))
        H = np.abs(hamiltonian(t, LEG)[0]) / float(Q.cruise(0.0))
        jump = np.linalg.norm(np.diff(t.u, axis=0), axis=1)
        near = np.convolve(jump > 0.5, np.ones(3), "same") > 0        # steps next to a jump of the thrust
        rows.append(dict(steps=N, largest=float(H.max()), median=float(np.median(H)), largest_away=float(H[~near].max()), near=int(near.sum()), at=float(t.t[int(H.argmax())] / t.t[-1])))
    return dict(rows=rows)


def follow_zone():
    """The leg formula with the shortest way around, on random legs that the zone really blocks."""
    rng, rows = np.random.default_rng(SEED), []
    while len(rows) < 20:
        a, b = rng.uniform(-600, 600, 2), rng.uniform(-600, 600, 2)
        z = (0.0, 0.0, float(rng.uniform(60, 200)))
        if min(np.linalg.norm(a), np.linalg.norm(b)) < z[2] + 20:
            continue
        L = {s: shortest_around(a, b, z, s) for s in (1, -1)}
        side = min(L, key=L.get)
        direct = float(np.linalg.norm(b - a))
        if L[side] < direct + 1:
            continue
        m = Mission(tuple(a), tuple(b), (z,))
        t = plan(Q, m, steps=max(60, int(direct / 6)), bends=(side * z[2] * 1.3, side * z[2] * 0.8, side * z[2] * 2))
        w = flown(t, m)
        rows.append(dict(direct=direct, shortest=L[side], radius=z[2], energy=t.energy, formula=float(Q.leg(L[side])), ratio=t.energy / float(Q.leg(L[side])), **{k: w[k] for k in ("energy_error", "end_error", "clearance")}))
    r = [x["ratio"] for x in rows]
    return dict(rows=rows, smallest=min(r), largest=max(r))


EXPERIMENTS = dict(d1=d1, d4=d4, d8=d8, d9=d9, d12=d12, d13=d13, follow_costate=follow_costate, follow_zone=follow_zone, follow_time=follow_time, follow_vehicle=follow_vehicle)


def main(names=None, out=None):
    global OUT
    OUT = Path(out or OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vehicle.json").write_text(json.dumps(asdict(Q), indent=1), encoding="utf-8")
    for name in names or EXPERIMENTS:
        t = time.time()
        res = EXPERIMENTS[name]()
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item()), encoding="utf-8")
        print(f"{name}: {time.time() - t:.1f} s", {k: v for k, v in res.items() if isinstance(v, (bool, np.bool_))}, flush=True)
    (OUT / "environment.json").write_text(json.dumps(environment(), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
