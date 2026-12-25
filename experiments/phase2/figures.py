"""Draws the Phase 2 figures from results/phase2/*.json.

    python experiments/phase2/figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase1"))
from figures import BLUE, GREEN, GREY, ORANGE, STYLE, W, letter  # noqa: E402

RES, FIG = ROOT / "results" / "phase2", ROOT / "report" / "figures"


def load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def geometry():
    """HS12: how the methods approach the solution. Right: why "infeasible" is a local statement."""
    d, t = load("paths"), load("p10")["trap"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.1), layout="constrained")
    X, Y = np.meshgrid(np.linspace(0, 6, 200), np.linspace(-0.4, 7, 200))
    a.contour(X, Y, 0.5 * X**2 + Y**2 - X * Y - 7 * X - 7 * Y, levels=12, colors="#BBBBBB", linewidths=0.6)
    th = np.linspace(-np.pi / 2, np.pi / 2, 200)
    a.fill(2.5 * np.cos(th), 5 * np.sin(th), color=BLUE, alpha=0.10, lw=0)
    a.plot(2.5 * np.cos(th), 5 * np.sin(th), color=GREY, lw=1)
    bar, pen, sq = (np.array(v) for v in ([r["x"] for r in d["barrier"]], [r["x"] for r in d["penalty"]], d["sqp"]))
    a.plot(*bar.T, "o-", color=BLUE, ms=3, label="Barrier")
    a.plot(*pen.T, "s-", color=ORANGE, ms=3, label="Penalty")
    a.plot(2, 3, "*", color="black", ms=9)
    a.annotate("solution", (2, 3), xytext=(1.9, 1.75), fontsize=8, ha="center")
    a.text(0.25, 0.1, "feasible", fontsize=8, color=GREY)
    a.set(xlim=(0, 6), ylim=(-0.4, 7), xlabel="$x_1$", ylabel="$x_2$")
    a.legend(loc="lower right")
    x = np.linspace(-3, 3, 400)
    b.axhline(0, color=GREY, lw=0.8)
    b.plot(x, x**3 - 3 * x + 3, color="black", lw=1.2)
    f = lambda z: z**3 - 3 * z + 3
    no = np.array([r["x1"] for r in t if r["sqp"] == "INFEASIBLE" and abs(r["x1"]) <= 3])
    yes = np.array([r["x1"] for r in t if r["sqp_solved"] and abs(r["x1"]) <= 3])
    b.plot(yes, f(yes), "o", color=BLUE, ms=3, label="SQP solves it")
    b.plot(no, f(no), "x", color=ORANGE, ms=4, label='SQP says "infeasible"')
    b.annotate("feasible: g ≤ 0", (-2.5, -4), fontsize=8, ha="center", xytext=(-1.35, -8.6))
    b.set(xlabel="$x_1$ at the start", ylabel="Constraint value g", ylim=(-16, 26))
    b.legend(loc="upper left")
    for ax, s in ((a, "a"), (b, "b")):
        letter(ax, s)
    return fig


def conditioning():
    d, q = load("p5")["problems"], load("p6")["problems"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.8), layout="constrained")
    for key, lab, col, mk in (("hs12", "HS12: 1 active of 2", BLUE, "o"), ("hs43", "HS43: 2 active of 4", ORANGE, "s"), ("hs22", "HS22: 2 active of 2", GREEN, "^")):
        r = d[key]["rows"]
        a.loglog([v["m"] for v in r], [v["condition"] for v in r], marker=mk, color=col, label=lab)
    a.invert_xaxis()
    a.set(xlabel="Barrier parameter μ", ylabel="Condition number of the Hessian", ylim=(1, 3e12))
    a.legend(loc="upper left")
    for key, col, mk in (("hs7", BLUE, "o"), ("hs40", ORANGE, "s")):
        r = q[key]["rows"]
        b.loglog([v["r"] for v in r], [v["violation"] for v in r], marker=mk, color=col, label=f"{key.upper()}, penalty")
        r = q[key]["al_log"]
        b.loglog([v["r"] for v in r], [v["violation"] for v in r], marker=mk, mfc="white", ls=":", color=col, label=f"{key.upper()}, augmented Lagrangian")
    b.set(xlabel="Penalty parameter r", ylabel="Constraint violation", ylim=(1e-12, 1e7))
    b.legend(loc="upper right", fontsize=7)
    for ax, s in ((a, "a"), (b, "b")):
        ax.margins(x=0.06)
        letter(ax, s)
    return fig


def sqp():
    d = load("p9")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.8), layout="constrained")
    for key, col, mk in (("hs12", BLUE, "o"), ("hs43", ORANGE, "s"), ("hs100", GREEN, "^")):
        for name, ls, face in (("errors", "-", col), ("bfgs_errors", ":", "white")):
            e = np.array(d["problems"][key][name])
            e = e[: int(np.argmax(e < 1e-11)) + 1] if (e < 1e-11).any() else e
            a.semilogy(e, marker=mk, ls=ls, color=col, mfc=face, ms=3.5, label=key.upper() if name == "errors" else None)
    a.plot([], [], ls=":", marker="o", mfc="white", color=GREY, ms=3.5, label="with BFGS")
    a.set(xlabel="Iteration", ylabel="Distance to the solution", xticks=range(0, 19, 3))
    a.legend(loc="lower left", fontsize=7)
    t = np.abs([r["angle"] for r in d["maratos"]])
    o = np.argsort(t)
    for k, col, mk, lab in (("exact without", ORANGE, "s", "Without correction"), ("exact with", BLUE, "o", "With correction")):
        b.plot(t[o], np.array([r[k] for r in d["maratos"]], float)[o], mk, ls="none", color=col, ms=3.5, label=lab)
    b.set(xlabel="Angle between start and solution (rad)", ylabel="SQP iterations", ylim=(0, None))
    b.margins(y=0.35)
    b.set_ylim(0, 11)
    b.legend(loc="upper left")
    for ax, s in ((a, "a"), (b, "b")):
        letter(ax, s)
    return fig


SOLVERS = {"sqp": "Own SQP, exact", "sqp-bfgs": "Own SQP, BFGS", "auglag": "Own augmented Lagr.", "barrier": "Own log barrier",
           "slsqp": "SciPy SLSQP", "trust-constr": "SciPy trust-constr", "ipopt": "IPOPT"}


def reliability2():
    t = {(r["problem"], r["solver"]): r["solved"] for r in load("benchmark")["table"]}
    P = list(dict.fromkeys(p for p, _ in t))
    M = np.array([[t.get((p, s), np.nan) for p in P] for s in SOLVERS])
    fig, ax = plt.subplots(figsize=(W, 2.9), layout="constrained")
    cmap = matplotlib.colormaps["cividis"].copy()
    cmap.set_bad("#EEEEEE")
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, "–" if np.isnan(v) else int(v), ha="center", va="center", fontsize=8, color="white" if v < 50 else "black")
    ax.set_xticks(range(len(P)), [p.upper().replace("HS", "") if p.startswith("hs") else "Mar." for p in P], fontsize=8)
    ax.set_yticks(range(len(SOLVERS)), SOLVERS.values(), fontsize=8)
    ax.axhline(3.5, color="white", lw=4)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Hock–Schittkowski problem number")
    fig.colorbar(im, ax=ax, label="Starts solved of 100", ticks=[0, 50, 100], shrink=0.9)
    return fig


FIGURES = dict(geometry=geometry, conditioning=conditioning, sqp=sqp, reliability2=reliability2)


def main(names=None):
    matplotlib.use("Agg")
    plt.rcParams.update(STYLE)
    FIG.mkdir(parents=True, exist_ok=True)
    for n in names or FIGURES:
        fig = FIGURES[n]()
        fig.savefig(FIG / f"{n}.png")
        plt.close(fig)
        print("wrote", f"{n}.png")


if __name__ == "__main__":
    main(sys.argv[1:])
