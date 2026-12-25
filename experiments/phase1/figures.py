"""Draws the Phase 1 figures from results/phase1/*.json. No number is computed anywhere else.

    python experiments/phase1/figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES, FIG = ROOT / "results" / "phase1", ROOT / "report" / "figures"
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#C04E00", "#00785A", "#6B6B6B"
STYLE = {"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
         "legend.fontsize": 8, "legend.frameon": False, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "lines.linewidth": 1.4,
         "lines.markersize": 4, "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans"}
W = 6.3                                     # text width of the report, inches


def load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def letter(ax, s):
    ax.text(-0.17, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def rates():
    d1, d2 = load("p1")["rows"], load("p2")["gradient_descent"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.8), layout="constrained")
    k = np.array([r["kappa"] for r in d1])
    dec = lambda rate: np.log(0.1) / np.log(rate)
    a.loglog(k, [r["steps_per_decade_predicted"] for r in d1], color=GREY, label="Theory, worst start")
    a.loglog(k, [dec(r["predicted"] * (1 + r["max_relative_deviation"])) for r in d1], "o", color=BLUE,
             label="Measured, worst start")
    med = [np.median(dec(np.array(r["random_mean_rates"]))) for r in d1]
    a.loglog(k, med, "s", mfc="white", color=ORANGE, label="Median of 100 random starts")
    a.set(xlabel="Condition number", ylabel="Steps per factor of ten in f")
    a.legend(loc="upper left", borderaxespad=0)
    a.set_ylim(None, 3e8)
    c = [r["condition_number"] for r in d2]
    for key, lab, col, mk in (("gd", "Gradient descent", ORANGE, "s"), ("bfgs", "BFGS", GREEN, "^"), ("newton", "Newton", BLUE, "o")):
        y = [r[key] for r in d2]
        b.loglog(c, y, marker=mk, color=col)
        b.annotate(lab, (c[-1], y[-1]), xytext=(0, 6), textcoords="offset points", ha="right", color=col, fontsize=8)
    b.set(xlabel="Condition number after rescaling", ylabel="Iterations to the same accuracy", ylim=(0.6, None))
    b.margins(y=0.12)
    for ax, s in ((a, "a"), (b, "b")):
        ax.margins(x=0.06)
        letter(ax, s)
    return fig


def differences():
    d = load("p3")
    h = np.array(d["steps"])
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.6), sharex=True, sharey=True, layout="constrained")
    names = {"rosenbrock-2": "Rosenbrock", "beale": "Beale", "himmelblau": "Himmelblau", "powell": "Powell singular"}
    for ax, (key, title) in zip(axs.flat, names.items()):
        for m, col, ls in (("forward", ORANGE, "-"), ("central", BLUE, "--"), ("complex", GREEN, ":")):
            v = d["functions"][key][m]
            lo = 1e-17                                    # zero error is drawn at this floor
            f = lambda q: np.maximum(np.array(v[q]), lo)
            ax.fill_between(h, f("q25"), f("q75"), color=col, alpha=0.18, lw=0)
            ax.plot(h, f("median"), color=col, ls=ls, label=f"{m.capitalize()} {'step' if m == 'complex' else 'differences'}")
        ax.set(xscale="log", yscale="log", title=title)
        ax.set_xticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3])
        ax.margins(0.03)
    fig.supxlabel("Relative step size", fontsize=9)
    fig.supylabel("Relative error of the gradient", fontsize=9)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    return fig


def convergence():
    d = load("orders")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.8), layout="constrained")
    r = d["rosenbrock"]
    for key, lab, col, mk in (("bfgs", "BFGS", GREEN, "^"), ("newton", "Newton", BLUE, "o")):
        y = np.array(r[key])
        y = y[: int(np.argmax(y < 1e-14)) + 1] if (y < 1e-14).any() else y
        a.semilogy(y[y > 0], marker=mk, color=col, ms=3)       # an exact zero ends the curve
        i = int(np.argmax(y < 1e-7))
        a.annotate(lab, (i, y[i]), xytext=(-10, 0), textcoords="offset points", ha="right", va="center", color=col, fontsize=8)
    a.semilogy(np.array(r["sd"])[: len(r["bfgs"])], color=ORANGE, ls="--")
    a.annotate("Steepest descent", (len(r["bfgs"]) - 1, r["sd"][len(r["bfgs"])]), xytext=(0, 5), textcoords="offset points",
               ha="right", color=ORANGE, fontsize=8)
    a.set(xlabel="Iteration", ylabel="Distance to the minimizer", title="Rosenbrock")
    e = np.array(d["powell"]["errors"])
    k = np.arange(e.size)
    b.semilogy(k, e, "o", color=BLUE, ms=3, label="Newton, measured")
    b.semilogy(k, e[-1] * (2 / 3.0) ** (k - k[-1]), color=GREY, lw=1, label="Ratio 2/3 per step")
    b.set(xlabel="Iteration", title="Powell singular")
    b.legend(loc="lower left")
    for ax, s in ((a, "a"), (b, "b")):
        ax.margins(0.04)
        letter(ax, s)
    return fig


def errors():
    d, q = load("noise"), load("solve_error")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.8), layout="constrained")
    x = [r["delta"] for r in d["rows"]]
    a.loglog(x, [r["bound"] for r in d["rows"]], color=GREY, label="Bound δ/μ")
    a.loglog(x, [r["worst"] for r in d["rows"]], "o", color=BLUE, label="Constant error, worst direction")
    a.loglog(x, [r["random"] for r in d["rows"]], "s", mfc="white", color=ORANGE, label="Random error")
    a.set(xlabel="Gradient error δ", ylabel="Distance where descent stalls")
    a.legend(loc="upper left")
    a.set_ylim(None, 2000 * max(r["bound"] for r in d["rows"]))
    for name, col, mk, lab in (("float32", ORANGE, "s", "32-bit"), ("float64", BLUE, "o", "64-bit")):
        rows = [r for r in q[name]["rows"] if r["median"] is not None]
        k, m = np.array([r["kappa"] for r in rows]), np.array([r["median"] for r in rows])
        b.errorbar(k, m, [m - [r["low"] for r in rows], [r["high"] for r in rows] - m], fmt=mk, color=col, elinewidth=0.8, label=lab)
    b.set(xscale="log", yscale="log", xlabel="Condition number", ylabel="Relative error of the solution")
    b.legend(loc="lower right")
    for ax, s in ((a, "a"), (b, "b")):
        ax.margins(x=0.05)
        letter(ax, s)
    return fig


LABEL = {"gd": "Gradient descent", "sd": "Steepest descent", "cg": "Nonlinear CG", "lbfgs": "L-BFGS", "bfgs": "BFGS",
         "sr1": "SR1 trust region", "newton": "Newton", "tr-newton": "Trust-region Newton", "scipy-CG": "SciPy CG",
         "scipy-L-BFGS-B": "SciPy L-BFGS-B", "scipy-BFGS": "SciPy BFGS", "scipy-Newton-CG": "SciPy Newton-CG",
         "scipy-trust-exact": "SciPy trust-exact"}
PLABEL = {"quadratic-1e2": "Quadr.\nκ = 10²", "quadratic-1e4": "Quadr.\nκ = 10⁴", "rosenbrock-2": "Rosen-\nbrock 2",
          "rosenbrock-10": "Rosen-\nbrock 10", "beale": "Beale", "powell": "Powell\nsingular", "himmelblau": "Himmel-\nblau",
          "rastrigin": "Rastrigin"}


def reliability():
    t = {(r["problem"], r["solver"]): r["solved"] for r in load("benchmark")["table"]}
    M = np.array([[t[p, s] for p in PLABEL] for s in LABEL])
    fig, ax = plt.subplots(figsize=(W, 4.3), layout="constrained")
    im = ax.imshow(M, cmap="cividis", vmin=0, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if v < 50 else "black")
    ax.set_xticks(range(len(PLABEL)), PLABEL.values(), fontsize=8)
    ax.set_yticks(range(len(LABEL)), LABEL.values(), fontsize=8)
    ax.axhline(7.5, color="white", lw=4)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, label="Starts solved, out of 100", ticks=[0, 25, 50, 75, 100], shrink=0.8)
    return fig


FIGURES = dict(rates=rates, differences=differences, convergence=convergence, errors=errors, reliability=reliability)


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
