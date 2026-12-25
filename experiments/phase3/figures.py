"""Draws the Phase 3 figures from results/phase3/*.json.

    python experiments/phase3/figures.py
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

from engopt.models import Cantilever, ten_bar  # noqa: E402

RES, FIG = ROOT / "results" / "phase3", ROOT / "report" / "figures"


def load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def beam():
    """Design space of the cantilever, and the multiplier used as a price."""
    d = load("s")
    c = Cantilever()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.2), layout="constrained")
    B, H = np.meshgrid(np.geomspace(5, 60, 400), np.geomspace(40, 220, 400))
    m = a.contour(B, H, c.mass(B / 1e3, H / 1e3), levels=[15, 20, 32.4, 50, 80], colors="#BBBBBB", linewidths=0.7)
    at = [(M / (7850 * 1.5 * h) * 1e6, h) for M, h in ((15, 49), (20, 49), (32.4, 180), (50, 180), (80, 180))]
    a.clabel(m, fmt=lambda v: f"{v:g} kg", fontsize=7, colors=GREY, manual=at)
    limits = [(c.tip_deflection(B / 1e3, H / 1e3) / c.deflection, BLUE, "-", "Deflection 6 mm"), (c.root_stress(B / 1e3, H / 1e3) / c.stress, GREEN, "--", "Stress 160 MPa"),
              (H / B / 3, ORANGE, "-.", "h = 3b"), (2 * c.buckling_use(B / 1e3, np.maximum(H, B) / 1e3), "black", ":", "Buckling, factor 2")]
    for Z, col, ls, lab in limits:
        a.contour(B, H, Z, levels=[1], colors=[col], linestyles=[ls], linewidths=1.5)
        a.plot([], [], color=col, ls=ls, label=lab)
    for key, mk, lab, off in (("self-weight", "o", "rule h ≤ 3b", (4, -19)), ("buckling formula", "s", "buckling formula", (8, 6))):
        q = d["designs"][key]
        a.plot(q["b_mm"], q["h_mm"], mk, color="black", ms=6, zorder=5)
        a.annotate(f"{q['mass']:.1f} kg", (q["b_mm"], q["h_mm"]), xytext=off, textcoords="offset points", fontsize=8, fontweight="bold")
    a.set(xscale="log", yscale="log", xlabel="Width b (mm)", ylabel="Height h (mm)")
    a.set_xticks([5, 10, 20, 50], ["5", "10", "20", "50"])
    a.set_yticks([40, 60, 100, 200], ["40", "60", "100", "200"])
    a.minorticks_off()
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower left", ncols=2, fontsize=8)
    t = np.array([r["change"] for r in d["prices"]]) * 100
    b.plot(t, [r["mass"] for r in d["prices"]], "-", color=BLUE, label="Solved again")
    b.plot(t, [r["predicted"] for r in d["prices"]], "--", color=ORANGE, label="Predicted from one multiplier")
    b.axvspan(-10, 10, color=GREY, alpha=0.12, lw=0)
    b.set(xlabel="Change of the deflection limit (%)", ylabel="Least mass (kg)")
    b.legend(loc="upper right")
    b.margins(x=0.03)
    for ax, s in ((a, "a"), (b, "b")):
        letter(ax, s)
    return fig


def trusses():
    """Local optima. Line width goes with the square root of the area."""
    d = load("t1")["designs"]
    show = [("classical", 0, "Best design"), ("classical", 1, "Second local optimum"), ("loads 150/50", 0, "Other loads, best design"), ("loads 150/50", 1, "Other loads, poor optimum")]
    show = [("classical", 0, "Best design"), ("classical", 1, "Second local optimum"), ("loads 150/50", 0, "Other loads, best design"), ("loads 150/50", 1, "Other loads, poor optimum")]
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.3), layout="constrained")
    for ax, (v, i, title), s in zip(axes.flat, show, "abcd"):
        q, t = d[v][i], ten_bar() if v == "classical" else ten_bar(((2, -150.0), (4, -150.0), (1, 50.0), (3, 50.0)))
        a = np.array(q["areas"])
        _, sig = t.analyse(a)
        for e, (p, r) in enumerate(t.bars):
            x, y = t.nodes[[p, r]].T
            small = a[e] < 1.01 * a.min()
            ax.plot(x, y, color=GREY if small else (BLUE if sig[e, 0] > 0 else ORANGE), lw=0.8 if small else 5.5 * np.sqrt(a[e] / 0.03), ls=":" if small else "-",
                    solid_capstyle="round", zorder=1)
        ax.plot(*t.nodes[:4].T, "o", color="white", mec="black", ms=5, zorder=3)
        ax.plot(*t.nodes[4:].T, "s", color="black", ms=6, zorder=3)
        for n in (1, 3):
            ax.annotate("", t.nodes[n] + [0, -2.6], t.nodes[n] + [0, -0.35], arrowprops=dict(arrowstyle="->", lw=1))
            if v == "loads 150/50":                      # a third of the size, upwards, at the upper joints
                ax.annotate("", t.nodes[n - 1] + [0, 1.9], t.nodes[n - 1] + [0, 0.35], arrowprops=dict(arrowstyle="->", lw=1))
        ax.set(aspect="equal", xlim=(-0.8, 19.4), ylim=(-3, 11.6))
        ax.axis("off")
        ax.set_title(f"{title}: {q['mass']:.0f} kg", fontsize=9)
        letter(ax, s)
    axes[1, 0].plot([], [], color=BLUE, lw=3, label="Tension")
    axes[1, 0].plot([], [], color=ORANGE, lw=3, label="Compression")
    axes[1, 0].plot([], [], color=GREY, lw=0.8, ls=":", label="At minimum area")
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


def bounds():
    """Closing the gap, and its cost."""
    b, r = load("t6")["bounds"], load("follow_scaling")["rows"]
    fig, (a, c) = plt.subplots(1, 2, figsize=(W, 2.9), layout="constrained")
    for key, col, ls, lab in (("classical", BLUE, "-", "Classical loads"), ("loads 150/50", ORANGE, "--", "Loads 150 and 50 kip"), ("stress only", GREEN, "-.", "Stress limits only"), ("buckling", "black", ":", "With tube buckling")):
        h = np.array(b[key]["history"])
        a.loglog(h[:, 1], np.maximum(1 - h[:, 2] / b[key]["upper"], 1e-7) * 100, color=col, ls=ls, label=lab)
    a.set(xlabel="Subproblems solved", ylabel="Gap to the best design (%)")
    a.legend(loc="lower left", fontsize=8)
    k = [v["redundant"] for v in r]
    c.semilogy(k, [v["seconds"] for v in r], "o-", color=BLUE)
    for v in r:
        c.annotate(f"{v['bars']} bars", (v["redundant"], v["seconds"]), xytext=(-7, 5), textcoords="offset points", ha="right", fontsize=8)
    c.set(xlabel="Redundant bar forces", ylabel="Seconds to a gap of 0.1 %", xticks=k, xlim=(0.1, max(k) + 0.3))
    c.margins(y=0.15)
    for ax, s in ((a, "a"), (c, "b")):
        letter(ax, s)
    return fig


FIGURES = dict(beam=beam, trusses=trusses, bounds=bounds)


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
