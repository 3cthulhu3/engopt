"""Draws the Phase 7 figures from results/phase7/*.json.

    python experiments/phase7/figures.py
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

RES, FIG = ROOT / "results" / "phase7", ROOT / "report" / "figures"
NAMES = dict(load="load", length="length", size="size", E="stiffness E", density="density", stress="stress limit", deflection="deflection limit", displacement="displacement limit", gravity="gravity",
             max_ratio="limit on h/b", a_min="smallest area", wool_price="wool price", foam_price="foam price", jacket_price="jacket price", heat_price="heat price", wool="wool conductivity",
             foam="foam conductivity", hot="pipe temperature", air="air temperature", limit="foam limit", radius="pipe radius", emissivity="emissivity", distance="distance", mass="mass",
             rotor_radius="rotor radius", profile="profile power", tip_speed="tip speed", drag_area="drag area", electronics="electronics", thrust="thrust limit", speed="speed limit",
             efficiency="efficiency", induced_factor="induced factor")


def load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def benchmark():
    d, p = load("n1")["rows"], load("n3")["profile"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.2), layout="constrained")
    for s, col, mk in (("BFGS", ORANGE, "s"), ("L-BFGS", BLUE, "o")):
        for f, ls, fill in (("quadratic", "-", col), ("Rosenbrock", "--", "white")):
            r = [x for x in d if x["solver"] == s and x["problem"] == f]
            a.plot([x["n"] for x in r], [x["seconds"] * 1e3 for x in r], ls=ls, marker=mk, mfc=fill, color=col, label=f"{s}, {f}")
    a.set(xscale="log", yscale="log", xlabel="Number of variables", ylabel="Time to the same accuracy (ms)", ylim=(None, 4e5))
    a.legend(loc="upper left", fontsize=7.5, borderaxespad=0)
    look = {"SLSQP": (BLUE, "-"), "IPOPT": (GREEN, "-"), "trust-constr": (GREY, "-"), "SQP, BFGS": (ORANGE, "-"), "SQP": (ORANGE, "--"), "augmented Lagrangian": (ORANGE, ":")}
    y = np.array(p["share"]) * 100
    for i, s in enumerate(p["solvers"]):
        b.plot(p["factor"], y[:, i], color=look[s][0], ls=look[s][1], label=s if look[s][0] != ORANGE else "own " + s)
    b.set(xscale="log", xlabel="Work as a multiple of the cheapest solver", ylabel="Runs solved (%)", ylim=(0, 102), xlim=(1, 100))
    b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncols=2, fontsize=7.5)
    letter(a, "a")
    letter(b, "b")
    return fig


def sensitivity():
    d = load("n4")["cases"]
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.6), layout="constrained")
    titles = {"beam": "Beam: mass", "truss": "Truss: mass", "insulation": "Insulation: cost over ten years", "drone leg": "Drone, 400 m: energy"}
    for ax, (c, r), s in zip(axes.flat, d.items(), "abcd"):
        k = sorted(r["elasticity"], key=lambda k: -abs(r["elasticity"][k]))[:7][::-1]
        v = [r["elasticity"][i] for i in k]
        ax.barh(range(len(k)), v, color=[BLUE if x > 0 else ORANGE for x in v], height=0.65)
        ax.set_yticks(range(len(k)), [NAMES[i] for i in k])
        ax.axvline(0, color="black", lw=0.6)
        ax.set_title(titles[c])
        ax.margins(x=0.06)
        ax.text(-0.52, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    fig.supxlabel("Change of the optimal value for 1 % more of a datum (%)", fontsize=9)
    return fig


FIGURES = dict(benchmark=benchmark, sensitivity=sensitivity)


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
