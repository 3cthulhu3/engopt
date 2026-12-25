"""Draws the Phase 5 figures from results/phase5/*.json.

    python experiments/phase5/figures.py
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

RES, FIG = ROOT / "results" / "phase5", ROOT / "report" / "figures"


def load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def routes():
    d = load("d4")
    P = {k: np.array(d["paths"][k]) for k in ("right", "left", "straight", "slow")}
    fig = plt.figure(figsize=(W, 4.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.05, 1))
    a, b, c = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    a.add_patch(plt.Circle((200, 15), 60, color=ORANGE, alpha=0.18, lw=0))
    a.text(200, 15, "no-fly zone", ha="center", va="center", fontsize=8)
    a.plot(*P["left"].T, "--", color=GREY)
    a.plot(*P["right"].T, color=BLUE)
    a.text(112, 74, f"{d['left']['energy']:.0f} J", fontsize=8, color=GREY, ha="right")
    a.text(112, -44, f"{d['right']['energy']:.0f} J, shortest way", fontsize=8, color=BLUE, ha="right")
    a.plot([0, 400], [0, 0], "o", color="black", ms=5)
    a.text(-6, 0, "start", ha="right", va="center", fontsize=8)
    a.text(406, 0, "goal", ha="left", va="center", fontsize=8)
    a.set(aspect="equal", xlim=(-35, 440), ylim=(-62, 92), xlabel="x (m)", ylabel="y (m)")
    t = np.array(d["paths"]["t"])
    b.plot(t, d["paths"]["speed"], color=BLUE)
    b.axhline(d["speeds"][1], color=GREY, lw=0.8, ls=":")
    b.text(15, d["speeds"][1] + 0.5, "most range per joule", fontsize=8, ha="center", color=GREY)
    b.set(xlabel="Time (s)", ylabel="Speed (m/s)", ylim=(0, 19))
    r = load("follow_time")["rows"]
    T = np.array([x["time"] for x in r])
    c.plot(T, [x["energy"] / 1e3 for x in r], "o-", color=BLUE)
    c.set(xlabel="Prescribed flight time (s)", ylabel="Energy (kJ)", ylim=(6, 17))
    for x in r:
        if x["length"] > 402:
            c.annotate(f"{x['length']:.0f} m", (x["time"], x["energy"] / 1e3), xytext=(-5, 4), textcoords="offset points", fontsize=8, ha="right", color=ORANGE)
    c.text(27, 6.4, "path stays 400 m", fontsize=8, color=GREY)
    for ax, s, dx in ((a, "a", -0.075), (b, "b", -0.17), (c, "c", -0.17)):
        ax.text(dx, 1.03, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    return fig


def wind():
    d, h = load("d9"), load("d12")
    R = d["rows"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.0), layout="constrained")
    ang = np.array([r["angle"] for r in R])
    base = np.array([r["replan"]["energy"] for r in R])
    for n, col, mk, lab in (("track calm plan", ORANGE, "s", "Track the calm-air plan"), ("mpc 8 s", BLUE, "o", "MPC, 8 s horizon")):
        a.plot(ang, (np.array([r[n]["energy"] for r in R]) / base - 1) * 100, mk, color=col, ms=4, label=lab)
    a.axhline(0, color=GREY, lw=0.8)
    a.set(xlabel="Wind blowing towards (degrees)", ylabel="Extra energy against re-planning (%)", xticks=range(0, 361, 90), xlim=(-8, 368))
    a.set_ylim(-3, 16)
    a.legend(loc="upper left")
    for c, col, mk, lab in (("straight", ORANGE, "s", "Straight line to the goal"), ("around", BLUE, "o", "Shortest way around")):
        q = [r for r in h["rows"] if r["cost_to_go"] == c]
        b.plot([r["horizon"] for r in q], [r["energy"] / 1e3 for r in q], marker=mk, color=col, label=lab)
    b.set(xlabel="Horizon (s)", ylabel="Energy in calm air (kJ)", xscale="log", ylim=(7.4, 10.9))
    b.set_xticks([1, 2, 4, 8, 12], ["1", "2", "4", "8", "12"])
    b.minorticks_off()
    b.legend(loc="upper right", title="Cost-to-go", title_fontsize=8, alignment="left")
    letter(a, "a")
    letter(b, "b")
    return fig


def missions():
    d, m = load("d8"), max(load("d13")["missions"], key=lambda v: v["detours"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.0), layout="constrained")
    x, y, r = m["zone"]
    a.add_patch(plt.Circle((x / 1e3, y / 1e3), r / 1e3, color=ORANGE, alpha=0.18, lw=0))
    for leg in m["legs"]:
        a.plot(*(np.array(leg["path"]).T / 1e3), color=BLUE, lw=1.3, zorder=1)
    for i, ((px, py), pr) in enumerate(zip(m["targets"], m["priority"])):
        seen = i + 1 in m["tour"]
        a.plot(px / 1e3, py / 1e3, "o", ms=11, color=BLUE if seen else "white", mec=BLUE if seen else GREY, zorder=2)
        a.text(px / 1e3, py / 1e3, f"{pr:.0f}", ha="center", va="center", fontsize=7, color="white" if seen else GREY, zorder=3)
    a.plot(0, 0, "s", color="black", ms=7, zorder=3)
    a.set(aspect="equal", xlim=(-3.4, 3.4), ylim=(-3.4, 3.4), xlabel="x (km)", ylabel="y (km)", xticks=[-3, 0, 3], yticks=[-3, 0, 3])
    ratio = np.sort([v["greedy"] / v["best"] for v in d["rows"]]) * 100
    b.hist(ratio, bins=np.arange(57.5, 102.5, 2.5), color=ORANGE, edgecolor="white")
    b.set(xlabel="Greedy choice, % of the best mission", ylabel="Missions of 100")
    letter(a, "a")
    letter(b, "b")
    return fig


FIGURES = dict(routes=routes, wind=wind, missions=missions)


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
