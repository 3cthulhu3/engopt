"""Draws the Phase 6 figures from results/phase6/*.json.

    python experiments/phase6/figures.py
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

RES, FIG = ROOT / "results" / "phase6", ROOT / "report" / "figures"


def load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def catalogue():
    e, p = load("e1"), load("follow_progress")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.0), layout="constrained")
    own, plain = np.array(e["best"]["history"]), np.array([h for h in p["history"] if h[0] > 0 and h[2] > 0])
    best = e["best"]["mass"]
    a.axhline(best, color=GREY, lw=0.8, ls=":")
    a.text(1700, best + 30, "best catalogue design", fontsize=8, color=GREY, ha="right", va="bottom")
    a.step(own[:, 0], own[:, 2], where="post", color=BLUE)
    a.step(plain[:, 0], plain[:, 2], where="post", color=ORANGE)
    a.annotate("Own search in\nforce space", (own[-1, 0], 2100), xytext=(8, 0), textcoords="offset points", color=BLUE, fontsize=8, va="center")
    a.annotate("HiGHS, plain program", (1700, plain[-1, 2]), xytext=(0, 6), textcoords="offset points", color=ORANGE, fontsize=8, ha="right")
    a.set(xscale="log", xlabel="Time (s)", ylabel="Proven lower bound (kg)", ylim=(800, 2750))
    m = np.array(e["local"]["masses"])
    x = (m / best - 1) * 100
    b.hist(x, bins=np.arange(-0.25, max(x) + 0.5, 0.5), color=BLUE, edgecolor="white", lw=0.5)
    b.axvline((e["rounded"]["mass"] / best - 1) * 100, color=ORANGE, lw=1.2, ls="--")
    b.text((e["rounded"]["mass"] / best - 1) * 100 + 0.4, b.get_ylim()[1] * 0.97, "rounded up", color=ORANGE, fontsize=8, va="top")
    b.set(xlabel="Excess mass over the proven optimum (%)", ylabel="Local searches of 100")
    letter(a, "a")
    letter(b, "b")
    return fig


def uncertain():
    f, p = load("f1"), load("f6")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.0), layout="constrained")
    q = np.linspace(0, 100, 101)
    for k, col, ls, lab in (("nominal", ORANGE, "-", "Phase 4 optimum"), ("chance", GREEN, "--", "1 % violations allowed"), ("robust", BLUE, "-.", "Safe in the whole box")):
        a.plot(f["designs"][k]["quantiles"], q, color=col, ls=ls, label=lab)
    a.axvline(120, color=GREY, lw=0.8, ls=":")
    a.text(120.7, 3, "limit", color=GREY, fontsize=8)
    a.set(xlabel="Temperature between the layers (°C)", ylabel="Share of cases below (%)", ylim=(0, 138), yticks=[0, 25, 50, 75, 100])
    a.legend(loc="upper left", borderaxespad=0, fontsize=7.5)
    for k, col, ls, lab in (("nominal", ORANGE, "-", "Design for 0.08 €/kWh"), ("mean", GREEN, "--", "Design for the mean price"), ("minimax", BLUE, "-.", "Smallest largest regret")):
        b.plot(p["prices"], np.array(p["regret"][k]) * 100, color=col, ls=ls, label=lab)
    b.set(xlabel="Heat price (€/kWh)", ylabel="Cost above the best design (%)", ylim=(0, 8.5))
    b.legend(loc="upper right", borderaxespad=0)
    letter(a, "a")
    letter(b, "b")
    return fig


def learning():
    d, h, t = load("l3"), load("follow_horizon"), load("follow_training")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.0), layout="constrained")
    best = d["sets"]["training"]["reference"]
    g = np.minimum.accumulate(d["trace"])
    s = np.array(d["simplex"])
    a.plot(2 * np.arange(1, len(g) + 1), (g / best - 1) * 100, color=BLUE)
    a.plot(5 * np.arange(len(s)) + 1, (s / best - 1) * 100, color=ORANGE, ls="--")
    a.annotate("Gradients through\nthe optimizer", (2 * len(g), (g[-1] / best - 1) * 100), xytext=(-2, -4), textcoords="offset points", color=BLUE, fontsize=8, va="top", ha="right")
    i = len(s) // 12
    a.annotate("Nelder–Mead", (5 * i, (s[i] / best - 1) * 100), xytext=(8, 6), textcoords="offset points", color=ORANGE, fontsize=8)
    a.set(xscale="log", yscale="log", xlabel="Closed loops simulated for each start", ylabel="Training cost above the reference (%)", ylim=(0.12, 30))
    n = [r["horizon"] for r in h["rows"]]
    b.plot(n[1:], [r["none"] * 100 for r in h["rows"]][1:], "s--", color=ORANGE, label="No terminal cost")
    b.plot(n, [r["riccati"] * 100 for r in h["rows"]], "o-", color=BLUE, label="Riccati terminal cost")
    b.plot([3], [h["learned"] * 100], "*", ms=12, color=GREEN, label="Learned terminal cost")
    b.set(yscale="log", xlabel="Horizon (steps)", ylabel="Cost above the reference (%)", ylim=(0.02, 400), xticks=n)
    b.legend(loc="upper right")
    for ax in (a, b):
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    letter(a, "a")
    letter(b, "b")
    return fig


FIGURES = dict(catalogue=catalogue, uncertain=uncertain, learning=learning)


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
