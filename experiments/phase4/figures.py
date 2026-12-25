"""Draws the Phase 4 figures from results/phase4/*.json.

    python experiments/phase4/figures.py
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

from engopt.models import Insulation, baseline  # noqa: E402
from engopt.models.insulation import integral, invert  # noqa: E402

RES, FIG = ROOT / "results" / "phase4", ROOT / "report" / "figures"


def load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def profile(c, t1, t2):
    """Radius (mm) and temperature through both layers, from the conduction integral."""
    Ti, Ts, q = (float(v) for v in c.state(t1, t2))
    r0, r1 = c.radius, c.radius + t1
    a = np.linspace(r0, r1, 60)
    T = np.linspace(20, 250, 4000)
    wool = np.interp(integral(c.wool, 250.0) - q * np.log(a / r0) / (2 * np.pi), integral(c.wool, T), T)
    b = np.linspace(r1, r1 + t2, 60)
    foam = invert(c.foam, integral(c.foam, Ti) - q * np.log(b / r1) / (2 * np.pi), 400.0)
    return np.r_[a, b] * 1e3, np.r_[wool, foam], r1 * 1e3, Ti


def insulation():
    d, c = load("b1"), Insulation()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.2), layout="constrained")
    X, Y = np.meshgrid(np.linspace(20, 240, 221), np.linspace(0, 140, 141))
    Ti, _, q = c.state(X / 1e3, Y / 1e3)
    C = c.material(X / 1e3, Y / 1e3) + c.watt * q
    a.contourf(X, Y, Ti, levels=[120, 1e3], colors=[ORANGE], alpha=0.15)
    m = a.contour(X, Y, C, levels=[325, 330, 340, 360, 400], colors="#AAAAAA", linewidths=0.7)
    a.clabel(m, fmt="%d", fontsize=7, colors=GREY)
    a.contour(X, Y, Ti, levels=[120], colors=[ORANGE], linewidths=1.5)
    B, F, Wo = d["designs"]["baseline"], d["designs"]["full"], d["wool_only"]
    for v, mk, face, lab, off, ha in ((B, "s", "white", "simple model", (-12, 8), "center"), (F, "o", "black", "best design", (7, -9), "left"), (Wo, "D", "white", "wool only", (0, 8), "center")):
        a.plot(v["wool_mm"], v["foam_mm"], mk, color="black", mfc=face, ms=6, zorder=5, clip_on=False)
        a.annotate(lab, (v["wool_mm"], v["foam_mm"]), xytext=off, textcoords="offset points", fontsize=8, ha=ha)
    a.text(26, 118, "foam above\n120 °C", fontsize=8, color=ORANGE)
    a.set(xlabel="Wool thickness (mm)", ylabel="Foam thickness (mm)")
    simple = baseline(c)
    for model, v, col, ls, lab in ((simple, B, GREY, "--", "Simple model, its own forecast"), (c, B, ORANGE, "-", "The same design, full model"), (c, F, BLUE, "-", "Best design, full model")):
        r, T, ri, Tv = profile(model, v["wool_mm"] / 1e3, v["foam_mm"] / 1e3)
        b.plot(r, T, color=col, ls=ls, label=lab)
        b.plot(ri, Tv, "o", color=col, ms=5)
    b.axhline(120, color="black", lw=0.8, ls=":")
    b.text(242, 124, "foam limit", fontsize=8, ha="right")
    b.set(xlabel="Radius (mm)", ylabel="Temperature (°C)", ylim=(0, 340), yticks=range(0, 251, 50))
    b.legend(loc="upper right", borderaxespad=0)
    for ax, s in ((a, "a"), (b, "b")):
        letter(ax, s)
    return fig


def choices():
    """The two competing designs, and what threatens the temperature limit."""
    p, e = load("follow_prices"), load("follow_changes")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.0), layout="constrained", width_ratios=(1, 1.1))
    i = int(np.argmin(np.abs(np.array(p["heat"]) - 0.08)))
    g = np.array([np.nan if v is None else v for v in p["gain"][i]]) * 100
    a.axhline(0, color=GREY, lw=1)
    a.plot(p["foam"], g, "o-", color=BLUE)
    a.axvline(400, color="black", lw=0.8, ls=":")
    a.axvline(p["break_even"], color=ORANGE, lw=1, ls="--")
    a.text(392, -5.4, "assumed", fontsize=8, ha="right")
    a.text(p["break_even"] + 10, 6.5, f"break-even\n{p['break_even']:.0f} €/m³", fontsize=8, color=ORANGE)
    a.set(xlabel="Foam price (€/m³)", ylabel="Saving against wool only (%)")
    rows = sorted(e["rows"], key=lambda r: r["interface"])
    names = {"nominal": "Data-sheet values", "air at 35 C": "Air at 35 °C", "pipe at 260 C": "Pipe at 260 °C", "wind, 25 W/m2K": "Wind", "bright metal jacket, 0.2": "Bright metal jacket",
             "aged foam, +0.010 W/mK": "Fully aged foam", "foam conducts 10 % more": "Foam conducts 10 % more", "wool conducts 10 % more": "Wool conducts 10 % more", "wool conducts 10 % less": "Wool conducts 10 % less"}
    for k, r in enumerate(rows):
        hot = r["interface"] > 120.01
        b.plot([120, r["interface"]], [k, k], color=GREY, lw=0.8, zorder=1)
        b.plot(r["interface"], k, "s" if hot else "o", color=ORANGE if hot else BLUE, ms=5)
    b.axvline(120, color="black", lw=0.8, ls=":")
    b.set_yticks(range(len(rows)), [names[r["case"]] for r in rows], fontsize=8)
    b.set(xlabel="Foam temperature, same design (°C)", xticks=[105, 110, 115, 120, 125])
    b.margins(x=0.08, y=0.07)
    letter(a, "a")
    b.text(-0.62, 1.04, "b", transform=b.transAxes, fontweight="bold", fontsize=10, va="bottom")
    return fig


def thin():
    d = load("b8")
    fig, a = plt.subplots(figsize=(3.4, 2.5), layout="constrained")
    a.plot(d["thickness_mm"], d["cost"], color=BLUE)
    a.plot(0, d["cost"][0], "o", color=ORANGE, clip_on=False)
    i = int(np.argmin(d["cost"]))
    a.plot(d["thickness_mm"][i], d["cost"][i], "s", color="black")
    a.annotate("solver stops here", (0, d["cost"][0]), xytext=(10, -14), textcoords="offset points", fontsize=8, color=ORANGE, va="top")
    a.annotate("cheapest", (d["thickness_mm"][i], d["cost"][i]), xytext=(0, 7), textcoords="offset points", fontsize=8, ha="center")
    a.set(xlabel="Insulation thickness (mm)", ylabel="Cost over ten years (€/m)")
    a.margins(x=0.03)
    return fig


FIGURES = dict(insulation=insulation, choices=choices, thin=thin)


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
