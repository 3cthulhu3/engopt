"""Turns results/phase4/*.json into LaTeX macros and tables.

    python experiments/phase4/report_numbers.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase1"))
import report_numbers as one  # noqa: E402

RES = ROOT / "results" / "phase4"
sci, num, table = one.sci, one.num, one.table


def load(n):
    return json.loads((RES / f"{n}.json").read_text(encoding="utf-8"))


def main():
    one.OUT.mkdir(parents=True, exist_ok=True)
    yes = lambda b: "held" if b else r"\textbf{failed}"
    a, b, t, c, p = map(load, ("b1", "b5", "b8", "follow_changes", "follow_prices"))
    D, F, B, S, W, M = a["designs"], a["designs"]["full"], a["designs"]["baseline"], a["designs"]["surface"], a["wool_only"], a["mean"]
    row = lambda lab, d, full: [lab, f"{d['wool_mm']:.1f}", f"{d['foam_mm']:.1f}", f"{d['cost']:.1f}", f"{full['interface']:.1f}" if d["foam_mm"] > 0 else "--", f"{full['cost']:.1f}"]
    table("insulation", "lrrrrr", ["Model", "Wool (mm)", "Foam (mm)", "Its cost", "True foam temp.", "True cost"],
          [row("Simple", B, a["in_full"]["baseline"]), row("Simple, detailed surface", S, a["in_full"]["surface"]), row("Mean-temperature $k$", M, M["in_full"]), row("Full", F, F), row("Full, wool only", W, W)])
    lab = {"slsqp": "SLSQP", "ipopt": "IPOPT", "own sqp": "Own SQP", "trust-constr": "trust-constr"}
    table("heatstarts", "lrrr", ["Solver", "Solved", "Reported success", "Median work"], [[lab[r["solver"]], r["solved"], r["said_success"], num(r["median_work"])] for r in b["rows"]])
    names = {"nominal": "Data-sheet values", "air at 35 C": "Air at 35\\,$^\\circ$C", "pipe at 260 C": "Pipe at 260\\,$^\\circ$C", "wind, 25 W/m2K": "Wind, 25\\,W/m$^2$K", "bright metal jacket, 0.2": "Bright jacket, emissivity 0.2",
             "aged foam, +0.010 W/mK": "Fully aged foam, $+0.010$\\,W/mK", "foam conducts 10 % more": "Foam conducts 10\\,\\% more", "wool conducts 10 % more": "Wool conducts 10\\,\\% more", "wool conducts 10 % less": "Wool conducts 10\\,\\% less"}
    table("changes", "lrrrr", ["Change", "Foam ($^\\circ$C)", "Heat (W/m)", "New wool (mm)", "New foam (mm)"],
          [[names[r["case"]], f"{r['interface']:.1f}", f"{r['heat']:.1f}", f"{r['new_wool_mm']:.0f}", f"{abs(r['new_foam_mm']):.0f}"] for r in c["rows"]])
    C = {r["case"]: r for r in c["rows"]}
    g = {r["gap"]: r for r in b["bounds"]}
    lo, hi = p["sides"]
    base = a["in_full"]["baseline"]
    m = {"HWool": f"{F['wool_mm']:.0f}", "HFoam": f"{F['foam_mm']:.0f}", "HCost": f"{F['cost']:.1f}", "HHeat": f"{F['heat']:.1f}", "HOver": f"{base['interface'] - 120:.1f}", "HHot": f"{base['interface']:.1f}",
         "HBaseTrue": f"{base['cost']:.1f}", "HBaseOwn": f"{B['cost']:.1f}", "HMore": f"{(F['cost'] / B['cost'] - 1) * 100:.0f}", "HSurfT": f"{max(abs(B[k] - S[k]) for k in ('wool_mm', 'foam_mm')):.1f}",
         "HSurfC": f"{abs(S['cost'] / B['cost'] - 1) * 100:.2f}", "HMeanT": f"{M['in_full']['interface']:.1f}", "HMeanD": f"{max(abs(M[k] - F[k]) for k in ('wool_mm', 'foam_mm')):.1f}",
         "HMeanKw": f"{M['conductivities'][0]:.4f}", "HMeanKf": f"{M['conductivities'][1]:.4f}", "HPrice": f"{a['price']:.3f}", "HPriceErr": sci(abs(a["slope"] / a["price"] - 1)),
         "HWoolOnly": f"{W['cost']:.1f}", "HWoolMm": f"{W['wool_mm']:.0f}", "HWoolMore": f"{(W['cost'] / F['cost'] - 1) * 100:.1f}", "HEnv": f"{max(r['error'] for r in a['envelope']) * 100:.2f}",
         "HWorse": f"{a['worse_wool']['interface'] - 120:.1f}", "HGridW": b["grid"]["wool_mm"], "HGridF": b["grid"]["foam_mm"], "HGridE": f"{b['grid']['excess'] * 100:.3f}", "HGridN": num(b["grid"]["points"]),
         "HLow": f"{g[1e-4]['lower']:.2f}", "HBoxes": num(g[1e-4]["boxes"]), "HBSec": f"{g[1e-4]['seconds']:.1f}", "HFvT": sci(a["worst_interface"]), "HFvQ": sci(a["worst_heat"]), "HFvB": sci(a["worst_balance"]),
         "HTableT": f"{c['table_interface']:.2f}", "HSafeMore": f"{c['safe_extra'] * 100:.1f}", "HSafeT": f"{c['safe']['interface']:.1f}", "HSafeW": f"{c['safe']['wool_mm']:.0f}", "HSafeF": f"{c['safe']['foam_mm']:.0f}",
         "HAir": f"{C['air at 35 C']['interface']:.1f}", "HEven": f"{p['break_even']:.0f}", "HEvenLo": f"{min(v['foam'] for v in p['line']):.0f}", "HEvenHi": f"{max(v['foam'] for v in p['line']):.0f}",
         "HSwitchW": f"{lo['layered_mm'][0]:.0f}", "HSwitchF": f"{lo['layered_mm'][1]:.0f}", "HThinT": f"{t['runs']['ipopt thick']['thickness_mm']:.0f}", "HThinS": f"{t['saving'] * 100:.1f}",
         "HThinBare": f"{t['cost'][0]:.1f}", "HThinBest": f"{min(t['cost']):.1f}", "HThinPeak": f"{max(t['cost']):.1f}"}
    v = {"BOne": a["b1"], "BTwo": a["b2"], "BThree": a["b3"], "BFour": a["b4"], "BFive": b["b5"], "BSix": a["b6"], "BSeven": a["b7"], "BEight": t["holds"], "BNine": a["b9"], "BTen": a["b10"], "LOne": b["g1"], "LTwo": a["g2"]}
    m |= {"V" + k: yes(x) for k, x in v.items()}
    (one.OUT / "numbers4.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in m.items()), encoding="utf-8")
    print(json.dumps(v))
    print({k: x for k, x in m.items() if not k.startswith("V")})


if __name__ == "__main__":
    main()
