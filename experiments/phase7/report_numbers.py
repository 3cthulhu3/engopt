"""Turns results/phase7/*.json into LaTeX macros and tables, and counts the verdicts of all phases.

    python experiments/phase7/report_numbers.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase1"))
import report_numbers as one  # noqa: E402

RES = ROOT / "results" / "phase7"
sci, num, table = one.sci, one.num, one.table


def load(n, phase=7):
    return json.loads((ROOT / "results" / f"phase{phase}" / f"{n}.json").read_text(encoding="utf-8"))


def verdicts():
    """Held and failed statements per phase, read from the tables of the report."""
    macro = {}
    for f in one.OUT.glob("numbers*.tex"):
        macro |= dict(re.findall(r"\\newcommand\{(\\\w+)\}\{(.*)\}", f.read_text(encoding="utf-8")))
    out = []
    for p in range(1, 7):
        text = (ROOT / "report" / f"results{p}.tex").read_text(encoding="utf-8")
        rows = re.findall(r"^[A-Z]\d+[ab]? & (\\\w+)", text, re.M)
        out.append((p, len(rows), sum("failed" in macro[r] for r in rows)))
    return out


def main():
    one.OUT.mkdir(parents=True, exist_ok=True)
    yes = lambda b: "held" if b else r"\textbf{failed}"
    pct = lambda x, d=1: f"{x * 100:.{d}f}"
    a, b, sc, pr, n3, s, l, bar = map(load, ("n1", "n2", "follow_scaling", "follow_precision", "n3", "n4", "n6", "follow_barrier"))
    T = {(r["problem"], r["n"], r["solver"]): r for r in a["rows"]}
    ms = lambda x: f"{x * 1e3:.2g}" if x < 0.1 else num(x * 1e3)
    rows = []
    for p in ("quadratic", "Rosenbrock"):
        for n in (10, 30, 100, 300, 1000):
            c = [T.get((p, n, k)) for k in ("BFGS", "L-BFGS", "SciPy BFGS", "SciPy L-BFGS-B")]
            rows.append([p if n == 10 else "", num(n), *[f"{r['iterations']:.0f}" if r else "--" for r in c], *[ms(r["seconds"]) if r else "--" for r in c]])
    body = "\n".join(" & ".join(r) + r" \\" + (r"\midrule" if i == 4 else "") for i, r in enumerate(rows))
    (one.OUT / "dimension.tex").write_text("\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n&& \\multicolumn{4}{c}{Iterations} & \\multicolumn{4}{c}{Time (ms)}\\\\\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\nFunction & $n$ & BFGS & L-BFGS & \\multicolumn{2}{c}{SciPy: both} & BFGS & L-BFGS & \\multicolumn{2}{c}{SciPy: both}\\\\\\midrule\n"
                                           + body + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    table("scaling", "lrrrr", ["Function", "$n$", "BFGS, scaled once", "BFGS, not scaled", "L-BFGS"], [[r["problem"], r["n"], *[f"{r[k]:.0f}" for k in ("scaled once", "not scaled", "L-BFGS")]] for r in sc["rows"]])
    table("precision", "llrrr", ["Evaluated in", "Solver", "Gradient $\\le10^{-8}$", "Median gradient", "Median error of $x$"], [[r["precision"], r["solver"], r["tolerance"], sci(r["gradient"]), sci(r["error"])] for r in pr["rows"]])
    order = [("SLSQP", "SLSQP"), ("IPOPT", "IPOPT"), ("trust-constr", "trust-constr"), ("SQP, BFGS", "Own SQP, BFGS"), ("SQP", "Own SQP, exact"), ("augmented Lagrangian", "Own augm.\\ Lagrangian"), ("barrier", "Own barrier")]
    cases = ["beam", "beam, buckling formula", "truss", "truss, loads 150/50", "insulation"]
    G = {(r["case"], r["solver"]): r for r in n3["table"]}

    def cell(c, k):
        r = G.get((c, k))
        if r is None:
            return "n/a"
        w = "" if r["median_work"] is None else f"\\,/\\,{num(r['median_work'])}"
        return f"{r['solved']}{w}"
    table("engineering", "lrrrrr", ["Solver", "Beam", "Beam, buckling", "Truss", "Truss 150/50", "Insulation"], [[n, *[cell(c, k) for c in cases]] for k, n in order])
    C = s["cases"]
    label = {"beam": "Beam (mass)", "truss": "Truss (mass)", "insulation": "Insulation (cost)", "drone leg": "Drone leg (energy)"}
    names = {"length": "length", "size": "size", "hot": "pipe temperature", "efficiency": "efficiency"}
    table("units7", "llll", ["Case", "Sums found (kg, m, s or \\texteuro)", "Required", "Largest error"],
          [[label[c], ", ".join(f"{v:.6f}" if abs(v) > 5e-7 else "0.000000" for v in r["sums"]), ", ".join(map(str, r["expected"])), sci(r["error"])] for c, r in C.items()])
    # how far apart two production solvers end at the same optimum
    apart = {}
    for c in cases:
        f = [r["f"] for k in ("SLSQP", "IPOPT") for r in n3["runs"][f"{c}|{k}"] if r["violation"] <= 1e-6 and abs(r["f"] / n3["targets"][c][0] - 1) <= 1e-5]
        apart[c] = max(f) / min(f) - 1
    t1, b1, d4, e1, s3 = load("t1", 3), load("b1", 4), load("d4", 5), load("e1", 6), load("s", 3)
    vehicle = load("follow_vehicle", 5)
    beams = s3["designs"]
    model = {"beam": f"$-{pct(1 - beams['buckling formula']['mass'] / beams['self-weight']['mass'], 0)}\\,\\%$: buckling formula instead of $h\\le3b$",
             "truss": f"$+{pct(e1['continuous']['mass'] / e1['free']['mass'] - 1, 1)}\\,\\%$: smallest area 1.62 instead of 0.1\\,in$^2$",
             "insulation": f"limit exceeded by {b1['in_full']['baseline']['interface'] - 120:.0f}\\,K: constant conductivities",
             "drone leg": f"$+{pct(d4['slow_extra'], 0)}\\,\\%$: flight time fixed too long"}
    table("where", "llllp{47mm}", ["Case", "Solvers", "Second optimum", "10\\,\\% in one datum", "Model or requirement"],
          [[label[c].split(" (")[0], sci(apart[c], 0) if c in apart else sci(1 - d4["straight_ratio"], 0), "none (convex)" if r["second"] == 0 else f"$+{pct(r['second'])}\\,\\%$",
            f"${pct(r['most_effect'], 0)}\\,\\%$ ({names[r['most']]})", model[c]] for c, r in C.items()])
    tools = {r["tool"]: r for r in l["tools"]}
    us = lambda x: f"{x * 1e6:,.0f}".replace(",", "\\,")
    table("tools", "lrrr", ["Tool", "Relative error", "Time ($\\mu$s)", "Preparation (s)"],
          [[k.replace("central", "Central").replace("complex", "Complex").replace("own, forward, with Hessian", "Own, forward mode, with Hessian"), sci(r["error"]), us(r["seconds"]), f"{r['build']:.2f}" if r["build"] else "--"] for k, r in sorted(tools.items(), key=lambda x: x[1]["error"])])
    table("barrier7", "lrrrr", ["Problem", "Start at $\\mu=1$", "Balanced start", "Work, $\\mu=1$", "Work, balanced"],
          [[p.upper(), *[next(r for r in bar["rows"] if r["problem"] == p and r["start"] == q)[k] if k == "solved" else num(next(r for r in bar["rows"] if r["problem"] == p and r["start"] == q)[k]) for k in ("solved", "median_work") for q in ("start at 1", "balanced start")]]
           for p in dict.fromkeys(r["problem"] for r in bar["rows"])])
    R = {(r["precision"], r["solver"]): r for r in pr["rows"]}
    med = l["median"]
    v = verdicts()
    rebuilt = ROOT / "results" / "phase7" / "n7.json"
    n7 = json.loads(rebuilt.read_text(encoding="utf-8")) if rebuilt.exists() else dict(holds=False, text="Not yet tried.", values=0, differing=0)
    mine = [a["n1"], b["n2"], n3["n3"], s["n4"], s["n5"], l["n6"], n7["holds"]]
    v.append((7, len(mine), sum(not x for x in mine)))
    topics = ["Unconstrained methods", "Constrained methods", "Structures", "Insulation", "Drone", "Advanced topics", "Full benchmark and release"]
    table("tally", "llrr", ["Phase", "Topic", "Registered statements", "Failed"], [[p, topics[p - 1], n, f or "0"] for p, n, f in v] + [["", "Total", sum(x[1] for x in v), sum(x[2] for x in v)]])
    quick = [G[c, "SQP, BFGS"]["median_ms"] / G[c, "SLSQP"]["median_ms"] for c in cases]
    Q, S = T["quadratic", 1000, "BFGS"], T["quadratic", 1000, "L-BFGS"]
    m = {"ZRatio": f"{Q['seconds'] / S['seconds']:.0f}", "ZRatioR": f"{T['Rosenbrock', 1000, 'BFGS']['seconds'] / T['Rosenbrock', 1000, 'L-BFGS']['seconds']:.0f}", "ZIterB": f"{Q['iterations']:.0f}", "ZIterL": f"{S['iterations']:.0f}",
         "ZSingleTol": b["rows"]["32 bit"]["tolerance"], "ZSingleErr": sci(R["32 bit", "own BFGS"]["error"]), "ZSingleSci": sci(R["32 bit", "SciPy BFGS"]["error"]), "ZSingleGrad": sci(R["32 bit", "own BFGS"]["gradient"]),
         "ZUnit": sci(max(r["error"] for r in C.values())), "ZPy": f"{med['pyomo_build'] / med['direct_build']:.0f}", "ZCv": f"{med['cvxpy_build'] / med['direct_build']:.0f}", "ZPyMs": f"{med['pyomo_build'] * 1e3:.1f}", "ZSolveMs": f"{med['direct_solve'] * 1e3:.0f}",
         "ZJax": sci(tools["JAX, 32 bit (default)"]["error"]), "ZTotal": sum(x[1] for x in v), "ZFailed": sum(x[2] for x in v), "ZHeat": pct(C["insulation"]["elasticity"]["heat_price"], 0), "ZLenB": f"{C['beam']['elasticity']['length']:.2f}",
         "ZLoadB": f"{C['beam']['elasticity']['load']:.2f}", "ZLoadT": f"{C['truss']['elasticity']['load']:.2f}", "ZStressT": f"{C['truss']['elasticity']['stress']:.3f}".replace("-", "$-$"), "ZSqpT": G["truss", "SQP"]["solved"], "ZSqpU": G["truss, loads 150/50", "SQP"]["solved"],
         "ZSqpBest": G["truss", "SQP"]["best"], "ZAlT": G["truss", "augmented Lagrangian"]["solved"], "ZTrust": G["truss", "trust-constr"]["solved"], "ZWrong": sum(r["wrong_claims"] for r in n3["table"]), "ZRuns": num(100 * len(n3["table"])),
         "ZBar": next(r["solved"] for r in bar["rows"] if r["problem"] == "hs100" and r["start"] == "start at 1"), "ZBarNew": next(r["solved"] for r in bar["rows"] if r["problem"] == "hs100" and r["start"] == "balanced start"),
         "ZFastLo": f"{min(quick):.0f}", "ZFastHi": f"{max(quick):.0f}", "ZRebuild": n7["text"], "ZRebuildValues": num(n7["values"]), "ZRebuildOff": num(n7["differing"]), "ZVehicle": len(vehicle["rows"]) if "rows" in vehicle else 0}
    for k, x in dict(NOne=a["n1"], NTwo=b["n2"], NThree=n3["n3"], NFour=s["n4"], NFive=s["n5"], NSix=l["n6"], NSeven=n7["holds"]).items():
        m["VZ" + k] = yes(x)
    (one.OUT / "numbers7.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in m.items()), encoding="utf-8")
    print(m, v)


if __name__ == "__main__":
    main()
