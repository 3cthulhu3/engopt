"""Turns results/phase5/*.json into LaTeX macros and tables.

    python experiments/phase5/report_numbers.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase1"))
import report_numbers as one  # noqa: E402

RES = ROOT / "results" / "phase5"
sci, num, table = one.sci, one.num, one.table


def load(n):
    return json.loads((RES / f"{n}.json").read_text(encoding="utf-8"))


def main():
    one.OUT.mkdir(parents=True, exist_ok=True)
    yes = lambda b: "held" if b else r"\textbf{failed}"
    a, d, r, w, h, z, c, q, v, t = map(load, ("d1", "d4", "d8", "d9", "d12", "d13", "follow_costate", "follow_zone", "follow_vehicle", "follow_time"))
    e = a["effort"]
    table("effort", "rrr", ["Steps", "Constant on each step", "Trapezoidal rule"], [[n, sci(x), sci(y)] for n, x, y in zip(e["hold"]["steps"], e["hold"]["error"], e["trapezoid"]["error"])])
    S, lab = w["summary"], {"track calm plan": "Track the calm-air plan", "mpc 8 s": "MPC, 8\\,s, way around", "mpc 8 s, straight": "MPC, 8\\,s, straight line", "replan": "Re-plan the whole flight"}
    table("wind", "lrrrrr", ["Controller", "Energy (J)", "Arrived", "Entered zone", "Lowest clearance (m)", "Solve time (ms)"],
          [[lab[k], num(x["mean"]), x["arrived"], x["entered"], f"${x['worst_clearance']:.1f}$", f"{x['solve_ms']:.1f}" if x["solve_ms"] > 0.1 else "$<0.1$"] for k, x in S.items()])
    H = {(x["cost_to_go"], x["horizon"]): x for x in h["rows"]}
    hs = sorted({x["horizon"] for x in h["rows"]})
    table("horizon", "l" + "r" * len(hs), ["Horizon (s)", *[f"{x:.0f}" for x in hs]],
          [["Way around", *[num(H["around", x]["energy"]) for x in hs]], ["Straight line", *[num(H["straight", x]["energy"]) for x in hs]], ["Solve time, way around (ms)", *[f"{H['around', x]['solve_ms']:.0f}" for x in hs]]])
    names = {"nominal": "Nominal", "mass +20 %": "Mass $+20\\,\\%$", "drag area +20 %": "Drag area $+20\\,\\%$", "profile power +20 %": "Profile power $+20\\,\\%$", "induced factor +20 %": "Induced factor $+20\\,\\%$", "efficiency 0.65": "Efficiency 0.65 instead of 0.75"}
    table("vehicle", "lrrr", ["Assumption", "Energy, 400\\,m leg (J)", "Change", "Best speed (m/s)"], [[names[x["case"]], num(x["energy"]), f"${x['change'] * 100:+.1f}\\,\\%$", f"{x['range_speed']:.1f}"] for x in v["rows"]])
    table("costate", "rrrr", ["Steps", "Largest", "Median", "Position of the largest"], [[x["steps"], f"{x['largest'] * 100:.2f}\\,\\%", f"{x['median'] * 100:.3f}\\,\\%", f"{x['at'] * 100:.0f}\\,\\% of the flight"] for x in c["rows"]])
    T = w["tests"]
    A, B, C, D = (T[k] for k in ("mpc against tracking", "mpc against replanning", "straight cost-to-go against tracking", "mpc against straight cost-to-go"))
    pc = lambda x: f"{abs(x['ratio'] - 1) * 100:.1f}"
    ci = lambda x: f"{abs(x['interval'][0] - 1) * 100:.1f} to {abs(x['interval'][1] - 1) * 100:.1f}" if x["ratio"] > 1 else f"{abs(x['interval'][1] - 1) * 100:.1f} to {abs(x['interval'][0] - 1) * 100:.1f}"
    over = lambda s, k: sum(x["wind"][s][1] > r[k] for x in r["rows"])
    legs = [x for m in z["missions"] for x in m["legs"]]
    planned = [d["straight"], d["slow"], d["right"], d["left"], *legs, *q["rows"]]
    clear = [x["clearance"] for x in planned if x["clearance"] < 1e9]
    m = {"FHover": f"{d['hover']:.0f}", "FEnd": f"{d['speeds'][0]:.1f}", "FRange": f"{d['speeds'][1]:.1f}", "FMetre": f"{d['speeds'][2]:.1f}", "FFast": f"{a['fastest']:.4f}", "FGap": sci(a["mpc_gap"]), "FShort": f"{a['short']['3'] * 100:.1f}",
         "FHoldForty": f"{15 + e['hold']['error'][2]:.3f}", "FHoldRel": f"{e['hold']['relative_at_40'] * 100:.2f}", "FTrapRel": f"{e['trapezoid']['relative_at_40'] * 100:.2f}", "FHoldS": f"${e['hold']['slope']:.2f}$", "FTrapS": f"${e['trapezoid']['slope']:.2f}$",
         "FStr": f"{d['straight']['energy']:.1f}", "FLow": f"{d['bound']:.1f}", "FStrGap": f"{(1 - d['straight_ratio']) * 100:.2f}", "FT": f"{d['straight']['time']:.1f}", "FSlowT": f"{d['slow_time']:.1f}", "FSlowE": f"{d['slow_extra'] * 100:.0f}", "FSlowL": f"{d['slow']['length']:.0f}",
         "FRight": f"{d['right']['energy']:.0f}", "FLeft": f"{d['left']['energy']:.0f}", "FBRight": f"{d['bounds']['-1']:.0f}", "FBLeft": f"{d['bounds']['1']:.0f}", "FZoneGap": f"{(1 - d['zone_ratio']) * 100:.1f}", "FNLeft": sum(x["left"] is True for x in d["routes"]), "FNRight": sum(x["left"] is False for x in d["routes"]),
         "FHam": f"{max(map(abs, d['hamiltonian'])) * 100:.1f}", "FSame": r["same"], "FGreedyN": r["greedy_worse"], "FGreedyMean": f"{r['greedy_mean'] * 100:.0f}", "FGreedyMin": f"{r['greedy_min'] * 100:.0f}",
         "FOverFive": over("5.0", "budget"), "FOverEight": over("8.0", "budget"), "FOverBat": over("8.0", "battery"), "FMpc": pc(A), "FMpcCI": ci(A), "FMpcN": A["better"], "FMpcP": sci(A["p"]), "FRep": pc(B), "FRepCI": ci(B), "FStrMpc": pc(C), "FStrP": f"{C['p']:.2f}", "FAround": pc(D),
         "FNone": w["none_arrived"], "FNoneN": w["none_n"], "FWorstMs": f"{S['mpc 8 s']['worst_ms']:.0f}", "FHor": f"{abs(h['extra']) * 100:.1f}", "FHorStr": f"{h['extra_straight'] * 100:.0f}",
         "FMis": f"{max(abs(x['ratio'] - 1) for x in z['missions']) * 100:.2f}", "FDet": z["detours"], "FLegs": len(legs), "FZLo": f"{(q['smallest'] - 1) * 100:.2f}", "FZHi": f"{(q['largest'] - 1) * 100:.2f}", "FZN": len(q["rows"]),
         "FSimE": sci(max(x["energy_error"] for x in planned)), "FSimP": f"{max(x['end_error'] for x in planned):.2f}", "FSimC": f"{min(clear):.2f}", "FNoRec": f"{v['no_recovery']['change'] * 100:.1f}", "FNoRecOld": f"{v['no_recovery']['old_plan_extra'] * 100:.1f}", "FTrack": S["track calm plan"]["entered"]}
    V = {"DOne": a["d1_hold"], "DTwo": a["d2"], "DThree": a["d3"], "DFour": d["d4"], "DFive": d["d5"], "DSix": d["d6"], "DSeven": d["d7"], "DEight": r["d8"], "DNine": w["d9"], "DTen": w["d10"], "DEleven": w["d11"], "DTwelve": h["d12"], "DThirteen": z["d13"],
         "KOne": a["d1_hold"] and a["d2"] and a["d3"], "KTwo": max(x["energy_error"] for x in planned) <= 5e-3 and max(x["end_error"] for x in planned) <= 0.5 and min(clear) >= -0.1}
    m |= {"V" + k: yes(x) for k, x in V.items()}
    (one.OUT / "numbers5.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in m.items()), encoding="utf-8")
    print(json.dumps(V))
    print({k: x for k, x in m.items() if not k.startswith("V")})


if __name__ == "__main__":
    main()
