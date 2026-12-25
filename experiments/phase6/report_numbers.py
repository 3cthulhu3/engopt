"""Turns results/phase6/*.json into LaTeX macros and tables.

    python experiments/phase6/report_numbers.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase1"))
import report_numbers as one  # noqa: E402

RES = ROOT / "results" / "phase6"
sci, num, table = one.sci, one.num, one.table


def load(n):
    return json.loads((RES / f"{n}.json").read_text(encoding="utf-8"))


def main():
    one.OUT.mkdir(parents=True, exist_ok=True)
    yes = lambda b: "held" if b else r"\textbf{failed}"
    e, p, six, bays, rel, f, pr, s, l, h, t, w, pg = map(load, ("e1", "e2", "e6", "follow_bays", "follow_relaxation", "f1", "f6", "l1", "l3", "follow_horizon", "follow_training", "follow_who", "follow_progress"))
    best = e["best"]["mass"]
    pct = lambda x, d=1: f"{x * 100:.{d}f}"
    sec = lambda x: f"{x:.1f}" if x < 100 else num(x)
    areas = lambda a: " & ".join(f"{v:.2f}" for v in a)
    rows = [("Continuous, from 0.1\\,in$^2$", e["free"]), ("Continuous, from 1.62\\,in$^2$", e["continuous"]), ("\\ \\ rounded up", e["rounded"]), ("\\ \\ rounded to nearest", e["nearest"]), ("\\textbf{Best catalogue design}", e["best"])]
    table("catdesigns", "l" + "r" * 11, ["Areas (in$^2$)", *map(str, range(1, 11)), "Mass (kg)"], [[n, areas(d["areas"]), f"{d['mass']:.1f}"] for n, d in rows])
    B = {r["bays"]: r for r in bays["rows"]}
    B[2] = dict(e["best"], bays=2)                             # the ten-bar truss with its published load, like the HiGHS run
    six_rows = []
    for r in six["rows"]:
        o = B[r["bays"]]
        done = r["status"] == "Optimal"
        six_rows.append([r["bays"], r["bars"], f"$42^{{{r['bars']}}}$", sec(r["seconds"]) if done else f"$>{num(r['seconds'])}$", "0" if done else pct(1 - r["lower"] / r["mass"], 0), sec(o["seconds"]), num(o["nodes"]), "0" if o["status"] == "Optimal" else pct(1 - o["lower"] / o["mass"], 1)])
    o = B[4]
    six_rows.append([4, 20, "$42^{20}$", "--", "--", sec(o["seconds"]) if o["status"] == "Optimal" else f"$>{num(o['seconds'])}$", num(o["nodes"]), "0" if o["status"] == "Optimal" else pct(1 - o["lower"] / o["mass"], 1)])
    table("catbays", "rrrrrrrr", ["Bays", "Bars", "Designs", "HiGHS (s)", "Gap (\\%)", "Own search (s)", "Nodes", "Gap (\\%)"], six_rows)
    table("catrelax", "l" + "r" * len(rel["rows"]), ["Cells per direction", *["none" if r["cells"] == 0 else str(r["cells"]) for r in rel["rows"]]], [["Lower bound (kg)", *[num(r["lower"]) for r in rel["rows"]]]])
    D = f["designs"]
    lab = {"nominal": "Phase 4 optimum", "chance": "1\\,\\% violations allowed", "robust": "Safe in the whole box"}
    table("robustdesigns", "lrrrrrr", ["Design", "Wool (mm)", "Foam (mm)", "Cost (\\texteuro/m)", "Extra", "Violations", "Hottest ($^\\circ$C)"],
          [[lab[k], f"{d['wool_mm']:.1f}", f"{d['foam_mm']:.1f}", f"{d['cost']:.1f}", f"{pct(d['cost'] / D['nominal']['cost'] - 1, 2)}\\,\\%", f"{pct(d['violations'], 1)}\\,\\%", f"{d['hottest']:.1f}"] for k, d in ((k, D[k]) for k in lab)]
          + [["Wool alone", f"{f['wool_only']['wool_mm']:.1f}", "0", f"{f['wool_only']['cost']:.1f}", f"{pct(f['wool_only']['cost'] / D['nominal']['cost'] - 1, 2)}\\,\\%", "--", "--"]])
    sg = lambda x, d=2: f"${x:+.{d}f}$"
    table("sensitivities", "lrrrr", ["1\\,\\% more", "Wool (mm)", "Foam (mm)", "Cost (\\texteuro/m)", "Error of the derivative"], [[r["data"].capitalize() + (" (from 0\\,$^\\circ$C)" if "temp" in r["data"] or "limit" in r["data"] else ""), sg(r["wool_mm"]), sg(r["foam_mm"]), sg(r["cost"]), sci(r["error"])] for r in s["rows"]])
    names = {"training": "Training (100 starts)", "held out": "Held out (1000 starts)", "twice as large": "Twice as large (1000 starts)"}
    table("learned", "lrrrr", ["Starts", "Reference cost", "No terminal cost", "Riccati", "Learned"], [[names[k], f"{d['reference']:.2f}", *[f"$+{pct(d['excess'][c], 2)}\\,\\%$" for c in ("none", "Riccati", "learned")]] for k, d in l["sets"].items()])
    table("trainsize", "rrrr", ["Training starts", "Excess in training", "Excess, held out: median", "worst of 5"], [[r["starts"], f"{pct(np.median(r['training']), 2)}\\,\\%", f"{pct(np.median(r['held_out']), 2)}\\,\\%", f"{pct(max(r['held_out']), 2)}\\,\\%"] for r in t["rows"]])
    H = {r["horizon"]: r for r in h["rows"]}
    held, far, k = l["sets"]["held out"], l["sets"]["twice as large"], s["kink"]
    lo, hi = pr["prices"][0], pr["prices"][-1]
    regret = {n: max(v) for n, v in pr["regret"].items()}
    m = {"QBest": f"{best:.2f}", "QLb": f"{e['best']['pounds']:.2f}", "QOwnS": f"{e['best']['seconds']:.1f}", "QOwnN": e["best"]["nodes"], "QCellS": f"{e['cells']['seconds']:.0f}", "QCellN": num(e["cells"]["nodes"]),
         "QCont": f"{e['continuous']['mass']:.2f}", "QContLow": f"{e['continuous']['lower']:.2f}", "QStep": pct(best / e["continuous"]["mass"] - 1, 2), "QMin": pct(e["continuous"]["mass"] / e["free"]["mass"] - 1), "QAll": pct(best / e["free"]["mass"] - 1),
         "QRound": pct(e["rounded"]["mass"] / best - 1), "QNear": pct(e["nearest"]["mass"] / best - 1), "QHit": e["local"]["hit"], "QHitLo": pct(e["local"]["interval"][0], 0), "QHitHi": pct(e["local"]["interval"][1], 0), "QLocMed": pct(np.median(e["local"]["masses"]) / best - 1), "QLocMax": pct(max(e["local"]["masses"]) / best - 1),
         "QPlainMass": f"{p['mass']:.0f}", "QPlainLow": f"{p['lower']:.0f}", "QPlainGap": pct(1 - p["lower"] / p["mass"], 0), "QPlainOver": pct(p["mass"] / best - 1), "QHalfLow": f"{pg['lower']:.0f}", "QHalfMass": f"{pg['mass']:.0f}", "QPlainN": num(p["nodes"]), "QPolish": e["polished"]["steps"], "QUse": pct(e["best"]["use"]["worst"], 2),
         "RHot": f"{D['nominal']['hottest']:.0f}", "RViol": pct(D["nominal"]["violations"], 0), "RExtra": pct(f["robust_extra"], 2), "RChance": pct(f["chance_extra"], 2), "RSave": pct(f["chance_saving"], 2), "RChanceV": pct(D["chance"]["violations"], 2),
         "RChanceHot": f"{D['chance']['hottest']:.1f}", "RScen": pct(f["scenario_mean"], 2), "RScenAbove": pct(f["scenario_above"], 0), "RScenMax": pct(max(f["scenario"]["share"]), 1), "RGap": f"{max(0.0, f['search_gap']):.3f}",
         "RMeanP": f"{np.mean([lo, hi]):.2f}", "RSto": f"{max(abs(pr['mean'][0] - pr['stochastic'][0]), abs(pr['mean'][1] - pr['stochastic'][1])) * 1e3:.4f}", "RReg": f"{pr['minimax']['largest']:.1f}", "RRegRel": pct(regret["minimax"]), "RRegHi": pct(pr["regret"]["minimax"][-1]),
         "RRegMean": pct(regret["mean"]), "RRegNom": pct(regret["nominal"]), "RMini": f"{pr['minimax']['price']:.3f}",
         "LErr": sci(s["worst"]), "LTime": f"{s['resolve_seconds'] / s['seconds']:.0f}", "LKink": f"{k['limit']:.0f}", "LLeft": f"${k['left']:.2f}$", "LRight": f"${abs(k['right']):.2f}$",
         "LRemoved": pct(l["removed"], 1), "LLead": pct(held["lead"][0], 1), "LLeadCI": f"{pct(held['lead'][1], 1)} to {pct(held['lead'][2], 1)}", "LGain": pct(w["gain"], 1), "LLoss": pct(w["loss"], 1), "LSmall": pct(w["small"], 1), "LQuart": pct(w["quarters"][0]["better"], 0), "LBetter": pct(held["better"], 0), "LWorse": pct(1 - held["better"], 0), "LLimit": pct(l["at_limit"], 0),
         "LGrad": l["grad_runs"], "LSimplex": num(l["simplex_runs"]) if l["simplex_runs"] else "more than 6000", "LFar": pct(far["excess"]["learned"], 2), "LHeld": pct(held["excess"]["learned"], 2), "LFarRic": pct(far["excess"]["Riccati"], 2), "LRadius": f"{l['radius']:.3f}", "LCross": sci(l["cross_check"]),
         "LGapRef": sci(max(x["largest_gap"] for x in l["sets"].values())), "LFour": pct(H[4]["riccati"], 2), "LFive": pct(H[5]["riccati"], 2), "LThree": pct(H[3]["riccati"], 2), "LLearnB": pct(h["learned"], 2), "LRicB": pct(t["riccati"], 2)}
    V = {"EOne": e["e1"], "ETwo": p["e2"], "EThree": e["e3"], "EFour": e["e4"], "EFive": e["e5"], "ESix": six["e6"], "FOne": f["f1"], "FTwo": f["f2"], "FThree": f["f3"], "FFour": f["f4"], "FFive": f["f5"], "FSix": pr["f6"],
         "DifOne": s["l1"], "DifTwo": s["l2"], "DifThree": l["l3"], "DifFour": l["l4"], "DifFive": l["l5"], "DifSix": l["l6"], "NTwo": f["g2"] and e["best"]["use"]["worst"] <= 1 + 1e-6 and s["worst"] <= 1e-4,
         "NThree": e["e3"] and e["cells"]["same"] and e["cells"]["status"] == "Optimal" and e["cells"]["lower"] >= best * (1 - 1e-6)}
    m |= {"V" + a: yes(x) for a, x in V.items()}
    m["VCount"] = sum(not x for a, x in V.items() if a[0] != "N")
    (one.OUT / "numbers6.tex").write_text("".join(f"\\newcommand{{\\{a}}}{{{x}}}\n" for a, x in m.items()), encoding="utf-8")
    print(json.dumps(V))
    print({a: x for a, x in m.items() if not a.startswith("V")})


if __name__ == "__main__":
    main()
