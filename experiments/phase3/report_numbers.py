"""Turns results/phase3/*.json into LaTeX macros and tables.

    python experiments/phase3/report_numbers.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase1"))
import report_numbers as one  # noqa: E402

RES = ROOT / "results" / "phase3"
sci, num, table = one.sci, one.num, one.table
VAR = {"classical": "Classical", "loads 150/50": "Loads 150 and 50\\,kip", "stress only": "Stress limits only", "buckling": "Tubes with buckling", "gravity": "With self-weight"}
PUBLISHED = {"classical": "5060.85", "loads 150/50": "4676.92", "stress only": "--", "buckling": "--", "gravity": "--"}


def load(n):
    return json.loads((RES / f"{n}.json").read_text(encoding="utf-8"))


def main():
    one.OUT.mkdir(parents=True, exist_ok=True)
    yes = lambda b: "held" if b else r"\textbf{failed}"
    s, t, t5, t6, pub, unit, sc, fb = map(load, ("s", "t1", "t5", "t6", "follow_published", "follow_units", "follow_scaling", "follow_beam"))
    D, B = s["designs"], t6["bounds"]
    table("beams", "lrrrrrr", ["Design", "$b$ (mm)", "$h$ (mm)", "Mass (kg)", "$\\sigma$ (MPa)", "Shear incl.\\ (mm)", "Buckling"],
          [[lab, f"{D[k]['b_mm']:.2f}", f"{D[k]['h_mm']:.2f}", f"{D[k]['mass']:.2f}", f"{D[k]['stress_MPa']:.0f}", f"{D[k]['deflection_with_shear_mm']:.3f}", f"{D[k]['buckling_factor']:.2f}"]
           for k, lab in (("no self-weight", "Rule $h\\le3b$, weightless"), ("self-weight", "Rule $h\\le3b$"), ("buckling formula", "Buckling formula"))])
    m = {"BeamInc": f"{s['increase'] * 100:.2f}", "BeamPrice": f"{s['price']:.2f}", "BeamPriceErr": f"{s['price_error'] * 100:.2f}", "BeamLight": f"{s['lighter'] * 100:.0f}",
         "BeamErr": sci(max(max(d["deflection_error"], d["stress_error"]) for d in D.values())), "BeamSLSQP": D["no self-weight"]["same_mass"]["slsqp"],
         "BeamRatio": f"{D['buckling formula']['h_mm'] / D['buckling formula']['b_mm']:.1f}", "BeamCaut": f"{D['buckling formula']['cautious_factor']:.3f}", "BeamTrue": f"{D['buckling formula']['buckling_factor']:.3f}",
         "BeamScaled": min(r["solved"] for r in fb["rows"] if r["scaled"]), "BeamScaledV": sci(max(r["largest_violation"] for r in fb["rows"] if r["scaled"])),
         "BeamStiff": f"{D['self-weight']['buckling_factor']:.0f}"}
    des = t["designs"]
    table("truss", "lrrrrr", ["Problem", "Mass (kg)", "(lb)", "Published (lb)", "Proven bound (kg)", "Next local optimum"],
          [[lab, f"{des[k][0]['mass']:.2f}", f"{des[k][0]['pounds']:.2f}", PUBLISHED[k], f"{B[k]['verified']:.2f}" if k in B else "--",
            f"+{(des[k][1]['mass'] / des[k][0]['mass'] - 1) * 100:.1f}\\,\\%" if len(des[k]) > 1 else "none found"] for k, lab in VAR.items()])
    T = {(r["solver"], r["variant"], r["scaled"]): r for r in t["table"]}
    row = lambda lab, r: [lab, *[r["hits"][i] if i < len(r["hits"]) else 0 for i in range(2)], 100 - r["either"], num(r["median_work"]) if r["median_work"] else "--"]
    table("starts", "lrrrr", ["Solver and form", "Best", "Second", "Neither", "Median work"],
          [row("SLSQP, nested", T["slsqp", "classical", True]), row("IPOPT, simultaneous", T["ipopt", "classical", True]), row("Own SQP with BFGS, nested", T["own sqp", "classical", True]),
           row("trust-constr, nested", T["trust-constr", "classical", True]), row("SLSQP, nested, raw SI units", T["slsqp", "classical", False])])
    yn = lambda b, a, c: a if b else c
    table("units", "lllr", ["Areas in", "Limits in", "Mass in", "Solved"],
          [[yn(r["areas_scaled"], "$0.01$\\,m$^2$", "m$^2$"), yn(r["limits_scaled"], "fractions", "Pa and m"), yn(r["mass_scaled"], "t", "kg"), r["solved"]] for r in unit["rows"]])
    name = {"arXiv:1306.1454": "Reference \\cite{ga2013}", "Rizzi": "Rizzi", "Sedaghati": "Sedaghati", "Schmit and Miura": "Schmit and Miura"}
    table("published", "llrrr", ["Design", "Loads", "Weight (lb)", "Proven bound (lb)", "Largest use of a limit"],
          [[name[r["source"]], "classical" if r["variant"] == "classical" else "150 and 50\\,kip", f"{r['recomputed']:.2f}", f"{r['lower_bound']:.2f}", f"{max(r['use_stress'], r['use_displacement']) * 100:.3f}\\,\\%"] for r in pub["rows"]])
    price = {r["constraint"]: r for r in t5["rows"]}
    disp = next(v for k, v in price.items() if k.startswith("displacement"))
    allr = [r for v in des.values() for r in v]
    ours = [r for r in pub["rows"] if r["source"].startswith("arXiv")]
    m |= {"TGrav": f"{t['gravity_increase'] * 100:.2f}", "TBuck": f"{t['buckling_increase'] * 100:.2f}", "TUse": f"{t['classical_buckling_use']:.1f}", "TPriceErr": sci(max(r["relative_error"] for r in t5["rows"])),
          "TPriceN": len(t5["rows"]), "TPriceDisp": num(disp["multiplier"]), "TPricePct": f"{disp['multiplier'] / 100:.1f}", "TNodes": num(B["classical"]["nodes"]), "TSec": f"{B['classical']['seconds']:.1f}",
          "TGap": f"{(1 - min(b['verified'] / b['upper'] for b in B.values())) * 100:.4f}", "TOld": f"{B['classical']['compliance_bound']:.1f}", "TOldGap": f"{(1 - B['classical']['compliance_bound'] / B['classical']['upper']) * 100:.1f}",
          "TAgree": sci(max(r["agreement"] for r in allr)), "TOver": sci(max(max(r["worst"] - 1, 0) for r in allr)), "TBest": f"{des['classical'][0]['mass']:.2f}", "TLow": f"{B['classical']['verified']:.2f}",
          "TPoor": f"{(des['loads 150/50'][1]['mass'] / des['loads 150/50'][0]['mass'] - 1) * 100:.0f}" if len(des["loads 150/50"]) > 1 else "--",
          "TPoorHits": T["slsqp", "loads 150/50", True]["hits"][1] if len(des["loads 150/50"]) > 1 else 0,
          "TPubUse": f"{(min(r['use_displacement'] for r in ours) - 1) * 100:.3f}", "TPubMax": f"{(max(r['use_displacement'] for r in ours) - 1) * 100:.3f}",
          "ScBars": sc["rows"][-1]["bars"], "ScRed": sc["rows"][-1]["redundant"], "ScSec": f"{sc['rows'][-1]['seconds']:.0f}", "ScNodes": num(sc["rows"][-1]["nodes"]),
          "ScFactor": f"{(sc['rows'][-1]['seconds'] / sc['rows'][1]['seconds']) ** 0.5:.0f}", "TTC": T["trust-constr", "classical", True]["hits"][1], "TSL": T["slsqp", "classical", True]["hits"][0]}
    v = {"SOne": s["s1"], "STwo": s["s2"], "SThree": s["s3"], "SFour": s["s4"], "SFive": s["s5"], "TOne": t["t1"], "TTwo": t["t2"], "TThree": t["t3"], "TFour": t["t4"], "TFive": t5["holds"], "TSix": t6["holds"],
         "JOne": s["s2"] and s["s4"], "JTwo": t["t1"], "JThree": max(r["agreement"] for r in allr) <= 1e-6 and max(r["worst"] for r in allr) <= 1 + 1e-6 and max(d["deflection_error"] for d in D.values()) <= 1e-6, "JFour": t6["g4"]}
    m |= {"V" + k: yes(x) for k, x in v.items()}
    (one.OUT / "numbers3.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in m.items()), encoding="utf-8")
    print(json.dumps(v))
    print({k: x for k, x in m.items() if not k.startswith("V")})


if __name__ == "__main__":
    main()
