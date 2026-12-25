"""Turns results/phase2/*.json into LaTeX macros and tables.

    python experiments/phase2/report_numbers.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase1"))
import report_numbers as one  # noqa: E402

RES = ROOT / "results" / "phase2"
sci, num, table = one.sci, one.num, one.table
SHORT = {"sqp": "Own SQP", "sqp-bfgs": "Own SQP, BFGS", "auglag": "Own aug.\\ Lagr.", "barrier": "Own barrier", "slsqp": "SLSQP",
         "trust-constr": "trust-constr", "ipopt": "IPOPT"}


def load(n):
    return json.loads((RES / f"{n}.json").read_text(encoding="utf-8"))


def main():
    one.OUT.mkdir(parents=True, exist_ok=True)
    yes = lambda b: "held" if b else r"\textbf{failed}"
    p5, p6, p7, p8, p9, p10, qp, b = map(load, ("p5", "p6", "p7", "p8", "p9", "p10", "qps", "benchmark"))
    m = {"BarOne": f"${p5['problems']['hs12']['slope']:.4f}$", "BarTwo": f"${p5['problems']['hs43']['slope']:.4f}$",
         "BarThree": f"${p5['problems']['hs22']['slope']:.4f}$", "BarFlat": f"{p5['problems']['hs22']['rows'][-1]['condition']:.1f}"}
    for k, n in (("hs7", "Seven"), ("hs40", "Forty")):
        q = p6["problems"][k]
        m |= {f"Pen{n}V": f"${q['slope_violation']:.4f}$", f"Pen{n}C": f"${q['slope_condition']:.4f}$", f"Pen{n}M": sci(q["rows"][-1]["multiplier_error"]),
              f"AL{n}R": num(q["al_r"]), f"AL{n}V": sci(q["al_violation"]), f"Pen{n}Last": sci(q["rows"][-1]["violation"])}
    m["PriceWorst"] = sci(max(r["relative_error"] for r in p8["rows"]))
    m["PriceN"] = len(p8["rows"])
    table("thresholds", "lrrr", ["Problem", "Largest multiplier", "Distance, $r$ 10\\,\\% above", "Distance, $r$ 10\\,\\% below"],
          [[k.upper(), f"{v['largest_multiplier']:.4f}", sci(max(v["above"].values())), f"{min(v['below'].values()):.3f}"] for k, v in p7["problems"].items()])
    table("ratios2", "lrl", ["Problem", "Iterations", r"$\|e_{k+1}\|/\|e_k\|^2$ over the last steps"],
          [[k.upper(), len(v["errors"]) - 1, ", ".join(f"{r:.2f}" for r in v["ratios"])] for k, v in p9["problems"].items()])
    m |= {"MarWith": f"{p9['medians']['exact with']:.0f}", "MarWithout": f"{p9['medians']['exact without']:.0f}",
          "MarBWith": f"{p9['medians']['bfgs with']:.0f}", "MarBWithout": f"{p9['medians']['bfgs without']:.0f}"}

    c = {(r["problem"], r["solver"]): r for r in p10["table"]}
    table("infeasible", "lrrr", ["Solver", "Two half-spaces", "Disc, half-plane", "Two discs"],
          [[lab, *[f"{c[p, s]['said_infeasible']}" for p in ("half_spaces", "disc_and_half_plane", "two_discs")]] for s, lab in SHORT.items()])
    t = p10["trap"]
    m |= {"FalseSuccess": sum(r["said_success"] for r in p10["table"]), "TrapN": len(t), "TrapSQP": sum(r["sqp"] == "INFEASIBLE" for r in t), "TrapIPOPT": sum(r["ipopt"] == "INFEASIBLE" for r in t),
          "TrapSolved": sum(r["sqp_solved"] for r in t)}
    m |= {"QPN": qp["problems"], "QPInf": qp["infeasible"], "QPWorst": sci(qp["worst_gap"]), "QPCert": qp["certificates"], "QPWrong": len(qp["wrong"]),
          "CycleNo": qp["cycled_without_safeguard"], "CycleYes": qp["cycled_with_safeguard"], "CycleN": num(qp["cycle_problems"])}
    table("qpsize", "rrrr", ["$n$", "Active constraints", "Active-set steps", "Interior-point iterations"],
          [[r["n"], f"{r['active_constraints']:.0f}", f"{r['active_set']:.0f}", f"{r['interior_point']:.0f}"] for r in qp["size"]])

    st = {(r["problem"], r["solver"]): r for r in b["standard"]}
    word = {"KKT": "success", "LIBRARY": "not converged", "LINE_SEARCH": "line search failed", "SMALL_STEP": "parameter limit", "MAX_ITER": "iteration limit", "BUDGET": "budget spent"}
    table("cusp", "llrrr", ["Solver", "Its own message", "$f-f^*$", "Distance", "Largest multiplier"],
          [[lab, word.get(st["hs13", s]["stop"], st["hs13", s]["stop"]), sci(st["hs13", s]["gap"]), sci(st["hs13", s]["distance"]), sci(st["hs13", s]["largest_multiplier"])]
           for s, lab in SHORT.items()])
    tb = {(r["problem"], r["solver"]): r for r in b["table"]}
    P = [p for p in dict.fromkeys(p for p, _ in tb) if p != "hs13"]
    table("work2", "l" + "r" * len(SHORT), ["Problem", *[v.replace("Own aug.\\ Lagr.", "Aug.\\ L.").replace("Own SQP, BFGS", "with BFGS").replace("Own barrier", "Barrier") for v in SHORT.values()]],
          [[p.upper() if p != "maratos" else "Maratos", *[num(tb[p, s]["median_work"]) if (p, s) in tb and tb[p, s]["solved"] >= 20 else "--" for s in SHORT]] for p in P])
    total = lambda s: sum(tb[p, s]["solved"] for p in P if (p, s) in tb)
    sig = [r for r in b["paired"] if r["p_holm"] < 0.05]
    m |= {"TotSQP": num(total("sqp")), "TotSLSQP": num(total("slsqp")), "TotIPOPT": num(total("ipopt")), "TotTC": num(total("trust-constr")), "TotBFGS": num(total("sqp-bfgs")), "TotAL": num(total("auglag")), "TotAll": num(100 * len(P)),
          "PairedN": len(b["paired"]), "PairedSig": len(sig), "BarHundred": tb["hs100", "barrier"]["solved"],
          "PairedMinP": f"{min(r['p_holm'] for r in b['paired']):.2f}", "RunsTwo": num(sum(len(v) for v in b["runs"].values()))}
    v = {"PFive": p5["holds"], "PSix": p6["holds"], "PSeven": p7["holds"], "PEight": p8["holds"], "PNinea": p9["p9a_holds"], "PNineb": p9["p9b_holds"],
         "PTen": p10["first_part_holds"] and p10["second_part_holds"], "HOne": qp["holds"], "HTwo": b["g2"], "HThree": b["g3"], "HFour": p10["first_part_holds"]}
    m |= {"V" + k: yes(x) for k, x in v.items()}
    (one.OUT / "numbers2.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in m.items()), encoding="utf-8")
    print(json.dumps(v))
    print({k: m[k] for k in m if k.startswith(("Tot", "Paired", "Trap", "Bar"))})


if __name__ == "__main__":
    main()
