"""Turns results/phase1/*.json into LaTeX macros and tables, so no number in the report is typed.

    python experiments/phase1/report_numbers.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES, OUT = ROOT / "results" / "phase1", ROOT / "report" / "generated"

PROBLEM = {"quadratic-1e2": r"Quadratic, $\kappa=10^2$", "quadratic-1e4": r"Quadratic, $\kappa=10^4$",
           "rosenbrock-2": "Rosenbrock, $n=2$", "rosenbrock-10": "Rosenbrock, $n=10$", "beale": "Beale",
           "powell": "Powell singular", "himmelblau": "Himmelblau", "rastrigin": "Rastrigin"}
SOLVER = {"gd": "Gradient descent", "sd": "Steepest descent", "cg": "Nonlinear CG", "lbfgs": "L-BFGS", "bfgs": "BFGS",
          "sr1": "SR1", "newton": "Newton", "tr-newton": "Trust-region Newton"}


def load(n):
    return json.loads((RES / f"{n}.json").read_text(encoding="utf-8"))


def sci(x, digits=1):
    if x == 0:
        return "$0$"
    m, e = f"{x:.{digits}e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def num(x):
    return f"{x:,.0f}".replace(",", r"\,")


def table(name, spec, head, rows):
    body = "\n".join(" & ".join(map(str, r)) + r" \\" for r in rows)
    text = f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{' & '.join(head)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = {}
    yes = lambda b: "held" if b else r"\textbf{failed}"

    p1 = load("p1")
    m["PoneDev"] = sci(max(r["max_relative_deviation"] for r in p1["rows"]))
    m["PoneWorst"] = f"{max(r['worst_random_ratio_over_bound'] for r in p1['rows']):.5f}"

    p2 = load("p2")
    g = p2["gradient_descent"]
    m |= {"PtwoPD": p2["n_positive_definite"], "PtwoInd": p2["n_indefinite"],
          "PtwoChanged": sum(p2["changed_positive_definite"].values()), "PtwoIndChanged": p2["changed_indefinite"]["2"],
          "GDzero": num(g[0]["gd"]), "GDtwo": num(g[-1]["gd"]), "CondTwo": num(g[-1]["condition_number"]),
          "BFGSzero": g[0]["bfgs"], "BFGStwo": g[-1]["bfgs"], "GDfactor": num(g[-1]["gd"] / g[0]["gd"])}

    p3 = load("p3")
    label = {"rosenbrock-2": "Rosenbrock", "beale": "Beale", "himmelblau": "Himmelblau", "powell": "Powell singular"}
    table("p3", "lrrrrr", ["Function", r"\multicolumn{1}{c}{Forward: step}", "error", "Central: step", "error", "Automatic: worst"],
          [[label[k], sci(v["forward"]["best_step"]), sci(v["forward"]["best_error"]), sci(v["central"]["best_step"]),
            sci(v["central"]["best_error"]), sci(v["automatic_max_error"])] for k, v in p3["functions"].items()])
    m["ComplexWorst"] = sci(max(v["complex_max_error_at_1e-20"] for v in p3["functions"].values()))

    o, fu = load("orders"), load("followup")
    m |= {"PowellRatio": f"{o['powell']['ratio_last']:.4f}", "NewtonOrder": f"{o['newton_order_last']:.2f}",
          "BFGSratio": f"{o['bfgs_min_ratio']:.4f}", "SDits": num(len(o["rosenbrock"]["sd"]) - 1)}
    fo = fu["order"]
    m |= {"HimOrder": f"{fo['himmelblau']['three_point_orders'][-1]:.3f}",
          "RosAltA": f"{fo['rosenbrock-2']['error_over_square'][-1]:.4f}", "RosAltB": f"{fo['rosenbrock-2']['error_over_square'][-2]:.4f}",
          "HimSharp": f"{fo['himmelblau']['sharp_constant']:.3f}", "HimRatio": f"{fo['himmelblau']['error_over_square'][-1]:.3f}",
          "RosOrders": ", ".join(f"{v:.2f}" for v in fo["rosenbrock-2"]["three_point_orders"][-5:])}
    names = ["textbook", "identity start", "capped trial step", "both", "SciPy"]
    table("bfgs", "lrrrrrr", ["Problem", "Curvature", "Textbook", "Identity start", "Capped step", "Both", "SciPy"],
          [[PROBLEM[r["problem"]], rf"$\times{r['curvature_factor']:g}$" if r["curvature_factor"] != 1 else r"$\times1$",
            *[num(r[k]["median"]) for k in names]] for r in fu["bfgs_variants"]])

    a = load("noise")
    m |= {"NoiseSlopeR": f"{a['slopes']['random']:.2f}", "NoiseSlopeW": f"{a['slopes']['worst']:.2f}"}
    table("fd", "rlrrr", ["$n$", "Gradient", "Work", "True gradient at the end", "Distance to minimizer"],
          [[r["n"], r["gradient"].capitalize(), num(r["work"]), sci(r["true_gradient"]), sci(r["distance"])] for r in a["difference_gradients"]])
    q = load("solve_error")
    m |= {"SlopeS": f"{q['float32']['slope']:.2f}", "SlopeD": f"{q['float64']['slope']:.2f}"}

    e = load("endpoints")
    k = e["newton-pure"]["kinds"]
    m |= {"PureMin": k.get("local minimum", 0), "PureSaddle": k.get("saddle", 0), "PureMax": k.get("local maximum", 0),
          "PureClaimed": num(e["newton-pure"]["solver_reported_success"]),
          "PureWrongPct": f"{(1000 - k.get('local minimum', 0)) / 10:.0f}",
          "SafeMin": num(e["newton"]["kinds"].get("local minimum", 0))}

    b = load("benchmark")
    cell = {(t["problem"], t["solver"]): t for t in b["table"]}
    table("work", "l" + "r" * 8, ["", r"Quad.\ $10^2$", r"Quad.\ $10^4$", "Ros.\\ 2", "Ros.\\ 10", "Beale", "Powell", "Himm.", "Rastr."],
          [[lab, *[num(cell[p, s]["median_work"]) if cell[p, s]["solved"] >= 20 else "--" for p in PROBLEM]] for s, lab in SOLVER.items()])
    star = lambda r: f"{r['ratio']:.2f}" + ("" if r["p_holm"] < 0.05 else r"\,(n.s.)")
    rt = {(r["problem"], r["own"]): r for r in b["work_ratios"]}
    owns = ["bfgs", "lbfgs", "cg", "newton", "tr-newton"]
    table("ratios", "lrrrrr", ["Problem", "BFGS", "L-BFGS", "CG", "Newton", "Trust region"],
          [[PROBLEM[p], *[star(rt[p, s]) if (p, s) in rt else "--" for s in owns]] for p in PROBLEM if any((p, s) in rt for s in owns)])
    pair = next(r for r in b["g2"]["rows"] if r["problem"] == "beale" and r["own"] == "newton")
    be = {s: cell["beale", s] for s in ("bfgs", "newton", "scipy-BFGS", "scipy-Newton-CG")}
    iv = lambda t: f"{t['solved']} ({100 * t['interval'][0]:.0f}--{100 * t['interval'][1]:.0f})"
    claimed = {s: sum(cell[p, s]["claimed_but_unsolved"] for p in PROBLEM if p != "rastrigin") for s in {t["solver"] for t in b["table"]}}
    all_beale = [cell["beale", s]["solved"] for s in {t["solver"] for t in b["table"]}]
    m |= {"BealeOwn": iv(be["bfgs"]), "BealeNewton": iv(be["newton"]), "BealeScipy": iv(be["scipy-BFGS"]),
          "BealeNCG": iv(be["scipy-Newton-CG"]), "BealeLow": min(all_beale), "BealeHigh": max(all_beale),
          "FalseLB": cell["beale", "scipy-L-BFGS-B"]["claimed_but_unsolved"], "FalseNCG": cell["beale", "scipy-Newton-CG"]["claimed_but_unsolved"],
          "FalseOwn": sum(cell["beale", s]["claimed_but_unsolved"] for s in SOLVER),
          "PairOwn": pair["only_own"], "PairLib": pair["only_library"], "PairP": f"{pair['p_paired_holm']:.2f}",
          "PairOther": sum(r["p_paired_holm"] < 0.05 for r in b["g2"]["rows"]) - (pair["p_paired_holm"] < 0.05),
          "PairN": len(b["g2"]["rows"]),
          "RastriginBest": max(t["solved"] for t in b["table"] if t["problem"] == "rastrigin"),
          "GoneDiff": sci(b["g1"]["largest_difference"]), "GoneN": sum(r["compared"] for r in b["g1"]["rows"]),
          "SROneQuad": num(cell["quadratic-1e4", "sr1"]["median_work"]), "Runs": num(len(b["runs"]))}
    v = {"P1": p1["holds"], "P2": p2["newton_holds"] and p2["gd_holds"], "P2b": p2["p2b_holds"], "P3": p3["holds"],
         "A1": o["a1_holds"], "A2": o["a2_holds"], "A3": a["holds"], "A4": q["holds"], "G1": b["g1"]["holds"], "G2": b["g2"]["holds"]}
    word = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four"]))
    for key, val in v.items():
        m["Verdict" + "".join(word.get(c, c) for c in key)] = yes(val)
    env = load("environment")
    m |= {"EnvPython": env["python"], "EnvNumpy": env["numpy"], "EnvScipy": env["scipy"]}
    (OUT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in m.items()), encoding="utf-8")
    print(json.dumps(v), claimed)


if __name__ == "__main__":
    main()
