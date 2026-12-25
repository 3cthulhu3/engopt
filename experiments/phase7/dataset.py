"""Writes the benchmark as plain CSV files to data/, from the problem definitions and the stored results.

    python experiments/phase7/dataset.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase7"))
import run as seven  # noqa: E402

from engopt.models.truss import INCH2  # noqa: E402
from engopt.problems import REGISTRY, get_problem  # noqa: E402
from engopt.problems.constrained import CONSTRAINED  # noqa: E402

DATA = ROOT / "data"


def load(phase, name):
    return json.loads((ROOT / "results" / f"phase{phase}" / f"{name}.json").read_text(encoding="utf-8"))


def write(name, head, rows):
    with open(DATA / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def main():
    DATA.mkdir(exist_ok=True)
    rows = []
    for group, problems in (("unconstrained", {k: get_problem(k) for k in REGISTRY}), ("constrained", {k: f() for k, f in CONSTRAINED.items()})):
        for k, p in problems.items():
            r = p.reference
            rows.append([k, group, p.n, len(p.g(p.x0)) if p.g else 0, len(p.h(p.x0)) if p.h else 0, p.problem_class.value, repr(float(r.f)), " ".join(repr(float(v)) for v in r.minimizers[0]), len(r.minimizers), r.source])
    goal = load(7, "n3")["targets"]
    size = {"beam": (2, 3, 0), "beam, buckling formula": (2, 3, 0), "truss": (10, 12, 0), "truss, loads 150/50": (10, 12, 0), "insulation": (5, 0, 3)}
    for c, v in goal.items():
        p = seven.case_problem(c, seven.case_starts(c, 1)[0], "SLSQP")
        size[c] = p.n, len(p.g(p.x0)) if p.g else 0, len(p.h(p.x0)) if p.h else 0
        rows.append([c, "engineering", *size[c], p.problem_class.value, repr(v[0]), "", len(v), "Phases 3 and 4; the column minimizers counts local minima"])
    write("problems.csv", ["problem", "group", "variables", "inequalities", "equalities", "class", "best_value", "minimizer", "minimizers", "source"], rows)
    b1, b2, b7 = load(1, "benchmark"), load(2, "benchmark"), load(7, "n3")
    write("runs_unconstrained.csv", ["problem", "solver", "start", "solved", "work_to_solve", "iterations", "nf", "ng", "nh", "stop", "gap", "gradient_norm", "verdict"],
          [[r[k] for k in ("problem", "solver", "start", "solved", "work_to_solve", "iterations", "nf", "ng", "nh", "stop", "gap", "gradient_norm", "kind")] for r in b1["runs"]])
    write("runs_constrained.csv", ["problem", "solver", "start", "solved", "f", "violation", "iterations", "work", "stop", "verdict"],
          [[*k.split("|"), *[r[c] for c in ("start", "solved", "f", "violation", "iterations", "work", "stop", "kind")]] for k, rs in b2["runs"].items() for r in rs])
    write("runs_engineering.csv", ["case", "solver", "start", "value", "violation", "iterations", "work", "stop"],
          [[*k.split("|"), i, *[r[c] for c in ("f", "violation", "iterations", "work", "stop")]] for k, rs in b7["runs"].items() for i, r in enumerate(rs)])
    t = load(3, "t1")["designs"]
    e = load(6, "e1")["best"]
    write("truss_designs.csv", ["variant", "local_optimum", "mass_kg", *[f"area_{i}_in2" for i in range(1, 11)]],
          [[v, i + 1, d["mass"], *d["areas_in2"]] for v, ds in t.items() for i, d in enumerate(ds)] + [["catalogue of 42 sizes", 1, e["mass"], *e["areas"]]])
    write("starts_engineering.csv", ["case", "start", "variable", "value"],
          [[c, i, j + 1, repr(float(v / INCH2 if c.startswith("truss") else np.exp(v) if c.startswith("beam") else v))] for c in goal for i, x in enumerate(seven.case_starts(c)) for j, v in enumerate(x)])


if __name__ == "__main__":
    main()
