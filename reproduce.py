"""Rebuilds every result, table, figure and the report, then compares them with the shipped results.

    python reproduce.py              # everything except four runs that take about 2.5 hours together
    python reproduce.py --all        # really everything
    python reproduce.py --report     # tables, figures and PDF from the stored results
    python reproduce.py --check      # only the comparison

Needs `pip install -e ".[experiments]"`, and LaTeX with latexmk for the PDF. The shipped results are kept in
build/shipped before anything is overwritten. The comparison is written to build/reproduction.md.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD, RESULTS = ROOT / "build", ROOT / "results"
PHASES = range(1, 8)
SLOW = ("e2", "e6_three", "follow_progress")              # phase 6, an hour, an hour and half an hour
# names of values that are times, or that count time
TIMES = {"seconds", "seconds_q25", "seconds_q75", "resolve_seconds", "median_ms", "solve_ms", "worst_ms", "history", "build",
         "direct_build", "direct_solve", "cvxpy_build", "pyomo_build"}
RELATIVE, ABSOLUTE = 1e-6, 1e-9


def run(*args, log):
    """One Python process with its own log. UTF-8 everywhere, also on Windows."""
    env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg")
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with open(log, "w", encoding="utf-8") as out:
        code = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=env).returncode
    print(f"  {'ok    ' if code == 0 else 'FAILED'} {time.time() - start:7.0f} s  {log.stem}", flush=True)
    if code:
        print(log.read_text(encoding="utf-8")[-1500:])
    return code == 0


def experiments(everything):
    script = lambda p: ROOT / "experiments" / f"phase{p}" / "run.py"
    logs = BUILD / "logs"

    def quick():
        return all([run(script(p), log=logs / f"phase{p}.log") for p in PHASES])

    def slow():
        return all([run(script(6), name, log=logs / f"phase6-{name}.log") for name in SLOW])
    with ThreadPoolExecutor(2) as pool:                    # the slow runs beside the others
        parts = [pool.submit(quick)] + ([pool.submit(slow)] if everything else [])
        ok = all([p.result() for p in parts])
    return run(script(6), "e6", log=logs / "phase6-e6.log") and ok if everything else ok


def report():
    ok = True
    for p in PHASES:
        for part in ("report_numbers", "figures"):
            ok &= run(ROOT / "experiments" / f"phase{p}" / f"{part}.py", log=BUILD / "logs" / f"phase{p}-{part}.log")
    ok &= run(ROOT / "experiments" / "phase7" / "dataset.py", log=BUILD / "logs" / "dataset.log")
    tex = shutil.which("latexmk")
    if not tex:
        print("  latexmk not found: tables and figures are done, the PDF is not")
        return ok
    r = subprocess.run([tex, "-pdf", "-interaction=nonstopmode", "main.tex"], cwd=ROOT / "report", capture_output=True)
    print("  ok     report/main.pdf" if r.returncode == 0 else "  FAILED report/main.pdf, see report/main.log")
    return ok and r.returncode == 0


def flatten(v, path=""):
    if isinstance(v, dict):
        for k, w in v.items():
            if k not in TIMES:
                yield from flatten(w, f"{path}.{k}" if path else k)
    elif isinstance(v, list):
        for i, w in enumerate(v):
            yield from flatten(w, f"{path}[{i}]")
    else:
        yield path, v


def equal(a, b):
    if isinstance(a, bool) or isinstance(b, bool) or not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return a == b
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return a == b or (math.isnan(a) and math.isnan(b))
    return abs(a - b) <= max(RELATIVE * max(abs(a), abs(b)), ABSOLUTE)


def compare():
    """Every stored value against the shipped one. Verdicts are the true/false values at the top of each file."""
    lines, verdicts, missing, total, off = [], [], 0, 0, 0
    for old in sorted((BUILD / "shipped").glob("phase*/*.json")):
        name = old.relative_to(BUILD / "shipped").as_posix()
        new = RESULTS / name
        if old.stem in ("environment", "n7"):               # n7 is the outcome of an earlier comparison
            continue
        if not new.exists():
            lines.append(f"| {name} | missing | | |")
            missing += 1
            continue
        a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (old, new))
        verdicts += [(name, k, v, b.get(k)) for k, v in a.items() if isinstance(v, bool) and v != b.get(k)]
        x, y = dict(flatten(a)), dict(flatten(b))
        bad = [k for k in x if k not in y or not equal(x[k], y[k])] + [k for k in y if k not in x]
        total, off = total + len(x), off + len(bad)
        if bad:
            size = [abs(x[k] - y[k]) / max(abs(x[k]), abs(y[k])) for k in bad if isinstance(x.get(k), (int, float)) and isinstance(y.get(k), (int, float)) and x[k] != y[k]
                    and math.isfinite(x[k]) and math.isfinite(y[k])]
            keys = sorted({k.split(".")[-1].split("[")[0] for k in bad})
            lines.append(f"| {name} | {len(bad)} of {len(x)} | {max(size, default=float('nan')):.1e} | {', '.join(keys[:8])}{' ...' if len(keys) > 8 else ''} |")
    text = [f"# Comparison with the shipped results\n\n{total} values compared, times left out. {off} differ by more than {RELATIVE:g} relative ({ABSOLUTE:g} absolute).\n",
            *([f"{missing} result files are missing.\n"] if missing else []),
            "All verdicts are the same.\n" if not verdicts else "Changed verdicts:\n\n" + "\n".join(f"- {n}: `{k}` was {v}, is {w}" for n, k, v, w in verdicts) + "\n"]
    if lines:
        text.append("| File | Differing values | Largest relative difference | Names |\n| --- | --- | --- | --- |\n" + "\n".join(lines) + "\n")
    BUILD.mkdir(exist_ok=True)
    (BUILD / "reproduction.md").write_text("\n".join(text), encoding="utf-8")
    (BUILD / "reproduction.json").write_text(json.dumps(dict(values=total, differing=off, changed_verdicts=verdicts, missing=missing, files=len(lines)), indent=1), encoding="utf-8")
    print("\n".join(text))
    return not verdicts and not missing


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("all", "report", "check"):
        a.add_argument(f"--{flag}", action="store_true")
    a = a.parse_args()
    if not (BUILD / "shipped").exists():
        shutil.copytree(RESULTS, BUILD / "shipped")
    start, ok = time.time(), True
    if not (a.report or a.check):
        print("experiments", flush=True)
        ok = experiments(a.all)
    if not a.check:
        print("tables, figures, report", flush=True)
        ok &= report()
    same = compare()
    print(f"finished in {(time.time() - start) / 60:.0f} minutes" + ("" if ok else ", with failures"))
    return 0 if ok and same else 1


if __name__ == "__main__":
    sys.exit(main())
