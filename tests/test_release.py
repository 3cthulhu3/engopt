"""Phase 7: fixes found by the full benchmark, profiles, plots, and the documentation itself."""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from engopt import Budget, from_functions, get_solver
from engopt.autodiff import derivatives
from engopt.bench import performance_profile
from engopt.bench.constrained import perturbed_starts, solved
from engopt.models import ten_bar, truss_problem
from engopt.models.truss import DISPLACEMENT
from engopt.problems.constrained import hs100
from engopt.routing import exhaustive, milp, program
from engopt.solvers import ProblemMismatch

ROOT = Path(__file__).resolve().parents[1]


def test_root_at_zero_has_an_infinite_slope_and_no_exception():
    assert np.isinf(derivatives(lambda x: x[0] ** (1 / 3), np.array([0.0]))[1][0])
    assert np.allclose(derivatives(lambda x: x[0] ** 3, np.array([0.0]))[1], 0)


def test_barrier_refuses_a_problem_without_constraint_hessians():
    with pytest.raises(ProblemMismatch):
        get_solver("barrier").solve(truss_problem(ten_bar(), displacement=DISPLACEMENT))


def test_balanced_barrier_cures_hs100():
    p = hs100()
    X = perturbed_starts(p, 12, 0)
    count = lambda m0: sum(solved(get_solver("barrier", m0=m0).solve(p, x, Budget(work=1e4)), p.reference) for x in X)
    assert count(None) == 12 and count(1.0) < 6


def test_balanced_barrier_finds_a_plain_optimum():
    p = from_functions("half disc", lambda x: x[0] + x[1], [0.1, 0.2], g=lambda x: [x[0] ** 2 + x[1] ** 2 - 1])
    assert np.allclose(get_solver("barrier", m0=None).solve(p).x, -(0.5**0.5), atol=1e-6)


def test_performance_profile_by_hand():
    y = performance_profile([[1, 2], [4, 1], [np.inf, 3], [np.inf, np.inf]], [1, 2, 4])
    assert np.allclose(y, [[0.25, 0.5], [0.25, 0.75], [0.5, 0.75]])


def test_program_describes_the_same_missions_as_enumeration():
    rng = np.random.default_rng(3)
    P, pr = rng.uniform(-1, 1, (6, 2)), rng.integers(1, 9, 5).astype(float)
    E = np.linalg.norm(P[:, None] - P[None], axis=2)
    a, b = exhaustive(E, pr, 3.0), milp(E, pr, 3.0)
    assert a[:2] == pytest.approx(b[:2])
    arcs, gain, fuel, rows, lo, up = program(E, pr, 3.0)
    x = np.zeros(len(gain))
    stops = [0, *a[2], 0]
    for i, j in zip(stops[:-1], stops[1:]):
        x[arcs.index((i, j))] = 1
    for k, node in enumerate(a[2]):
        x[len(arcs) + node] = k
    assert np.all(rows @ x <= up + 1e-9) and np.all(rows @ x >= lo - 1e-9)
    assert gain @ x == pytest.approx(a[0]) and fuel @ x * 3.0 == pytest.approx(a[1])


def test_plots_draw():
    plt = pytest.importorskip("matplotlib.pyplot")
    from engopt.plots import convergence, profile
    from engopt.problems import himmelblau
    plt.switch_backend("Agg")
    p = himmelblau()
    ax = convergence([get_solver(k).solve(p, [0.0, 0.0]) for k in ("bfgs", "gd")], reference=0.0)
    assert len(ax.lines) == 2 and ax.get_yscale() == "log"
    assert len(convergence([get_solver("bfgs").solve(p, [0.0, 0.0])]).lines) == 1
    assert len(profile([[1, 2], [3, np.inf]], ["a", "b"]).lines) == 2
    plt.close("all")


PAGES = [ROOT / "README.md", ROOT / "data" / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


@pytest.mark.parametrize("page", PAGES, ids=[p.parent.name + "/" + p.name for p in PAGES])
def test_code_in_the_documentation_runs(page, tmp_path):
    code = "\n".join(re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.S))
    if not code:
        pytest.skip("no Python on this page")
    file = tmp_path / "page.py"
    file.write_text("import matplotlib\nmatplotlib.use('Agg')\n" + code, encoding="utf-8")
    r = subprocess.run([sys.executable, "-X", "utf8", str(file)], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]


@pytest.mark.parametrize("page", PAGES, ids=[p.parent.name + "/" + p.name for p in PAGES])
def test_links_in_the_documentation_exist(page):
    text = re.sub(r"```.*?```|`[^`]*`", "", page.read_text(encoding="utf-8"), flags=re.S)
    for target in re.findall(r"\]\((?!https?:|#)([^)#]+)", text):
        assert (page.parent / target).exists(), target


def test_theory_map_names_real_files_and_modules():
    text = (ROOT / "docs" / "theory-map.md").read_text(encoding="utf-8")
    for name in re.findall(r"`(test_\w+\.py)`", text):
        assert (ROOT / "tests" / name).exists(), name
    for row in re.findall(r"^\| *T?\d* *\|[^|]+\|([^|]*)\|", text, re.M):
        for module in re.findall(r"`([\w.]+)`", row):
            assert (ROOT / "src" / "engopt" / (module.replace(".", "/") + ".py")).exists(), module


def test_api_page_is_up_to_date():
    code = "import sys; sys.path.insert(0, 'docs'); import make_api; sys.stdout.write(make_api.page())"
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert r.stdout == (ROOT / "docs" / "api.md").read_text(encoding="utf-8")


def test_registered_predictions_are_unchanged():
    import hashlib
    page = (ROOT / "docs" / "reproducing.md").read_text(encoding="utf-8")
    found = re.findall(r"`(PREDICTIONS\w*\.md)` \| `(\w{8})`", page)
    assert len(found) == 7
    for name, digest in found:
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")       # a checkout on Windows may change line ends
        assert hashlib.sha256(data).hexdigest().startswith(digest), name


def test_comparison_ignores_times_and_finds_changes():
    sys.path.insert(0, str(ROOT))
    import reproduce
    a = dict(x=[1.0, 2.0], seconds=3.0, ok=True, n=None)
    assert dict(reproduce.flatten(a)) == {"x[0]": 1.0, "x[1]": 2.0, "ok": True, "n": None}
    assert reproduce.equal(1.0, 1.0 + 1e-9) and not reproduce.equal(1.0, 1.001) and not reproduce.equal(True, False)
    assert reproduce.equal(float("nan"), float("nan")) and reproduce.equal(1e-12, 5e-11) and not reproduce.equal(None, 1.0)
