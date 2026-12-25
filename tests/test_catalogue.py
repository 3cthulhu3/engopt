"""Catalogue trusses: the tree searches against complete enumeration, bounds, local search."""

import itertools

import numpy as np
import pytest

from engopt.catalogue import SIZES, ForceSpace, Model, _safe_bound, local_search, neighbours, round_up, shrink, solve_by_cells, solve_milp, tree_search, within_limits
from engopt.models import bay_truss, ten_bar
from engopt.models.truss import DISPLACEMENT, INCH2, STRESS
from engopt.verify_structures import check_truss

pytest.importorskip("highspy")
LIMITS = dict(stress=STRESS, displacement=DISPLACEMENT)


def enumerate_all(t, sizes, **limits):
    D = np.array(list(itertools.product(range(len(sizes)), repeat=t.m)))
    mass = sizes[D] @ (t.density * t.lengths)
    order = np.argsort(mass, kind="stable")
    for i in range(0, len(order), 20000):
        ok = within_limits(t, sizes[D[order[i: i + 20000]]], **limits)
        if ok.any():
            j = order[i + int(ok.argmax())]
            return D[j], float(mass[j])
    return None, np.inf


@pytest.mark.parametrize("seed", range(6))
def test_all_methods_equal_enumeration_on_one_bay(seed):
    rng = np.random.default_rng(seed)
    t = bay_truss(1, load=-rng.uniform(300e3, 1500e3))
    sizes = np.sort(rng.choice(SIZES, 9, replace=False))
    limits = dict(stress=STRESS, displacement=DISPLACEMENT / rng.uniform(1, 6))
    d, m = enumerate_all(t, sizes, **limits)
    for r in (solve_milp(t, sizes, **limits), solve_by_cells(t, sizes, cells=4, **limits), tree_search(t, sizes, **limits)):
        if d is None:
            assert not np.isfinite(r.mass)
        else:
            assert r.mass == pytest.approx(m, rel=1e-9) and r.lower == pytest.approx(m, rel=1e-6)
            assert within_limits(t, sizes[r.index], **limits)[0]


@pytest.mark.parametrize("pick", [(0, 27, 32, 41), (3, 28, 36, 41)])
def test_tree_search_equals_enumeration_on_ten_bars(pick):
    t, sizes = ten_bar(), SIZES[list(pick)]
    d, m = enumerate_all(t, sizes, **LIMITS)
    r = tree_search(t, sizes, **LIMITS)
    assert r.mass == pytest.approx(m, rel=1e-9) and r.lower == pytest.approx(m, rel=1e-6)


def test_published_design_is_feasible_and_proven_best():
    t = ten_bar()
    d = round_up(np.array([33.5, 1.62, 22.9, 14.2, 1.62, 1.62, 7.97, 22.9, 22.0, 1.62]) * INCH2)
    c = check_truss(t, SIZES[d], STRESS, DISPLACEMENT)
    assert c["worst"] <= 1 + 1e-9 and t.mass(SIZES[d]) / 0.45359237 == pytest.approx(5490.74, abs=0.01)
    r = tree_search(t, start_design=d, **LIMITS)
    assert r.status == "Optimal" and r.lower >= t.mass(SIZES[d]) * (1 - 1e-8)


def test_force_space_contains_the_forces_of_random_designs():
    t = ten_bar()
    S, rng = ForceSpace(t), np.random.default_rng(0)
    for _ in range(20):
        a = rng.choice(SIZES, 10)
        q = (t.analyse(a)[1] * a[:, None])[:, 0]
        assert np.allclose(S.q0 + S.N @ q[S.red], q, atol=1e-9 * np.abs(q).max())


def test_shrunken_box_keeps_good_designs():
    t, rng = ten_bar(), np.random.default_rng(1)
    found = [local_search(t, x, **LIMITS)[0] for x in rng.integers(20, 42, (300, 10)) if within_limits(t, SIZES[x], **LIMITS)[0]]
    M = Model(t, SIZES, cutoff=2650.0, **LIMITS)
    box, n = shrink(M, M.root), 0
    for d in found:
        if t.mass(SIZES[d]) <= 2650:
            q = (t.analyse(SIZES[d])[1][:, 0] * SIZES[d])[M.space.red]
            assert np.all((q >= box[:, 0] - 1e-3) & (q <= box[:, 1] + 1e-3))
            n += 1
    assert n >= 3


def test_any_multipliers_give_a_valid_bound():
    t = ten_bar()
    M = Model(t, SIZES, **LIMITS)
    lp = M.program(M.root, integer=False)[0]
    rng = np.random.default_rng(2)
    assert max(_safe_bound(lp, rng.normal(size=lp.num_row_) * s) for s in (0, 1e-3, 1.0)) * M.unit <= 2490.557


def test_local_search_and_rounding():
    t = ten_bar()
    d, m, _ = local_search(t, np.full(10, 41), **LIMITS)
    N = neighbours(d, 42)
    assert within_limits(t, SIZES[d], **LIMITS)[0]
    assert not np.any(within_limits(t, SIZES[N], **LIMITS) & (SIZES[N] @ (t.density * t.lengths) < m * (1 - 1e-9)))
    assert np.array_equal(round_up(SIZES), np.arange(42)) and round_up([1.7 * INCH2])[0] == 1
    with pytest.raises(ValueError):
        round_up([40 * INCH2])
    with pytest.raises(ValueError):
        local_search(t, np.zeros(10, int), **LIMITS)
