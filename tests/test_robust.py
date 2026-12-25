"""Insulation with uncertain data: monotonicity, safe designs, regret."""

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engopt import get_solver
from engopt.models import Insulation, insulation_problem
from engopt.robust import WORST, DataBox, cheapest_safe, hottest, interface, least_wool, price_regret

C, BOX = Insulation(), DataBox()
unit = st.floats(-1, 1)


@settings(max_examples=60, deadline=None)
@given(st.floats(0.01, 0.3), st.floats(0.005, 0.2), st.tuples(unit, unit, unit, unit), st.integers(0, 3), unit)
def test_interface_is_monotone_in_every_datum(t1, t2, z, i, new):
    z = np.array(z)
    y = z.copy()
    y[i] = new
    a, b = hottest(C, BOX, t1, t2, np.array([z, y]))
    assert (b - a) * (y[i] - z[i]) * WORST[i] >= -1e-7


def test_surface_heat_rises_with_the_surface_and_falls_with_the_air_temperature():
    Ts, Ta = np.meshgrid(np.linspace(12, 250, 120), np.linspace(10, 30, 41), indexing="ij")
    c = replace(C, air=Ta)
    q = np.where(Ts > Ta + 0.01, c.surface(np.maximum(Ts, Ta + 0.01), 0.2), np.nan)
    assert np.nanmin(np.diff(q, axis=0)) > 0 and np.nanmax(np.diff(q, axis=1)) < 0


def test_more_wool_cools_the_foam():
    for t2 in (0.01, 0.07, 0.2):
        assert np.all(np.diff(interface(C, np.linspace(0, 0.4, 200), t2)) < 0)


def test_arrays_of_data_equal_one_by_one():
    z = np.random.default_rng(0).uniform(-1, 1, (5, 4))
    one = [float(interface(BOX.case(C, v), 0.1, 0.06)) for v in z]
    assert np.allclose(hottest(C, BOX, 0.1, 0.06, z), one, atol=1e-9)


def test_reduced_search_equals_the_nonlinear_program():
    t1, t2, cost = cheapest_safe(C, lambda a, b: float(interface(C, a, b)), t2_max=0.12, grid=9)
    r = get_solver("sqp", gtol=1e-11, ctol=1e-12).solve(insulation_problem(C))
    assert cost == pytest.approx(r.f * 100, rel=1e-8)
    assert [t1, t2] == pytest.approx(r.x[:2] * 0.1, abs=1e-5)


def test_robust_design_is_safe_everywhere_and_tight_in_the_corner():
    W = BOX.case(C, WORST)
    t1, t2, _ = cheapest_safe(C, lambda a, b: float(interface(W, a, b)), t2_max=0.12, grid=9)
    assert hottest(C, BOX, t1, t2, np.random.default_rng(1).uniform(-1, 1, (5000, 4))).max() <= C.limit + 1e-6
    assert float(interface(W, t1, t2)) == pytest.approx(C.limit, abs=1e-4)


def test_least_wool_limits():
    assert least_wool(C, 0.05, lambda a, b: 0.0) == 0.0
    assert least_wool(C, 0.05, lambda a, b: 1e9) == np.inf


def test_regret_is_zero_for_the_best_design_and_linear_in_price():
    t1, t2, cost = cheapest_safe(C, lambda a, b: float(interface(C, a, b)), t2_max=0.12, grid=9)
    assert price_regret(C, [[t1, t2]], [C.heat_price], [cost])[0, 0] == pytest.approx(0, abs=1e-9)
    r = price_regret(C, [[0.1, 0.1]], [0.04, 0.10, 0.16], [0, 0, 0])[0]
    assert r[1] == pytest.approx((r[0] + r[2]) / 2)
