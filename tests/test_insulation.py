from dataclasses import replace

import numpy as np
import pytest
from numpy.polynomial import polynomial as P

from engopt import get_solver, verify_kkt
from engopt.derivatives import check_constraint_derivatives
from engopt.models import Insulation, baseline, insulation_lower_bound, insulation_problem, thin_tube_problem
from engopt.models.insulation import FOAM, WOOL, WOOL_K, WOOL_T, integral, invert
from engopt.verify_heat import AIR, by_shooting, pipe_by_volumes, surface_coefficient

FULL = Insulation()


def layers(c, t1, t2):
    return [(t1, lambda T: P.polyval(T, c.wool)), (t2, lambda T: P.polyval(T, c.foam))]


def test_material_laws_match_the_data_sheets():
    assert np.abs(P.polyval(WOOL_T, WOOL) - WOOL_K).max() <= 5e-4        # half a unit of the last printed digit
    assert P.polyval(-20.0, FOAM) == pytest.approx(0.022) and P.polyval(50.0, FOAM) == pytest.approx(0.027)
    T = np.linspace(20, 250, 7)
    assert invert(FOAM, integral(FOAM, T), 1e3) == pytest.approx(T)


def test_one_layer_by_hand():
    """Constant k and h: q = 2 pi (Tp - Ta) / (ln(r1/r0)/k + 1/(h r1))."""
    c = replace(baseline(), foam=(0.04,))
    r1 = c.radius + 0.1
    q = 2 * np.pi * 230 / (np.log(r1 / c.radius) / 0.04 + 1 / (10 * r1))
    Ti, Ts, got = c.state(0.06, 0.04)
    assert got == pytest.approx(q, rel=1e-6)
    v = pipe_by_volumes(c.radius, [(0.06, lambda T: 0.04), (0.04, lambda T: 0.04)], 250, 20, h=10.0, cells=20)
    assert v["heat_in"] == pytest.approx(q, rel=1e-9) and v["interfaces"][0] == pytest.approx(float(Ti), abs=1e-6)


@pytest.mark.parametrize("t1, t2", [(0.108, 0.0725), (0.03, 0.15), (0.2, 0.01)])
def test_model_against_volumes_and_shooting(t1, t2):
    for c in (FULL, replace(FULL, h=10.0)):
        Ti, Ts, q = (float(v) for v in c.state(t1, t2))
        v = pipe_by_volumes(c.radius, layers(c, t1, t2), 250, 20, c.h, c.emissivity)
        assert v["interfaces"][0] == pytest.approx(Ti, abs=0.02) and v["heat_in"] == pytest.approx(q, rel=1e-4)
        assert v["heat_in"] == pytest.approx(v["heat_out"], rel=1e-8)
    assert by_shooting(c.radius, layers(c, t1, t2), 250, 20, 10.0) == pytest.approx(q, rel=1e-6)


def test_surface_law():
    # both implementations, with fitted and with tabulated air, agree to 1 %
    for D, Ts in ((0.2, 25.0), (0.5, 24.0), (0.4, 60.0)):
        a = FULL.surface(Ts, D / 2) / (np.pi * D * (Ts - 20))
        assert surface_coefficient(Ts, 20.0, D, 0.9) == pytest.approx(a, rel=0.01)
    assert AIR.shape == (4, 4)


def test_heat_flow_is_monotone_in_each_resistance():
    """The lower bound rests on this."""
    rng = np.random.default_rng(0)
    x, y, r = rng.uniform(0, 2, 300), rng.uniform(0, 2, 300), rng.uniform(0.06, 0.6, 300)
    q = FULL.network(x, y, r)[2]
    assert np.all(FULL.network(x + 0.1, y, r)[2] < q)
    assert np.all(FULL.network(x, y + 0.1, r)[2] < q)
    assert np.all(FULL.network(x, y, r * 1.1)[2] > q)


def test_bound_holds_on_random_designs():
    rng = np.random.default_rng(1)
    t1, t2 = rng.uniform(0, 0.4, 200_000), rng.uniform(0, 0.4, 200_000)
    t2[:1000] = 0
    ok = FULL.state(t1, t2)[0] <= FULL.limit
    best = FULL.cost(t1, t2)[ok].min()
    f = get_solver("scipy-c").solve(insulation_problem()).f * 100
    b = insulation_lower_bound(FULL, f, 1e-3)
    assert b.status == "gap reached" and 0.999 * f <= b.lower * (1 + 1e-12)
    assert b.lower <= f <= best * (1 + 1e-9)
    with pytest.raises(ValueError):
        insulation_lower_bound(FULL, 1e6)


@pytest.mark.parametrize("c", [FULL, baseline(), replace(FULL, h=15.0)])
def test_solvers_agree_and_derivatives_are_right(c):
    p = insulation_problem(c)
    check_constraint_derivatives(p, p.x0 * 1.1)
    a, b = get_solver("scipy-c").solve(p), get_solver("ipopt").solve(p)
    assert a.f == pytest.approx(b.f, rel=1e-6)
    v = verify_kkt(p, a.x)
    assert v.kind == "local minimum" and v.active == ("upper x3",)


def test_two_local_optima_when_foam_is_dear():
    c = replace(FULL, foam_price=600.0)
    a = get_solver("scipy-c").solve(insulation_problem(c, start=(0.1, 0.05)))
    b = get_solver("scipy-c").solve(insulation_problem(c, start=(0.2, 0.001)))
    assert a.x[1] > 0.5 and b.x[1] < 1e-6 and a.f > b.f * 1.005
    assert verify_kkt(insulation_problem(c), a.x).kind == "local minimum"
    assert insulation_lower_bound(c, b.f * 100, 1e-3).lower >= 0.999 * b.f * 100 * (1 - 1e-12)


def test_thin_tube_has_a_misleading_minimum():
    p = thin_tube_problem()
    bare, thick = get_solver("scipy-c").solve(p, np.zeros(1)), get_solver("scipy-c").solve(p, np.array([5.0]))
    assert bare.x[0] == pytest.approx(0, abs=1e-9) and thick.f < bare.f
    assert verify_kkt(p, bare.x).kind == "local minimum"
