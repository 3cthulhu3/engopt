import copy

import numpy as np
import pytest

from engopt import get_solver, truss_lower_bound, verify_bound, verify_kkt
from engopt.derivatives import check_constraint_derivatives
from engopt.models import Cantilever, Truss, bay_truss, beam_problem, ten_bar, truss_problem
from engopt.models.truss import A_MIN, DISPLACEMENT, INCH2, STRESS, tube_factor
from engopt.verify_structures import beam_by_elements, check_truss, lateral_buckling_factor, truss_by_forces

LB, KIP = 0.45359237, 4448.2216152605


# ---- the independent checks against closed forms

def test_beam_elements_reproduce_textbook_values():
    P, L, E, I, w = 2000.0, 1.5, 210e9, 1.8e-6, 200.0
    tip, moment = beam_by_elements(P, L, E, I, w)
    assert tip == pytest.approx(P * L**3 / (3 * E * I) + w * L**4 / (8 * E * I), rel=1e-12)
    assert abs(moment) == pytest.approx(P * L + w * L**2 / 2, rel=1e-10)
    S = 5e6                                                # shear adds P L / S + w L^2 / (2 S)
    assert beam_by_elements(P, L, E, I, w, shear_stiffness=S)[0] - tip == pytest.approx(P * L / S + w * L**2 / (2 * S), rel=1e-8)


def test_lateral_buckling_constants():
    assert lateral_buckling_factor(1, 0, 1, 1, 1) == pytest.approx(4.0126, abs=1e-4)
    assert lateral_buckling_factor(0, 1, 1, 1, 1) == pytest.approx(12.85, abs=1e-2)
    # Dunkerley's rule must be on the safe side for mixed loads
    for a in (0.2, 0.5, 0.8):
        assert lateral_buckling_factor(a, 1 - a, 1, 1, 1) >= 1 / (a / 4.0126 + (1 - a) / 12.85) * (1 - 1e-4)


def test_two_bar_truss_by_hand():
    # bars at 45 degrees from (-1, 1) and (1, 1) to a loaded joint at the origin
    nodes, bars, F = [[-1, 1], [1, 1], [0, 0]], [[0, 2], [1, 2]], np.zeros((3, 2))
    F[2, 1] = -1000.0
    q, u = truss_by_forces(nodes, bars, F, (0, 1), 200e9, [1e-4, 1e-4])
    assert q == pytest.approx([1000 / 2**0.5] * 2)
    assert u[2] == pytest.approx([0, -1000 * 2**0.5 / (200e9 * 1e-4)], abs=1e-15)


@pytest.mark.parametrize("gravity", [False, True])
def test_force_method_agrees_with_stiffness_method(gravity):
    rng = np.random.default_rng(1)
    for t in (ten_bar(), bay_truss(3)):
        a = np.exp(rng.uniform(0, 3.5, t.m)) * INCH2
        c = check_truss(t, a, STRESS, DISPLACEMENT, A_MIN, gravity=gravity)
        u, s = t.analyse(a, gravity)
        assert c["forces"][0] / a == pytest.approx(s[:, 0], rel=1e-9, abs=1e-6 * np.abs(s).max())
        assert c["displacements"].ravel()[t.free] == pytest.approx(u[:, 0], rel=1e-9, abs=1e-12)
        assert c["compatibility_error"] < 1e-9


# ---- models

def test_beam_closed_form_and_convexity():
    c = Cantilever(gravity=0)
    p = beam_problem(c)
    r = get_solver("sqp").solve(p)
    b = (4 * c.load * c.length**3 / (27 * c.E * c.deflection)) ** 0.25
    assert np.exp(r.x) == pytest.approx([b, 3 * b], rel=1e-8)
    assert verify_kkt(p, r.x).global_claim == "proven by convexity"
    p = beam_problem(Cantilever(max_ratio=None, buckling_safety=2.0))
    rng = np.random.default_rng(0)
    for _ in range(50):                                   # every Hessian is positive semidefinite where b <= h
        x = np.sort(np.log(rng.uniform(0.005, 0.3, 2)))
        for H in [p.hess(x), *p.hess_g(x)]:
            assert np.linalg.eigvalsh(H)[0] >= -1e-9 * np.abs(H).max()


@pytest.mark.parametrize("kw", [dict(), dict(gravity=True), dict(tube_ratio=10.0), dict(displacement=None), dict(scaled=False)])
def test_nested_derivatives(kw):
    p = truss_problem(ten_bar(), **kw)
    x = p.x0 * np.exp(np.random.default_rng(3).uniform(-1, 1, 10))
    e, J = 1e-30, p.jac_g(x)
    for i in range(10):
        z = x.astype(complex)
        z[i] += 1j * e
        assert J[:, i] == pytest.approx(p.g(z).imag / e, rel=1e-9, abs=1e-9 * np.abs(J).max())


def test_formulations_agree_at_a_point():
    t = ten_bar()
    a0 = np.linspace(1, 30, 10) * INCH2
    n = truss_problem(t, tube_ratio=10.0, gravity=True, a0=a0)
    s = truss_problem(t, tube_ratio=10.0, gravity=True, a0=a0, form="simultaneous")
    assert np.abs(s.h(s.x0)).max() < 1e-10                # the start is in equilibrium
    assert s.f(s.x0) == pytest.approx(n.f(n.x0))
    gn, gs = n.g(n.x0), s.g(s.x0)
    assert gs[:20] == pytest.approx(gn[:20], rel=1e-9)
    assert gs[20:] == pytest.approx(gn[36:], rel=1e-9)
    assert check_constraint_derivatives(s, s.x0) is not None


@pytest.mark.parametrize("loads, displacement, pounds", [
    (None, DISPLACEMENT, 5060.85), (((2, -150 * KIP), (4, -150 * KIP), (1, 50 * KIP), (3, 50 * KIP)), DISPLACEMENT, 4676.92), (None, None, 1593.18)])
def test_published_optima_are_reproduced_and_proven(loads, displacement, pounds):
    t = ten_bar() if loads is None else ten_bar(loads)
    p = truss_problem(t, displacement=displacement)
    r = min((get_solver("scipy-c").solve(p, x) for x in (np.full(10, 1.0), np.linspace(2, 0.3, 10), np.linspace(0.3, 2, 10))), key=lambda r: r.f)
    m = p.meta["mass"](r.x)
    assert m / LB == pytest.approx(pounds, abs=0.02)
    assert check_truss(t, p.meta["area"](r.x), STRESS, displacement, A_MIN)["worst"] < 1 + 1e-6
    b = truss_lower_bound(t, m, STRESS, displacement, A_MIN, gap=1e-4)
    assert b.lower >= (1 - 1e-4) * m
    assert verify_bound(t, b.certificate) == pytest.approx(b.lower, rel=1e-9)


def test_several_load_cases():
    t = ten_bar()
    F = np.concatenate([t.loads, -0.5 * t.loads])
    two = Truss(t.nodes, t.bars, F, t.supports, t.E, t.density)
    p, q = truss_problem(two), truss_problem(t)
    x = np.linspace(0.5, 2, 10)
    assert p.g(x).size == 72 and p.g(x).max() == pytest.approx(q.g(x).max())      # the half load is never worse here
    r = get_solver("scipy-c").solve(p, np.ones(10))
    assert check_truss(two, p.meta["area"](r.x), STRESS, DISPLACEMENT, A_MIN)["worst"] < 1 + 1e-6
    with pytest.raises(ValueError):
        truss_lower_bound(two, 1e4, STRESS, a_min=A_MIN)


# ---- the lower bound

def test_bound_is_below_a_brute_force_search():
    """One bay, five areas: 20 000 random feasible designs, none below the bound."""
    t = bay_truss(1)
    kw = dict(displacement=DISPLACEMENT / 2)
    p = truss_problem(t, **kw)
    rng = np.random.default_rng(0)
    best = np.inf
    for _ in range(20000):                                # random designs scaled onto the feasible boundary
        a = np.exp(rng.uniform(-3, 3, 5)) * 1e-2
        c = p.g(a / 1e-2).max() + 1                       # stresses and displacements go with 1/scale
        a = np.maximum(a * c, A_MIN)
        if p.g(a / 1e-2).max() <= 1e-9:
            best = min(best, t.mass(a))
    r = get_solver("scipy-c").solve(p, np.ones(5))
    b = truss_lower_bound(t, r.f * 1e3 * (1 + 1e-7), STRESS, a_min=A_MIN, gap=1e-4, max_seconds=30, **kw)
    assert b.status == "gap reached"
    assert b.lower <= best and r.f * 1e3 <= best < 1.1 * r.f * 1e3


def test_bound_does_not_cut_off_known_designs():
    """With a loose upper bound the proven value must stay below every feasible design we know."""
    t = ten_bar()
    b = truss_lower_bound(t, 3000.0, STRESS, DISPLACEMENT, A_MIN, gap=0.2399)
    assert b.lower <= 2295.5647
    b = truss_lower_bound(t, 3000.0, STRESS, DISPLACEMENT, A_MIN, gap=1e-3, max_seconds=5, tube_ratio=10.0)
    assert b.lower <= 2303.8256


def test_tampered_certificates():
    t = ten_bar()
    c = truss_lower_bound(t, 2295.5647, STRESS, DISPLACEMENT, A_MIN, gap=0.01).certificate
    good = verify_bound(t, c)
    leaves = [i for i, v in enumerate(c["tree"]) if v.get("lam")]
    rng = np.random.default_rng(0)
    for i in rng.choice(leaves, 10):                      # wrong multipliers may weaken the bound, never lift it
        bad = copy.deepcopy(c)
        bad["tree"][i]["lam"] = (np.array(bad["tree"][i]["lam"]) * rng.uniform(0, 3)).tolist()
        assert verify_bound(t, bad) <= 2295.5647
    bad = copy.deepcopy(c)
    bad["tree"][leaves[0]]["lam"][0] = -1.0
    with pytest.raises(ValueError):
        verify_bound(t, bad)
    bad = copy.deepcopy(c)                                # a leaf dropped: both children point to one node
    node = next(v for v in bad["tree"] if "children" in v)
    node["children"][1] = node["children"][0]
    with pytest.raises(ValueError):
        verify_bound(t, bad)
    lighter = Truss(t.nodes, t.bars, 0.9 * t.loads, t.supports, t.E, t.density)
    try:                                                  # a certificate for another load is refused or proves less
        assert verify_bound(lighter, c) < good
    except ValueError:
        pass


def test_tube_factor():
    r, th = 0.05, 0.005
    area, inertia = 2 * np.pi * r * th, np.pi * r**3 * th
    assert inertia == pytest.approx(tube_factor(10) * area**2)
