"""Independent re-analysis of a layered pipe insulation by finite volumes. No import from `models`.

Unknowns are cell temperatures. Conductivities come from the table by interpolation of a callable,
fluxes between neighbours from the harmonic resistance of two half cells, and the surface from its own
implementation of the convection law with tabulated air properties. Solved by damped fixed-point sweeps.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq

# dry air at 1 atm: K, W/mK, m2/s, Prandtl (standard textbook table)
AIR = np.array([[250, 22.3e-3, 11.44e-6, 0.720], [300, 26.3e-3, 15.89e-6, 0.707], [350, 30.0e-3, 20.92e-6, 0.700], [400, 33.8e-3, 26.41e-6, 0.690]])


def surface_coefficient(Ts, Ta, diameter, emissivity):
    """Natural convection from a horizontal cylinder (Churchill and Chu) plus radiation, W/m2K."""
    Tf = 273.15 + 0.5 * (Ts + Ta)
    k, nu, pr = (np.interp(Tf, AIR[:, 0], AIR[:, i]) for i in (1, 2, 3))
    grashof = 9.80665 * abs(Ts - Ta) * diameter**3 / (Tf * nu**2)
    f = (1 + (0.559 / pr) ** 0.5625) ** (-16 / 9)
    nusselt = (0.60 + 0.387 * (grashof * pr * f) ** (1 / 6)) ** 2
    a, b = Ts + 273.15, Ta + 273.15
    return nusselt * k / diameter + emissivity * 5.670374419e-8 * (a + b) * (a * a + b * b)


def pipe_by_volumes(radius, layers, hot, air, h=None, emissivity=0.9, cells=400):
    """`layers`: list of (thickness in m, conductivity as a function of Celsius). Returns interface
    temperatures, surface temperature, heat in and heat out per metre."""
    edges, k_of, start = [radius], [], radius
    for t, k in layers:
        if t <= 0:
            continue
        edges += list(start + t * (np.arange(1, cells + 1) / cells))
        k_of += [k] * cells
        start += t
    r = np.array(edges)
    mid = np.sqrt(r[:-1] * r[1:])                          # logarithmic middle: exact for constant k
    n, two = len(mid), 2 * np.pi
    T = np.linspace(hot, air, n + 2)[1:-1]
    Ts = air + 10.0
    for sweep in range(500):
        k = np.array([f(v) for f, v in zip(k_of, T)])
        inner, outer = np.log(mid / r[:-1]) / (two * k), np.log(r[1:] / mid) / (two * k)
        link = np.r_[inner[0], outer[:-1] + inner[1:]]    # resistance from the left neighbour
        hs = h if h is not None else surface_coefficient(Ts, air, 2 * r[-1], emissivity)
        last = outer[-1] + 1 / (two * r[-1] * hs)
        g = np.r_[1 / link, 1 / last]
        A = np.zeros((3, n))
        A[1] = g[:-1] + g[1:]
        A[0, 1:], A[2, :-1] = -g[1:-1], -g[1:-1]
        b = np.zeros(n)
        b[0], b[-1] = g[0] * hot, g[-1] * air
        new = solve_banded((1, 1), A, b)
        q_out = g[-1] * (new[-1] - air)
        Ts_new = air + q_out / (two * r[-1] * hs)
        change = max(np.abs(new - T).max(), abs(Ts_new - Ts))
        T, Ts = new, Ts_new
        if change < 1e-11 * hot:
            break
    q_in = g[0] * (hot - T[0])
    faces, pos = [], 0
    for t, _ in layers[:-1]:
        if t > 0:
            pos += cells
        if 0 < pos < n:                                    # flux through the half cell gives the face value
            faces.append(float(T[pos - 1] - q_in * outer[pos - 1]))
    # the surface loss, evaluated afresh from the surface temperature
    hs = h if h is not None else surface_coefficient(Ts, air, 2 * r[-1], emissivity)
    return dict(interfaces=faces, surface=float(Ts), heat_in=float(q_in), heat_out=float(two * r[-1] * hs * (Ts - air)), sweeps=sweep + 1)


def by_shooting(radius, layers, hot, air, h):
    """Second check for a fixed surface coefficient: integrate dT/dr from the surface inwards."""
    from scipy.integrate import solve_ivp
    R = radius + sum(t for t, _ in layers)

    def pipe_side(Ts):
        q, T, r = 2 * np.pi * R * h * (Ts - air), Ts, R
        for t, k in reversed(layers):
            T = solve_ivp(lambda r, y: [-q / (2 * np.pi * r * k(y[0]))], (r, r - t), [T], rtol=1e-11, atol=1e-11).y[0, -1]
            r -= t
        return T
    Ts = brentq(lambda s: pipe_side(s) - hot, air + 1e-9, air + 60, xtol=1e-12)
    return 2 * np.pi * R * h * (Ts - air)
