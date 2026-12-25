"""Independent flight simulator. Shares no code with `models.drone`: forces and power are written out again,
and the motion is integrated with an adaptive Runge-Kutta method instead of the optimizer's grid rule."""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp


def air_power(q, air_velocity, horizontal_thrust):
    """Electric power from momentum theory. `horizontal_thrust` per mass; q supplies the numbers only."""
    V = math.hypot(*air_velocity)
    lift, side = q.mass * q.gravity, q.mass * math.hypot(*horizontal_thrust)
    T = math.hypot(lift, side)
    area = q.rotors * math.pi * q.rotor_radius**2
    # Glauert: v_i = T / (2 rho A sqrt(V^2 + v_i^2)), solved by Newton
    vi = math.sqrt(T / (2 * q.air * area))
    for _ in range(50):
        root = math.sqrt(V * V + vi * vi)
        g = vi * root - T / (2 * q.air * area)
        step = g / (root + vi * vi / root)
        vi -= step
        if abs(step) < 1e-13:
            break
    push = q.mass * (air_velocity[0] * horizontal_thrust[0] + air_velocity[1] * horizontal_thrust[1])
    if push < 0:
        push *= q.recovery
    return (q.induced_factor * T * vi + q.profile * (1 + 3 * (V / q.tip_speed) ** 2) + push) / q.efficiency + q.electronics


def fly(q, start, times, controls, wind=(0.0, 0.0), velocity=(0.0, 0.0), zones=()):
    """Fly given controls (linear between grid times). Returns the end state, energy and clearance."""
    times, U = np.asarray(times, float), np.asarray(controls, float)

    def rate(t, s):
        u = (np.interp(t, times, U[:, 0]), np.interp(t, times, U[:, 1]))
        a = (s[2] - wind[0], s[3] - wind[1])
        k = 0.5 * q.air * q.drag_area * math.hypot(*a) / q.mass
        return [s[2], s[3], u[0] - k * a[0], u[1] - k * a[1], air_power(q, a, u)]
    y0, out = [*start, *velocity, 0.0], []
    for a, b in zip(times[:-1], times[1:]):                    # restart at the kinks of the control
        r = solve_ivp(rate, (a, b), y0, rtol=1e-9, atol=1e-9, t_eval=np.linspace(a, b, 9))
        out.append(r.y.T)
        y0 = r.y[:, -1]
    path = np.vstack(out)
    clear = min((float(np.min(np.hypot(path[:, 0] - x, path[:, 1] - y))) - R for x, y, R in zones), default=float("inf"))
    return dict(end=y0[:2], end_speed=math.hypot(y0[2], y0[3]), energy=float(y0[4]), clearance=clear, path=path,
                top_speed=float(np.hypot(path[:, 2], path[:, 3]).max()), thrust=float(np.hypot(U[:, 0], U[:, 1]).max()))
