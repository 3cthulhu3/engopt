"""Step-length rules (theory module T5). phi(a) = f(x + a p), dphi its derivative."""

from __future__ import annotations

import numpy as np

F_NOISE = 1e-14   # assumed rounding noise of f relative to max(1, |f|); scale f to order 1


class LineSearchFailed(Exception):
    pass


def backtracking(phi, phi0, dphi0, a0=1.0, c1=1e-4, shrink=0.5, a_min=1e-20):
    """Armijo rule: first a in a0, a0*shrink, ... with phi(a) <= phi0 + c1 a dphi0."""
    a, noise = a0, F_NOISE * max(1.0, abs(phi0))
    while a > a_min:
        v = phi(a)
        if np.isfinite(v) and v <= phi0 + c1 * a * dphi0 + (noise if -a * dphi0 < 10 * noise else 0):
            return a, v
        a *= shrink
    raise LineSearchFailed("no step satisfies the Armijo condition")


def strong_wolfe(phi, dphi, phi0, dphi0, a0=1.0, c1=1e-4, c2=0.9, a_max=1e10, max_eval=60):
    """Bracketing then zooming (Nocedal and Wright, algorithms 3.5 and 3.6).

    Returns (a, phi(a)) with sufficient decrease and |dphi(a)| <= c2 |dphi0|.
    Near a minimum the decrease in f drops below rounding noise and Armijo cannot be tested.
    There the derivative form of the condition is used, dphi(a) <= (2 c1 - 1) dphi0, which is
    equivalent for a quadratic (Hager and Zhang's approximate Wolfe condition).
    """
    args = (phi, dphi, phi0, dphi0, a0, c1, c2, a_max, max_eval)
    try:
        return _strong_wolfe(*args, slope_only=False)
    except _BlindSearchFailed:
        # A step can pass the Armijo test by a lucky last bit, although it lies far beyond the minimum.
        # The bracket then excludes the minimum. Search again and trust only the slope.
        return _strong_wolfe(*args, slope_only=True)


class _BlindSearchFailed(LineSearchFailed):
    """The search failed where every change of f is below its rounding noise."""


def _strong_wolfe(phi, dphi, phi0, dphi0, a0, c1, c2, a_max, max_eval, slope_only):
    if not dphi0 < 0:
        raise LineSearchFailed("not a descent direction")
    noise = F_NOISE * max(1.0, abs(phi0))
    n = 0

    def failed(message, a):
        return (_BlindSearchFailed if -a * dphi0 < noise and not slope_only else LineSearchFailed)(message)

    def ev(a):
        nonlocal n
        n += 1
        if n > max_eval:
            raise failed("too many trial steps", a)
        v = phi(a)
        return (v, dphi(a)) if np.isfinite(v) else (np.inf, np.nan)

    def decrease(a, v, d):
        return (v <= phi0 + c1 * a * dphi0 and not slope_only) or (v <= phi0 + noise and d <= (2 * c1 - 1) * dphi0)

    def zoom(lo, hi):
        while True:
            (al, vl, dl), (ah, vh, dh) = lo, hi
            w = ah - al
            a = al + 0.5 * w
            if np.isfinite(vh) and np.isfinite(dh):          # cubic through both ends
                t1 = dl + dh - 3 * (vl - vh) / (al - ah)
                rad = t1 * t1 - dl * dh
                if rad >= 0:
                    t2 = np.sign(w) * np.sqrt(rad)
                    den = dh - dl + 2 * t2
                    if den != 0:
                        a = ah - w * (dh + t2 - t1) / den
            if not (min(al, ah) + 0.1 * abs(w) <= a <= max(al, ah) - 0.1 * abs(w)):
                a = al + 0.5 * w                              # safeguard: stay inside
            if abs(w) <= 1e-16 * max(1.0, abs(al)):
                raise failed("bracket shrank to rounding level", max(al, ah))
            v, d = ev(a)
            if not decrease(a, v, d) or v > vl + noise:
                hi = (a, v, d)
            else:
                if abs(d) <= -c2 * dphi0:
                    return a, v
                if d * w >= 0:
                    hi = lo
                lo = (a, v, d)

    prev, a = (0.0, phi0, dphi0), a0
    while True:
        v, d = ev(a)
        cur = (a, v, d)
        if not decrease(a, v, d) or (prev[0] > 0 and v > prev[1] + noise):
            return zoom(prev, cur)
        if abs(d) <= -c2 * dphi0:
            return a, v
        if d >= 0:
            return zoom(cur, prev)
        if a >= a_max:
            raise LineSearchFailed("no upper bracket: f seems unbounded below along p")
        prev, a = cur, min(3 * a, a_max)


def exact(dphi, a0=1.0, rtol=1e-10, a_max=1e10):
    """First stationary point of phi along the ray, by bracketing and safeguarded secant."""
    lo, hi = 0.0, a0
    dlo, dhi = dphi(0.0), dphi(a0)
    if not dlo < 0:
        raise LineSearchFailed("not a descent direction")
    while dhi < 0:
        lo, dlo, hi = hi, dhi, 2 * hi
        if hi > a_max:
            raise LineSearchFailed("no stationary point along p")
        dhi = dphi(hi)
    side = 0
    for _ in range(200):
        if not np.isfinite(dhi):
            a = 0.5 * (lo + hi)
        else:
            a = hi - dhi * (hi - lo) / (dhi - dlo)     # Illinois variant of regula falsi
        d = dphi(a)
        if d == 0 or hi - lo <= rtol * hi:
            return a
        if d < 0:
            lo, dlo = a, d
            if side == -1 and np.isfinite(dhi):
                dhi *= 0.5
            side = -1
        else:
            hi, dhi = a, d
            if side == 1:
                dlo *= 0.5
            side = 1
    return 0.5 * (lo + hi)
