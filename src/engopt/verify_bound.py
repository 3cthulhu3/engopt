"""Checks the certificate of a branch-and-bound lower bound. No solver, no import from `global_truss`
or `models`: everything is rebuilt from the truss data and closed-form minimization.

What is checked:
1. q = q0 + N r reproduces every force state in equilibrium with the load.
2. The root box contains the redundant forces of every design not heavier than `upper`.
3. The leaves of the tree cover the root box, because each split only cuts a box in two.
4. On each leaf, weak duality: for the stored multipliers y >= 0 the Lagrangian of a relaxation is
   minimized in closed form over simple bounds. The result bounds the mass from below, however bad y is.
Floating point is used, so the bound is subject to rounding (about 1e-9 relative), not a formal proof.
"""

from __future__ import annotations

import numpy as np


def verify_bound(truss, cert) -> float:
    """The proven lower bound in kg. Raises ValueError if the certificate has a hole."""
    X = np.asarray(truss.nodes, float)
    F = np.asarray(truss.loads, float).reshape(-1, *X.shape)
    if len(F) != 1:
        raise ValueError("one load case only")
    upper, sig, amin, disp, tube = (cert[k] for k in ("upper", "stress", "a_min", "displacement", "tube_ratio"))
    if not amin > 0:
        raise ValueError("a positive minimum area is needed")
    keep = np.array([n not in set(truss.supports) for n in range(len(X))])
    bars = [tuple(b) for b in np.asarray(truss.bars, int)]
    m, dim = len(bars), X.shape[1]
    L = np.array([np.linalg.norm(X[j] - X[i]) for i, j in bars])
    H = np.zeros((len(X), dim, m))
    for e, (i, j) in enumerate(bars):
        H[i, :, e], H[j, :, e] = (X[i] - X[j]) / L[e], (X[j] - X[i]) / L[e]
    B, f = H[keep].reshape(-1, m), F[0][keep].ravel()
    dof, red = len(f), list(cert["redundant"])
    rest = [e for e in range(m) if e not in red]
    if len(set(red)) != m - dof or np.linalg.cond(B[:, rest]) > 1e8:
        raise ValueError("the chosen bars do not determine the others")
    q0, N = np.zeros(m), np.zeros((m, len(red)))
    q0[rest] = np.linalg.solve(B[:, rest], f)
    N[rest] = -np.linalg.solve(B[:, rest], B[:, red])
    N[red] = np.eye(len(red))
    if max(np.abs(B @ q0 - f).max() / np.abs(f).max(), np.abs(B @ N).max()) > 1e-9:
        raise ValueError("forces out of equilibrium")

    w = truss.density * L                               # kg per m^2 of area
    a_hi = amin + (upper - amin * w.sum()) / w
    s_lo = 1 / a_hi
    k = L / truss.E
    # |u| from the elongations: u = pinv(B') v with |v| <= k sig
    u_hi = np.abs(np.linalg.pinv(B.T)) @ (k * sig)
    if disp:
        u_hi = np.minimum(u_hi, disp)
    euler = None if tube is None else np.pi**2 * truss.E * tube / (4 * np.pi) / L**2
    nr = len(red)
    # the solver's units: only used to read the stored multipliers
    A0, Q = 1e-2, np.abs(f).max()

    def leaf(box, lam):
        """min over (r, u, s) in simple bounds of  sum w/s + sum_i y_i (row_i - rhs_i)."""
        if lam is None:
            raise ValueError("leaf without multipliers")
        y = np.asarray(lam, float)
        if np.any(y < 0) or not np.all(np.isfinite(y)):
            raise ValueError("negative multiplier")
        ql, qu = q0.copy(), q0.copy()
        for c in range(nr):                             # interval arithmetic
            ends = N[:, [c]] * box[c]
            ql += ends.min(axis=1)
            qu += ends.max(axis=1)
        small = np.maximum(np.maximum(ql, -qu), 0)
        with np.errstate(divide="ignore"):
            s_hi = np.minimum(1 / amin, sig / small)
        if np.any(s_hi < s_lo):
            return np.inf
        cr, cu, cs, const = np.zeros(nr), np.zeros(dof), np.zeros(m), 0.0
        blocks = y[: 6 * m].reshape(6, m) * A0 / Q      # a row in force/area carries this unit
        # (q - ql)(s - s_lo) >= 0, (qu - q)(s_hi - s) >= 0, (qu - q)(s - s_lo) >= 0, (q - ql)(s_hi - s) >= 0
        for yb, qe, se, sign in ((blocks[0], ql, s_lo, 1), (blocks[1], qu, s_hi, 1), (blocks[2], qu, s_lo, -1), (blocks[3], ql, s_hi, -1)):
            # sign (qe s + se q - qe se - z) <= 0  with  z = q s = v / k
            cr += sign * (yb * se) @ N
            cs += sign * yb * qe
            cu -= sign * B @ (yb / k)
            const += sign * (yb * (se * q0 - qe * se)).sum()
        cu += B @ ((blocks[4] - blocks[5]) / k)         # |z| <= sig
        const -= sig * (blocks[4] + blocks[5]).sum()
        used = 6 * m
        if euler is not None:
            q_free = -euler / s_hi**2                   # above this force the buckling limit is not felt
            for e in range(m):
                if ql[e] < q_free[e] * (1 + 1e-12):
                    end = min(qu[e], q_free[e])
                    top = np.sqrt(euler[e] / -ql[e])
                    if end <= ql[e] * (1 - 1e-12):
                        slope, c = 0.0, np.sqrt(euler[e] / -min(qu[e], -1e-300)) if qu[e] < 0 else s_hi[e]
                    else:
                        slope = (np.sqrt(euler[e] / -end) - top) / (end - ql[e])
                        c = top - slope * ql[e]
                    yb = y[used] * A0                   # row in 1/area
                    used += 1
                    cs[e] += yb                         # s - slope q - c <= 0
                    cr -= yb * slope * N[e]
                    const -= yb * (c + slope * q0[e])
        if used != y.size:
            raise ValueError("wrong number of multipliers")
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(cs > 0, np.sqrt(w / cs), np.inf)
        s = np.clip(s, s_lo, s_hi)
        return float(const + np.minimum(cr * box[:, 0], cr * box[:, 1]).sum() - np.abs(cu) @ u_hi + (w / s + cs * s).sum())

    tree, lowest, seen = cert["tree"], np.inf, set()
    big = sig * a_hi[red]
    stack = [(0, np.stack([-big, big], axis=1))]
    while stack:
        i, box = stack.pop()
        if i in seen:
            raise ValueError("a node is used twice")
        seen.add(i)
        node = tree[i]
        if "children" in node:
            (j, at), (left, right) = node["split"], node["children"]
            at *= Q
            if not box[j, 0] <= at <= box[j, 1]:
                raise ValueError("split outside the box")
            a, b = box.copy(), box.copy()
            a[j, 1], b[j, 0] = at, at
            stack += [(left, a), (right, b)]
        elif node["lam"] is None and _empty(box, q0, N, sig, amin, s_lo):
            continue
        else:
            lowest = min(lowest, leaf(box, node["lam"]))
    return float(min(lowest, upper))


def _empty(box, q0, N, sig, amin, s_lo):
    """Does some bar need more area than any design below the upper bound has?"""
    ends = N[:, :, None] * box[None]
    ql, qu = q0 + ends.min(axis=2).sum(axis=1), q0 + ends.max(axis=2).sum(axis=1)
    small = np.maximum(np.maximum(ql, -qu), 0)
    with np.errstate(divide="ignore"):
        return bool(np.any(np.minimum(1 / amin, sig / small) < s_lo))
