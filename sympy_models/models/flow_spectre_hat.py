"""The Spectre -> Hat flow with the bit at the 14th vertex, from the definition of the companion repository, recomputed.

Definition (spectre_hat_collinearity_flow_model.py and SPECTRE_HAT_FLOW.md of github.com/brentharts/spectre-monotile-py):
with tau in [0, 1],

    a = 1,   b(tau) = 1 + (sqrt 3 - 1) tau,   omega(tau) = omega_0 (1 - tau),   h(tau) = a tan(omega(tau) / 2),

and the flat vertex P_8 (between the two collinear edges of Tile(a, b)) is pushed perpendicular to the chord P_7 -> P_9 by
s h, s = +1 outward and s = -1 inward (the bit of spectre_hat_time_model.py). The curved edges of the repository's tile are
not modelled: this is the straight-edged polygon, built on tile_vertices of models/gauging_monotile.py. No code is copied.

Checked:
  * the two moved edges have length a / cos(omega/2); the turn at P_8 is -s omega and its two neighbours change by
    +s omega/2 each, so the total turn stays one full turn; the cross product of the two edges is -2 s a h;
  * the area is A(a, b) + s a h, so the two values of the bit differ by 2 a h, which falls to zero at the Hat, where
    both outlines are Tile(1, sqrt 3) of area 8 sqrt 3;
  * for omega_0 = 30 and 120 degrees both outlines are simple polygons for every tau on a grid; for 160 degrees the inward
    one self-intersects for tau <= 0.145 (the repository reports 0.13 for its curved outline, a different curve).

Reading beside Carcassi's derivation: the flow sends two distinguishable states (s = +-1) to one at tau = 1. A map that
merges states is not reversible, and the count of states it can carry falls from 2 to 1, an entropy of ln 2 to 0; so the
flow is not an evolution in the sense of the derivation, which is the repository's own statement that the arrow is
imposed and not derived.
"""
import math

import numpy as np
import sympy as sp

from eqlib import Equation, check, register
from models import gauging_monotile as gm

NAME = "flow_spectre_hat"
ENTRY = "spectre-chair44"
SRC = "derived: the flow defined in brentharts/spectre-monotile-py (SPECTRE_HAT_FLOW.md), recomputed on the straight-edged tile"


def _eq(key, title, latex, notes, cites=("spectre-monotile-py", "hr-gauging-monotile")):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind="derived", source=SRC,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def signed_area(P):
    P = np.asarray(P, dtype=float)
    Q = np.roll(P, -1, axis=0)
    return float(np.sum(P[:, 0] * Q[:, 1] - Q[:, 0] * P[:, 1]) / 2)


def is_simple(P):
    """No two non-adjacent edges of the closed polygon cross."""
    n = len(P)
    ccw = lambda A, B, C: (C[1] - A[1]) * (B[0] - A[0]) - (B[1] - A[1]) * (C[0] - A[0])
    for i in range(n):
        for j in range(i + 2, n):
            if (j + 1) % n == i:
                continue
            A, B, C, D = P[i], P[(i + 1) % n], P[j], P[(j + 1) % n]
            if ccw(A, B, C) * ccw(A, B, D) < -1e-12 and ccw(C, D, A) * ccw(C, D, B) < -1e-12:
                return False
    return True


def flat_index(steps):
    k = [i for i in range(14) if steps[i] == steps[(i + 1) % 14]]
    assert len(k) == 1
    return k[0] + 1


def outline(tau, s, omega0_deg, a=1.0):
    """The 14 vertices of the flow polygon, and h(tau)."""
    b = a * (1 + (math.sqrt(3) - 1) * tau)
    pts, steps = gm.tile_vertices(sp.Float(a), sp.Float(b))
    P = np.array([[float(x), float(y)] for x, y in pts[:-1]])
    k = flat_index([(float(x), float(y)) for x, y in steps])
    h = a * math.tan(math.radians(omega0_deg) * (1 - tau) / 2)
    Q = P.copy()
    Q[k, 0] += 1e-6
    out = 1.0 if abs(signed_area(Q)) > abs(signed_area(P)) else -1.0
    P[k, 0] += s * out * h
    return P, h, k


def turns(P):
    n = len(P)
    ang = [math.atan2(P[(i + 1) % n][1] - P[i][1], P[(i + 1) % n][0] - P[i][0]) for i in range(n)]
    return [((ang[i] - ang[i - 1] + math.pi) % (2 * math.pi)) - math.pi for i in range(n)]       # turn at vertex i


def build_and_verify():
    a, b, h, w = sp.symbols("a b h omega", positive=True)
    s = sp.Symbol("s")
    pts, steps = gm.tile_vertices(a, b)
    k = flat_index(steps)
    assert steps[k - 1][0] == 0 and steps[k][0] == 0                         # the two collinear edges run along the y axis
    shoelace = lambda P: sp.Rational(1, 2) * sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))
    base = pts[:-1]
    A0 = sp.expand(-shoelace(base))
    moved = lambda d: [(x + d, y) if i == k else (x, y) for i, (x, y) in enumerate(base)]
    out = sp.sign(sp.expand(-shoelace(moved(1)) - A0).subs({a: 1, b: 1}))    # the x direction that adds area
    P = moved(s * out * h)
    e7 = (P[k][0] - P[k - 1][0], P[k][1] - P[k - 1][1])
    e8 = (P[k + 1][0] - P[k][0], P[k + 1][1] - P[k][1])
    cross = sp.expand(e7[0] * e8[1] - e7[1] * e8[0])
    area = sp.expand(-shoelace(P))
    hw = a * sp.tan(w / 2)
    e = _eq("fsh_flow", "The Spectre to Hat flow: the opened 14th vertex, its turn, and the area of the two outlines",
            r"h=a\tan\tfrac\omega2:\ \ |e_7|=|e_8|=\frac{a}{\cos(\omega/2)},\quad e_7\times e_8=-2sah,\quad "
            r"\text{turn at }P_8=-s\,\omega;%%BR%%A_s(\tau)=2\sqrt3a^2+3ab+\sqrt3b^2+s\,a\,h(\tau),\qquad A_+-A_-=2ah\ \to\ 0\ \ (\tau\to1)",
            "The flow of the companion repository changes b from 1 to sqrt 3 and closes the 14th vertex, whose turn omega falls "
            "linearly to zero. Pushing that vertex by h perpendicular to the fixed chord makes the two edges at it of length "
            "a / cos(omega/2) and turns the outline there by omega, outward or inward with the sign of the bit s; the two neighbours "
            "take up half each, so the total turn is unchanged. The area is that of Tile(a, b) plus s a h. The two values of the bit "
            "differ in area by 2 a h, and at the Hat, where h = 0, the two outlines are the same polygon of area 8 sqrt 3. Two "
            "states are sent to one: the flow is not reversible at its end, and the entropy of the bit that an observer of the "
            "outline can read falls from ln 2 to 0. In the terms of the derivation it is not a deterministic and reversible "
            "evolution, which agrees with the repository's statement that its arrow is imposed by a rule and not derived.",
            cites=("spectre-monotile-py", "hr-gauging-monotile", "carcassi-derivation"))
    check(NAME, "the two moved edges have squared length a^2 + h^2, which is (a / cos(omega/2))^2 for h = a tan(omega/2)",
          sp.expand(e7[0] ** 2 + e7[1] ** 2 - a**2 - h**2 * s**2) == 0 and sp.expand(e8[0] ** 2 + e8[1] ** 2 - a**2 - h**2 * s**2) == 0
          and sp.simplify(a**2 + hw**2 - (a / sp.cos(w / 2)) ** 2) == 0, eq=e)
    check(NAME, "the cross product of the two edges is -2 s a h", sp.expand(cross + 2 * s * a * h) == 0, eq=e)
    check(NAME, "the area is 2 sqrt3 a^2 + 3 a b + sqrt3 b^2 + s a h", sp.expand(area - (2 * sp.sqrt(3) * a**2 + 3 * a * b + sp.sqrt(3) * b**2 + s * a * h)) == 0, eq=e)
    check(NAME, "at tau = 1 (b = sqrt 3 a, h = 0) both outlines have area 8 sqrt 3 a^2",
          sp.expand(area.subs({b: sp.sqrt(3) * a, h: 0}) - 8 * sp.sqrt(3) * a**2) == 0, eq=e)
    ok_turn = True
    for w0 in (30.0, 75.0, 120.0):
        for tau in (0.0, 0.3, 0.8):
            ww = math.radians(w0) * (1 - tau)
            base_t = turns(outline(tau, +1, 0.0)[0])
            for sg in (+1, -1):
                Pn, _, kk = outline(tau, sg, w0)
                t_ = turns(Pn)
                ok_turn &= abs(t_[kk] + sg * ww) < 1e-9 and abs(t_[kk - 1] - base_t[kk - 1] - sg * ww / 2) < 1e-9
                ok_turn &= abs(t_[kk + 1] - base_t[kk + 1] - sg * ww / 2) < 1e-9 and abs(sum(t_) + 2 * math.pi) < 1e-9
    check(NAME, "numerically at omega_0 = 30, 75, 120 degrees and tau = 0, 0.3, 0.8: the turn at P_8 is -s omega, its neighbours change by +s omega/2, "
                "and the total turn is -2 pi", ok_turn, eq=e)
    Pp, Pm = outline(1.0, +1, 120.0)[0], outline(1.0, -1, 120.0)[0]
    check(NAME, "at tau = 1 the outlines of s = +1 and s = -1 are the same polygon", np.allclose(Pp, Pm, atol=1e-12), eq=e)

    grid = np.linspace(0, 1, 201)
    bad = {(w0, sg): [float(t) for t in grid if not is_simple(outline(t, sg, w0)[0])] for w0 in (30.0, 120.0, 160.0) for sg in (+1, -1)}
    e2 = _eq("fsh_valid", "When the inward value of the bit is not a valid outline",
             r"\omega_0=30^\circ,\,120^\circ:\ \text{both outlines simple for all }\tau;\qquad "
             r"\omega_0=160^\circ:\ s=-1\ \text{self-intersects for}\ \tau\le0.145",
             "For a large opening angle the inward value pushes the vertex through the opposite side of the tile, and the outline "
             "crosses itself; the bit is then forced to +1 near the Spectre end. On a grid of 201 values of tau this happens for "
             "the straight-edged polygon at omega_0 = 160 degrees up to tau = 0.145 and never at 30 or 120 degrees. The "
             "repository reports 0.13 for its outline with curved edges, which is a different curve; the two numbers are not "
             "expected to agree and are not compared further.")
    check(NAME, "omega_0 = 30 and 120 degrees: both outlines are simple at 201 values of tau",
          all(not bad[(w0, sg)] for w0 in (30.0, 120.0) for sg in (+1, -1)), eq=e2)
    check(NAME, "omega_0 = 160 degrees: s = +1 is always simple; s = -1 self-intersects exactly for tau <= 0.145 on the grid",
          not bad[(160.0, +1)] and bad[(160.0, -1)] == [float(t) for t in grid if t <= 0.145 + 1e-9], eq=e2)
