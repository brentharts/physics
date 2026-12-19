"""The elementary mathematics under T. Palmer's Rational Quantum Mechanics: Niven's theorem, a finite sphere of states, bit strings.

Source: T. Palmer, "Solving the Mysteries of Quantum Mechanics: Why Nature Abhors a Continuum", arXiv:2602.16382 (v1,
February 2026, not peer reviewed). It was read through an automated summary of the full text in which several equations
were garbled; the definitions used here are the ones the summary gave in words: states of a qubit are the points of the
sphere with cos^2(theta/2) = m/L and phi/2pi = n/L, 0 <= m, n <= L; a state is a class of strings of L signs whose fraction
of +1 is cos^2(theta/2); i acts on two signs by (a1, a2) -> (-a2, a1); there are quaternion operators on four signs.

Checked here, as mathematics:
  * Niven's theorem. For phi = 2 pi p/q in lowest terms cos phi is rational only for q in {1, 2, 3, 4, 6}, eight angles in a
    turn. By enumeration for q <= 400 (the degree of 2 cos(2 pi/q) is totient(q)/2 for q >= 3, checked against sympy's
    minimal polynomial for q <= 30), and by the argument: 2 cos(n x) is a monic integer polynomial in 2 cos x, so a rational
    value of 2 cos is an integer, one of -2, -1, 0, 1, 2.
  * The count. The sphere at level L has L (L - 1) + 2 points, 14 at L = 4 as the paper says, and the grid is uniform in
    (phi, cos theta), the canonical coordinates of the sphere: each of its L^2 cells has the same area 4 pi/L^2.
  * Bit strings. A string of L signs with m plus signs has mean cos theta and variance sin^2 theta. The operator i is a
    signed permutation with i^2 = -1 that preserves the symplectic form, the complex structure of the derivation. On four
    signs there are signed permutations I, J, K with I^2 = J^2 = K^2 = -1 and IJ = K; the three used here are our choice of
    operators with the relations the paper states, not a transcription of its Eqs. 49-50.
  * The inequality |sin t'| |sin t''| >= |cos t|, read as a statement about the angles from a unit vector to three
    orthogonal axes, where it is the uncertainty relation of a qubit; that reading of the paper's Eq. 25 is ours.

Not checked: the "impossible triangle" corollary, the argument about Bell's inequality (which the summary flags as resting
on a rationality assumption on exact settings and a failure of measurement independence), the step from the inequality to
position and momentum, the value of L, and any physical claim.
"""
import itertools
import math
from fractions import Fraction as Fr

import sympy as sp

from eqlib import Equation, check, register
from models import gauging_monotile as gm

NAME = "rational_states"
ENTRY = "carcassi"
SRC = "derived: elementary facts under T. Palmer, arXiv:2602.16382 (read through an automated summary)"


def _eq(key, title, latex, notes, cites=("palmer-raqm",)):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind="derived", source=SRC,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def niven_denominators(qmax):
    """The q <= qmax for which cos(2 pi p/q), gcd(p, q) = 1, is rational: degree totient(q)/2 <= 1 (q >= 3), and q = 1, 2."""
    return [q for q in range(1, qmax + 1) if q <= 2 or sp.totient(q) // 2 == 1]


def niven_angles():
    """The fractions p/q of a turn in [0, 1) at which the cosine is rational."""
    return sorted({Fr(p, q) for q in (1, 2, 3, 4, 6) for p in range(q) if math.gcd(p, q) == 1})


def sphere_points(L):
    """Distinct points (z, phi/2pi) with cos^2(theta/2) = m/L, phi/2pi = n/L; the poles are single points."""
    pts = set()
    for m in range(L + 1):
        z = Fr(2 * m, L) - 1
        for n in range(L + 1):
            pts.add((z, Fr(0)) if m in (0, L) else (z, Fr(n % L, L)))
    return sorted(pts)


I2 = sp.Matrix([[0, -1], [1, 0]])                                            # (a1, a2) -> (-a2, a1)
QI = sp.Matrix([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]])
QJ = sp.Matrix([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]])
QK = QI * QJ


def build_and_verify():
    _niven()
    _count()
    _strings()
    _inequality()


def _niven():
    x = sp.Symbol("x")
    P = [sp.Integer(2), x]                                       # P_n(2 cos t) = 2 cos(n t): P_{n+1} = x P_n - P_{n-1}
    for _ in range(2, 13):
        P.append(sp.expand(x * P[-1] - P[-2]))
    qs = niven_denominators(400)
    angles = niven_angles()
    e = _eq("rqs_niven", "Niven's theorem: a rational angle has a rational cosine at eight places in a turn",
            r"\frac{\phi}{2\pi}=\frac pq,\ \cos\phi\in\mathbb Q\iff q\in\{1,2,3,4,6\}:\quad "
            r"\phi\in\{0,\tfrac\pi3,\tfrac\pi2,\tfrac{2\pi}3,\pi,\tfrac{4\pi}3,\tfrac{3\pi}2,\tfrac{5\pi}3\};"
            r"%%BR%%2\cos n\theta=P_n(2\cos\theta),\ \ P_{n+1}=xP_n-P_{n-1}\ \text{monic, integer}",
            "The number 2 cos(n t) is a monic polynomial with integer coefficients in 2 cos t. If t is a rational part of a "
            "turn, some multiple of it is a full turn, so 2 cos t is a root of a monic integer polynomial; a rational root of "
            "such a polynomial is an integer, and 2 cos t lies between -2 and 2. So the cosine is 0, +-1/2 or +-1. Equivalently, "
            "the degree of 2 cos(2 pi/q) is half the totient of q, which is 1 only for q = 3, 4, 6. Palmer's theory rests on this "
            "theorem: on his discrete sphere a rational angle and a rational cosine exclude each other except at these places. "
            "The same eight directions are eight of the twelve edge directions of the Spectre, whose angles are multiples of "
            "30 degrees; the other four have cosine +-sqrt(3)/2, and sqrt 3 = 2 cos 30 is the Hat's edge ratio. "
            "That coincidence is a remark about the number 12 and is not in the paper.",
            cites=("palmer-raqm", "spectre-monotile-py"))
    check(NAME, "P_n is monic with integer coefficients for n = 1 ... 12, and P_n(2 cos t) = 2 cos(n t) (n = 5, 12)",
          all(sp.Poly(p, x).LC() == 1 and all(c.is_integer for c in sp.Poly(p, x).all_coeffs()) for p in P[1:])
          and all(sp.simplify(sp.expand_trig(P[n].subs(x, 2 * sp.cos(sp.Symbol("t"))) - 2 * sp.cos(n * sp.Symbol("t")))) == 0 for n in (5, 12)), eq=e)
    check(NAME, "the monic integer polynomial P_q(x) - 2 has 2 cos(2 pi p/q) as a root (q = 5, 7, 12, exact)",
          all(sp.rem(P[q] - 2, sp.minimal_polynomial(2 * sp.cos(2 * sp.pi * p / q), x), x) == 0
              for q, p in ((5, 1), (7, 2), (12, 5))), eq=e)
    check(NAME, "the degree of the minimal polynomial of 2 cos(2 pi/q) is totient(q)/2 for 3 <= q <= 30",
          all(sp.degree(sp.minimal_polynomial(2 * sp.cos(2 * sp.pi / q), x), x) == sp.totient(q) // 2 for q in range(3, 31)), eq=e)
    check(NAME, "for q <= 400 the degree is 1 only for q in {1, 2, 3, 4, 6}", qs == [1, 2, 3, 4, 6], eq=e)
    check(NAME, "these give eight angles in a turn, with cosines 1, 1/2, 0, -1/2, -1, -1/2, 0, 1/2",
          len(angles) == 8 and [sp.cos(2 * sp.pi * sp.Rational(a.numerator, a.denominator)) for a in angles]
          == [1, sp.Rational(1, 2), 0, -sp.Rational(1, 2), -1, -sp.Rational(1, 2), 0, sp.Rational(1, 2)], eq=e)
    _, steps = gm.tile_vertices(sp.Integer(1), sp.Integer(1))
    dirs = sorted({int(round(math.degrees(math.atan2(float(dy), float(dx))))) % 360 for dx, dy in steps})
    niv = {int(a * 360) for a in angles}
    check(NAME, "the fourteen edges of the Spectre point in multiples of 30 degrees; the twelve such directions contain the eight Niven angles, and the "
                "other four (30, 150, 210, 330) have cosine +-sqrt(3)/2",
          all(d % 30 == 0 for d in dirs) and niv <= set(range(0, 360, 30)) and set(range(0, 360, 30)) - niv == {30, 150, 210, 330}
          and all(sp.cos(sp.pi * d / 180) ** 2 == sp.Rational(3, 4) for d in (30, 150, 210, 330)), eq=e)


def _count():
    L = sp.Symbol("L", positive=True, integer=True)
    counts = {l: len(sphere_points(l)) for l in range(1, 13)}
    e = _eq("rqs_sphere_count", "The sphere of states at level L: L(L-1)+2 points on a grid of equal areas",
            r"\cos^2\tfrac\theta2=\frac mL,\ \frac{\phi}{2\pi}=\frac nL:\quad \#=L(L-1)+2\ \ (14\ \text{at}\ L=4);\qquad "
            r"\Delta(\cos\theta)\,\Delta\phi=\frac2L\cdot\frac{2\pi}L=\frac{4\pi}{L^2}",
            "With the poles counted once the level-L sphere has L - 1 circles of L points and two poles. Because "
            "cos^2(theta/2) = (1 + cos theta)/2, the grid is evenly spaced in cos theta and in phi, and these are the canonical "
            "coordinates of the sphere: its area form is d phi d(cos theta). Every cell of the grid has the same area, 4 pi/L^2, "
            "and L^2 of them cover the sphere. So Palmer's discretisation is a count of states by equal cells of the symplectic "
            "area, which is the measure the derivation of Carcassi arrives at from the other side: there the continuum and its "
            "invariant density are derived from assumptions on states, here the continuum is denied and the cells are taken as "
            "primary. The logarithm of the count grows as 2 ln L. At L = 1 there are two points, a bit.",
            cites=("palmer-raqm", "carcassi-derivation", "carcassi-information"))
    check(NAME, "enumerated for L = 1 ... 12: the distinct points number L (L - 1) + 2", all(counts[l] == l * (l - 1) + 2 for l in counts), eq=e)
    check(NAME, "there are 14 points at L = 4 and 2 at L = 1", counts[4] == 14 and counts[1] == 2, eq=e)
    th, ph = sp.symbols("theta phi", positive=True)
    check(NAME, "the area form sin(theta) d theta d phi is d phi d(-cos theta), and the sphere's area 4 pi is L^2 cells of area (2/L)(2 pi/L)",
          sp.simplify(sp.diff(-sp.cos(th), th) - sp.sin(th)) == 0 and sp.integrate(sp.sin(th), (th, 0, sp.pi), (ph, 0, 2 * sp.pi)) == 4 * sp.pi
          and sp.simplify(L**2 * (2 / L) * (2 * sp.pi / L) - 4 * sp.pi) == 0, eq=e)
    check(NAME, "the values of cos theta at level L are evenly spaced by 2/L (L = 7)",
          sorted({z for z, _ in sphere_points(7)}) == [Fr(2 * m, 7) - 1 for m in range(8)], eq=e)


def _strings():
    ok_stats = True
    for Lv in range(1, 9):
        for bits in itertools.product((1, -1), repeat=Lv):
            m = bits.count(1)
            mu = Fr(sum(bits), Lv)
            var = Fr(sum(b * b for b in bits), Lv) - mu**2
            ok_stats &= mu == 2 * Fr(m, Lv) - 1 and var == 1 - mu**2
    omega = sp.Matrix([[0, 1], [-1, 0]])
    e = _eq("rqs_bit_strings", "Bit strings: mean and spread, the operator i, and quaternions on four signs",
            r"\mu=\frac1L\sum a_k=\cos\theta,\ \ \sigma^2=1-\mu^2=\sin^2\theta;\qquad i(a_1,a_2)=(-a_2,a_1),\ i^2=-1,\ i^{\mathsf T}\omega\,i=\omega;"
            r"%%BR%%I^2=J^2=K^2=-1,\quad IJ=K=-JI\quad\text{(signed permutations of four signs)}",
            "A string of L signs with a fraction cos^2(theta/2) of plus signs has mean cos theta and variance sin^2 theta, for every "
            "string. The operator that Palmer uses for the imaginary unit sends a pair of signs to the second negated and the first; "
            "it is a signed permutation, so it maps strings of signs to strings of signs, its square is negation and its fourth "
            "power the identity. As a matrix it is the rotation by a quarter turn, which preserves the symplectic form: it is the "
            "complex structure J of the derivation's account of the inner product (models/complex_inner_product.py), found there from "
            "the invariance of a product state and taken here as a permutation. On four signs there are signed permutations with "
            "the quaternion relations; the three displayed in the model are our choice, since the paper's own definitions did not "
            "survive extraction, and only the relations it states are claimed.",
            cites=("palmer-raqm", "carcassi-derivation"))
    check(NAME, "for every string of L = 1 ... 8 signs with m plus signs the mean is 2m/L - 1 and the variance is 1 - mean^2", ok_stats, eq=e)
    check(NAME, "i^2 = -1, i^4 = 1, and i sends each of the four strings of two signs to a string of two signs",
          I2**2 == -sp.eye(2) and I2**4 == sp.eye(2) and all(set(I2 * sp.Matrix(v)) <= {1, -1} for v in itertools.product((1, -1), repeat=2)), eq=e)
    check(NAME, "i preserves the symplectic form: i^T omega i = omega, and i is omega up to sign", I2.T * omega * I2 == omega and I2 == -omega, eq=e)
    check(NAME, "I^2 = J^2 = K^2 = -1, IJ = K, JK = I, KI = J and IJ = -JI on four signs",
          all(M**2 == -sp.eye(4) for M in (QI, QJ, QK)) and QI * QJ == QK and QJ * QK == QI and QK * QI == QJ and QI * QJ == -QJ * QI, eq=e)
    check(NAME, "I, J, K are signed permutations: they map the 16 strings of four signs among themselves",
          all(set(M * sp.Matrix(v)) <= {1, -1} for M in (QI, QJ, QK) for v in itertools.product((1, -1), repeat=4))
          and all(sorted(abs(c) for c in M.row(r)) == [0, 0, 0, 1] for M in (QI, QJ, QK) for r in range(4)), eq=e)


def _inequality():
    nx, ny, nz = sp.symbols("n_x n_y n_z", real=True)
    gap = sp.expand((1 - nx**2) * (1 - nz**2) - ny**2)
    on_sphere = sp.expand(gap.subs(ny**2, 1 - nx**2 - nz**2))
    th, ph = sp.symbols("theta phi", real=True)
    psi = sp.Matrix([sp.cos(th / 2), sp.exp(sp.I * ph) * sp.sin(th / 2)])
    sx, sy, sz = sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])
    ev = lambda M: sp.simplify((psi.H * M * psi)[0])
    bloch = [sp.simplify(sp.expand_complex(ev(M))) for M in (sx, sy, sz)]
    worst = min((1 - x * x) * (1 - z * z) - y * y
                for Lv in (4, 9, 16) for zc, f in sphere_points(Lv)
                for x, y, z in [(math.sqrt(max(0.0, 1 - float(zc) ** 2)) * math.cos(2 * math.pi * float(f)),
                                 math.sqrt(max(0.0, 1 - float(zc) ** 2)) * math.sin(2 * math.pi * float(f)), float(zc))])
    e = _eq("rqs_inequality", "The inequality |sin t'| |sin t''| >= |cos t| as the uncertainty relation of a qubit",
            r"n_x^2+n_y^2+n_z^2=1:\quad (1-n_x^2)(1-n_z^2)-n_y^2=n_x^2n_z^2\ \ge0\ \Longrightarrow\ "
            r"\sigma_x\,\sigma_z\ \ge\ |\langle\sigma_y\rangle|,\qquad \sigma_a=\sqrt{1-n_a^2}",
            "Let a unit vector make angles t', t and t'' with three orthogonal axes, so that its components are the three "
            "cosines. Then sin t' sin t'' is at least |cos t|, with equality when the vector lies in a coordinate plane "
            "containing the middle axis, because the difference of the squares is n_x^2 n_z^2. For a qubit the components are "
            "the expectations of the Pauli matrices and sqrt(1 - n^2) their spreads, so this is the Robertson relation "
            "sigma_x sigma_z >= |<sigma_y>|. In the language of bit strings the spread of a string is sin and its mean cos. "
            "Reading the paper's inequality this way is ours, since its triangle was not legible in the text we had; the paper "
            "goes on from it to position and momentum by an averaging step that is not checked here. The uncertainty relation "
            "of the derivation is reached differently, from the Gaussian pair (qmo_gaussian_pair).",
            cites=("palmer-raqm", "carcassi-derivation"))
    check(NAME, "on the unit sphere (1 - n_x^2)(1 - n_z^2) - n_y^2 = n_x^2 n_z^2, which is not negative", sp.expand(on_sphere - nx**2 * nz**2) == 0, eq=e)
    check(NAME, "the Pauli expectations of cos(t/2)|0> + e^{i phi} sin(t/2)|1> are (sin t cos phi, sin t sin phi, cos t), of unit length",
          all(sp.simplify(b - w) == 0 for b, w in zip(bloch, (sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th))))
          and sp.simplify(sum(b**2 for b in bloch) - 1) == 0, eq=e)
    check(NAME, "the variance of a Pauli matrix in that state is 1 minus its squared expectation (sigma^2 = 1)",
          all(M * M == sp.eye(2) for M in (sx, sy, sz)), eq=e)
    check(NAME, "at every point of the level-4, 9 and 16 spheres the difference is not negative (to 1e-12)", worst > -1e-12, eq=e)
