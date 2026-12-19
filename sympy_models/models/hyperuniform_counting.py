"""Counting points in a window: volume-law and boundary-law fluctuations (hyperuniformity), and what a sharp edge does.

The question comes from hyperuniformity.py and chair44_slice.py of github.com/brentharts/spectre-monotile-py, which measure
the fluctuations of orientation fields of the Chair44 and Spectre tilings in windows. Nothing is copied from them: the
statements here are the textbook facts those measurements rest on, in the simplest point sets, set beside the counting of
Carcassi's derivation. There, a region of state space is measured by a count of states, and independent parts add; here
the count of points of a set in a window is a random variable when the window is placed at random, and its variance says
whether the parts of the window are independent.

  * Independent points (Poisson): the variance of the count equals its mean, rho L, a volume law.
  * A lattice in one dimension: the count in a window of length L takes two values, its variance is f (1 - f) <= 1/4 with f
    the fractional part of L, and its entropy is at most ln 2. The fluctuation is one bit and it sits at the two ends.
  * The Fibonacci chain, a cut-and-project set: density phi / sqrt 5, two gaps in ratio phi, and a count that stays
    within a bounded distance of rho L for windows up to 5120 (numerical).
  * The square lattice in a disc: the variance grows like the perimeter (fitted exponent near 1), against R^2 for
    independent points (numerical).
  * A smooth window: with a Gaussian window of width R the variance on the lattice is sum_{m != 0} |w^(2 pi m)|^2, which is
    exponentially small in R^2, while for independent points it is rho R sqrt(pi). The boundary law belongs to the sharp
    edge of the window; the Gaussian is the minimum-uncertainty window of models/irreducible_momentum.py.

Not tested: hyperuniformity of the Spectre or Chair44 tilings themselves, which the companion repository measures.
"""
import math

import mpmath as mp
import numpy as np
import sympy as sp

from eqlib import Equation, check, register

NAME = "hyperuniform_counting"
ENTRY = "spectre-chair44"
SRC = "derived: textbook facts behind hyperuniformity.py of brentharts/spectre-monotile-py, recomputed"
PHI = (1 + 5 ** 0.5) / 2


def _eq(key, title, latex, notes, cites=("spectre-monotile-py", "carcassi-derivation")):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind="derived", source=SRC,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def fibonacci_chain(n_points):
    n = np.arange(n_points)
    return n + (PHI - 1) * np.floor((n + 1) / PHI)


def window_counts(x, L, n_windows=4000):
    c = np.linspace(x[0] + 1, x[-1] - L - 1, n_windows)
    return np.searchsorted(x, c + L) - np.searchsorted(x, c)


def disc_variance(R, g=16):
    """Variance of the number of points of Z^2 in a disc of radius R, the centre running over a g x g grid of the unit cell."""
    m = int(R) + 2
    X, Y = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1))
    cs = [((X - (i + 0.5) / g) ** 2 + (Y - (j + 0.5) / g) ** 2 <= R * R).sum() for i in range(g) for j in range(g)]
    return float(np.var(cs)), float(np.mean(cs))


def gaussian_window_variance(R, terms=6):
    """sum_{m != 0} |w^(2 pi m)|^2 for w(x) = exp(-x^2 / 2 R^2), with w^(k) = R sqrt(2 pi) exp(-R^2 k^2 / 2)."""
    return 2 * sum(2 * mp.pi * R**2 * mp.e ** (-4 * mp.pi**2 * m**2 * R**2) for m in range(1, terms))


def build_and_verify():
    _poisson_and_lattice()
    _fibonacci()
    _disc()
    _smooth_window()


def _poisson_and_lattice():
    lam, f = sp.symbols("lambda f", positive=True)
    k = sp.Symbol("k", integer=True, nonnegative=True)
    pmf = sp.exp(-lam) * lam**k / sp.factorial(k)
    mean = sp.summation(k * pmf, (k, 0, sp.oo))
    second = sp.summation(k**2 * pmf, (k, 0, sp.oo))
    e = _eq("huc_volume_law", "Independent points: the variance of the count is its mean",
            r"P(N=k)=e^{-\rho L}\frac{(\rho L)^k}{k!}:\quad \langle N\rangle=\rho L,\quad \sigma_N^2=\rho L;\qquad "
            r"\text{two disjoint windows: }\sigma^2_{N_1+N_2}=\sigma^2_{N_1}+\sigma^2_{N_2}",
            "For points placed independently the count in a window is Poisson, so its variance equals its mean and grows with "
            "the volume of the window; the counts of disjoint windows are independent and their variances add. This is the "
            "counting analogue of independent parts in the derivation, where the measures of independent degrees of freedom "
            "multiply and entropies add. A count that fluctuates less than this has parts that are not independent.")
    check(NAME, "the Poisson distribution has mean lambda and variance lambda", sp.simplify(mean - lam) == 0 and sp.simplify(second - mean**2 - lam) == 0, eq=e)
    l1, l2 = sp.symbols("l1 l2", positive=True)
    j = sp.Symbol("j", integer=True, nonnegative=True)
    conv = sp.summation(pmf.subs({lam: l1, k: j}) * pmf.subs({lam: l2, k: 5 - j}), (j, 0, 5))
    check(NAME, "the sum of two independent Poisson counts is Poisson with the summed mean (checked at k = 5), so variances add",
          sp.simplify(conv - pmf.subs({lam: l1 + l2, k: 5})) == 0, eq=e)

    n = sp.Symbol("n", integer=True, nonnegative=True)
    mean_l = (1 - f) * n + f * (n + 1)
    var_l = sp.expand((1 - f) * n**2 + f * (n + 1) ** 2 - mean_l**2)
    H = -f * sp.log(f) - (1 - f) * sp.log(1 - f)
    e2 = _eq("huc_lattice_bit", "A lattice in one dimension: the count in a window fluctuates by one bit",
             r"L=n+f:\quad N\in\{n,\,n+1\},\ P(n+1)=f;\quad \langle N\rangle=L,\quad \sigma_N^2=f(1-f)\le\tfrac14,\quad "
             r"S=-f\ln f-(1-f)\ln(1-f)\le\ln 2",
             "A window of length L = n + f placed at random on the integers holds n or n + 1 points, the larger number with "
             "probability f. The mean is L, as for independent points of density 1, but the variance never exceeds 1/4 "
             "whatever the length, and the entropy of the count never exceeds ln 2. The fluctuation is a single bit, and "
             "it comes from the two ends of the window: the boundary of an interval is two points, and the variance does "
             "not grow with it. This is the one-dimensional case of a boundary law, the same form as the bound on the entropy "
             "of a region of the gauged register by its cut edges (ghr_boundary_bound), reached here by counting alone.",
             cites=("spectre-monotile-py", "hr-gauging-monotile", "carcassi-information"))
    check(NAME, "the mean is n + f = L and the variance is f (1 - f)", sp.expand(mean_l - n - f) == 0 and sp.expand(var_l - f * (1 - f)) == 0, eq=e2)
    check(NAME, "f (1 - f) is largest at f = 1/2, where it is 1/4", sp.solve(sp.diff(f * (1 - f), f), f) == [sp.Rational(1, 2)]
          and (f * (1 - f)).subs(f, sp.Rational(1, 2)) == sp.Rational(1, 4), eq=e2)
    check(NAME, "the entropy of the count is largest at f = 1/2, where it is ln 2", sp.simplify(H.subs(f, sp.Rational(1, 2)) - sp.log(2)) == 0
          and sp.simplify(sp.diff(H, f).subs(f, sp.Rational(1, 2))) == 0 and sp.diff(H, f, 2).subs(f, sp.Rational(1, 2)) < 0, eq=e2)
    ints = np.arange(0, 4000)
    direct = [float(np.var(window_counts(ints.astype(float), L, 20001))) for L in (7.3, 100.5, 1000.25)]
    check(NAME, "direct count on the integers at L = 7.3, 100.5, 1000.25: variances 0.21, 0.25, 0.1875 to 1e-3",
          all(abs(v - w) < 1e-3 for v, w in zip(direct, (0.21, 0.25, 0.1875))), eq=e2)


def _fibonacci():
    x = fibonacci_chain(400000)
    gaps = np.diff(x)
    rho = (len(x) - 1) / (x[-1] - x[0])
    nL, nS = int(np.sum(np.isclose(gaps, PHI))), int(np.sum(np.isclose(gaps, 1.0)))
    stats = []
    for L in (5, 20, 80, 320, 1280, 5120):
        c = window_counts(x, L)
        stats.append((L, float(np.var(c)), float(np.abs(c - rho * L).max())))
    phi = sp.GoldenRatio
    e = _eq("huc_fibonacci", "The Fibonacci chain: a cut-and-project set with bounded count fluctuations",
            r"x_n=n+(\varphi-1)\Big\lfloor\frac{n+1}{\varphi}\Big\rfloor:\ \ \text{gaps }\varphi,\,1\ \text{in ratio }\varphi{:}1,\quad "
            r"\rho=\frac{\varphi}{\sqrt5};\qquad |N(L)-\rho L|<2,\ \ \sigma_N^2<0.3\ \ (L\le5120)",
            "The chain has two gaps, long and short, in the ratio of the golden mean, and the long gap occurs phi times as "
            "often. It is the simplest relative of the aperiodic tilings: not periodic, yet a projection of a lattice, with "
            "density phi / sqrt 5. In windows of length 5 to 5120 the count stays within 2 of rho L and its variance below 0.3, "
            "where independent points of the same density would have a variance of 3700 at the longest window. The bound "
            "is numerical, on 400000 points; that the discrepancy of this set is bounded for all L is a theorem that is not "
            "proved here. Order without periodicity keeps the boundary law.")
    check(NAME, "the gaps are phi and 1 only, and the long ones are phi times as many (to 1e-4)",
          nL + nS == len(gaps) and abs(nL / nS - PHI) < 1e-4, eq=e)
    check(NAME, "the density is phi / sqrt 5 = 1 / (1 + (phi - 1)/phi)", sp.simplify(phi / sp.sqrt(5) - 1 / (1 + (phi - 1) / phi)) == 0
          and abs(rho - float(phi / sp.sqrt(5))) < 1e-6, eq=e)
    check(NAME, "for L = 5 ... 5120 the count is within 2 of rho L and its variance is below 0.3",
          all(v < 0.3 and d < 2 for _, v, d in stats), eq=e)
    check(NAME, "independent points of the same density would have variance rho L = 3705 at L = 5120", abs(rho * 5120 - 3705) < 1, eq=e)


def _disc():
    bands = [(4, 5), (8, 10), (16, 20), (32, 40)]
    avg = []
    for lo, hi in bands:
        Rs = np.linspace(lo, hi, 9)
        vs = [disc_variance(R) for R in Rs]
        avg.append((float(np.mean(Rs)), float(np.mean([v for v, _ in vs])), float(np.mean([m_ / (math.pi * R * R) for (_, m_), R in zip(vs, Rs)]))))
    slope = float(np.polyfit(np.log([a[0] for a in avg]), np.log([a[1] for a in avg]), 1)[0])
    e = _eq("huc_disc", "The square lattice in a disc: the variance grows with the perimeter",
            r"\sigma_N^2(R)\sim c\,R\quad(\mathbb Z^2,\ \text{disc of radius }R),\qquad \text{independent points: }\sigma_N^2=\pi R^2\rho",
            "The number of points of the square lattice in a disc of radius R, with the centre placed at random in a cell, has mean "
            "pi R^2 and a variance that grows like R, the perimeter, and not like R^2. The exponent fitted to averages over four "
            "bands of radius between 4 and 40 is near 1. The variance at a single radius jumps about, for arithmetic reasons, "
            "which is why bands are averaged; the linear law is a known theorem and is only illustrated here.")
    check(NAME, "the mean count is pi R^2 to 1 percent in each band", all(abs(a[2] - 1) < 0.01 for a in avg), eq=e)
    check(NAME, "the band-averaged variance grows with a fitted exponent between 0.7 and 1.3", 0.7 < slope < 1.3, eq=e)
    check(NAME, "at R near 36 the variance is below one fiftieth of pi R^2", avg[-1][1] < math.pi * avg[-1][0] ** 2 / 50, eq=e)


def _smooth_window():
    R, x, kk = sp.symbols("R x k", positive=True)
    w = sp.exp(-x**2 / (2 * R**2))
    poisson = sp.integrate(w**2, (x, -sp.oo, sp.oo))
    xr = sp.Symbol("xr", real=True)
    wr = sp.exp(-xr**2 / (2 * R**2))
    what = sp.simplify(sp.integrate(wr * sp.cos(kk * xr), (xr, -sp.oo, sp.oo)))
    rows = []
    for Rv in (0.2, 0.3, 0.45):
        S = lambda u: mp.nsum(lambda n: mp.e ** (-(n + u) ** 2 / (2 * Rv**2)), [-mp.inf, mp.inf])
        m1 = mp.quad(S, [0, 1])
        m2 = mp.quad(lambda u: S(u) ** 2, [0, 1])
        rows.append((Rv, float(m2 - m1**2), float(gaussian_window_variance(Rv))))
    sx, sk = R / sp.sqrt(2), 1 / (R * sp.sqrt(2))                      # widths of w^2 and of w^^2
    e = _eq("huc_smooth_window", "A smooth window removes the boundary term: the variance on a lattice is exponentially small",
            r"w(x)=e^{-x^2/2R^2}:\quad \sigma^2_{\mathbb Z}=\sum_{m\ne0}|\hat w(2\pi m)|^2=4\pi R^2\sum_{m\ge1}e^{-4\pi^2m^2R^2},\qquad "
            r"\sigma^2_{\rm Poisson}=\rho\!\int\!w^2=\rho R\sqrt\pi;\quad \sigma_x\sigma_k=\tfrac12",
            "Weight each point by a Gaussian window of width R in place of counting inside a sharp interval. For independent points "
            "the variance is rho times the integral of the squared window, still a volume law. On the lattice it is the sum of the "
            "squared Fourier transform of the window at the reciprocal lattice, by Poisson summation, and falls like "
            "exp(-4 pi^2 R^2): already 1e-3 at R = 0.45. So the bounded variance f (1 - f) of the sharp window is produced by its "
            "edges, whose Fourier transform decays only like 1/k. This is the way round the difficulty with diffraction from a "
            "sharp-edged tile: a sharp edge has unbounded spread in the conjugate variable, and the Gaussian, the "
            "minimum-uncertainty window with sigma_x sigma_k = 1/2 (the Gaussian pair of the derivation, qmo_gaussian_pair), "
            "is the one that hides the edge. The statement is about windows; it does not make a tile a quantum state.",
            cites=("spectre-monotile-py", "carcassi-derivation"))
    check(NAME, "the Poisson variance per unit density is the integral of w^2, R sqrt(pi)", sp.simplify(poisson - R * sp.sqrt(sp.pi)) == 0, eq=e)
    check(NAME, "the Fourier transform of the window is R sqrt(2 pi) exp(-R^2 k^2 / 2)",
          sp.simplify(what - R * sp.sqrt(2 * sp.pi) * sp.exp(-R**2 * kk**2 / 2)) == 0, eq=e)
    check(NAME, "the variance over the offset of the lattice sum equals the reciprocal-lattice sum at R = 0.2, 0.3, 0.45 (relative 1e-8)",
          all(abs(d - s_) < 1e-8 * max(s_, 1e-30) + 1e-14 for _, d, s_ in rows), eq=e)
    check(NAME, "that variance is below 1e-3 at R = 0.45, where the Poisson value is 0.80", rows[-1][2] < 1e-3 and abs(0.45 * math.sqrt(math.pi) - 0.80) < 0.01, eq=e)
    check(NAME, "the widths of w^2 in x and of its transform squared in k are R/sqrt 2 and 1/(R sqrt 2): product 1/2", sp.simplify(sx * sk - sp.Rational(1, 2)) == 0, eq=e)
