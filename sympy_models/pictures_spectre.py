"""Five teaching figures that connect the monotile material to the rest of the knowledge base.

Source of the questions: Hartshorn's repository github.com/brentharts/spectre-monotile-py (the 14th-vertex bit, the BKL
orbit behind the Spectre's factors, the E8 bridge, the orbifold of the cusp torus). Nothing is copied from its scripts:
each panel is recomputed here, in exact arithmetic where possible, from the fork's own tile (models/gauging_monotile.py),
and every plotted number is asserted before it is drawn. The checks are returned and counted in the paper.

  fig_sp_bit      the bit at the 14th vertex: two outlines, area A +- a h, a window of ln 2
  fig_sp_turning  the turning number of the outline: fourteen turns, all multiples of 30 degrees, summing to one full turn
  fig_sp_bkl      the Mixmaster orbit of 3 + sqrt 15, the Pell unit 4 + sqrt 15 and the outline dimension 1.3993
  fig_sp_e8       the shells of the E8 lattice, 240 sigma_3(n), and two ways to split the 240 roots
  fig_sp_orbifold the cusp torus modulo Z/6: stabilisers 6, 2, 3 and the Euler characteristic 0 of S^2(2,3,6)

Requires matplotlib.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import sympy as sp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from models import gauging_monotile as gm  # noqa: E402
from models.carcassi_bridges import holds  # noqa: E402

INK = "#222222"
C = {"a": "#1b6ca8", "b": "#d98200", "c": "#7a3b8f", "r": "#b3282d", "g": "#8a8a8a"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})


def panel_label(ax, text):
    ax.text(-0.12, 1.04, text, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK)


def tile(a, b):
    pts, steps = gm.tile_vertices(sp.nsimplify(a), sp.nsimplify(b))
    return np.array([[float(x), float(y)] for x, y in pts]), [(float(x), float(y)) for x, y in steps]


def signed_area(P):
    P = np.asarray(P)
    Q = np.roll(P, -1, axis=0)
    return float(np.sum(P[:, 0] * Q[:, 1] - Q[:, 0] * P[:, 1]) / 2)


def is_simple(P):
    """No two non-adjacent edges of the closed polygon cross."""
    n = len(P)

    def ccw(A, B, Cc):
        return (Cc[1] - A[1]) * (B[0] - A[0]) - (B[1] - A[1]) * (Cc[0] - A[0])

    for i in range(n):
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue
            A, B, Cc, D = P[i], P[(i + 1) % n], P[j], P[(j + 1) % n]
            if ccw(A, B, Cc) * ccw(A, B, D) < -1e-12 and ccw(Cc, D, A) * ccw(Cc, D, B) < -1e-12:
                return False
    return True


# --------------------------------------------------------------------------------------------------
def figure_bit(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1, 1.1]})
    P, steps = tile(1, 1)
    open_ = P[:-1]                                   # the 14 vertices
    flat = [i for i in range(14) if steps[i] == steps[(i + 1) % 14]]
    assert len(flat) == 1
    k = flat[0] + 1                                  # the vertex between the two collinear edges
    A0 = abs(signed_area(open_))
    assert abs(A0 - (3 + 3 * math.sqrt(3))) < 1e-12
    sgn = -1.0 if signed_area(open_) < 0 else 1.0     # +x displacement of this vertex changes |area| by sgn-dependent sign
    hs = np.linspace(-0.6, 0.6, 61)
    areas = []
    for h in hs:
        Q = open_.copy()
        Q[k, 0] += h
        areas.append(abs(signed_area(Q)))
    areas = np.array(areas)
    slope = np.polyfit(hs, areas, 1)[0]
    assert np.allclose(areas, A0 + slope * hs, atol=1e-12) and abs(abs(slope) - 1.0) < 1e-12      # exactly a*h with a = 1
    s_out = 1 if slope > 0 else -1                    # the sign of h that adds area
    h0 = 0.35
    outlines = {}
    for s in (+1, -1):
        Q = open_.copy()
        Q[k, 0] += s * s_out * h0
        assert is_simple(Q)
        outlines[s] = Q
    assert is_simple(open_)
    assert int((np.abs(outlines[1] - outlines[-1]).max(axis=1) > 1e-12).sum()) == 1      # one vertex differs, so two edges
    checks.append("Fig. S1(a): moving the flat vertex of the Spectre (the vertex between its two collinear edges) by +-0.35 perpendicular to the chord "
                  "gives two simple outlines that differ only in two edges")
    for s, col in ((+1, C["a"]), (-1, C["r"])):
        Q = np.vstack([outlines[s], outlines[s][:1]])
        a.plot(Q[:, 0], Q[:, 1], color=col, lw=1.4, label=f"$s={'+' if s > 0 else '-'}1$")
        a.plot([Q[k, 0]], [Q[k, 1]], "o", color=col, ms=5)
    a.plot([open_[k, 0]], [open_[k, 1]], "o", mfc="white", mec=INK, ms=5)
    a.set_aspect("equal")
    a.axis("off")
    a.legend(fontsize=7.5, frameon=False, loc="lower left", handlelength=1.5)
    panel_label(a, "(a)")

    a_len = 1.0
    P2, steps2 = tile(1, math.sqrt(3))
    open2 = P2[:-1]
    k2 = [i for i in range(14) if steps2[i] == steps2[(i + 1) % 14]][0] + 1
    A2 = abs(signed_area(open2))
    assert abs(A2 - 8 * math.sqrt(3)) < 1e-12
    areas2 = []
    for h in hs:
        Q = open2.copy()
        Q[k2, 0] += h
        areas2.append(abs(signed_area(Q)))
    areas2 = np.array(areas2)
    assert np.allclose(areas2, A2 + np.polyfit(hs, areas2, 1)[0] * hs, atol=1e-12) and abs(abs(np.polyfit(hs, areas2, 1)[0]) - 1.0) < 1e-12
    checks.append("Fig. S1(b): the area of Tile(1,1) and of Tile(1,sqrt 3) is linear in the displacement h of the flat vertex with slope of modulus a = 1, "
                  "at 61 values of h; the two outlines differ in area by 2 a h")
    b.plot(hs, areas - A0, color=C["a"], lw=1.6, label="Spectre")
    b.plot(hs, areas2 - A2, color=C["b"], lw=1.6, ls="--", label="Hat")
    b.axhline(0, color=INK, lw=0.6)
    b.axvline(0, color=INK, lw=0.6)
    b.set_xlabel("displacement $h$ of the 14th vertex")
    b.set_ylabel("area $-$ area at $h=0$")
    b.legend(fontsize=7.5, frameon=False, loc="upper left")
    b.text(0.58, -0.45, r"two values $\pm h$ differ by $2ah$," + "\none bit, $\\ln 2$", ha="right", fontsize=7.5, color=INK)
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_sp_bit.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def figure_turning(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    turns_by = {}
    for name, (la, lb), col in (("Spectre", (1, 1), C["a"]), ("Hat", (1, math.sqrt(3)), C["b"])):
        P, steps = tile(la, lb)
        ang = [math.atan2(dy, dx) for dx, dy in steps]
        turns = [((ang[(i + 1) % 14] - ang[i] + math.pi) % (2 * math.pi)) - math.pi for i in range(14)]
        sixths = [t / (math.pi / 6) for t in turns]
        assert np.allclose(sixths, np.round(sixths), atol=1e-9)
        assert abs(sum(turns) + 2 * math.pi) < 1e-9                     # the steps run clockwise: one full turn, -2 pi
        assert sum(1 for t in sixths if abs(t) < 1e-9) == 1              # exactly one flat vertex
        turns_by[name] = (np.round(sixths).astype(int), col)
        s = np.cumsum([0] + [math.hypot(*st) for st in steps])
        theta = np.concatenate([[0], np.cumsum(turns)])
        a.step(s / s[-1], theta / math.pi, where="post", color=col, lw=1.5, label=name)
    assert list(turns_by["Spectre"][0]) == list(turns_by["Hat"][0])
    checks.append("Fig. S2: the 14 exterior angles of Tile(1,1) and of Tile(1,sqrt 3) are the same integers times 30 degrees, exactly one of them zero, and sum "
                  "to one full turn (|sum| = 2 pi) for both")
    a.set_xlabel("arclength / perimeter")
    a.set_ylabel(r"tangent angle / $\pi$")
    a.legend(fontsize=7.5, frameon=False, loc="lower left")
    panel_label(a, "(a)")
    t = turns_by["Spectre"][0]
    cols = [C["a"] if v > 0 else (C["r"] if v < 0 else C["g"]) for v in t]
    b.bar(range(1, 15), t * 30, color=cols, width=0.7)
    b.axhline(0, color=INK, lw=0.6)
    b.set_xlabel("vertex")
    b.set_ylabel("exterior angle (degrees)")
    b.text(0.97, 0.06, f"sum = {int(t.sum()) * 30}$^\\circ$", transform=b.transAxes, ha="right", fontsize=8, color=INK, bbox=dict(fc="white", ec="none", pad=1))
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_sp_turning.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def figure_bkl(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    S15, S5 = sp.sqrt(15), sp.sqrt(5)

    def step(u):
        return sp.radsimp(u - 1) if float(u) >= 2 else sp.radsimp(1 / (u - 1))

    u0 = 3 + S15
    orbit = [u0]
    for _ in range(7):
        orbit.append(step(orbit[-1]))
    assert sp.simplify(orbit[7] - u0) == 0 and all(sp.simplify(orbit[i] - u0) != 0 for i in range(1, 7))
    kinds = ["subtract" if float(orbit[i]) >= 2 else "invert" for i in range(7)]
    assert kinds == ["subtract"] * 5 + ["invert"] * 2                    # the era of 6 epochs and the era of 1
    # multiplier: product of du'/du along the closed orbit
    mult = sp.Integer(1)
    for i in range(7):
        mult *= 1 if kinds[i] == "subtract" else -1 / (orbit[i] - 1) ** 2
    assert sp.simplify(mult - (4 + S15) ** 2) == 0
    lam = sp.sqrt(4 + S15)
    assert sp.simplify(mult - lam**4) == 0
    assert holds("Spectre inflation quadratic", mu=lam**2)
    checks.append("Fig. S3(a): the Mixmaster orbit of u = 3 + sqrt 15 closes after exactly 7 epochs (5 subtractions, then two inversions), at no earlier epoch, "
                  "with multiplier (4 + sqrt 15)^2 = lambda^4, exact; lambda^2 satisfies the library's 'Spectre inflation quadratic'")
    vals = [float(x) for x in orbit[:7]] * 3
    colors = [C["a"] if k_ == "subtract" else C["r"] for k_ in kinds] * 3
    a.plot(range(len(vals)), vals, color=C["g"], lw=0.8)
    a.scatter(range(len(vals)), vals, c=colors, s=22, zorder=3)
    a.plot([], [], "o", color=C["a"], label=r"$u\mapsto u-1$")
    a.plot([], [], "o", color=C["r"], label=r"$u\mapsto 1/(u-1)$")
    a.set_xlabel("epoch")
    a.set_ylabel("$u$")
    a.legend(fontsize=7.5, frameon=False, loc="upper right")
    panel_label(a, "(a)")

    D_exact = sp.log(2 + S5) / sp.log(lam)
    Dv = float(D_exact)
    assert abs(Dv - 1.39925) < 1e-5
    m_nu, m_lam = -(2 + S5) ** 2, lam**4
    assert abs(float(2 * sp.log(abs(m_nu)) / sp.log(m_lam)) - Dv) < 1e-12
    xs, ys, errs = [], [], []
    for n in range(1, 8):
        z = sp.expand((4 + S15) ** n)
        x, y = int(z.coeff(S15, 0)), int(z.coeff(S15, 1))
        assert x * x - 15 * y * y == 1
        xs.append(x)
        ys.append(y)
        errs.append(abs(sp.N(sp.Rational(x, y) - S15, 60)))
    ratios = [float(errs[i + 1] / errs[i]) for i in range(len(errs) - 1)]
    want = float((4 + S15) ** -2)
    assert all(abs(r - want) < 0.01 * want for r in ratios[2:])
    checks.append("Fig. S3(b): (4 + sqrt 15)^n = x_n + y_n sqrt 15 with x_n^2 - 15 y_n^2 = 1 for n = 1 ... 7; the error |x_n/y_n - sqrt 15| falls by "
                  "(4 + sqrt 15)^-2 per step (to 1 percent); the outline dimension is ln(2 + sqrt 5)/ln lambda = 2 ln|m_nu| / ln m_lambda = 1.3993")
    b.semilogy(range(1, 8), [float(e) for e in errs], "o-", color=C["a"], ms=4, lw=1.3, label=r"$|x_n/y_n-\sqrt{15}|$")
    b.semilogy(range(1, 8), [float(errs[0]) * want ** (n - 1) for n in range(1, 8)], "--", color=INK, lw=0.9, label=r"$(4+\sqrt{15})^{-2n}$ scaled")
    b.set_xlabel("$n$")
    b.set_ylabel("error")
    b.legend(fontsize=7.5, frameon=False, loc="upper right")
    b.text(0.04, 0.08, f"$D=\\ln(2+\\sqrt{{5}})/\\ln\\lambda={Dv:.4f}$", transform=b.transAxes, fontsize=8, color=INK)
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_sp_bkl.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def _e8_counts(max_norm2=8):
    """Count the vectors of E8 = D8+ of each squared norm, by enumeration of integer and half-integer coordinates."""
    counts = {m: 0 for m in range(2, max_norm2 + 1, 2)}
    rng = range(-2, 3)
    arr = np.array(list(itertools.product(rng, repeat=8)), dtype=np.int16)
    arr = arr[arr.sum(axis=1) % 2 == 0]
    n2 = (arr.astype(np.int32) ** 2).sum(axis=1)
    for m in counts:
        counts[m] += int((n2 == m).sum())
    half = np.array(list(itertools.product([-5, -3, -1, 1, 3, 5], repeat=8)), dtype=np.int16)     # twice the coordinate
    s = half.astype(np.int32)
    s = s[s.sum(axis=1) % 4 == 0]                              # the sum of the coordinates, s.sum()/2, is even
    n4 = (s ** 2).sum(axis=1)                                   # four times the squared norm
    for m in counts:
        counts[m] += int((n4 == 4 * m).sum())
    return counts


def figure_e8(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    counts = _e8_counts(8)
    sigma3 = lambda n: sum(d**3 for d in sp.divisors(n))
    assert counts == {2: 240, 4: 2160, 6: 6720, 8: 17520}
    assert all(counts[2 * n] == 240 * sigma3(n) for n in range(1, 5))
    checks.append("Fig. S4(a): the vectors of E8 (integer or half-integer coordinates, even coordinate sum) of squared norm 2, 4, 6, 8 number 240, 2160, 6720, "
                  "17520 by enumeration, which is 240 sigma_3(n) for n = 1 ... 4")
    ns = [1, 2, 3, 4]
    a.bar(ns, [counts[2 * n] for n in ns], color=C["a"], width=0.65)
    for n in ns:
        a.text(n, counts[2 * n] + 300, f"{counts[2 * n]}\n$=240\\cdot{sigma3(n)}$", ha="center", fontsize=7.5, color=INK)
    a.set_xticks(ns)
    a.set_xticklabels(["2", "4", "6", "8"])
    a.set_xlabel("squared norm")
    a.set_ylabel("vectors in the shell")
    a.set_ylim(0, 21500)
    panel_label(a, "(a)")

    integer_roots = 4 * math.comb(8, 2)
    half_roots = 2 ** 7
    assert integer_roots == 112 and half_roots == 128 and integer_roots + half_roots == counts[2] == 240
    e6, a2, mixed = 72, 6, 27 * 3 * 2
    assert e6 + a2 + mixed == 240
    checks.append("Fig. S4(b): the 240 roots are 112 + 128 (integer and half-integer type, counted as 4 C(8,2) and 2^7), and also 72 + 6 + 2 x 3 x 27 "
                  "(E6, A2 and the (27,3), (27bar,3bar) pieces of the branching E8 > E6 x A2)")
    bars = [("integer + half-integer", [112, 128], [C["a"], C["b"]]), ("E6 x A2 branching", [72, 6, 162], [C["c"], C["g"], C["r"]])]
    for i, (lab, parts, cols) in enumerate(bars):
        left = 0
        for p_, c_ in zip(parts, cols):
            b.barh(i, p_, left=left, color=c_, height=0.5)
            b.text(left + p_ / 2, i, str(p_), ha="center", va="center", fontsize=8, color="white")
            left += p_
    b.set_yticks([0, 1])
    b.set_yticklabels(["integer +\nhalf-integer", r"$E_6$, $A_2$, 2$\times$3$\times$27"], fontsize=8)
    b.set_xlabel("roots (total 240)")
    b.set_xlim(0, 245)
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_sp_e8.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def figure_orbifold(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.1]})
    R = sp.Matrix([[0, -1], [1, 1]])
    assert R**6 == sp.eye(2) and R**3 == -sp.eye(2) and all(R**k != sp.eye(2) for k in (1, 2, 3))
    pts = [(Fr(i, 6), Fr(j, 6)) for i in range(6) for j in range(6)]

    def act(M, p):
        x = (M[0, 0] * p[0] + M[0, 1] * p[1], M[1, 0] * p[0] + M[1, 1] * p[1])
        return (Fr(x[0]) % 1, Fr(x[1]) % 1)

    stab = {}
    for p in pts:
        n = sum(1 for k in range(6) if act(R**k, p) == (p[0] % 1, p[1] % 1))
        if n > 1:
            stab[p] = n
    from collections import Counter
    assert Counter(stab.values()) == {6: 1, 2: 3, 3: 2}
    # classes under the group: one for each stabiliser value, grouped into orbits
    seen, orbits = set(), []
    for p in stab:
        if p in seen:
            continue
        orb = {act(R**k, p) for k in range(6)}
        seen |= orb
        orbits.append((stab[p], len(orb)))
    assert sorted(orbits) == [(2, 3), (3, 2), (6, 1)]
    cone = [2, 3, 6]
    chi = 2 - sum(1 - Fr(1, n) for n in cone)
    assert chi == 0 == Fr(0, 6) and 2 - 2 * 1 == 0                      # chi(torus) = 0, so chi(orbifold) = chi(T)/6 = 0
    checks.append("Fig. S5: R = [[0,-1],[1,1]] has order 6 with R^3 = -1; on the 36 points of (1/6)Z^2 mod Z^2 the points with a nontrivial stabiliser fall in "
                  "three orbits with stabilisers 6 (1 point), 2 (3 points) and 3 (2 points); 2 - sum(1 - 1/n) = 0 = chi(T^2)/6")
    E1, E2 = np.array([1.0, 0.0]), np.array([0.5, math.sqrt(3) / 2])
    cell = np.array([[0, 0], E1, E1 + E2, E2, [0, 0]])
    a.plot(cell[:, 0], cell[:, 1], color=INK, lw=1)
    cmap = {6: C["r"], 2: C["a"], 3: C["b"]}
    for p, n in stab.items():
        xy = float(p[0]) * E1 + float(p[1]) * E2
        a.plot([xy[0]], [xy[1]], "o", color=cmap[n], ms=8)
    for n, lab in ((6, "stabiliser 6"), (2, "stabiliser 2"), (3, "stabiliser 3")):
        a.plot([], [], "o", color=cmap[n], label=lab)
    a.set_aspect("equal")
    a.axis("off")
    a.legend(fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=3, handletextpad=0.2, columnspacing=0.8)
    panel_label(a, "(a)")

    contrib = [2] + [-(1 - Fr(1, n)) for n in cone]
    run = np.cumsum([float(c_) for c_ in contrib])
    assert abs(run[-1]) < 1e-12
    labels = [r"$\chi(S^2)$", "order 2", "order 3", "order 6"]
    cols = [C["g"], C["a"], C["b"], C["r"]]
    left = 0.0
    for i, (c_, lab, col) in enumerate(zip(contrib, labels, cols)):
        c_ = float(c_)
        b.bar(i, c_, bottom=0 if i == 0 else run[i - 1], color=col, width=0.6)
        b.text(i, (run[i - 1] if i else 0) + c_ / 2, f"{c_:+.2f}".replace("+2.00", "2"), ha="center", va="center", fontsize=8, color="white")
    b.axhline(0, color=INK, lw=0.8)
    b.set_xticks(range(4))
    b.set_xticklabels(labels, fontsize=8)
    b.set_ylabel("running sum")
    b.text(1.5, 1.85, r"final $\chi=0=\chi(T^2)/6$", ha="center", fontsize=8, color=INK)
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_sp_orbifold.pdf")
    plt.close(fig)


def make(out: Path) -> list[str]:
    checks: list[str] = []
    figure_bit(out, checks)
    figure_turning(out, checks)
    figure_bkl(out, checks)
    figure_e8(out, checks)
    figure_orbifold(out, checks)
    return checks


def section(n_checks: int) -> str:
    """The subsection of the concise paper that holds these figures."""
    return (
        "\\section{Five teaching figures that connect the monotile to the rest of the graph}\\label{sec:sp-figures}\n"
        "Each figure below recomputes, from the fork's own tile and in exact arithmetic where possible, a question raised in "
        "the companion repository of the monotile~\\cite{hr-gauging-monotile}, and ties it to an equation or a quantity "
        f"already in the graph ({n_checks} checks, counted in the totals). They are meant to be read as exercises: "
        "Figure~\\ref{fig:sp-bit} is the bit of the register as an area, Figure~\\ref{fig:sp-turning} an integer that comes from "
        "local angles, Figure~\\ref{fig:sp-bkl} the number-theory behind the Spectre factors, Figure~\\ref{fig:sp-e8} the shells of the "
        "lattice behind the $E_8$ nodes, and Figure~\\ref{fig:sp-orbifold} the Euler characteristic of a quotient. "
        "That two structures share a number is not a theorem about the tiling; the captions say which statements are exact and "
        "which are only side by side.\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_sp_bit.pdf}\n"
        "  \\caption{The bit at the 14th vertex. (a)~The Spectre with its flat vertex (open circle) pushed out ($s=+1$) or in "
        "($s=-1$) by $h=0.35$; the two outlines differ at one vertex, so in two edges. (b)~The area of the Spectre and of the Hat "
        "against the displacement $h$ of that vertex: the same line, of slope $a=1$, so the two values of the bit differ by "
        "$2ah$ in area and coincide at $h=0$. The bit itself is one of two states, $\\ln2$ of entropy (Section~\\ref{sec:carcassi-info}).}"
        "\\label{fig:sp-bit}\n\\end{figure}\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_sp_turning.pdf}\n"
        "  \\caption{An integer from local angles. (a)~The tangent angle of the outline against arclength for the Spectre and the Hat: "
        "the same steps in angle, at different arclengths, since only the edge lengths differ. (b)~The fourteen exterior angles, integer multiples of $30^\\circ$, "
        "one of them zero (the flat vertex); they sum to one full turn (the outline is traversed clockwise).}"
        "\\label{fig:sp-turning}\n\\end{figure}\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_sp_bkl.pdf}\n"
        "  \\caption{Where $4+\\sqrt{15}$ comes from. (a)~The Mixmaster (BKL) map $u\\mapsto u-1$ for $u\\ge2$, $u\\mapsto 1/(u-1)$ "
        "otherwise, on the orbit of $3+\\sqrt{15}$: it closes after seven epochs, five subtractions and two inversions, "
        "with multiplier $(4+\\sqrt{15})^2=\\lambda^4$. (b)~The powers of the unit $4+\\sqrt{15}$ solve $x^2-15y^2=1$, and the "
        "convergents $x_n/y_n$ approach $\\sqrt{15}$ with error falling by $(4+\\sqrt{15})^{-2}$ per step. The outline dimension "
        "$\\ln(2+\\sqrt5)/\\ln\\lambda=1.3993$ is a ratio of the log-multipliers of two closed orbits. This holds for every "
        "periodic continued fraction, so it is a fact about numbers and not about the tiling.}"
        "\\label{fig:sp-bkl}\n\\end{figure}\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_sp_e8.pdf}\n"
        "  \\caption{The $E_8$ lattice. (a)~The number of lattice vectors of squared norm $2,4,6,8$, counted by enumeration, "
        "is $240\\sigma_3(n)$. (b)~The $240$ roots as $112+128$ (integer and half-integer coordinates) and as $72+6+162$, the roots of "
        "$E_6$ and $A_2$ and the two pieces $(27,3)$ and $(\\overline{27},\\bar3)$ of the branching used in the chirality "
        "material (Appendix~\\ref{app:speculation}).}\\label{fig:sp-e8}\n\\end{figure}\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_sp_orbifold.pdf}\n"
        "  \\caption{The cusp torus modulo $\\mathbb Z/6$. (a)~The torus of the hexagonal lattice and the six points with a nontrivial "
        "stabiliser under the $60^\\circ$ rotation: one with stabiliser $6$, three with $2$, two with $3$. (b)~The Euler "
        "characteristic of the quotient, $2-\\tfrac12-\\tfrac23-\\tfrac56=0=\\chi(T^2)/6$. Sharing the group $\\mathbb Z/6$ with the "
        "fibre of a cosmological model is all the overlap the repository claims.}\\label{fig:sp-orbifold}\n\\end{figure}\n\\FloatBarrier\n")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent / "build"
    here.mkdir(exist_ok=True)
    for c_ in make(here):
        print("ok ", c_)
