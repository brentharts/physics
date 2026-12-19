"""Four figures for the Hartshorn and Romanov models, drawn from the registered models.

Each plotted number is asserted from the model before it is drawn; the assertions are returned as checks and counted in
the paper, as in pictures.py and pictures_carcassi.py. Nothing is copied from the companion repositories' figure scripts.

  fig_hr_tile     (a) the Spectre Tile(1,1) and the Hat Tile(1,sqrt 3) with the flat vertex, areas by the shoelace formula;
                  (b) the dimension of the gauge-invariant space at each level (models/gauging_monotile.py)
  fig_hr_bounds   (a) the hole radius R_n / lambda^n settling at the fixed point of the paper's recursion;
                  (b) the number of boundary configurations 2^(n-1) at fixed charge against 2^n
  fig_hr_forest   (a) the fixed links of the period-3 forest gauge in the layer z = 0 (models/forest_gauge.py);
                  (b) the number of free partners of a free link under three gauge choices, in three and four dimensions
  fig_hr_certs    (a) the proved bounds on the gauge-fixed Hessian next to the earlier bound and the lower value;
                  (b) the fixed links per plaquette of the two forest gauges

Requires matplotlib.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import sympy as sp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from models import forest_gauge as f3  # noqa: E402
from models import forest_gauge_4d as f4  # noqa: E402
from models import gauging_monotile as gm  # noqa: E402

INK = "#222222"
C = {"a": "#1b6ca8", "b": "#d98200", "c": "#7a3b8f", "g": "#8a8a8a"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})


def panel_label(ax, text):
    ax.text(-0.12, 1.04, text, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK)


# --------------------------------------------------------------------------------------------------
def figure_tile(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.3, 1]})
    s3 = sp.sqrt(3)
    for (la, lb), name, col, dx in (((1, 1), "Spectre", C["a"], 0.0), ((1, s3), "Hat", C["b"], 4.2)):
        pts, steps = gm.tile_vertices(sp.Integer(1), lb)
        P = np.array([[float(x), float(y)] for x, y in pts])
        area = abs(float(sum(pts[i][0] * pts[i + 1][1] - pts[i + 1][0] * pts[i][1] for i in range(len(pts) - 1)) / 2))
        want = float(3 + 3 * s3) if name == "Spectre" else float(8 * s3)
        assert abs(area - want) < 1e-12 and np.allclose(P[0], P[-1])
        flat = [i for i in range(len(steps) - 1) if steps[i] == steps[i + 1]]
        assert len(flat) == 1 and len(steps) == 14
        shift = np.array([dx - P[:, 0].min(), 0.0])
        Q = P + shift
        a.fill(Q[:, 0], Q[:, 1], color=col, alpha=0.18)
        a.plot(Q[:, 0], Q[:, 1], color=col, lw=1.5)
        a.plot([Q[flat[0] + 1, 0]], [Q[flat[0] + 1, 1]], "o", color=INK, ms=5)
        a.text(Q[:, 0].mean(), Q[:, 1].min() - 0.35, f"{name}, area {want:.3f}", ha="center", fontsize=8, color=INK)
    checks.append("Fig. H1(a): the Spectre Tile(1,1) and the Hat Tile(1,sqrt 3) have fourteen edges, one flat vertex each, close up, and have the shoelace areas "
                  "3 + 3 sqrt 3 and 8 sqrt 3 (models/gauging_monotile.py tile_vertices)")
    a.set_aspect("equal")
    a.axis("off")
    panel_label(a, "(a)")

    ks = np.arange(1, 8)
    dims = []
    for k in ks:
        A = sp.zeros(int(k) + 1, int(k) + 1)
        for i in range(int(k)):
            A[i, i + 1] = A[i + 1, i] = 1
        dims.append(int((A**12)[0, 0]))
    assert dims[:6] == [1, 32, 89, 122, 131, 132] and dims[6] == 132 == int(sp.catalan(6))
    checks.append("Fig. H1(b): closed 12-step walks on the paths A_2 ... A_8 are 1, 32, 89, 122, 131, 132, 132, so the dimension saturates at C_6 = 132")
    b.bar(ks, dims, color=C["a"], width=0.7)
    b.axhline(132, color=INK, lw=0.8, ls="--")
    b.set_xlabel("level $k$")
    b.set_ylabel(r"dimension of $H_k$")
    for k_, d_ in zip(ks, dims):
        b.text(k_, d_ + 3, str(d_), ha="center", fontsize=7.5, color=INK)
    b.set_ylim(0, 150)
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_hr_tile.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def figure_bounds(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    lam = float(sp.sqrt(4 + sp.sqrt(15)))
    r_, D_ = 10.0, 3.5
    rho = (r_ + D_ * lam) / (lam - 1)
    R = [0.0]
    for n in range(40):
        R.append(R[-1] + r_ * lam**n + D_ * lam ** (n + 1))
    x = np.array([R[n] / lam**n for n in range(len(R))])
    # R_n / lam^n obeys x_{n+1} = x_n / lam + r/lam + D, and tends to rho_* from below
    assert np.allclose(x[1:], x[:-1] / lam + r_ / lam + D_, rtol=1e-9)
    assert abs(x[-1] - rho) < 1e-9 and 10.97 < rho < 10.98 and np.all(np.diff(x[:16]) > 0)
    checks.append("Fig. H2(a): R_n/lam^n from R_0 = 0 obeys x' = x/lam + r/lam + D at 40 steps, rises monotonically over the first 15 steps and ends within 1e-9 of "
                  "(r + D lam)/(lam - 1) = 10.98 (lam^2 = 4 + sqrt 15, r = 10, D = 3.5)")
    a.plot(range(len(x)), x, "o-", color=C["a"], ms=3, lw=1.2)
    a.axhline(rho, color=INK, lw=0.8, ls="--")
    a.text(len(x) - 1, rho - 0.9, r"$\rho_*=10.98$", ha="right", fontsize=8, color=INK)
    a.set_xlabel("$n$")
    a.set_ylabel(r"$R_n/\lambda^n$")
    a.set_xlim(0, 20)
    panel_label(a, "(a)")

    ns = list(range(1, 11))
    even = [sum(1 for s in range(2**n) if bin(s).count("1") % 2 == 0) for n in ns]
    assert even == [2 ** (n - 1) for n in ns]
    checks.append("Fig. H2(b): the even-parity strings of n bits number 2^(n-1), counted by enumeration for n = 1 ... 10")
    b.semilogy(ns, [2**n for n in ns], "o--", color=C["g"], ms=4, lw=1, label=r"$2^n$ all strings")
    b.semilogy(ns, even, "s-", color=C["b"], ms=4, lw=1.4, label=r"$2^{n-1}$ at fixed charge")
    b.set_xlabel("cut edges $n$")
    b.set_ylabel("configurations")
    b.legend(fontsize=7.5, frameon=False, loc="upper left")
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_hr_bounds.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def _partner_count(dim, cells, period, fixed, x, a):
    """Distinct non-fixed links sharing a plaquette with link (x, a) in Z^dim."""
    u = lambda i: tuple(int(j == i) for j in range(dim))
    ad = lambda p, q, s=1: tuple(m + s * n for m, n in zip(p, q))
    part = set()
    for b_ in range(dim):
        if b_ == a:
            continue
        for s in (0, -1):
            o = ad(x, u(b_), s)
            if a < b_:
                ls = [(o, a), (ad(o, u(a)), b_), (ad(o, u(b_)), a), (o, b_)]
            else:
                ls = [(o, b_), (ad(o, u(b_)), a), (ad(o, u(a)), b_), (o, a)]
            part |= {g for g in ls if g != (x, a) and not fixed(*g)}
    return len(part)


def figure_forest(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1, 1.15]})

    fixed_links = [(x, k) for x in itertools.product(range(3), repeat=3) for k in range(3) if f3.is_fixed(x, k)]
    assert len(fixed_links) == 27 and len(f3.CELLS) * 3 - len(fixed_links) == 54
    # every site is the head of exactly one fixed link, and the head link of x is the fixed link ending at x
    heads = [f3.add(x, f3.unit(k)) for x, k in fixed_links]
    heads_cell = sorted(tuple(v % 3 for v in h) for h in heads)
    assert heads_cell == sorted(f3.CELLS)
    # the parent of x is x - e_mu(x), one step down in the coordinate sum, so a chain of parents never returns
    # the coordinate sum falls by one along every parent step (parent of x = x - e_mu(x)): a forest, no cycles
    assert all(sum(f3.add(x, f3.unit(f3.mu(x)), -1)) == sum(x) - 1 for x in f3.CELLS)
    checks.append("Fig. H3(a): the period-3 pattern fixes 27 of the 81 links of a cell, and the heads of the fixed links run over all 27 sites exactly once, nine fixed links run along each axis (in the layer z = 0 the heads of the fixed links are 6 along y and 3 along z), each parent step lowering the coordinate sum by one "
                  "(models/forest_gauge.py)")
    import collections
    assert collections.Counter(f3.MU.values()) == {0: 9, 1: 9, 2: 9}
    assert collections.Counter(f3.mu((x, y, 0)) for x in range(3) for y in range(3)) == {1: 6, 2: 3}
    L = 6
    for x in itertools.product(range(L), repeat=2):
        z = (x[0], x[1], 0)
        k = f3.mu(f3.add(z, (0, 0, 0)))
        tail = f3.add(z, f3.unit(k), -1)
        # the fixed link ends at z and starts at z - e_k: draw it when it lies in the layer
        if k < 2:
            a.annotate("", xy=(z[0], z[1]), xytext=(tail[0], tail[1]),
                       arrowprops=dict(arrowstyle="-|>", color=C["a"] if k == 0 else C["b"], lw=1.3, shrinkA=2, shrinkB=2))
        else:
            a.plot([z[0]], [z[1]], "o", color=C["c"], ms=5)
    a.plot([], [], color=C["b"], label=r"fixed $y$-link")
    a.plot([], [], "o", color=C["c"], label=r"head of a $z$-link")
    a.set_xlim(-1.4, L - 0.4)
    a.set_ylim(-1.4, L - 0.4)
    a.set_aspect("equal")
    a.set_xticks(range(L))
    a.set_yticks(range(L))
    a.set_xlabel("$x$")
    a.set_ylabel("$y$")
    a.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, handlelength=1.2)
    panel_label(a, "(a)")

    n3 = {"forest": set(), "temporal": set(), "none": set()}
    cells3 = f3.CELLS
    for x in cells3:
        for k in range(3):
            if not f3.is_fixed(x, k):
                n3["forest"].add(_partner_count(3, cells3, 3, f3.is_fixed, x, k))
            n3["none"].add(_partner_count(3, cells3, 3, lambda *g: False, x, k))
            if k < 2:
                n3["temporal"].add(_partner_count(3, cells3, 3, lambda y, c: c == 2, x, k))
    n4 = {"forest": set(), "temporal": set(), "none": set()}
    for x in f4.CELLS:
        for k in range(4):
            if not f4.is_fixed(x, k):
                n4["forest"].add(_partner_count(4, f4.CELLS, 2, f4.is_fixed, x, k))
            n4["none"].add(_partner_count(4, f4.CELLS, 2, lambda *g: False, x, k))
            if k < 3:
                n4["temporal"].add(_partner_count(4, f4.CELLS, 2, lambda y, c: c == 3, x, k))
    assert n3["forest"] == {7} and n3["temporal"] == {8} and n3["none"] == {12}
    assert n4["forest"] == {12} and n4["temporal"] == {14} and n4["none"] == {18}
    checks.append("Fig. H3(b): every free link has 7 free partners in the 3D forest gauge, 8 in temporal gauge, 12 with no gauge fixing; "
                  "and 12, 14 and 18 in four dimensions (the period-2 pattern; plaquette enumeration)")
    xs = np.arange(2)
    w = 0.25
    for i, (key, col, lab) in enumerate((("none", C["g"], "no gauge fixing"), ("temporal", C["b"], "temporal gauge"), ("forest", C["a"], "forest gauge"))):
        vals = [next(iter(n3[key])), next(iter(n4[key]))]
        b.bar(xs + (i - 1) * w, vals, w, color=col, label=lab)
        for xx, v in zip(xs + (i - 1) * w, vals):
            b.text(xx, v + 0.3, str(v), ha="center", fontsize=7.5, color=INK)
    b.set_xticks(xs)
    b.set_xticklabels([r"$\mathbb{Z}^3$", r"$\mathbb{Z}^4$"])
    b.set_ylabel("free partners of a free link")
    b.set_ylim(0, 21)
    b.legend(fontsize=7.5, frameon=False, loc="upper left")
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_hr_forest.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def figure_certs(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    from fractions import Fraction as Fr
    vals = [("lower\n(float)", float(f4.H_LOWER), C["g"]), ("proved\n$h_F$", float(f4.H_PROVED), C["a"]), ("earlier\nBBL", float(f4.H_BBL), C["b"])]
    assert f4.H_LOWER < f4.H_PROVED < f4.H_BBL and f4.H_BBL == Fr(29, 2) and f4.H_PROVED == Fr(14420001, 10**6)
    gain = float((f4.H_BBL - f4.H_PROVED) / f4.H_BBL)
    assert 0.0054 < gain < 0.0056
    checks.append("Fig. H4(a): 13.974 < 14.420001 < 29/2 (quoted values of models/forest_gauge_4d.py); the proved bound is 0.55 percent below 29/2")
    for i, (lab, v, col) in enumerate(vals):
        a.plot([i, i], [13.9, v], color=col, lw=6, solid_capstyle="butt")
        a.text(i, v + 0.02, f"{v:.6g}", ha="center", fontsize=7.5, color=INK)
    a.set_xticks(range(3))
    a.set_xticklabels([v[0] for v in vals], fontsize=8)
    a.set_ylim(13.9, 14.62)
    a.set_ylabel(r"bound on the Hessian")
    panel_label(a, "(a)")

    c3 = {1: 0, 2: 0}
    for x in f3.CELLS:
        for k in range(3):
            for l in range(k + 1, 3):
                n = sum(f3.is_fixed(*g) for g in [(x, k), (f3.add(x, f3.unit(k)), l), (f3.add(x, f3.unit(l)), k), (x, l)])
                c3[n] += 1
    c4 = {1: 0}
    for x in f4.CELLS:
        for k in range(4):
            for l in range(k + 1, 4):
                n = sum(f4.is_fixed(*g) for g in f4.plaquette_links(x, k, l))
                c4[n] = c4.get(n, 0) + 1
    assert c3 == {1: 54, 2: 27} and c4 == {1: 96}
    checks.append("Fig. H4(b): of the 81 plaquettes of a 3D cell 54 contain one fixed link and 27 two; all 96 plaquettes of a 4D cell contain exactly one")
    b.bar([0, 1], [c3[1], c4[1]], color=C["a"], width=0.5, label="one fixed link")
    b.bar([0], [c3[2]], bottom=[c3[1]], color=C["b"], width=0.5, label="two fixed links")
    for xx, v, bot in ((0, c3[1], 0), (0, c3[2], c3[1]), (1, c4[1], 0)):
        b.text(xx, bot + v / 2, str(v), ha="center", va="center", fontsize=8, color="white")
    b.set_xticks([0, 1])
    b.set_xticklabels([r"$\mathbb{Z}^3$ (81)", r"$\mathbb{Z}^4$ (96)"])
    b.set_ylabel("plaquettes per cell")
    b.legend(fontsize=7.5, frameon=False, loc="upper right")
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_hr_certs.pdf")
    plt.close(fig)


def make(out: Path) -> list[str]:
    checks: list[str] = []
    figure_tile(out, checks)
    figure_bounds(out, checks)
    figure_forest(out, checks)
    figure_certs(out, checks)
    return checks


def section(n_checks: int) -> str:
    """The subsection of the concise paper that holds these figures."""
    return (
        "\\section{Four figures for the Hartshorn--Romanov models}\\label{sec:hr-figures}\n"
        "The figures below are computed from the registered models of the monotile and of the forest gauge, and every "
        f"plotted number is asserted before it is drawn ({n_checks} checks, counted in the totals). "
        "Figure~\\ref{fig:hr-tile} shows the tile and the levels of the gauge-invariant space, "
        "Figure~\\ref{fig:hr-bounds} the bound on a hole and the count behind the boundary bound, "
        "Figure~\\ref{fig:hr-forest} the fixed links of the forest gauge and what they do to the number of partners, and "
        "Figure~\\ref{fig:hr-certs} the bounds on the Hessian and the plaquette types.\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_hr_tile.pdf}\n"
        "  \\caption{The tile and the levels. (a)~The Spectre, $\\mathrm{Tile}(1,1)$, and the Hat, $\\mathrm{Tile}(1,\\sqrt3)$: fourteen "
        "edges each, one flat vertex (dot), areas $3+3\\sqrt3$ and $8\\sqrt3$. (b)~Dimension of the gauge-invariant space of twelve "
        "spin-$\\tfrac12$ punctures at level $k$, the closed twelve-step walks on a path; it reaches the Catalan number $132$.}"
        "\\label{fig:hr-tile}\n\\end{figure}\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_hr_bounds.pdf}\n"
        "  \\caption{Two bounds. (a)~The ratio $R_n/\\lambda^n$ of the radius of a hole to the length factor, from the recursion "
        "$R_{n+1}=R_n+r\\lambda^n+D\\lambda^{n+1}$ with $r=10$, $D=3.5$: it rises to the fixed point $10.98$. (b)~Configurations "
        "of the parities of $n$ cut edges: $2^n$ in all and $2^{n-1}$ at fixed enclosed charge, so the entropy is at most "
        "$(n-1)\\ln2$.}\\label{fig:hr-bounds}\n\\end{figure}\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_hr_forest.pdf}\n"
        "  \\caption{The forest gauge. (a)~The fixed links of the period-3 pattern in the layer $z=0$: arrows are fixed links "
        "along $y$ (no fixed link along $x$ ends in this layer), a dot is a site whose fixed link runs along $z$. (b)~The number of free partners of a free link, "
        "that is of free links sharing a plaquette with it, with no gauge fixing, in temporal gauge and in the forest gauge, in "
        "three and four dimensions.}\\label{fig:hr-forest}\n\\end{figure}\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_hr_certs.pdf}\n"
        "  \\caption{Bounds and plaquettes. (a)~The quoted bounds on the gauge-fixed Hessian in four dimensions: the proved "
        "$14.420001$ lies between the floating-point value $13.974$ and the earlier bound $29/2$. (b)~Plaquettes of a period cell "
        "by the number of fixed links they contain: $54$ with one and $27$ with two in three dimensions, all $96$ with exactly one in "
        "four.}\\label{fig:hr-certs}\n\\end{figure}\n\\FloatBarrier\n")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent / "build"
    here.mkdir(exist_ok=True)
    for c_ in make(here):
        print("ok ", c_)
