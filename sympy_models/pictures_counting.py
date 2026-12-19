"""Five figures on counting: fluctuations in windows, the Chair44 slices, the Spectre -> Hat flow, and relative descriptions.

Drawn from models/hyperuniform_counting.py, models/chair44_slices.py, models/flow_spectre_hat.py and models/adlam_kastner.py.
Each plotted number is asserted before it is drawn; the assertions are returned as checks and counted in the paper.

  fig_ct_variance    (a) variance of the count in a window in one dimension: independent points, the integers, the Fibonacci chain;
                     (b) the square lattice in a disc against independent points
  fig_ct_window      (a) sharp against Gaussian window on the integers; (b) the entropy of the count, one bit at most
  fig_ct_chair       (a) a slice of the depth-3 Chair44 patch; (b) boundary faces, contacts and the orientation sum per chair
  fig_ct_flow        (a) the two outlines of the Spectre -> Hat flow at three values of tau; (b) the two area sheets closing
  fig_ct_relational  (a) the entropy of a system relative to two observers, and the conjugate-basis statistics;
                     (b) the mutual information that a reference of finite spread induces between independent systems

Requires matplotlib.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from document import cite, esc  # noqa: E402
from models import chair44_slices as c44  # noqa: E402
from models import flow_spectre_hat as fl  # noqa: E402
from models import hyperuniform_counting as hu  # noqa: E402

INK = "#222222"
C = {"a": "#1b6ca8", "b": "#d98200", "c": "#7a3b8f", "r": "#b3282d", "g": "#8a8a8a"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
LEG = dict(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))


def panel_label(ax, text):
    ax.text(-0.12, 1.04, text, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK)


def figure_variance(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    Ls = np.array([2.5 * 1.6**k for k in range(17)])
    x = hu.fibonacci_chain(400000)
    rho = (len(x) - 1) / (x[-1] - x[0])
    vf = np.array([np.var(hu.window_counts(x, L)) for L in Ls])
    frac = Ls - np.floor(Ls)
    vl = frac * (1 - frac)
    ints = np.arange(0, 12000, dtype=float)
    vl_direct = np.array([np.var(hu.window_counts(ints, L, 20001)) for L in Ls])
    assert np.allclose(vl, vl_direct, atol=2e-3) and vl.max() <= 0.25 and vf.max() < 0.3
    checks.append("Fig. C1(a): at 17 window lengths from 2.5 to 4600 the variance on the integers is f(1 - f) <= 1/4 (direct count, to 2e-3) and on the "
                  "Fibonacci chain below 0.3, while rho L reaches 3300")
    a.loglog(Ls, rho * Ls, color=INK, lw=1.3, label=r"independent points, $\rho L$")
    a.loglog(Ls, np.maximum(vf, 1e-3), "o-", color=C["a"], ms=3, lw=1, label="Fibonacci chain")
    a.loglog(Ls, np.maximum(vl, 1e-3), "s-", color=C["b"], ms=3, lw=1, label="integers, $f(1-f)$")
    a.axhline(0.25, color=C["g"], lw=0.8, ls="--")
    a.set_xlabel("window length $L$")
    a.set_ylabel("variance of the count")
    a.legend(ncol=2, **LEG)
    panel_label(a, "(a)")

    Rs = np.linspace(3, 40, 60)
    res = [hu.disc_variance(R) for R in Rs]
    v = np.array([r[0] for r in res])
    slope_all = np.polyfit(np.log(Rs), np.log(v), 1)[0]
    assert 0.6 < slope_all < 1.4 and np.all(v < math.pi * Rs**2 / 4)
    checks.append("Fig. C1(b): the variance of the count of Z^2 in a disc at 60 radii from 3 to 40 has a fitted exponent between 0.6 and 1.4 and is everywhere "
                  "below a quarter of pi R^2")
    b.loglog(Rs, math.pi * Rs**2, color=INK, lw=1.3, label=r"independent points, $\pi R^2$")
    b.loglog(Rs, v, ".", color=C["a"], ms=4, label=r"$\mathbb{Z}^2$ in a disc")
    c0 = np.exp(np.mean(np.log(v) - np.log(Rs)))
    b.loglog(Rs, c0 * Rs, color=C["a"], lw=0.9, ls="--", label=r"$\propto R$")
    b.set_xlabel("radius $R$")
    b.set_xticks([3, 10, 30])
    b.set_xticklabels(["3", "10", "30"])
    b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set_ylabel("variance of the count")
    b.legend(ncol=3, columnspacing=0.8, handlelength=1.2, **LEG)
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_ct_variance.pdf")
    plt.close(fig)


def figure_window(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    Rs = np.linspace(0.15, 1.0, 30)
    smooth = np.array([float(hu.gaussian_window_variance(R)) for R in Rs])
    ratio = smooth[-1] / (4 * math.pi * Rs[-1] ** 2 * math.exp(-4 * math.pi**2 * Rs[-1] ** 2))
    assert np.all(np.diff(smooth[5:]) < 0) and abs(ratio - 1) < 1e-6 and smooth[-1] < 1e-15
    checks.append("Fig. C2(a): the Gaussian-window variance on the integers decreases for R > 0.3, equals its leading term 4 pi R^2 exp(-4 pi^2 R^2) at R = 1 "
                  "(to 1e-6) and is below 1e-15 there; the Poisson value R sqrt(pi) is 1.77")
    a.semilogy(Rs, Rs * math.sqrt(math.pi), color=INK, lw=1.3, label=r"independent points, $R\sqrt{\pi}$")
    a.semilogy(Rs, smooth, color=C["a"], lw=1.5, label="integers, Gaussian window")
    a.axhline(0.25, color=C["b"], lw=1.2, ls="--", label="integers, sharp window (max)")
    a.set_xlabel("window width $R$")
    a.set_ylabel("variance")
    a.set_ylim(1e-17, 10)
    a.legend(ncol=1, **{**LEG, "bbox_to_anchor": (0.5, -0.24)})
    panel_label(a, "(a)")

    f = np.linspace(1e-4, 1 - 1e-4, 400)
    H = -f * np.log(f) - (1 - f) * np.log(1 - f)
    assert abs(H.max() - math.log(2)) < 1e-4 and abs(f[np.argmax(H)] - 0.5) < 2e-3
    Ls = np.array([1, 10, 100, 1000.0])
    gauss = 0.5 * np.log(2 * math.pi * math.e * Ls)
    assert np.all(np.diff(gauss) > 1.15) and np.allclose(np.diff(gauss), 0.5 * math.log(10))
    checks.append("Fig. C2(b): the entropy of the lattice count, -f ln f - (1-f) ln(1-f), peaks at ln 2 at f = 1/2; the Gaussian entropy of a Poisson count, "
                  "(1/2) ln(2 pi e L), rises by (1/2) ln 10 per decade of L")
    b.plot(f, H, color=C["a"], lw=1.5, label="integers: entropy of the count")
    b.axhline(math.log(2), color=C["g"], lw=0.8, ls="--")
    b.text(0.02, math.log(2) + 0.05, r"$\ln 2$", fontsize=8, color=INK)
    for L, g_ in zip(Ls, gauss):
        b.axhline(g_, color=INK, lw=0.8, ls=":")
        b.text(0.98, g_ + 0.05, f"independent, $L={L:g}$", ha="right", fontsize=7, color=INK)
    b.set_xlabel("fractional part $f$ of the window length")
    b.set_ylabel("entropy of the count (nats)")
    b.set_ylim(0, 5.3)
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_ct_window.pdf")
    plt.close(fig)


def figure_chair(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4))
    n = 3
    own = c44.patch(n)
    z0 = 1
    sl = {(c[0], c[1]): i for c, i in own.items() if c[2] == z0}
    sizes = {}
    for i in sl.values():
        sizes[i] = sizes.get(i, 0) + 1
    assert set(sizes.values()) == {3, 4} and len(sl) == 4 * 4**n
    n_sq, n_L = sum(1 for v in sizes.values() if v == 4), sum(1 for v in sizes.values() if v == 3)
    assert 4 * n_sq + 3 * n_L == 256 and (n_sq, n_L) == (16, 64)
    checks.append("Fig. C3(a): the slice z = 1 of the depth-3 Chair44 patch has 256 cells in 16 squares and 64 L-trominoes, the two cross-sections of a chair")
    for (x, y), i in sl.items():
        a.add_patch(Rectangle((x, y), 1, 1, fc=C["b"] if sizes[i] == 3 else C["a"], ec="none", alpha=0.85 if sizes[i] == 3 else 0.25))
        for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            if sl.get((x + dx, y + dy)) != i:
                x0, y0 = x + (dx == 1), y + (dy == 1)
                a.plot([x0, x0 + (dy != 0)], [y0, y0 + (dx != 0)], color=INK, lw=0.6)
    a.set_xlim(-0.5, 16.5)
    a.set_ylim(-0.5, 16.5)
    a.set_aspect("equal")
    a.axis("off")
    panel_label(a, "(a)")

    ns = [1, 2, 3, 4]
    bf, ct, i0 = [], [], []
    for m in ns:
        o = c44.patch(m)
        faces, pairs = 0, set()
        for c, i in o.items():
            for ax in range(3):
                for sd in (-1, 1):
                    d = list(c)
                    d[ax] += sd
                    j = o.get(tuple(d))
                    if j is None:
                        faces += 1
                    elif j != i:
                        pairs.add((min(i, j), max(i, j)))
        s = c44.notch_sum(m)
        bf.append(faces / 8**m)
        ct.append(len(pairs) / 8**m)
        i0.append(sum(v * v for v in s) / 8**m)
    assert np.allclose(bf, [24 * 0.5**m for m in ns]) and np.allclose(i0, [3 * 0.5**m for m in ns])
    assert np.allclose(ct, [29 / 8 - 3 * 0.5**m - 8.0**-m for m in ns])
    checks.append("Fig. C3(b): per chair, at depths 1-4, the boundary faces are 24 x 2^-n, the orientation sum squared 3 x 2^-n, and the contacts "
                  "29/8 - 3 x 2^-n - 8^-n, by enumeration")
    b.semilogy(ns, bf, "o-", color=C["a"], ms=4, label="boundary faces per chair")
    b.semilogy(ns, i0, "s-", color=C["r"], ms=4, label=r"$|\sum$ notch$|^2$ per chair")
    b.semilogy(ns, ct, "^-", color=C["b"], ms=4, label="contacts per chair")
    b.axhline(29 / 8, color=C["g"], lw=0.8, ls="--")
    b.axhline(3, color=INK, lw=0.8, ls=":")
    b.text(4, 3 * 0.8, "independent\norientations: 3", ha="right", va="top", fontsize=7, color=INK)
    b.set_xticks(ns)
    b.set_xlabel("depth $n$")
    b.legend(ncol=2, columnspacing=0.8, **LEG)
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_ct_chair.pdf")
    plt.close(fig)


def figure_flow(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})
    w0 = 60.0
    dx = 0.0
    for tau in (0.0, 0.5, 1.0):
        Pp, h, k = fl.outline(tau, +1, w0)
        Pm = fl.outline(tau, -1, w0)[0]
        assert fl.is_simple(Pp) and fl.is_simple(Pm)
        assert abs(abs(fl.signed_area(Pp)) - abs(fl.signed_area(Pm)) - 2 * h) < 1e-12
        sh = np.array([dx - Pp[:, 0].min(), 0])
        for P, col in ((Pp, C["a"]), (Pm, C["r"])):
            Q = np.vstack([P, P[:1]]) + sh
            a.plot(Q[:, 0], Q[:, 1], color=col, lw=1.2)
        a.text((Pp + sh)[:, 0].mean(), Pp[:, 1].min() - 0.45, f"$\\tau={tau:g}$", ha="center", fontsize=8, color=INK)
        dx += (Pp[:, 0].max() - Pp[:, 0].min()) + 0.7
    assert np.allclose(fl.outline(1.0, +1, w0)[0], fl.outline(1.0, -1, w0)[0])
    checks.append("Fig. C4(a): at omega_0 = 60 degrees and tau = 0, 0.5, 1 both outlines are simple, their areas differ by 2 a h, and at tau = 1 they coincide")
    a.plot([], [], color=C["a"], label="$s=+1$")
    a.plot([], [], color=C["r"], label="$s=-1$")
    a.set_aspect("equal")
    a.axis("off")
    a.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)
    panel_label(a, "(a)")

    taus = np.linspace(0, 1, 101)
    bb = 1 + (math.sqrt(3) - 1) * taus
    A0 = 2 * math.sqrt(3) + 3 * bb + math.sqrt(3) * bb**2
    hh = np.tan(math.radians(w0) * (1 - taus) / 2)
    num = np.array([[abs(fl.signed_area(fl.outline(t, sg, w0)[0])) for t in taus] for sg in (+1, -1)])
    assert np.allclose(num[0], A0 + hh, atol=1e-10) and np.allclose(num[1], A0 - hh, atol=1e-10)
    assert abs(num[0][-1] - 8 * math.sqrt(3)) < 1e-10 and np.all(np.diff(hh) < 0)
    checks.append("Fig. C4(b): at 101 values of tau the shoelace areas of the two outlines are A(1, b) +- h with h = tan(omega/2), h decreasing to 0, and both "
                  "end at 8 sqrt 3")
    b.plot(taus, num[0], color=C["a"], lw=1.5, label="area, $s=+1$")
    b.plot(taus, num[1], color=C["r"], lw=1.5, label="area, $s=-1$")
    b.set_xlabel(r"$\tau$ (Spectre $\to$ Hat)")
    b.set_ylabel("area")
    b2 = b.twinx()
    b2.spines["right"].set_visible(True)
    b2.plot(taus, 2 * hh, color=INK, lw=1, ls="--")
    b2.set_ylabel("difference $2ah$ (dashed)")
    b2.set_ylim(0, 2.6)
    b.legend(ncol=2, **LEG)
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_ct_flow.pdf")
    plt.close(fig)


def figure_relational(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    th = np.linspace(1e-3, math.pi / 2 - 1e-3, 300)
    p = np.cos(th) ** 2
    S = -p * np.log(p) - (1 - p) * np.log(1 - p)
    psame = []
    plus, minus = np.array([1, 1]) / math.sqrt(2), np.array([1, -1]) / math.sqrt(2)
    for t in th:
        psi = np.array([math.cos(t), 0, 0, math.sin(t)])
        psame.append(sum((np.kron(u, u) @ psi) ** 2 for u in (plus, minus)))
    psame = np.array(psame)
    assert np.allclose(psame, 0.5 + np.cos(th) * np.sin(th)) and abs(S.max() - math.log(2)) < 1e-4
    rho_S_eigs = np.array([np.linalg.eigvalsh(np.outer(v, v).reshape(2, 2, 2, 2).trace(axis1=1, axis2=3))
                           for v in (np.array([math.cos(t), 0, 0, math.sin(t)]) for t in th[::30])])
    assert np.allclose(rho_S_eigs.max(axis=1), np.maximum(p[::30], 1 - p[::30]))
    checks.append("Fig. C5(a): for a|00> + b|11> at 300 angles the conjugate-basis agreement is 1/2 + ab, the reduced state of S has eigenvalues a^2, b^2 "
                  "(partial trace at 10 angles) and its entropy peaks at ln 2")
    a.plot(p, S, color=C["a"], lw=1.5, label="entropy of $S$ relative to Wigner")
    a.plot(p, 0 * p, color=C["b"], lw=1.5, label="relative to the friend")
    a.plot(p, psame, color=C["c"], lw=1.3, ls="--", label=r"$P$(same), conjugate basis")
    a.axhline(0.5, color=C["g"], lw=0.8, ls=":")
    a.text(0.5, 0.52, "mixture: 1/2", ha="center", fontsize=7, color=INK)
    a.axhline(math.log(2), color=C["g"], lw=0.8, ls=":")
    a.text(0.02, math.log(2) + 0.02, r"$\ln 2$", fontsize=7.5, color=INK)
    a.set_xlabel("$a^2$")
    a.set_ylim(-0.03, 1.08)
    a.legend(ncol=1, **{**LEG, "bbox_to_anchor": (0.5, -0.24)})
    panel_label(a, "(a)")

    s1 = np.linspace(0, 3, 200)
    for s2, col in ((1.0, C["a"]), (2.0, C["b"])):
        I = 0.5 * np.log((s1**2 + s2**2) ** 2 / ((s1**2 + s2**2) ** 2 - s1**4))
        cov = np.array([[1, 0, 0], [-1, 1, 0], [-1, 0, 1]])
        for sv in (0.5, 1.0, 2.5):
            Sg = cov @ np.diag([sv**2, s2**2, s2**2]) @ cov.T
            rel = Sg[1:, 1:]
            direct = 0.5 * math.log(rel[0, 0] * rel[1, 1] / np.linalg.det(rel))
            assert abs(direct - np.interp(sv, s1, I)) < 1e-3
        assert I[0] == 0 and np.all(np.diff(I) > 0)
        b.plot(s1, I, color=col, lw=1.5, label=f"$\\sigma_2=\\sigma_3={s2:g}$")
    assert abs(0.5 * math.log(4 / 3) - np.interp(1.0, s1, 0.5 * np.log((s1**2 + 1) ** 2 / ((s1**2 + 1) ** 2 - s1**4)))) < 1e-4
    checks.append("Fig. C5(b): the mutual information of two positions relative to a reference of spread sigma_1 is 0 at sigma_1 = 0, increases with it, equals "
                  "(1/2) ln(4/3) for unit spreads, and matches the covariance computed from the linear map at three values")
    b.axhline(0.5 * math.log(4 / 3), color=C["g"], lw=0.8, ls=":")
    b.set_xlabel(r"spread of the reference, $\sigma_1$")
    b.set_ylabel("mutual information (nats)")
    b.legend(ncol=2, **LEG)
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_ct_relational.pdf")
    plt.close(fig)


def make(out: Path) -> list[str]:
    checks: list[str] = []
    figure_variance(out, checks)
    figure_window(out, checks)
    figure_chair(out, checks)
    figure_flow(out, checks)
    figure_relational(out, checks)
    return checks


def section(n_checks: int, by_key) -> str:
    """The section of the concise paper for the counting models: the statements, then the figures."""
    def show(key):
        eq = by_key[key]
        n = len(eq.verified)
        return (f"\\noindent {esc(eq.title)}{cite(eq.cites)} \\textit{{({n} check{'s' if n != 1 else ''}).}}\n"
                f"\\begin{{equation}}\\label{{ceq:{eq.key}}}\n  {eq.latex(multiline=True)}\n\\end{{equation}}\n")

    def fig(name, label, caption):
        return (f"\\begin{{figure}}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{{build/{name}.pdf}}\n"
                f"  \\caption{{{caption}}}\\label{{{label}}}\n\\end{{figure}}\n\n")

    return (
        "\\section{Counting in windows: volume laws, boundary laws and the Chair44}\\label{sec:counting}\n"
        "Carcassi's derivation measures a region of state space by a count, and independent parts add. The companion repository of "
        "the monotile~\\cite{spectre-monotile-py} asks a question of the same kind about tilings: how much does the content of a window "
        "fluctuate when the window is moved? For independent points the variance of the count grows with the volume; for an ordered set "
        "it grows with the boundary, and the set is called hyperuniform. This section checks the textbook cases and three exact "
        "statements about the Chair44 hierarchy and the Spectre--Hat flow, recomputed here "
        f"(the figures add {n_checks} checks). None of it tests the aperiodicity of a tiling.\n\n"
        "\\paragraph{Volume law and boundary law.} The count of independent points is Poisson. On a lattice in one dimension the "
        "count in a window is one bit, and the Fibonacci chain, a projection of a lattice, keeps a bounded fluctuation.\n"
        + show("huc_volume_law") + show("huc_lattice_bit") + show("huc_fibonacci") + show("huc_disc") +
        "\\paragraph{The sharp edge.} The bounded variance comes from the edges of the window. A Gaussian window, the one of least "
        "spread in position and wavenumber together (Section~\\ref{sec:carcassi-momentum}), removes it. This is how the question of "
        "diffraction from a sharp-edged tile is best put: the edge, not the order, carries the slow tail.\n"
        + show("huc_smooth_window") +
        "\\paragraph{The Chair44 patch.} The eight child poses of Tsiokos's chair~\\cite{tsiokos-chair44} generate the hierarchy. The "
        "boundary and contact counts that the knowledge base quoted are recomputed, and so are the slices, the projection and the sum of the "
        "orientations, which grows like a boundary.\n"
        + show("c44_patch") + show("c44_slices") + show("c44_orientation") +
        "\\paragraph{The Spectre--Hat flow.} With the repository's definition of the flow, the bit at the 14th vertex is an area, "
        "and the flow merges its two values at the Hat.\n"
        + show("fsh_flow") + show("fsh_valid") + "\n"
        + fig("fig_ct_variance", "fig:ct-variance",
              "Fluctuations of a count. (a)~One dimension: the variance of the number of points in a window of length $L$ for independent "
              "points (a volume law), the integers ($f(1-f)\\le\\tfrac14$, dashed bound) and the Fibonacci chain (bounded). "
              "(b)~The square lattice in a disc: the variance scatters about a line proportional to the perimeter, far below $\\pi R^2$.")
        + fig("fig_ct_window", "fig:ct-window",
              "The edge of the window. (a)~On the integers a sharp window has variance up to $\\tfrac14$ at any size; a Gaussian "
              "window has $4\\pi R^2e^{-4\\pi^2R^2}$, far below the value for independent points. (b)~The entropy of the count on the "
              "integers never exceeds $\\ln2$, one bit, while for independent points it grows as $\\tfrac12\\ln L$.")
        + fig("fig_ct_chair", "fig:ct-chair",
              "The Chair44 hierarchy. (a)~The slice $z=1$ of the depth-3 patch: 16 squares (blue) and 64 L-trominoes (orange), the two cross-sections "
              "of a chair. (b)~Per chair: boundary faces $24\\cdot2^{-n}$ and the squared sum of the notch vectors $3\\cdot2^{-n}$ both fall, "
              "against the value $3$ for independent orientations, while the contacts tend to $29/8$ (dashed).")
        + fig("fig_ct_flow", "fig:ct-flow",
              "The Spectre--Hat flow with $\\omega_0=60^\\circ$. (a)~The outlines for the two values of the bit at $\\tau=0,\\tfrac12,1$; at the "
              "Hat they are one polygon. (b)~The two areas $A(1,b)\\pm h$ and their difference $2ah$, which closes at $\\tau=1$: two states "
              "become one.")
        + fig("fig_ct_relational", "fig:ct-relational",
              "Relative descriptions (Section~\\ref{sec:carcassi-philosophy}). (a)~Wigner's friend: the entropy of the system is zero relative to "
              "the friend and up to $\\ln2$ relative to Wigner; in the conjugate basis the records agree with probability $\\tfrac12+ab$, which a "
              "mixture cannot give. (b)~Positions relative to a reference of spread $\\sigma_1$: two independent systems acquire mutual "
              "information, zero only for a sharp reference.")
        + "\\FloatBarrier\n")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent / "build"
    here.mkdir(exist_ok=True)
    for c_ in make(here):
        print("ok ", c_)
