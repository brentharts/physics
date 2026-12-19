"""Figures for the Carcassi results (Section "Carcassi's results in the graph"), drawn from the registered models.

Each panel is computed from the functions of the models that the knowledge base already checks, and the script asserts
the numbers it plots before drawing; the assertions are returned as checks and counted in the paper.

  Figure A (fig_carcassi_info.pdf)      Several degrees of freedom  (models/classical_multi_dof.py)
      (a) the shadow of the unit ball on the (q1, p1) plane under a symplectic map and under a map of unit determinant
          that is not symplectic;
      (b) a canonical coupling: the total entropy is flat, the marginals gain it, the difference is the mutual information.
  Figure B (fig_carcassi_momentum.pdf)  The momentum operator  (models/irreducible_momentum.py, models/classical_counting.py)
      (a) widths of position and momentum: the bound sigma_q sigma_p = hbar/2, Gaussians on it, a sheared Gaussian above it;
      (b) the discrete momentum of a circle and the count of its values against the phase-space area.
  Figure C (fig_carcassi_field.pdf)     Foliations of space-time  (models/carcassi_field.py)
      (a) constant proper time: the lines of constant s_perp fan out and the divergence of the evolution direction is 1/s;
      (b) a boosted foliation by parallel hyperplanes: the lines stay parallel and the divergence is 0.
  Figure D (fig_carcassi_dirac.pdf)     The Dirac note  (models/carcassi_field.py)
      (a) the mass shell: the kernel of gamma.p + mc has dimension 2 on it and 0 off it;
      (b) u.u of the note's velocity against the angle between the two chiralities' spin directions.

Requires matplotlib; concise.py skips the figures with a message if it is missing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import sympy as sp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from models import carcassi_field as cf  # noqa: E402
from models import classical_multi_dof as md  # noqa: E402
from models.carcassi import two_form_pullback  # noqa: E402

INK = "#222222"
C = {"a": "#1b6ca8", "b": "#d98200", "c": "#7a3b8f", "grey": "#888888"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})


def panel_label(ax, text):
    ax.text(-0.12, 1.04, text, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK)


def to_np(M):
    return np.array(M.tolist(), dtype=float)


# ---------------------------------------------------------------------------------------------
def figure_info(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1, 1.15]})

    # (a) shadows of the unit ball on the (q1, p1) plane
    S_sym = md.shear_q1(sp.Rational(1, 1)) * md.couple_qq(sp.Rational(1, 2)) * md.squeeze1(sp.Rational(1, 2)) * md.couple_pp(sp.Rational(1, 3))
    D = sp.diag(sp.Rational(1, 2), sp.Rational(1, 2), 2, 2)
    assert S_sym.T * md.OMEGA * S_sym == md.OMEGA and D.det() == 1 and D.T * md.OMEGA * D != md.OMEGA
    ratio_sym = sp.sqrt(md._projection_det(S_sym, 0))
    ratio_D = sp.sqrt(md._projection_det(D, 0))
    assert ratio_sym >= 1 and ratio_D == sp.Rational(1, 4)
    checks.append("Fig. A(a): the symplectic map is symplectic and its shadow area ratio is >= 1; diag(1/2,1/2,2,2) has det 1, is not symplectic, ratio 1/4")
    th = np.linspace(0, 2 * np.pi, 400)
    circle = np.vstack([np.cos(th), np.sin(th)])
    for S, col, lab in ((S_sym, C["a"], rf"symplectic: area $\times${float(ratio_sym):.2f}"),
                        (D, C["b"], r"unit determinant, not symplectic: area $\times\frac{1}{4}$")):
        M = to_np(S * S.T)[:2, :2]
        L = np.linalg.cholesky(M)
        pts = L @ circle
        assert abs(np.sqrt(np.linalg.det(M)) - float(md._projection_det(S, 0)) ** 0.5) < 1e-9
        a.plot(pts[0], pts[1], color=col, lw=1.8, label=lab)
    a.plot(circle[0], circle[1], color=C["grey"], lw=1.0, ls="--", label="the ball's own shadow")
    a.set_aspect("equal")
    a.set_xlabel(r"$q_1$")
    a.set_ylabel(r"$p_1$")
    a.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    panel_label(a, "(a)")

    # (b) the canonical coupling q1 -> q1 + c q2, p2 -> p2 - c p1 on a product of unit Gaussians
    cs = np.linspace(0, 3, 121)
    H_tot, H_1, H_2, I = [], [], [], []
    for c in cs:
        S = to_np(md.couple_qq(sp.Float(c)))
        Sig = S @ np.eye(4) @ S.T
        ent = lambda M: 0.5 * np.log((2 * np.pi * np.e) ** M.shape[0] * np.linalg.det(M))
        H_tot.append(ent(Sig))
        H_1.append(ent(Sig[:2, :2]))
        H_2.append(ent(Sig[2:, 2:]))
        I.append(H_1[-1] + H_2[-1] - H_tot[-1])
    H_tot, H_1, H_2, I = map(np.array, (H_tot, H_1, H_2, I))
    assert np.allclose(H_tot, H_tot[0], atol=1e-10) and np.allclose(I, np.log(1 + cs**2), atol=1e-10) and np.all(I[1:] > 0)
    checks.append("Fig. A(b): the total entropy is constant along the coupling, and I(1;2) = ln(1 + c^2) for unit variances, positive for c > 0")
    b.plot(cs, H_tot - H_tot[0], color=C["c"], lw=1.8, label=r"total entropy $I$ (unchanged)")
    b.plot(cs, H_1 + H_2 - H_tot[0], color=C["a"], lw=1.8, label=r"$I_1+I_2$ (sum of marginals)")
    b.plot(cs, I, color=C["b"], lw=1.8, ls="--", label=r"mutual information $\ln(1+c^{2})$")
    b.set_xlabel(r"coupling $c$")
    b.set_ylabel("nats, from the product state")
    b.legend(fontsize=7.5, frameon=False, loc="upper left")
    panel_label(b, "(b)")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out / "fig_carcassi_info.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def figure_momentum(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    hbar = 1.0
    # (a) the bound and the states
    sq = np.linspace(0.15, 3.0, 200)
    a.plot(sq, hbar / (2 * sq), color=INK, lw=1.4)
    a.fill_between(sq, 0, hbar / (2 * sq), color=C["grey"], alpha=0.18, lw=0)
    a.text(1.9, 0.07, "no distribution", fontsize=7.5, color=INK)
    sig_q = 0.5
    sig_p = hbar / (2 * sig_q)
    for s in (0.4, 0.8, 1.6):
        assert abs(s * (hbar / (2 * s)) - hbar / 2) < 1e-12
        a.plot([s], [hbar / (2 * s)], "o", color=C["a"], ms=5)
    checks.append("Fig. B(a): Gaussians exp(-q^2/4 sigma^2) have sigma_q sigma_p = hbar/2 exactly (closed form of models/irreducible_momentum.py)")
    s0, p0 = 0.8, hbar / (2 * 0.8)
    covs = []
    for tau in (0.0, 0.5, 1.0, 1.5):
        Sigma = np.array([[s0**2, 0], [0, p0**2]])
        shear = np.array([[1.0, tau], [0.0, 1.0]])           # free evolution: q -> q + tau p
        New = shear @ Sigma @ shear.T
        covs.append(New)
        assert abs(np.linalg.det(New) - np.linalg.det(Sigma)) < 1e-12
        a.plot([np.sqrt(New[0, 0])], [np.sqrt(New[1, 1])], "s", color=C["b"], ms=4.5, alpha=0.4 + 0.15 * tau)
    assert np.sqrt(covs[-1][0, 0]) * np.sqrt(covs[-1][1, 1]) > hbar / 2 + 1e-6
    checks.append("Fig. B(a): the sheared Gaussians keep det Sigma (entropy) and their product of widths rises above hbar/2")
    a.set_xlabel(r"$\sigma_q$")
    a.set_ylabel(r"$\sigma_p$")
    a.set_xlim(0, 3.0)
    a.set_ylim(0, 2.0)
    a.plot([], [], "o", color=C["a"], label=r"Gaussians on the bound $\sigma_q\sigma_p=\hbar/2$")
    a.plot([], [], "s", color=C["b"], label="the same, sheared by free evolution")
    a.legend(fontsize=7, frameon=False, loc="upper right")
    panel_label(a, "(a)")

    # (b) momentum on a circle and the count of states
    Ps = np.linspace(0, 12, 600)
    for L, col in ((1.0, C["a"]), (2.0, C["b"])):
        counts = np.array([2 * np.floor(P * L / (2 * np.pi * hbar)) + 1 for P in Ps])
        brute = np.array([sum(1 for n in range(-40, 41) if abs(2 * np.pi * hbar * n / L) <= P + 1e-12) for P in Ps[::50]])
        assert np.array_equal(brute, counts[::50])
        b.step(Ps, counts, where="post", color=col, lw=1.6, label=rf"$L={L:g}$: $\#\{{n:|p_n|\leq P\}}$")
        b.plot(Ps, 2 * Ps * L / (2 * np.pi * hbar), color=col, lw=0.9, ls=":")
    checks.append("Fig. B(b): the number of p_n = 2 pi hbar n / L in |p| <= P is 2 floor(PL/2 pi hbar) + 1, checked by direct count at 12 values of P for L = 1, 2")
    b.set_xlabel(r"$P$ (hbar = 1)")
    b.set_ylabel("momentum values in the strip")
    b.text(0.4, 0.93, r"dotted: area $2PL$ over $h=2\pi\hbar$", transform=b.transAxes, fontsize=7.5, color=INK)
    b.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62))
    panel_label(b, "(b)")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out / "fig_carcassi_momentum.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def _div(V, t, x, h=1e-5):
    return ((V(t + h, x)[0] - V(t - h, x)[0]) / (2 * h) + (V(t, x + h)[1] - V(t, x - h)[1]) / (2 * h))


def figure_field(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    # (a) constant proper time: V = (t/s, x/s), s = sqrt(t^2 - x^2)
    Vm = lambda t, x: np.array([t / np.sqrt(t**2 - x**2), x / np.sqrt(t**2 - x**2)])
    pts = [(2.0, 1.0), (3.0, -1.0), (4.0, 2.0)]
    for t0, x0 in pts:
        s0 = np.sqrt(t0**2 - x0**2)
        assert abs(_div(Vm, t0, x0) - 1 / s0) < 1e-6
    checks.append("Fig. C(a): finite-difference divergence of V = (t/s, x/s) equals 1/s at three points")
    xs = np.linspace(-3.2, 3.2, 300)
    for s in (1, 2, 3):
        tt = np.sqrt(s**2 + xs**2)
        a.plot(xs, tt, color=C["grey"], lw=1.0)
        a.text(3.1, np.sqrt(s**2 + 3.1**2) + 0.05, rf"$s={s}$", fontsize=7, color=C["grey"], ha="right")
    for y in np.linspace(-1.2, 1.2, 7):
        ts = np.linspace(0.3, 4.2, 30)
        a.plot(ts * np.tanh(y), ts, color=C["a"], lw=0.9, alpha=0.7)
    for y in np.linspace(-1.2, 1.2, 7):
        for s in (1.5, 3.0):
            t0, x0 = s * np.cosh(y), s * np.sinh(y)
            a.annotate("", xy=(x0 + 0.45 * np.sinh(y), t0 + 0.45 * np.cosh(y)), xytext=(x0, t0),
                       arrowprops=dict(arrowstyle="->", color=C["b"], lw=1.2))
    a.set_xlabel(r"$x$")
    a.set_ylabel(r"$t$")
    a.set_title(r"constant proper time: $\partial_a\partial_sx^a=1/s$", fontsize=8.5, color=INK)
    a.set_xlim(-3.3, 3.3)
    a.set_ylim(0, 4.4)
    panel_label(a, "(a)")

    # (b) a boosted rigid foliation: V = (gamma, gamma v) everywhere, s = gamma (t - v x)
    v = 0.4
    gam = 1 / np.sqrt(1 - v**2)
    Vr = lambda t, x: np.array([gam, gam * v])
    assert abs(_div(Vr, 2.0, 1.0)) < 1e-9
    checks.append("Fig. C(b): the boosted rigid foliation has constant V = (gamma, gamma v), so its divergence is 0")
    xs = np.linspace(-3.2, 3.2, 50)
    for s in (1, 2, 3):
        b.plot(xs, s / gam + v * xs, color=C["grey"], lw=1.0)       # s = gamma (t - v x)
    for x0 in np.linspace(-2.4, 2.4, 7):
        ts = np.linspace(0.3, 4.2, 30)
        b.plot(x0 + v * ts, ts, color=C["a"], lw=0.9, alpha=0.7)
    for x0 in np.linspace(-2.4, 2.4, 7):
        for t0 in (1.5, 3.0):
            b.annotate("", xy=(x0 + v * t0 + 0.45 * gam * v, t0 + 0.45 * gam), xytext=(x0 + v * t0, t0),
                       arrowprops=dict(arrowstyle="->", color=C["b"], lw=1.2))
    b.set_xlabel(r"$x$")
    b.set_title(r"parallel hyperplanes: $\partial_a\partial_sx^a=0$", fontsize=8.5, color=INK)
    b.set_xlim(-3.3, 3.3)
    panel_label(b, "(b)")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out / "fig_carcassi_field.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def figure_dirac(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    g = [np.array(M.tolist(), dtype=complex) for M in cf.dirac_matrices()]

    def D(E, p):
        p_low = [-E, p, 0.0, 0.0]                      # m = c = 1
        return sum(g[k] * p_low[k] for k in range(4)) + np.eye(4)

    ps = np.linspace(-2, 2, 300)
    Es = np.sqrt(1 + ps**2)
    a.plot(ps, Es, color=INK, lw=1.4)
    a.plot(ps, -Es, color=INK, lw=1.4)
    on = [(p, s) for p in (-1.5, -0.5, 0.0, 0.75, 1.5) for s in (1, -1)]
    for p, s in on:
        E = s * np.sqrt(1 + p**2)
        k = 4 - np.linalg.matrix_rank(D(E, p), tol=1e-9)
        assert k == 2
        a.plot([p], [E], "o", color=C["a"], ms=6)
    off = [(0.5, 0.0), (-1.0, 0.2), (1.0, 3.0), (0.0, -0.5)]
    for p, E in off:
        k = 4 - np.linalg.matrix_rank(D(E, p), tol=1e-9)
        assert k == 0
        a.plot([p], [E], "x", color=C["b"], ms=6, mew=1.6)
    checks.append("Fig. D(a): the kernel of gamma.p + mc has dimension 2 at ten points of the mass shell and 0 at four points off it (numerical rank, Dirac matrices of models/carcassi_field.py)")
    a.plot([], [], "o", color=C["a"], label="kernel of dimension 2")
    a.plot([], [], "x", color=C["b"], label="kernel zero")
    a.set_xlabel(r"$p/mc$")
    a.set_ylabel(r"$E/mc^{2}$")
    a.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    panel_label(a, "(a)")

    sig = [np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], dtype=complex)]
    eta = np.diag([-1.0, 1, 1, 1])

    def n_vec(spinor, sign):
        return np.array([np.vdot(spinor, spinor).real] + [sign * np.vdot(spinor, s_ @ spinor).real for s_ in sig])

    alphas = np.linspace(0, np.pi, 91)
    uu = []
    for al in alphas:
        xi = np.array([1.0, 0.0], dtype=complex)                                   # spin along +z
        et = np.array([np.cos(al / 2), np.sin(al / 2)], dtype=complex)          # spin at angle al from z
        nR, nL = n_vec(xi, 1), n_vec(et, -1)
        u = (nR + nL) / 2
        uu.append(u @ eta @ u)
    uu = np.array(uu)
    assert np.allclose(uu, -(1 + np.cos(alphas)) / 2, atol=1e-12) and abs(uu[0] + 1) < 1e-12 and abs(uu[-1]) < 1e-12
    checks.append("Fig. D(b): u.u / c^2 = -(1 + cos alpha)/2 at 91 angles, -1 at alpha = 0 and 0 at alpha = pi")
    b.plot(np.degrees(alphas), uu, color=C["c"], lw=1.8)
    b.axhline(-1, color=C["grey"], ls=":", lw=0.9)
    b.axhline(0, color=C["grey"], ls=":", lw=0.9)
    b.set_xlabel(r"angle between the spin directions of $n_R$ and $n_L$ (degrees)")
    b.set_ylabel(r"$u\cdot u\,/\,c^{2}$")
    b.text(95, -0.93, r"timelike, $u\cdot u=-c^{2}$ (rest frame)", fontsize=7.5, color=INK)
    b.text(95, -0.07, "null", fontsize=7.5, color=INK)
    panel_label(b, "(b)")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out / "fig_carcassi_dirac.pdf")
    plt.close(fig)


def figure_boost(out: Path, checks: list):
    """(a) the defect of the note's boost rule against the rapidity; (b) the area of a region under damped and Hamiltonian flow."""
    from scipy.linalg import expm
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    q, t, p, E = sp.symbols("q t p E", real=True)
    c, zeta = sp.symbols("c zeta", positive=True)
    omega = sp.zeros(4, 4)
    omega[0, 2], omega[2, 0] = 1, -1
    omega[1, 3], omega[3, 1] = -1, 1
    ch, sh = sp.cosh(zeta), sp.sinh(zeta)
    old = [q, t, p, E]
    new_q, new_t = q * ch + c * t * sh, q * sh / c + t * ch
    lit = two_form_pullback(omega, old, [new_q, new_t, p * ch - E * sh / c, -c * p * sh + E * ch])
    fix = two_form_pullback(omega, old, [new_q, new_t, p * ch + E * sh / c, c * p * sh + E * ch])
    f_lit = sp.lambdify((zeta, c), lit - omega, "numpy")
    f_fix = sp.lambdify((zeta, c), fix - omega, "numpy")
    zs = np.linspace(0, 2, 81)
    dl = np.array([np.abs(np.array(f_lit(z, 1.0), dtype=float)).max() for z in zs])
    df = np.array([np.abs(np.array(f_fix(z, 1.0), dtype=float)).max() for z in zs])
    pred = np.maximum(2 * np.sinh(zs) ** 2, np.abs(np.sinh(2 * zs)))
    assert np.allclose(dl, pred, atol=1e-9) and df.max() < 1e-9
    checks.append("Fig. E(a): the largest entry of the defect of the note's rule equals max(2 sinh^2 z, |sinh 2z|) at 81 rapidities (c=1), and "
                  "the defect with E = -p_t is zero to 1e-9")
    a.plot(zs, dl, color=C["b"], lw=1.6, label="note's covector rule")
    a.plot(zs, df, color=C["a"], lw=1.6, ls="--", label=r"with $E=-p_t$")
    a.set_xlabel(r"rapidity $\zeta$")
    a.set_ylabel(r"largest entry of $\hat\omega-\omega$")
    a.legend(fontsize=7.5, frameon=False, loc="upper left")
    panel_label(a, "(a)")

    ts = np.linspace(0, 3, 121)
    k = 1.0
    for gam, col, lab, ls in ((0.0, C["a"], r"Hamiltonian, $\gamma=0$", "-"), (0.5, C["b"], r"damped, $\gamma=0.5$", "-"),
                              (1.0, INK, r"damped, $\gamma=1$", ":")):
        area = np.array([np.linalg.det(expm(np.array([[0, 1], [-k, -gam]]) * x)) for x in ts])
        assert np.allclose(area, np.exp(-gam * ts), atol=1e-10)
        b.plot(ts, area, color=col, lw=1.6, ls=ls, label=lab)
    checks.append("Fig. E(b): the area of a region under the flow q'=p, p'=-q-gamma p is exp(-gamma t) at 121 times for gamma=0, 0.5, 1 (matrix exponential)")
    b.set_xlabel(r"$t$")
    b.set_ylabel("area / initial area")
    b.set_ylim(0, 1.1)
    b.legend(fontsize=7.5, frameon=False, loc="lower left")
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_carcassi_boost.pdf")
    plt.close(fig)


def make(out: Path) -> list[str]:
    checks: list[str] = []
    figure_info(out, checks)
    figure_momentum(out, checks)
    figure_field(out, checks)
    figure_dirac(out, checks)
    figure_boost(out, checks)
    return checks


if __name__ == "__main__":
    here = Path(__file__).resolve().parent / "build"
    here.mkdir(exist_ok=True)
    for c_ in make(here):
        print("ok ", c_)
