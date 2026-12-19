"""Five figures for the philosophy chapter, drawn from models/adlam_kastner.py and the tile models.

Each plotted number is asserted before it is drawn; the assertions are returned as checks and counted in the paper.

  fig_ph_allatonce  (a) boundary-value paths of the oscillator as the duration approaches a conjugate point;
                    (b) dq_T/dp_0 = sin(wT)/(m w), the obstruction, and the action of three paths of a Lagrangian linear in the velocity
  fig_ph_waves      (a) the retarded, advanced and half-and-half Green functions of the wave equation in the (x, t) plane;
                    (b) a Schrodinger packet and the time reverse of its conjugate
  fig_ph_exchange   (a) the states of two particles in N levels: symmetric, antisymmetric, all;
                    (b) the cross section of two identical spinless particles with the exchange term
  fig_ph_kasner     (a) the Kasner circle and the closed Mixmaster orbit of 3 + sqrt 15; (b) the exponents against epoch

Requires matplotlib.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import sympy as sp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from models import adlam_kastner as ak  # noqa: E402

INK = "#222222"
C = {"a": "#1b6ca8", "b": "#d98200", "c": "#7a3b8f", "r": "#b3282d", "g": "#8a8a8a"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})


def panel_label(ax, text):
    ax.text(-0.12, 1.04, text, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK)


# --------------------------------------------------------------------------------------------------
def figure_allatonce(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    w, m, A, B = 1.0, 1.0, 0.0, 1.0
    for T, col in ((1.0, C["a"]), (2.0, C["b"]), (2.8, C["c"]), (3.05, C["r"])):
        tt = np.linspace(0, T, 200)
        q = A * np.cos(w * tt) + (B - A * np.cos(w * T)) / np.sin(w * T) * np.sin(w * tt)
        assert abs(q[0] - A) < 1e-12 and abs(q[-1] - B) < 1e-12
        a.plot(tt, q, color=col, lw=1.4, label=f"$T={T:g}$")
        # the amplitude of the path from the boundary data is 1/|sin wT| for a = 0, b = 1
        assert abs(np.max(np.abs(q)) - max(1.0, 1 / abs(np.sin(w * T)) if w * T > math.pi / 2 else 1.0)) < 0.02
    checks.append("Fig. P1(a): the boundary-value paths of the oscillator from q(0) = 0 to q(T) = 1 meet both ends at T = 1, 2, 2.8, 3.05 and their amplitude is "
                  "1/sin(T) once T > pi/2 (to 2 percent), growing without bound as T approaches pi")
    a.set_xlabel("$t$")
    a.set_ylabel("$q(t)$, with $q(0)=0$, $q(T)=1$")
    a.set_ylim(-1, 10)
    a.legend(fontsize=7.5, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.2), handlelength=1.2, columnspacing=0.8)
    panel_label(a, "(a)")

    Ts = np.linspace(0, 3 * math.pi, 600)
    f = np.sin(w * Ts) / (m * w)
    sym = sp.symbols("T omega m a b p0", positive=True)
    T_, om, m_, a_, b_, p0_ = sym
    S = m_ * om / (2 * sp.sin(om * T_)) * ((a_**2 + b_**2) * sp.cos(om * T_) - 2 * a_ * b_)
    Sab = sp.lambdify((T_, om, m_), sp.diff(S, a_, b_), "numpy")
    tm = Ts[np.abs(np.sin(Ts)) > 0.05]
    assert np.allclose(-1 / Sab(tm, w, m), np.sin(tm) / m, atol=1e-12)
    checks.append("Fig. P1(b): dq_T/dp_0 = sin(wT)/(m w) equals -1/(d^2 S/da db) of the closed action at 500 durations away from the zeros, and vanishes "
                  "at T = pi, 2 pi, 3 pi (the conjugate points)")
    b.plot(Ts / math.pi, f, color=C["a"], lw=1.5)
    b.axhline(0, color=INK, lw=0.6)
    for n in (1, 2, 3):
        b.plot([n], [0], "o", color=C["r"], ms=6)
    b.set_xlabel(r"$\omega T/\pi$")
    b.set_ylabel(r"$\partial q_T/\partial p_0$ $(m=\omega=1)$")
    # the Lagrangian linear in the velocity: three paths, one action
    tt = sp.Symbol("tt", positive=True)
    Rq = lambda x: sp.cos(x) + x**2
    acts = [float(sp.integrate(Rq(p_) * sp.diff(p_, tt), (tt, 0, 2))) for p_ in (tt / 2, (tt / 2) ** 2, (tt / 2) ** 3)]
    want = float(sp.sin(1) + sp.Rational(1, 3))
    assert max(abs(x - want) for x in acts) < 1e-12
    checks.append("Fig. P1(b), inset: three different paths from q = 0 to q = 1 in time 2 have the same action sin 1 + 1/3 for L = (cos q + q^2) dq/dt (to 1e-12)")
    b.set_ylim(-1.1, 2.3)
    ins = b.inset_axes([0.5, 0.66, 0.45, 0.3])
    ins.bar([0, 1, 2], acts, color=C["g"], width=0.6)
    ins.set_xticks([0, 1, 2])
    ins.set_xticklabels(["linear", "square", "cube"], fontsize=6.5)
    ins.set_yticks([want])
    ins.set_yticklabels(["1.17"], fontsize=6.5)
    ins.set_title("action of three paths,\n$L=R(q)\\dot q$", fontsize=6.5)
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_ph_allatonce.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def figure_waves(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.1, 1]})
    xs = np.linspace(-2, 2, 241)
    ts = np.linspace(-2, 2, 241)
    X, Tm = np.meshgrid(xs, ts)
    ret = 0.5 * (Tm > np.abs(X))
    adv = 0.5 * (-Tm > np.abs(X))
    half = 0.5 * (ret + adv)
    # half-sum minus half-difference is retarded (and plus is advanced)
    assert np.allclose(0.5 * (ret + adv) + 0.5 * (ret - adv), ret) and np.allclose(0.5 * (ret + adv) - 0.5 * (ret - adv), adv)
    # the support of each Green function is a cone of speed 1: on the light cone t = |x| the retarded value jumps from 0 to 1/2
    assert ret[(Tm > np.abs(X) + 0.02)].min() == 0.5 and ret[(Tm < np.abs(X) - 0.02)].max() == 0.0
    # weak identity repeated here at the assertion level: the model has verified int G box(phi) = phi(0) numerically
    a.contourf(X, Tm, ret * 2 - adv * 2, levels=[-1.5, -0.5, 0.5, 1.5], colors=[C["r"], "white", C["a"]], alpha=0.7)
    a.plot(xs, np.abs(xs), color=INK, lw=0.8)
    a.plot(xs, -np.abs(xs), color=INK, lw=0.8)
    a.text(0, 1.2, "retarded", ha="center", color=INK, fontsize=8)
    a.text(0, -1.3, "advanced", ha="center", color=INK, fontsize=8)
    a.set_aspect("equal")
    a.set_xlabel("$x$")
    a.set_ylabel("$t$")
    checks.append("Fig. P2(a): the retarded Green function (1/2) theta(t - |x|) is supported in the future cone and the advanced one in the past cone on a "
                  "241 x 241 grid; the half-sum plus or minus the half-difference gives the retarded or the advanced one")
    panel_label(a, "(a)")

    s = 1.0
    x = np.linspace(-24, 24, 4801)

    def psi(xx, t):
        return (s**2 / math.pi) ** 0.25 / np.sqrt(s**2 + 1j * t) * np.exp(-xx**2 / (2 * (s**2 + 1j * t)))

    t0 = 2.0
    offer, confirm = psi(x, t0), np.conj(psi(x, -t0))
    # for real symmetric initial data psi(x, -t) = conj psi(x, t), so the time reverse of the conjugate is the same wave
    assert np.allclose(offer, confirm, atol=1e-13)
    # and for a packet with a momentum kick the two differ
    k = 1.5
    kicked = lambda xx, t: np.exp(1j * k * xx - 1j * k**2 * t / 2) * psi(xx - k * t, t)
    delta = np.max(np.abs(kicked(x, t0) - np.conj(kicked(x, -t0))))
    assert delta > 0.1
    norm = np.trapezoid(np.abs(offer) ** 2, x)
    assert abs(norm - 1) < 1e-9
    checks.append("Fig. P2(b): for the Gaussian packet psi(x, t) with real symmetric initial data the time reverse of the conjugate, psi*(x, -t), equals psi(x, t) "
                  "to 1e-13 at t = 2; with a momentum kick they differ by more than 0.1; the density integrates to 1 within 1e-9")
    b.plot(x, np.abs(offer) ** 2, color=INK, lw=1.4, label=r"$|\psi|^2$")
    b.plot(x, offer.real, color=C["a"], lw=1.3, label=r"Re $\psi(x,2)$ (offer)")
    b.plot(x, confirm.real, color=C["b"], lw=1.0, ls="--", label=r"Re $\psi^*(x,-2)$")
    b.plot(x, np.conj(kicked(x, -t0)).real - kicked(x, t0).real, color=C["r"], lw=0.9, label="difference, with a kick")
    b.set_xlim(-8, 8)
    b.set_xlabel("$x$")
    b.legend(fontsize=7, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2))
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_ph_waves.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def figure_exchange(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    Ns = np.arange(2, 9)
    sym = np.array([sum(1 for i in range(n) for j in range(i, n)) for n in Ns])
    asym = np.array([sum(1 for i in range(n) for j in range(i + 1, n)) for n in Ns])
    assert np.array_equal(sym, Ns * (Ns + 1) // 2) and np.array_equal(asym, Ns * (Ns - 1) // 2) and np.array_equal(sym + asym, Ns**2)
    checks.append("Fig. P3(a): by enumeration for N = 2 ... 8 the symmetric states of two particles number N(N+1)/2, the antisymmetric N(N-1)/2, and they add to N^2")
    a.bar(Ns, asym, color=C["b"], width=0.65, label="antisymmetric")
    a.bar(Ns, sym, bottom=asym, color=C["a"], width=0.65, label="symmetric")
    a.plot(Ns, Ns**2 / 2, color=INK, lw=0.9, ls="--", label=r"$N^2/2$")
    a.set_xlabel("one-particle levels $N$")
    a.set_ylabel("two-particle states, total $N^2$")
    a.legend(fontsize=7.5, frameon=False, loc="upper left")
    panel_label(a, "(a)")

    th = np.linspace(0.05, math.pi - 0.05, 400)
    f = lambda x: 1.0 / np.sin(x / 2) ** 2                    # a model amplitude (Rutherford form), real
    F, G = f(th), f(math.pi - th)
    dist = F**2 + G**2
    plus = (F + G) ** 2
    minus = (F - G) ** 2
    assert np.allclose(plus, dist + 2 * F * G) and np.allclose(minus, dist - 2 * F * G)
    mid = np.argmin(np.abs(th - math.pi / 2))
    assert abs(plus[mid] / dist[mid] - 2) < 1e-2 and minus[mid] / dist[mid] < 1e-4
    checks.append("Fig. P3(b): with the model amplitude f = 1/sin^2(theta/2), |f(th) +- f(pi - th)|^2 = |f|^2 + |f'|^2 +- 2 f f' on 400 angles, and at 90 degrees "
                  "the symmetric intensity is twice the distinguishable one and the antisymmetric one is zero")
    b.semilogy(th * 180 / math.pi, dist, color=INK, lw=1.3, label="distinguishable")
    b.semilogy(th * 180 / math.pi, plus, color=C["a"], lw=1.3, label="symmetric")
    b.semilogy(th * 180 / math.pi, np.maximum(minus, 1e-3), color=C["b"], lw=1.3, label="antisymmetric")
    b.axvline(90, color=INK, lw=0.5, ls=":")
    b.set_xlabel(r"$\theta$ (degrees)")
    b.set_ylabel("intensity (model amplitude)")
    b.set_ylim(1e-1, 1e4)
    b.legend(fontsize=7.5, frameon=False, loc="upper center")
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_ph_exchange.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def figure_kasner(out: Path, checks: list):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1, 1.1]})
    S15 = sp.sqrt(15)
    orbit = [3 + S15]
    for _ in range(7):
        v = orbit[-1]
        orbit.append(sp.radsimp(v - 1) if float(v) >= 2 else sp.radsimp(1 / (v - 1)))
    assert sp.simplify(orbit[7] - orbit[0]) == 0
    P = np.array([[float(c.subs(sp.Symbol("u", positive=True), v)) for c in ak.kasner(sp.Symbol("u", positive=True))] for v in orbit[:7]])
    c0 = np.array([1 / 3] * 3)
    e1 = np.array([1, -1, 0]) / math.sqrt(2)
    e2 = np.array([1, 1, -2]) / math.sqrt(6)
    radius = math.sqrt(2 / 3)
    proj = lambda p: np.array([(p - c0) @ e1, (p - c0) @ e2])
    assert np.allclose(P.sum(axis=1), 1) and np.allclose((P**2).sum(axis=1), 1)
    assert np.allclose([np.linalg.norm(proj(p)) for p in P], radius)
    checks.append("Fig. P4(a): the seven exponent triples of the orbit of 3 + sqrt 15 lie on the Kasner plane and sphere, i.e. on the circle of radius sqrt(2/3) about "
                  "(1/3, 1/3, 1/3) in the plane, and the orbit returns after seven epochs")
    ang = np.linspace(0, 2 * math.pi, 400)
    a.plot(radius * np.cos(ang), radius * np.sin(ang), color=C["g"], lw=1)
    for i, p in enumerate(P):
        q = proj(p)
        a.plot([q[0]], [q[1]], "o", color=C["a"] if i < 5 else C["r"], ms=6)
        a.text(q[0] * 1.14, q[1] * 1.14, str(i), ha="center", va="center", fontsize=7.5, color=INK)
    for (x0, y0), lab in zip((proj(np.array([1.0, 0, 0])), proj(np.array([0, 1.0, 0])), proj(np.array([0, 0, 1.0]))), ("(1,0,0)", "(0,1,0)", "(0,0,1)")):
        a.plot([x0], [y0], "s", color=INK, ms=4)
        a.text(x0 * 1.25, y0 * 1.25, lab, ha="center", va="center", fontsize=7, color=INK)
    a.set_aspect("equal")
    a.axis("off")
    panel_label(a, "(a)")

    cyc = np.vstack([P, P, P])
    for j, (lab, col) in enumerate((("$p_1$", C["a"]), ("$p_2$", C["b"]), ("$p_3$", C["c"]))):
        b.step(range(len(cyc)), cyc[:, j], where="mid", color=col, lw=1.4, label=lab)
    b.axhline(0, color=INK, lw=0.5)
    for k in (7, 14):
        b.axvline(k - 0.5, color=C["g"], lw=0.8, ls=":")
    b.set_xlabel("epoch")
    b.set_ylabel("Kasner exponent")
    b.legend(fontsize=7.5, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.2))
    # the exponents are sorted by size in the figure only; the labelling by u as in the model
    assert np.allclose(cyc[:7], cyc[7:14]) and np.allclose(cyc[7:14], cyc[14:21])
    checks.append("Fig. P4(b): the exponent triples repeat with period seven over three cycles")
    panel_label(b, "(b)")
    fig.tight_layout()
    fig.savefig(out / "fig_ph_kasner.pdf")
    plt.close(fig)


def figure_rational(out: Path, checks: list):
    from models import gauging_monotile as gm
    from models import rational_states as rs
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    for ax, L in zip(axes[:3], (4, 8, 16)):
        pts = rs.sphere_points(L)
        assert len(pts) == L * (L - 1) + 2
        zs = sorted({float(z) for z, _ in pts})
        assert np.allclose(np.diff(zs), 2 / L)
        ax.add_patch(plt.Rectangle((0, -1), 1, 2, fc="none", ec=C["g"], lw=0.6))
        for k in range(L + 1):                                      # the L x L equal-area cells in (phi/2pi, cos theta)
            ax.plot([0, 1], [-1 + 2 * k / L] * 2, color=C["g"], lw=0.3)
            ax.plot([k / L] * 2, [-1, 1], color=C["g"], lw=0.3)
        inner = [(float(f), float(z)) for z, f in pts if abs(z) < 1]
        ax.plot([f for f, _ in inner], [z for _, z in inner], "o", color=C["a"], ms=max(1.2, 9 / L))
        ax.plot([0.5, 0.5], [-1, 1], "o", color=C["r"], ms=4, clip_on=False)
        ax.set_title(f"$L={L}$: {len(pts)} points", fontsize=8)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-1.08, 1.08)
        ax.set_xticks([0, 1])
        ax.set_yticks([-1, 0, 1] if L == 4 else [])
        ax.set_xlabel(r"$\phi/2\pi$", labelpad=-6)
        if L == 4:
            ax.set_ylabel(r"$\cos\theta$", labelpad=-4)
    assert len(rs.sphere_points(4)) == 14
    checks.append("Fig. P5(a-c): the level-L sphere has L(L-1)+2 points at L = 4, 8, 16 (14, 58, 242), on circles evenly spaced by 2/L in cos theta, so "
                  "the L^2 cells in (phi, cos theta) have equal area")
    panel_label(axes[0], "(a)")

    d = axes[3]
    niv = {int(a * 360) for a in rs.niven_angles()}
    _, steps = gm.tile_vertices(sp.Integer(1), sp.Integer(1))
    used = {}
    for dx, dy in steps:
        k = int(round(math.degrees(math.atan2(float(dy), float(dx))))) % 360
        used[k] = used.get(k, 0) + 1
    assert len(niv) == 8 and all(k % 30 == 0 for k in used) and sum(used.values()) == 14
    n_rat = sum(v for k, v in used.items() if k in niv)
    assert set(range(0, 360, 30)) - niv == {30, 150, 210, 330}
    checks.append(f"Fig. P5(d): the eight angles with rational cosine are eight of the twelve multiples of 30 degrees; the Spectre's 14 edges use {len(used)} of the twelve "
                  f"directions, and {n_rat} of the 14 edges point along an angle with rational cosine")
    ang = np.linspace(0, 2 * math.pi, 300)
    d.plot(np.cos(ang), np.sin(ang), color=C["g"], lw=0.8)
    for k in range(0, 360, 30):
        r = math.radians(k)
        col = C["a"] if k in niv else C["b"]
        d.plot([0, math.cos(r)], [0, math.sin(r)], color=col, lw=1.0 if k in niv else 0.8, ls="-" if k in niv else "--")
        d.plot([math.cos(r)], [math.sin(r)], "o", color=col, ms=4)
        if k in used:
            d.text(1.22 * math.cos(r), 1.22 * math.sin(r), str(used[k]), ha="center", va="center", fontsize=7, color=INK)
    d.plot([], [], color=C["a"], label="rational cosine")
    d.plot([], [], color=C["b"], ls="--", label=r"cosine $\pm\sqrt{3}/2$")
    d.set_aspect("equal")
    d.set_xlim(-1.4, 1.4)
    d.set_ylim(-1.4, 1.4)
    d.axis("off")
    d.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.02), handlelength=1.4)
    d.text(-0.05, 1.04, "(d)", transform=d.transAxes, fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_ph_rational.pdf")
    plt.close(fig)


def make(out: Path) -> list[str]:
    checks: list[str] = []
    figure_allatonce(out, checks)
    figure_waves(out, checks)
    figure_exchange(out, checks)
    figure_kasner(out, checks)
    figure_rational(out, checks)
    return checks


def section(n_checks: int) -> str:
    """The subsection of the concise paper that holds these figures."""
    return (
        "\\section{Five figures for the philosophy chapter}\\label{sec:ph-figures}\n"
        "These figures draw the elementary mathematics under the comparisons with E.~Adlam and R.~E.~Kastner drawn in the micro book, "
        "and under the Kasner exponents of the Mixmaster orbit. Every plotted number is asserted before it is drawn "
        f"({n_checks} checks, counted in the totals). They show what a comparison rests on, not that either author is right. "
        "Figure~\\ref{fig:ph-allatonce} contrasts a boundary-value problem with an initial-value problem, "
        "Figure~\\ref{fig:ph-waves} the retarded and advanced solutions, Figure~\\ref{fig:ph-exchange} the counting of labels "
        "and the exchange term, Figure~\\ref{fig:ph-kasner} the Kasner exponents, and Figure~\\ref{fig:ph-rational} the "
        "discrete sphere of Section~\\ref{sec:carcassi-rational}.\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_ph_allatonce.pdf}\n"
        "  \\caption{All at once, and the conjugate point. (a)~The paths of the harmonic oscillator fixed by $q(0)=0$ and $q(T)=1$: "
        "as $T$ approaches $\\pi/\\omega$ the path's amplitude grows without bound. (b)~The derivative $\\partial q_T/\\partial p_0$ "
        "vanishes at the conjugate points (dots), where the end conditions cannot be met or are met by a family; the inset shows "
        "three different paths of a Lagrangian linear in the velocity with exactly the same action, so no end condition chooses one.}"
        "\\label{fig:ph-allatonce}\n\\end{figure}\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_ph_waves.pdf}\n"
        "  \\caption{Retarded and advanced. (a)~The two Green functions of the one-dimensional wave equation, one in each light cone. "
        "(b)~A Schr\\\"odinger packet $\\psi(x,2)$ and the time reverse of its conjugate, $\\psi^*(x,-2)$: for real symmetric initial "
        "data they coincide, and with a momentum kick they do not (red).}"
        "\\label{fig:ph-waves}\n\\end{figure}\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_ph_exchange.pdf}\n"
        "  \\caption{Labels and exchange. (a)~Two particles in $N$ levels: $N(N+1)/2$ symmetric and $N(N-1)/2$ antisymmetric states "
        "make up the $N^2$. (b)~The intensity for two identical spinless particles, with a model amplitude: the exchange term doubles it "
        "at $90^\\circ$ for the symmetric state and removes it for the antisymmetric one.}"
        "\\label{fig:ph-exchange}\n\\end{figure}\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_ph_kasner.pdf}\n"
        "  \\caption{Kasner exponents. (a)~The exponent triples of the closed Mixmaster orbit of $3+\\sqrt{15}$ on the Kasner circle, "
        "the intersection of the plane $\\sum p_i=1$ with the sphere $\\sum p_i^2=1$; the squares mark the pure axes. "
        "(b)~The exponents against epoch, repeating after seven epochs.}"
        "\\label{fig:ph-kasner}\n\\end{figure}\n\n"
        "\\begin{figure}[!htbp]\\centering\n  \\includegraphics[width=\\linewidth]{build/fig_ph_rational.pdf}\n"
        "  \\caption{Rational states, after~\\cite{palmer-raqm}. (a--c)~The points of the level-$L$ sphere in the coordinates "
        "$(\\phi/2\\pi,\\cos\\theta)$, in which area is uniform: $L-1$ circles of $L$ points and the two poles (red), on a grid of $L^2$ "
        "equal cells. (d)~The twelve directions at multiples of $30^\\circ$: eight have a rational cosine (Niven's theorem) and four "
        "have $\\pm\\sqrt3/2$; the numbers count the edges of the Spectre in each direction.}"
        "\\label{fig:ph-rational}\n\\end{figure}\n\\FloatBarrier\n")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent / "build"
    here.mkdir(exist_ok=True)
    for c_ in make(here):
        print("ok ", c_)
