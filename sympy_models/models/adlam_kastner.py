"""Small exact models for the philosophy chapter: all-at-once histories, retarded and advanced waves, labels, Kasner exponents.

The chapter of the micro book (book/micro_philosophy.tex) places Carcassi's derivation and the tilings beside work by
E. Adlam and R. E. Kastner, and says that their papers were read as abstracts. For this model the argument of Adlam's
"Two Roads to Retrocausality" was read in the full text of the preprint, and Kastner's overview of the transactional
interpretation was read as the preprint; what is computed here are the elementary mathematical facts that those
accounts rest on, not the accounts. Each statement says what it does not show.

  * All-at-once against initial-value (Adlam; Wharton's Lagrangian models as she describes them). The harmonic oscillator's
    boundary-value problem q(0) = a, q(T) = b has a unique solution unless sin(omega T) = 0, where it has none or a whole
    family. The action of the solution is a generating function with p_0 = -dS/da and p_T = dS/db, and the obstruction
    is the vanishing of d q_T / d p_0 = sin(omega T)/(m omega), the same quantity as the pole of d^2 S / da db.
    For a Lagrangian linear in the velocity, models/carcassi.py shows every path is a solution: the all-at-once
    constraint then selects nothing.
  * Retarded, advanced and half-and-half (Kastner, Cramer, Wheeler and Feynman). Both G = (1/2) theta(t - |x|) and
    (1/2) theta(-t - |x|) are Green functions of the one-dimensional wave equation; their difference is a solution without
    source. For the Schrodinger equation psi* solves the conjugate equation and psi*(x, -t) solves the original: the
    "confirmation wave" of the transactional picture is the time reverse of an offer wave, and psi psi* is the Born weight.
  * Labels and exchange (Kastner on symmetrisation, and the book's counting of labels). Of N^2 two-particle states, N(N+1)/2
    are symmetric and N(N-1)/2 antisymmetric; the cross section for two identical spinless particles has the exchange
    term 2 Re(f(theta) f*(pi - theta)), which doubles or removes the intensity at 90 degrees.
  * Relative states (Adlam on relational quantum mechanics; her two papers were read in the text, through automated summaries
    that did not reach the end of the longer one). For the Wigner's-friend state a|0>|0> + b|1>|1> the state of S is pure
    relative to the friend and mixed relative to Wigner, with entropy up to ln 2; the records agree with probability one
    in the measured basis, and the statistics in the conjugate basis, 1/2 + ab, tell the entangled state from a mixture.
  * A reference that is not described relative to itself, classically. Positions relative to a reference particle: the
    reference's own relative position is identically zero; the change of variables has Jacobian one, so the total entropy
    is kept (the entropy law of the derivation), but two independent systems described relative to a reference of spread
    sigma_1 are correlated, with mutual information that vanishes only for a sharp reference.
  * Kasner exponents (E. Kasner, 1921). p1 = -u/(1+u+u^2), p2 = (1+u)/(1+u+u^2), p3 = u(1+u)/(1+u+u^2) satisfy the sum
    rule and the sphere condition, which together are e1 = 1 and e2 = 0; the Mixmaster step u -> u - 1 acts on them by
    a fractional-linear map, and the sequence of exponents of the closed orbit of 3 + sqrt 15 repeats after seven epochs.
"""
import sympy as sp
import numpy as np
from scipy import integrate

from eqlib import Equation, check, register
from models.carcassi_bridges import holds

NAME = "adlam_kastner"
ENTRY = "carcassi"
BRIDGES: dict[str, list[str]] = {}


def _eq(key, title, source, latex, notes, cites, kind="derived"):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind=kind, source=source,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def build_and_verify():
    _all_at_once()
    _retarded_advanced()
    _labels()
    _kasner()
    _wigner()
    _reference()


# --------------------------------------------------------------------------------------------------
def _all_at_once():
    t, T = sp.symbols("t T", positive=True)
    m, w = sp.symbols("m omega", positive=True)
    a, b, p0 = sp.symbols("a b p0", real=True)
    q = sp.Function("q")
    # the classical path with q(0) = a, q(T) = b
    path = a * sp.cos(w * t) + (b - a * sp.cos(w * T)) / sp.sin(w * T) * sp.sin(w * t)
    eom = sp.diff(path, t, 2) + w**2 * path
    L = m * sp.diff(path, t) ** 2 / 2 - m * w**2 * path**2 / 2
    # on shell L is a total derivative: L = d/dt (m q qdot / 2), so S = m/2 [q qdot] from 0 to T
    S = m / 2 * (path * sp.diff(path, t)).subs(t, T) - m / 2 * (path * sp.diff(path, t)).subs(t, 0)
    S_closed = m * w / (2 * sp.sin(w * T)) * ((a**2 + b**2) * sp.cos(w * T) - 2 * a * b)
    pstart = sp.simplify(m * sp.diff(path, t).subs(t, 0))
    pend = sp.simplify(m * sp.diff(path, t).subs(t, T))
    # the same map from the initial-value side: q_T = a cos + p0 sin/(m w)
    qT = a * sp.cos(w * T) + p0 * sp.sin(w * T) / (m * w)
    Sab = sp.diff(S_closed, a, b)
    e = _eq("akp_all_at_once", "A boundary-value problem has a solution only away from conjugate points, and its action is a generating function",
            "derived: the harmonic oscillator, beside the all-at-once account of E. Adlam [Two Roads to Retrocausality] and the symplectic map of the derivation",
            r"q(0)=a,\ q(T)=b:\ \ q(t)=a\cos\omega t+\frac{b-a\cos\omega T}{\sin\omega T}\sin\omega t;\quad "
            r"S=\frac{m\omega\,[(a^2+b^2)\cos\omega T-2ab]}{2\sin\omega T},\ \ p_0=-\frac{\partial S}{\partial a},\ p_T=\frac{\partial S}{\partial b};"
            r"%%BR%%\frac{\partial q_T}{\partial p_0}=\frac{\sin\omega T}{m\omega}=-\Big(\frac{\partial^2S}{\partial a\,\partial b}\Big)^{-1}",
            "In the initial-value form the state (q, p) at one time fixes the whole history and every duration is allowed. In the "
            "all-at-once form a constraint on both ends is imposed and the history is the stationary path. For the harmonic "
            "oscillator the path exists and is unique unless omega T is a multiple of pi, where there is no solution (b different "
            "from (-1)^n a) or a family (b equal to it). The classical action of the path is the generating function of the "
            "canonical map: minus its a-derivative is the initial momentum, its b-derivative the final one. The obstruction is the "
            "vanishing of the derivative of the final position with respect to the initial momentum, which is the pole of the mixed "
            "second derivative of S. So the two descriptions agree where both are defined, and the boundary-value one is defined on "
            "less. This is a statement about one mechanical system, and says nothing on whether Adlam's laws on histories "
            "are an improvement on dynamics, nor on the quantum case; it shows what an all-at-once constraint can fail to do.",
            ["adlam-retrocausality", "carcassi-lagrangian", "carcassi-derivation"])
    check(NAME, "the path solves the equation of motion and meets both ends", sp.simplify(eom) == 0 and sp.simplify(path.subs(t, 0) - a) == 0
          and sp.simplify(path.subs(t, T) - b) == 0, eq=e)
    qdd = sp.diff(path, t, 2)
    check(NAME, "L - d/dt(m q qdot/2) = -(m/2) q (qddot + w^2 q), identically, so L is a total derivative on the path",
          sp.expand(L - sp.diff(m * path * sp.diff(path, t) / 2, t) + m * path * (qdd + w**2 * path) / 2) == 0, eq=e)
    check(NAME, "the action m/2 [q qdot] from 0 to T is m w [(a^2 + b^2) cos wT - 2 a b] / (2 sin wT)", sp.simplify(S - S_closed) == 0, eq=e)
    check(NAME, "p_0 = -dS/da and p_T = dS/db", sp.simplify(pstart + sp.diff(S_closed, a)) == 0 and sp.simplify(pend - sp.diff(S_closed, b)) == 0, eq=e)
    check(NAME, "dq_T/dp_0 = sin(wT)/(m w) = -1/(d^2S/da db), which has a pole where sin(wT) = 0",
          sp.simplify(sp.diff(qT, p0) - sp.sin(w * T) / (m * w)) == 0 and sp.simplify(sp.diff(qT, p0) + 1 / Sab) == 0, eq=e)
    # at omega T = pi: solvable only for b = -a, and then every p0 works
    sol_pi = sp.simplify((a * sp.cos(w * T) + p0 * sp.sin(w * T) / (m * w)).subs(T, sp.pi / w))
    check(NAME, "at omega T = pi the final position is -a whatever the initial momentum: b = -a has a whole family, any other b none",
          sp.simplify(sol_pi + a) == 0, eq=e)
    # the canonical map (a, p0) -> (q_T, p_T) has unit determinant, so the two descriptions are related by a symplectomorphism
    pT = -m * w * a * sp.sin(w * T) + p0 * sp.cos(w * T)
    J = sp.Matrix([[sp.diff(qT, a), sp.diff(qT, p0)], [sp.diff(pT, a), sp.diff(pT, p0)]])
    check(NAME, "the map (q_0, p_0) -> (q_T, p_T) has determinant 1", sp.simplify(J.det() - 1) == 0, eq=e)

    # the degenerate Lagrangian: every path is a solution, so no boundary condition selects a history
    q_ = sp.Function("path")(t)
    R = sp.Function("R")
    Ld = R(q_) * sp.diff(q_, t)
    el = sp.diff(Ld, q_) - sp.diff(sp.diff(Ld, sp.diff(q_, t)), t)
    e2 = _eq("akp_nothing_selected", "For a Lagrangian linear in the velocity every history satisfies the all-at-once condition",
             "derived: models/carcassi.py gcl_degenerate, read as a statement about boundary conditions",
             r"L=R(q)\dot q\ \Longrightarrow\ \partial_qL-\tfrac d{dt}\partial_{\dot q}L\equiv0,\quad S=\int_{q_a}^{q_b}R\,dq\ \text{for every path}",
             "With the Lagrangian of the note, linear in the velocity, the action of any path between two fixed ends is the same "
             "number, so stationarity holds for all of them. An all-at-once law that assigned weight by this action would "
             "weight them equally and the constraint would not choose a history. It is the opposite of the oscillator, where "
             "the constraint chooses one except at the conjugate points. The note's conjecture that only convex Lagrangians give a "
             "well defined problem is not tested.", ["adlam-retrocausality", "carcassi-lagrangian"])
    check(NAME, "the Euler-Lagrange expression of R(q) dq/dt vanishes identically", sp.simplify(el) == 0, eq=e2)
    # two different paths with the same ends have the same action for R(q) = cos q + q^2, U = sin q + q^3/3
    tt = sp.Symbol("tt", positive=True)
    Rq = lambda x: sp.cos(x) + x**2
    act = lambda pth: sp.integrate(Rq(pth) * sp.diff(pth, tt), (tt, 0, 2))
    p_lin, p_quad, p_wild = tt / 2, (tt / 2) ** 2, (tt / 2) ** 3
    U1 = sp.sin(1) + sp.Rational(1, 3)
    check(NAME, "three different paths from q = 0 to q = 1 in time 2 all have the action U(1) - U(0) = sin 1 + 1/3 for R = cos q + q^2",
          all(sp.simplify(act(pp) - U1) == 0 for pp in (p_lin, p_quad, p_wild)), eq=e2)


# --------------------------------------------------------------------------------------------------
def _retarded_advanced():
    x, t = sp.symbols("x t", real=True)
    # weak form of the 1D wave equation: int G (phi_tt - phi_xx) = phi(0, 0), for G = 1/2 theta(t - |x|) and G = 1/2 theta(-t - |x|)
    phi = (1 + x + 2 * t + x * t) * sp.exp(-(x**2 + t**2))
    box_phi = sp.lambdify((x, t), sp.diff(phi, t, 2) - sp.diff(phi, x, 2), "numpy")
    ph0 = float(phi.subs({x: 0, t: 0}))
    ret = integrate.dblquad(lambda xx, tt: 0.5 * box_phi(xx, tt), 0, 12, lambda tt: -tt, lambda tt: tt, epsabs=1e-11, epsrel=1e-11)[0]
    adv = integrate.dblquad(lambda xx, tt: 0.5 * box_phi(xx, tt), -12, 0, lambda tt: tt, lambda tt: -tt, epsabs=1e-11, epsrel=1e-11)[0]
    # their difference is a solution of the homogeneous equation: pairing with box phi gives zero
    # a Gaussian Schrodinger packet, hbar = m = 1: psi_t = (i/2) psi_xx
    s = sp.symbols("sigma", positive=True)
    psi = (s**2 / sp.pi) ** sp.Rational(1, 4) / sp.sqrt(s**2 + sp.I * t) * sp.exp(-x**2 / (2 * (s**2 + sp.I * t)))
    sch = lambda f: sp.I * sp.diff(f, t) + sp.diff(f, x, 2) / 2
    conj = sp.conjugate(psi)
    rev = conj.subs(t, -t)
    rho = sp.simplify(sp.expand_complex(psi * conj))
    dens = sp.sqrt(s**2 / (sp.pi * (s**4 + t**2))) * sp.exp(-s**2 * x**2 / (s**4 + t**2))
    e = _eq("akp_advanced_retarded", "Retarded and advanced Green functions, and the conjugate wave as the time reverse",
            "derived: the one-dimensional wave equation and the free Schrodinger equation, beside Wheeler and Feynman as used in the transactional interpretation [Kastner]",
            r"(\partial_t^2-\partial_x^2)\,\tfrac12\theta(\pm t-|x|)=\delta(t)\delta(x),\quad G_{\rm ret}-G_{\rm adv}\ \text{solves the equation without source};"
            r"%%BR%%i\partial_t\psi=-\tfrac12\partial_x^2\psi\ \Rightarrow\ -i\partial_t\psi^*=-\tfrac12\partial_x^2\psi^*,\quad "
            r"\psi^*(x,-t)\ \text{solves the original equation},\quad \psi\psi^*=|\psi|^2",
            "The wave equation has two Green functions, one supported in the future cone of the source and one in the past "
            "cone, and both are solutions; their half-sum is the time-symmetric one and their difference a free wave. The "
            "transactional interpretation takes the quantum state as an offer wave and the response of an absorber as a "
            "confirmation wave, the adjoint of a state. For the free Schrodinger equation the complex conjugate of a solution solves "
            "the time-reversed equation, so the conjugate with t replaced by -t is a solution of the same equation: the "
            "confirmation wave is the time reverse of an offer wave, and the product of the two is the Born weight. These are "
            "facts about two equations. That absorbers produce confirmation waves, that transactions are real, and what "
            "happens in the relativistic case, are Kastner's claims and are not tested.",
            ["kastner-ti-overview", "adlam-retrocausality"])
    check(NAME, "retarded Green function: the integral of (1/2) theta(t - |x|) (phi_tt - phi_xx) is phi(0, 0), numerically to 1e-8",
          abs(ret - ph0) < 1e-8, eq=e)
    check(NAME, "advanced Green function: the integral of (1/2) theta(-t - |x|) (phi_tt - phi_xx) is phi(0, 0), numerically to 1e-8",
          abs(adv - ph0) < 1e-8, eq=e)
    check(NAME, "their difference pairs to zero with phi_tt - phi_xx: a solution without a source", abs(ret - adv) < 1e-8, eq=e)
    check(NAME, "a Gaussian packet solves i psi_t = -psi_xx/2", sp.simplify(sch(psi)) == 0, eq=e)
    pts = [{x: sp.Rational(i, 3), t: sp.Rational(j, 5), s: sp.Rational(k, 2)} for i, j, k in ((1, 2, 3), (-2, 1, 1), (3, -4, 2), (0, 7, 5))]
    res_conj = lambda f: [complex(sp.N((-sp.I * sp.diff(f, t) + sp.diff(f, x, 2) / 2).subs(pt), 30)) for pt in pts]
    res_orig = lambda f: [complex(sp.N(sch(f).subs(pt), 30)) for pt in pts]
    check(NAME, "psi* solves the conjugate equation -i psi*_t = -psi*_xx/2, and psi*(x, -t) solves the original equation (residuals below 1e-20 at four exact points)",
          max(abs(r) for r in res_conj(conj)) < 1e-20 and max(abs(r) for r in res_orig(rev)) < 1e-20, eq=e)
    check(NAME, "psi psi* is the Gaussian density of width growing as sqrt(sigma^4 + t^2)/sigma, of unit integral",
          sp.simplify(rho - dens) == 0 and sp.simplify(sp.integrate(dens, (x, -sp.oo, sp.oo)) - 1) == 0, eq=e)


# --------------------------------------------------------------------------------------------------
def _labels():
    Nn = sp.Symbol("N", positive=True, integer=True)
    fr, gr, fi, gi = sp.symbols("f_r g_r f_i g_i", real=True)
    F, G = fr + sp.I * fi, gr + sp.I * gi                      # f(theta) and f(pi - theta)
    exch = lambda sgn: sp.simplify(sp.expand(sp.expand_complex((F + sgn * G) * sp.conjugate(F + sgn * G))))
    cross = lambda sgn: sp.expand(fr**2 + fi**2 + gr**2 + gi**2 + sgn * 2 * (fr * gr + fi * gi))
    e = _eq("akp_exchange", "Two identical particles: counting the states, and the exchange term of the cross section",
            "derived: the counting of states of two particles in N levels and the cross section of two identical spinless particles, beside R. E. Kastner on symmetrisation",
            r"N^2=\tfrac12N(N+1)+\tfrac12N(N-1);\qquad |f(\theta)\pm f(\pi-\theta)|^2=|f(\theta)|^2+|f(\pi-\theta)|^2\pm2\,\mathrm{Re}\,f(\theta)f^*(\pi-\theta),"
            r"\ \ \theta=\tfrac\pi2:\ \ 4|f|^2\ \text{or}\ 0",
            "Two particles with N one-particle states have N^2 product states; the symmetric ones number N(N+1)/2 and the "
            "antisymmetric N(N-1)/2, and the two add up to the whole. Distinguishable particles scatter with the sum of the two "
            "intensities; for identical spinless ones the amplitude is symmetrised and the intensity gets the exchange term. At 90 "
            "degrees the two amplitudes coincide, so the intensity of the symmetric case doubles that of two distinguishable "
            "particles (four times one amplitude squared, against two) and the antisymmetric one vanishes. Kastner's reading is "
            "that the two scattering channels related by exchange are physically distinct; the arithmetic shows how the "
            "exchange term is the same kind of term as the interference of the derivation, a correlation coefficient between two "
            "amplitudes (Eq. cip_interference). It does not decide whether labels are physical.",
            ["kastner-symmetrization", "carcassi-derivation"])
    check(NAME, "the symmetric and antisymmetric states of two particles in N levels number N(N+1)/2 and N(N-1)/2, and add to N^2",
          sp.simplify(Nn * (Nn + 1) / 2 + Nn * (Nn - 1) / 2 - Nn**2) == 0, eq=e)
    check(NAME, "enumerated for N = 2 ... 8: unordered pairs with repetition and without, against the formulae",
          all(sum(1 for i in range(n) for j in range(i, n)) == n * (n + 1) // 2 and sum(1 for i in range(n) for j in range(i + 1, n)) == n * (n - 1) // 2
              for n in range(2, 9)), eq=e)
    check(NAME, "|f + g|^2 and |f - g|^2 are |f|^2 + |g|^2 plus or minus 2 Re f g*", sp.expand(exch(1) - cross(1)) == 0 and sp.expand(exch(-1) - cross(-1)) == 0, eq=e)
    check(NAME, "at theta = pi/2, g = f: the symmetric intensity is 4|f|^2, twice the distinguishable value 2|f|^2, and the antisymmetric is 0",
          sp.expand(cross(1).subs({gr: fr, gi: fi}) - 4 * (fr**2 + fi**2)) == 0 and sp.expand(cross(-1).subs({gr: fr, gi: fi})) == 0, eq=e)


# --------------------------------------------------------------------------------------------------
def kasner(u):
    d = 1 + u + u**2
    return (-u / d, (1 + u) / d, u * (1 + u) / d)


def _kasner():
    u = sp.symbols("u", positive=True)
    p1, p2, p3 = kasner(u)
    q1, q2, q3 = kasner(u - 1)
    esym1 = sp.simplify(p1 + p2 + p3)
    esym2 = sp.simplify(p1 * p2 + p1 * p3 + p2 * p3)
    e = _eq("akp_kasner", "The Kasner exponents of the Mixmaster parameter, and the era step u -> u - 1",
            "derived: the Kasner conditions and the parametrisation by u, beside E. Kasner (1921); the orbit of 3 + sqrt 15 is the one of the Spectre note",
            r"p_1=\frac{-u}{1+u+u^2},\ p_2=\frac{1+u}{1+u+u^2},\ p_3=\frac{u(1+u)}{1+u+u^2}:\ \ \sum p_i=1,\ \ \sum p_i^2=1\iff e_2=0;"
            r"%%BR%%u\to u-1:\ \ p_1'=\frac{2p_1+p_2}{1+2p_1},\ p_2'=\frac{-p_1}{1+2p_1},\ p_3'=\frac{2p_1+p_3}{1+2p_1}",
            "Kasner's vacuum solution of 1921 has a diagonal metric with power laws of the time whose exponents sum to one and whose "
            "squares sum to one. The two conditions are the vanishing of the first symmetric function minus one and of the "
            "second; the parametrisation by one number u covers them. The volume then grows linearly with t, because the "
            "exponents sum to one, and the second condition is the constraint, the vanishing of a Hamiltonian, which is the same "
            "kind of statement as the vanishing of the invariant Hamiltonian on the states of the relativistic derivation. "
            "Lowering u by one is the step from one Kasner epoch to the next within an era, and acts on the exponents by the "
            "fractional-linear map displayed. This is true of the exponents as numbers; that the Spectre's inflation factor "
            "has the same unit is a fact about the continued fraction of 3 + sqrt 15, not about the tiling.",
            ["kasner-1921", "hartshorn-romanov"])
    check(NAME, "p1 + p2 + p3 = 1 and p1^2 + p2^2 + p3^2 = 1", esym1 == 1 and sp.simplify(p1**2 + p2**2 + p3**2) == 1, eq=e)
    check(NAME, "the second condition is e_2 = p1 p2 + p1 p3 + p2 p3 = 0, given the first (sum of squares = 1 - 2 e_2)", esym2 == 0, eq=e)
    check(NAME, "the volume exponent is 1: the spatial volume grows like t", esym1 == 1, eq=e)
    den = 1 + 2 * p1
    check(NAME, "u -> u - 1 acts as p1' = (2 p1 + p2)/(1 + 2 p1), p2' = -p1/(1 + 2 p1), p3' = (2 p1 + p3)/(1 + 2 p1)",
          sp.simplify(q1 - (2 * p1 + p2) / den) == 0 and sp.simplify(q2 + p1 / den) == 0 and sp.simplify(q3 - (2 * p1 + p3) / den) == 0, eq=e)
    # the closed orbit of 3 + sqrt 15: the exponents repeat after seven epochs
    S15 = sp.sqrt(15)
    orbit = [3 + S15]
    for _ in range(7):
        v = orbit[-1]
        orbit.append(sp.radsimp(v - 1) if float(v) >= 2 else sp.radsimp(1 / (v - 1)))
    exps = [tuple(sp.radsimp(sp.simplify(c.subs(u, v))) for c in kasner(u)) for v in orbit]
    check(NAME, "on the orbit of 3 + sqrt 15 the exponents after seven epochs equal the first, and not earlier",
          all(sp.simplify(x - y) == 0 for x, y in zip(exps[7], exps[0])) and all(any(sp.simplify(x - y) != 0 for x, y in zip(exps[i], exps[0])) for i in range(1, 7)), eq=e)
    check(NAME, "each epoch on the orbit satisfies both Kasner conditions exactly",
          all(sp.simplify(sum(ex) - 1) == 0 and sp.simplify(sum(c**2 for c in ex) - 1) == 0 for ex in exps), eq=e)
    check(NAME, "the multiplier of the closed orbit, (4 + sqrt 15)^2, is the fourth power of lambda, where lambda^2 satisfies the library's 'Spectre inflation quadratic'",
          holds("Spectre inflation quadratic", mu=4 + S15), eq=e)
    BRIDGES[e.key] = ["Spectre inflation quadratic", "Spectre inflation factor"]


# --------------------------------------------------------------------------------------------------
def _wigner():
    th = sp.Symbol("theta", real=True)
    a, b = sp.cos(th), sp.sin(th)                                  # real amplitudes, a^2 + b^2 = 1
    psi = sp.Matrix([a, 0, 0, b])                                  # a|00> + b|11> in the basis |S F>
    rho = psi * psi.T
    rho_S = sp.Matrix(2, 2, lambda i, j: sum(rho[2 * i + k, 2 * j + k] for k in range(2)))
    p = sp.Symbol("p", positive=True)
    H = -p * sp.log(p) - (1 - p) * sp.log(1 - p)
    plus, minus = sp.Matrix([1, 1]) / sp.sqrt(2), sp.Matrix([1, -1]) / sp.sqrt(2)
    kron = lambda u, v: sp.Matrix([u[i] * v[j] for i in range(2) for j in range(2)])
    P_same = sp.simplify((kron(plus, plus).T * psi)[0] ** 2 + (kron(minus, minus).T * psi)[0] ** 2)
    mix = a**2 * sp.diag(1, 0, 0, 0) + b**2 * sp.diag(0, 0, 0, 1)
    P_same_mix = sp.simplify(sum((kron(u, u).T * mix * kron(u, u))[0] for u in (plus, minus)))
    e = _eq("akp_relative_states", "Wigner's friend: one system, a pure state relative to one observer and a mixed one relative to another",
            "derived: the two-qubit state of the Wigner's-friend discussion in E. Adlam's papers on relational quantum mechanics",
            r"\psi_{SF}=a|0\rangle|0\rangle+b|1\rangle|1\rangle:\ \ \rho_S=\mathrm{diag}(a^2,b^2),\ \ S(\rho_S)=-a^2\ln a^2-b^2\ln b^2\le\ln2,\ \ S(\psi_{SF})=0;"
            r"%%BR%%P(\text{records agree})=1\ \text{in the measured basis},\qquad P(\text{same})=\tfrac12+ab\ \text{in the conjugate basis}\ (\text{mixture: }\tfrac12)",
            "Relative to the friend, who has measured, the system has a definite value and a pure state, entropy zero. Relative to "
            "Wigner, who describes friend and system together, the pair is in the entangled state and the system alone is mixed, "
            "with entropy up to ln 2, one bit, at equal amplitudes. The entropy of the same system therefore depends on the "
            "describing system, as the information entropy of a distribution in the derivation depends on the coordinates. A "
            "measurement of the friend's record in the measured basis agrees with the system with probability one, which is the "
            "content the cross-perspective link postulate of Adlam and Rovelli needs from the formalism; and the statistics in the "
            "conjugate basis, 1/2 + ab, differ from the 1/2 of a mixture, so Wigner's state is not just ignorance of the friend's "
            "result. Whether the friend's outcome is an absolute fact, and whether quantum mechanics is then incomplete, is Adlam's "
            "argument; the arithmetic is the same under either answer.",
            ["adlam-relationality", "adlam-collapse", "carcassi-information"])
    check(NAME, "the reduced state of S is diag(a^2, b^2), and the joint state is pure (rho^2 = rho)",
          sp.simplify(rho_S - sp.diag(a**2, b**2)) == sp.zeros(2, 2) and sp.simplify(rho * rho - rho) == sp.zeros(4, 4), eq=e)
    check(NAME, "its entropy -p ln p - (1-p) ln(1-p) is largest at p = 1/2, where it is ln 2",
          sp.simplify(H.subs(p, sp.Rational(1, 2)) - sp.log(2)) == 0 and sp.simplify(sp.diff(H, p).subs(p, sp.Rational(1, 2))) == 0, eq=e)
    check(NAME, "the system and the record agree with probability a^2 + b^2 = 1 in the measured basis", sp.simplify(rho[0, 0] + rho[3, 3] - 1) == 0, eq=e)
    check(NAME, "in the conjugate basis the two agree with probability 1/2 + a b for the entangled state and 1/2 for the mixture",
          sp.simplify(P_same - sp.Rational(1, 2) - a * b) == 0 and sp.simplify(P_same_mix - sp.Rational(1, 2)) == 0, eq=e)


def _reference():
    s1, s2, s3 = sp.symbols("sigma_1 sigma_2 sigma_3", positive=True)
    M = sp.Matrix([[1, 0, 0], [-1, 1, 0], [-1, 0, 1]])              # (x1, x2, x3) -> (x1, x2 - x1, x3 - x1)
    Sig = sp.diag(s1**2, s2**2, s3**2)
    new = M * Sig * M.T
    rel = new[1:, 1:]
    ent = lambda S_: sp.log((2 * sp.pi * sp.E) ** S_.shape[0] * S_.det()) / 2
    I = sp.simplify(ent(rel[:1, :1]) + ent(rel[1:, 1:]) - ent(rel))
    I_closed = sp.log((s1**2 + s2**2) * (s1**2 + s3**2) / ((s1**2 + s2**2) * (s1**2 + s3**2) - s1**4)) / 2
    e = _eq("akp_reference", "Described relative to a reference: the reference has no state relative to itself, and its spread correlates the rest",
            "derived: positions relative to a reference particle, with the entropy law of the derivation; beside E. Adlam, 'Why does the wavefunction collapse in relational approaches'",
            r"y_i=x_i-x_1:\ \ y_1\equiv0;\quad \det\frac{\partial(x_1,y_2,y_3)}{\partial(x_1,x_2,x_3)}=1;\quad \mathrm{Var}(y_i)=\sigma_1^2+\sigma_i^2,\ \ \mathrm{Cov}(y_2,y_3)=\sigma_1^2;"
            r"%%BR%%I(y_2;y_3)=\tfrac12\ln\frac{(\sigma_1^2+\sigma_2^2)(\sigma_1^2+\sigma_3^2)}{(\sigma_1^2+\sigma_2^2)(\sigma_1^2+\sigma_3^2)-\sigma_1^4}\ \ge0,\ =0\iff\sigma_1=0",
            "Adlam compares a relational state to the position of a ball relative to a table: the table is held fixed and is not "
            "a variable, so it has no description relative to itself. In coordinates this is exact. Positions relative to "
            "particle 1 make its own coordinate identically zero: it has no distribution, and one degree of freedom has left the "
            "description. Keeping the reference's own position alongside, the change of variables has Jacobian one and by the "
            "entropy law of the derivation the total entropy is unchanged. But the relative description alone is not neutral: "
            "three independent Gaussians give relative positions whose variances carry the spread of the reference, and which "
            "are correlated through it, with the mutual information displayed, zero only for a sharp reference. Independent "
            "systems are independent relative to a perfect reference only. This is a classical model of what a relative "
            "description leaves out, the unstated part in the derivation's words; it is not a model of a quantum event, and the "
            "discontinuity Adlam describes, when system and reference interact, is not computed.",
            ["adlam-collapse", "adlam-relationality", "carcassi-information", "carcassi-derivation"])
    check(NAME, "the map to (x1, x2 - x1, x3 - x1) has determinant 1, so the total Gaussian entropy is unchanged",
          M.det() == 1 and sp.simplify(ent(new) - ent(Sig)) == 0
          and holds("Entropy under change of variables", I_x=ent(Sig), I_y=ent(new), J=1), eq=e)
    Mrel = sp.Matrix([[-1, 1, 0], [-1, 0, 1]])
    check(NAME, "the relative positions alone are a map of rank 2 from three coordinates, whose kernel is the common shift (1, 1, 1): one degree of freedom leaves",
          Mrel.rank() == 2 and Mrel * sp.Matrix([1, 1, 1]) == sp.zeros(2, 1), eq=e)
    check(NAME, "Var(y_i) = sigma_1^2 + sigma_i^2 and Cov(y_2, y_3) = sigma_1^2",
          sp.expand(rel - sp.Matrix([[s1**2 + s2**2, s1**2], [s1**2, s1**2 + s3**2]])) == sp.zeros(2, 2), eq=e)
    check(NAME, "the mutual information of the two relative positions is the closed form, positive, and zero when sigma_1 -> 0",
          sp.simplify(sp.expand_log(I - I_closed, force=True)) == 0 and sp.limit(I_closed, s1, 0) == 0
          and I_closed.subs({s1: 1, s2: 1, s3: 1}) == sp.log(sp.Rational(4, 3)) / 2, eq=e)
    check(NAME, "the relative description of one system has more entropy than its own: (1/2) ln(1 + sigma_1^2/sigma_2^2) > 0",
          sp.simplify(sp.expand_log(ent(rel[:1, :1]) - ent(sp.Matrix([[s2**2]])) - sp.log(1 + s1**2 / s2**2) / 2, force=True)) == 0, eq=e)
    BRIDGES[e.key] = ["Entropy under change of variables"]
