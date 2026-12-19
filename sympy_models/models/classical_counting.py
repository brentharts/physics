"""Counting labels and the classical uncertainty relation of Carcassi's derivation, checked in sympy.

Source: Carcassi, Aidala, Baker and Bieri, "From physical assumptions to classical and quantum Hamiltonian and
Lagrangian particle mechanics" [CD], tiny edition: "The idea in miniature: counting labels" and "Classical uncertainty
principle".

Verified here:
  * On a finite set of states, a bijection sends a set of labels to a set with the same number of labels and
    independent sets of labels to independent sets (one example, exhaustively).
  * The cell width k dq is invariant when k transforms inversely to q, and the map (q, p) -> (f(q), p/f'(q)) preserves
    the area dq ^ dp.
  * A flow preserves the area exactly when the curl of S_b = S^a omega_ab vanishes, which is the divergence of S; then
    S_a = d_a H is Hamilton's equations.
  * The worked example: H = p^2/2m + k q^2/2 in the coordinates q' = q^3, p' = p.
  * Two degrees of freedom: a linear map preserving the two-form has determinant 1 (Liouville), and a map can preserve
    the volume without preserving the area of each degree of freedom.
  * The product of two Gaussians has entropy ln(2 pi sigma_q sigma_p) + 1 and satisfies the paper's stationarity
    condition; a uniform distribution and a sheared Gaussian of the same entropy have a larger product of spreads; the
    free evolution is such a shear. The bound equals hbar/2 when the entropy is 1 + ln(pi hbar).

Not tested: that the Gaussian is the minimum over all distributions (the paper's variational argument is checked only
as a stationarity condition, and on two other families), the non-squeezing theorem, and the argument that labels must
be cells or that evolution is continuous, which the paper itself calls a sketch.
"""
import itertools

import sympy as sp

from eqlib import Equation, check, register
from models.carcassi_bridges import holds

NAME = "classical_counting"
ENTRY = "carcassi"
CD = "[CD] Carcassi et al., From physical assumptions to classical and quantum mechanics"

# registered key -> knowledge-base equations it cross-checks (read by models/knowledge.py)
BRIDGES: dict[str, list[str]] = {}


def _eq(key, title, source, latex, notes, cites, kind="paper"):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind=kind, source=source,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def build_and_verify():
    _labels()
    _area_and_hamilton()
    _example()
    _two_degrees()
    _uncertainty()


def _zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


# --------------------------------------------------------------------------------------------------
def _labels():
    na, nb = 3, 4
    states = list(itertools.product(range(na), range(nb)))
    rows = [frozenset(s for s in states if s[0] == i) for i in range(na)]      # one state variable: 3 labels
    cols = [frozenset(s for s in states if s[1] == j) for j in range(nb)]      # another: 4 labels
    perm = {s: states[(5 * i + 7) % len(states)] for i, s in enumerate(states)}  # a bijection that mixes rows and columns
    image = lambda label: frozenset(perm[s] for s in label)
    independent = lambda L1, L2: all(a & b for a in L1 for b in L2)
    partition = lambda L: sum(len(a) for a in L) == len(states) and len(frozenset().union(*L)) == len(states)
    e = _eq("ccl_labels", "A bijection conserves the number of labels", CD + ", the idea in miniature: counting labels",
            r"\#(\mathcal A\times\mathcal B)=\#\mathcal A\cdot\#\mathcal B\ \ \text{for independent sets of labels};\qquad "
            r"T\ \text{bijective}\ \Rightarrow\ \#T(\mathcal A)=\#\mathcal A,\ \ T(\mathcal A),T(\mathcal B)\ \text{independent}",
            "The opening argument of the paper in a finite case: twelve states, a state variable with three labels and one "
            "with four, each label of one overlapping each label of the other. The combined set has twelve labels. A "
            "bijection of the states that mixes the two variables sends each set of labels to a set of labels with the same "
            "count and keeps the two independent. One example, checked exhaustively; the statement for bijections in "
            "general is elementary and is the paper's.", ["carcassi-derivation"])
    check(NAME, "the two sets of labels are partitions and independent, and the combined set has 3 x 4 = 12 labels",
          partition(rows) and partition(cols) and independent(rows, cols)
          and len({a & b for a in rows for b in cols}) == na * nb, eq=e)
    r2, c2 = [image(a) for a in rows], [image(b) for b in cols]
    check(NAME, "the map is a bijection that does not send rows to rows", len(set(perm.values())) == len(states) and set(r2) != set(rows), eq=e)
    check(NAME, "the images are partitions with the same numbers of labels, 3 and 4, and are independent",
          partition(r2) and partition(c2) and len(set(r2)) == na and len(set(c2)) == nb and independent(r2, c2), eq=e)


# --------------------------------------------------------------------------------------------------
def _area_and_hamilton():
    q, p, k = sp.symbols("q p k", real=True)
    f = sp.Function("f")(q)
    Sq, Sp = sp.Function("S^q")(q, p), sp.Function("S^p")(q, p)
    H = sp.Function("H")(q, p)
    om = sp.Matrix([[0, 1], [-1, 0]])
    e = _eq("ccl_area_hamilton", "Conserving the count of labels gives Hamilton's equations", CD + ", the idea in miniature: counting labels",
            r"k'\,dq'=k\,dq,\qquad S_b=S^a\omega_{ab}:\ \ \partial_qS_p-\partial_pS_q=\partial_qS^q+\partial_pS^p,\qquad "
            r"S_a=\partial_aH\iff d_tq=\partial_pH,\ d_tp=-\partial_qH",
            "A cell has a centre q and a width; if the wave number k transforms inversely to q, the width k dq does not "
            "depend on the coordinate, and the point transformation (q, p) -> (f(q), p/f'(q)) preserves the area. For a "
            "flow S, lowering the index with the paper's omega gives a covector whose curl is the divergence of S, so the "
            "area is preserved exactly when the curl vanishes, and a gradient S_a = d_a H is Hamilton's equations. That a "
            "curl-free covector is a gradient is the Poincare lemma, used and not checked.", ["carcassi-derivation"])
    fp = sp.diff(f, q)
    check(NAME, "k' dq' = k dq for q' = f(q), k' = k/f'", _zero((k / fp) * fp - k), eq=e)
    check(NAME, "(q, p) -> (f(q), p/f'(q)) has Jacobian determinant 1", _zero(sp.Matrix([f, p / fp]).jacobian([q, p]).det() - 1), eq=e)
    S_low = (sp.Matrix([[Sq, Sp]]) * om)                                       # S_b = S^a omega_ab
    check(NAME, "S_q = -S^p and S_p = S^q, and the curl of S_b is the divergence of S^a",
          S_low[0] == -Sp and S_low[1] == Sq and _zero(sp.diff(S_low[1], q) - sp.diff(S_low[0], p) - (sp.diff(Sq, q) + sp.diff(Sp, p))), eq=e)
    sol = sp.solve([sp.Eq(S_low[0], sp.diff(H, q)), sp.Eq(S_low[1], sp.diff(H, p))], [Sq, Sp])
    check(NAME, "S_a = d_a H gives dq/dt = dH/dp, dp/dt = -dH/dq, a flow of zero divergence",
          _zero(sol[Sq] - sp.diff(H, p)) and _zero(sol[Sp] + sp.diff(H, q)) and _zero(sp.diff(sol[Sq], q) + sp.diff(sol[Sp], p)), eq=e)


# --------------------------------------------------------------------------------------------------
def _example():
    m, k, q, Q = sp.symbols("m k q Q", positive=True)                         # Q is the paper's q' = q^3
    p = sp.symbols("p", real=True)
    H = p**2 / (2 * m) + k * q**2 / 2
    Hn = p**2 / (2 * m) + k * Q**sp.Rational(2, 3) / 2
    om = sp.diff(Q**sp.Rational(1, 3), Q)                                      # omega_{q'p'} = dq/dq'
    qdot, pdot = sp.diff(H, p), -sp.diff(H, q)
    Qdot = (3 * q**2 * qdot).subs(q, Q**sp.Rational(1, 3))                     # d(q^3)/dt
    e = _eq("ccl_example", "Hamilton's equations in coordinates that are not conjugate", CD + ", the idea in miniature: counting labels",
            r"q'=q^3,\ p'=p:\quad H=\frac{p'^2}{2m}+\frac{k}{2}q'^{2/3},\quad \omega_{q'p'}=\tfrac13q'^{-2/3};\qquad "
            r"\tfrac13q'^{-2/3}\,d_tq'=\frac{p'}{m},\quad -\tfrac13q'^{-2/3}\,d_tp'=\frac{k}{3}q'^{-1/3}",
            "The paper's example of the equations S^a omega_ab = d_b H in coordinates where omega is not constant. The "
            "Hamiltonian, the component of omega and both equations are as printed, and they are the equations of the "
            "harmonic oscillator. Checked for q > 0.", ["carcassi-derivation"])
    check(NAME, "H in the new coordinates and omega_{q'p'} = (1/3) q'^(-2/3)",
          _zero(Hn.subs(Q, q**3) - H) and _zero(om - Q**sp.Rational(-2, 3) / 3), eq=e)
    check(NAME, "omega dq'/dt = dH/dp' = p'/m, with dq'/dt computed from dq/dt = p/m", _zero(om * Qdot - sp.diff(Hn, p)), eq=e)
    check(NAME, "-omega dp'/dt = dH/dq' = (k/3) q'^(-1/3), with dp'/dt = -k q",
          _zero(-om * pdot.subs(q, Q**sp.Rational(1, 3)) - sp.diff(Hn, Q)) and _zero(sp.diff(Hn, Q) - k * Q**sp.Rational(-1, 3) / 3), eq=e)


# --------------------------------------------------------------------------------------------------
def _two_degrees():
    Om = sp.Matrix([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]])  # coordinates (q1, q2, p1, p2)
    M = sp.Matrix(4, 4, sp.symbols("m:16", real=True))
    pf = lambda A: A[0, 1] * A[2, 3] - A[0, 2] * A[1, 3] + A[0, 3] * A[1, 2]
    s = sp.symbols("s", positive=True)
    e = _eq("ccl_two_degrees", "Area in each degree of freedom, and volume", CD + ", the idea in miniature: counting labels",
            r"M^T\Omega M=\Omega\ \Longrightarrow\ \det M=1;\qquad \mathrm{Pf}(M^T\Omega M)=\det M\,\mathrm{Pf}(\Omega);\qquad "
            r"\mathrm{diag}(2,\tfrac12,1,1):\ \det=1,\ \ M^T\Omega M\neq\Omega",
            "With two degrees of freedom the conserved form is the sum of the areas. A linear map preserving it has "
            "determinant one, which is Liouville's theorem in the linear case: the Pfaffian identity holds for every 4 x 4 "
            "matrix. The converse fails: stretching one coordinate and shrinking the other keeps the volume and changes the "
            "area of each degree of freedom. This is the distinction the paper draws when it says two things are conserved, "
            "the areas and the independence, and that it relates to the non-squeezing theorem; the theorem is not tested.",
            ["carcassi-derivation"])
    check(NAME, "Pf(M^T Omega M) = det(M) Pf(Omega) for a generic 4 x 4 matrix, so a map preserving Omega has determinant 1",
          sp.expand(pf(M.T * Om * M) - M.det() * pf(Om)) == 0 and pf(Om) == -1, eq=e)
    V = sp.diag(2, sp.Rational(1, 2), 1, 1)
    check(NAME, "diag(2, 1/2, 1, 1) preserves the volume and not the form", V.det() == 1 and V.T * Om * V != Om, eq=e)
    S = sp.diag(s, 1, 1 / s, 1)
    check(NAME, "diag(s, 1, 1/s, 1), a squeeze within one degree of freedom, preserves the form", S.T * Om * S == Om, eq=e)


# --------------------------------------------------------------------------------------------------
def _uncertainty():
    q, p = sp.symbols("q p", real=True)
    sq, sp_, a, b, tau, hbar = sp.symbols("sigma_q sigma_p a b tau hbar", positive=True)
    l1 = sp.symbols("lambda_1", real=True)
    rho = sp.exp(-q**2 / (2 * sq**2)) * sp.exp(-p**2 / (2 * sp_**2)) / (2 * sp.pi * sq * sp_)
    ln_rho = -q**2 / (2 * sq**2) - p**2 / (2 * sp_**2) - sp.log(2 * sp.pi * sq * sp_)
    integ = lambda f: sp.integrate(sp.integrate(f, (q, -sp.oo, sp.oo)), (p, -sp.oo, sp.oo))
    I0 = sp.simplify(-integ(rho * ln_rho))
    bound = lambda I: sp.exp(I - 1) / (2 * sp.pi)
    e = _eq("ccl_uncertainty", "The classical uncertainty relation", CD + ", classical uncertainty principle",
            r"\rho=\frac{1}{2\pi\sigma_q\sigma_p}e^{-\frac{q^2}{2\sigma_q^2}}e^{-\frac{p^2}{2\sigma_p^2}}:\ \ "
            r"I_0=\ln(2\pi\sigma_q\sigma_p)+1,\qquad \sigma_q\sigma_p\ \ge\ \frac{e^{I_0-1}}{2\pi};%%BR%%"
            r"\frac{e^{I_0-1}}{2\pi}=\frac{\hbar}{2}\iff I_0=1+\ln(\pi\hbar)",
            "The paper fixes the entropy of a distribution on one degree of freedom and asks for the smallest product of the "
            "spreads. The product of two Gaussians has the entropy printed and satisfies the paper's stationarity condition, "
            "with the multiplier lambda_2 = -2 sigma_q^2 sigma_p^2. Two other families of the same entropy have a larger "
            "product: a uniform distribution on a rectangle, and a Gaussian sheared by a canonical map, which is what free "
            "evolution does to the first one, so the bound is reached at one instant and exceeded afterwards while the "
            "entropy stays the same. The bound is hbar/2 for the entropy 1 + ln(pi hbar), that is 1 - ln 2 nats relative to "
            "one cell of area h. That the Gaussian is the minimum over all distributions is the paper's variational "
            "argument, checked here as a stationarity condition only.", ["carcassi-derivation", "carcassi-information"])
    check(NAME, "the Gaussian is normalised and its entropy is ln(2 pi sigma_q sigma_p) + 1",
          sp.simplify(integ(rho) - 1) == 0 and _zero(sp.expand_log(I0 - sp.log(2 * sp.pi * sq * sp_) - 1, force=True)), eq=e)
    check(NAME, "it saturates the bound: exp(I_0 - 1)/(2 pi) = sigma_q sigma_p", _zero(bound(sp.log(2 * sp.pi * sq * sp_) + 1) - sq * sp_), eq=e)
    l2 = -2 * sq**2 * sp_**2
    stationarity = q**2 * sp_**2 + sq**2 * p**2 + l1 - l2 * ln_rho - l2
    l1_val = sp.solve(sp.Eq(stationarity.subs({q: 0, p: 0}), 0), l1)[0]
    check(NAME, "the paper's condition (q^2 sigma_p^2 + sigma_q^2 p^2 + lambda_1 - lambda_2 ln rho - lambda_2 = 0) holds identically with lambda_2 = -2 sigma_q^2 sigma_p^2",
          _zero(stationarity.subs(l1, l1_val)), eq=e)
    I_box, prod_box = sp.log(a * b), a * b / 12                                # uniform on a rectangle a x b
    check(NAME, "a uniform distribution on a rectangle: sigma_q sigma_p = ab/12 exceeds the bound ab/(2 pi e)",
          _zero(bound(I_box) - a * b / (2 * sp.pi * sp.E)) and sp.simplify(prod_box / bound(I_box)) == sp.pi * sp.E / 6
          and float(sp.pi * sp.E / 6) > 1, eq=e)
    var_q_sheared = sq**2 + tau**2 * sp_**2                                    # q -> q + tau p (free evolution, tau = t/m)
    shear = sp.Matrix([[1, tau], [0, 1]])
    check(NAME, "the shear q -> q + tau p is canonical, so the entropy is unchanged (the library's law with J = 1)",
          shear.det() == 1 and holds("Entropy under change of variables", I_x=I0, I_y=I0, J=1), eq=e)
    cov = shear * sp.diag(sq**2, sp_**2) * shear.T
    check(NAME, "after the shear sigma_q^2 = sigma_q^2 + tau^2 sigma_p^2, so the product of spreads exceeds the bound for tau > 0",
          _zero(cov[0, 0] - var_q_sheared) and cov[1, 1] == sp_**2 and _zero(cov.det() - sq**2 * sp_**2)
          and sp.simplify(cov[0, 0] * cov[1, 1] - sq**2 * sp_**2) == tau**2 * sp_**4, eq=e)
    I_h = sp.solve(sp.Eq(bound(sp.Symbol("I")), hbar / 2), sp.Symbol("I"))[0]
    check(NAME, "the bound is hbar/2 when I_0 = 1 + ln(pi hbar), which is 1 - ln 2 relative to a cell of area 2 pi hbar",
          _zero(sp.expand_log(I_h - 1 - sp.log(sp.pi * hbar), force=True))
          and _zero(sp.expand_log(I_h - sp.log(2 * sp.pi * hbar) - (1 - sp.log(2)), force=True)), eq=e)
    BRIDGES[e.key] = ["Entropy under change of variables", "Heisenberg uncertainty principle"]
