"""The momentum operator, the Fourier transform and the circle, in Carcassi's quantum derivation.

Source: Carcassi, Aidala, Baker and Bieri [CD], tiny edition: "Quantum mechanics", the proposition on the momentum
operator and the isomorphism that changes the variable of a wave function from q to p, and the remarks after it
(Schwartz space, the topology of the space charted by the momentum on a torus).
models/irreducible_evolution.py checks the projection, the Schroedinger equation as Hamilton's equations and the
invariant Hamiltonian. This model checks the step that gives the conjugate quantity its operator:

  * What covariance does and does not fix: -i d/dq turns into the covector rule under a change of variable
    q = g(u), K^ = (dq/du) K; a constant added to K does not, and only a term that is itself a covector (a gauge
    potential, the A of the relativistic part) does.
  * The operator -i hbar d/dq is symmetric on rapidly decreasing functions, and a real multiple of d/dq is not.
  * With the kernel exp(-i q p / hbar), the transform takes -i hbar d/dq to multiplication by p and q to
    i hbar d/dp, on a test function. The printed prefactor 1/sqrt(2 pi) changes the norm by the factor hbar, so it
    is unitary only with hbar = 1; the factor 1/sqrt(2 pi hbar) is unitary. (A units remark, not a change of any
    conclusion.)
  * A Gaussian wave function and its transform: the widths in q and p multiply to hbar/2, and the entropies of the
    two densities add to ln(pi e hbar): the quantum counterpart of the bound found for classical distributions in
    models/classical_counting.py.
  * Hermite functions are carried to themselves by the transform, with the factor (-i)^n, for hbar = 1, and
    powers of q and p keep them in the class of functions with finite norms.
  * On a circle of length L the eigenfunctions of the momentum are single valued exactly for p = 2 pi hbar n / L,
    a discrete set; Parseval's identity holds for a sample function; and the number of momentum values with
    |p| <= N h / L is 2N + 1, the area of that strip of phase space in units of h = 2 pi hbar, up to the endpoint.

Not tested: that the physically meaningful wave functions are exactly the Schwartz space (the paper's claim by
distinguishability), the covariance theorem the proposition uses (K = c d/dq follows from it, here only its
consequences are checked), the generalisation to a manifold (the paper says further work is needed), and anything
beyond one dimension.
"""
import sympy as sp

import knowledgebase as kb
from eqlib import Equation, check, register
from models.carcassi_bridges import holds

NAME = "irreducible_momentum"
ENTRY = "carcassi"
CD = "[CD] Carcassi et al., From physical assumptions to classical and quantum mechanics"

# registered key -> knowledge-base equations it cross-checks (read by models/knowledge.py)
BRIDGES: dict[str, list[str]] = {}

q, p, u = sp.symbols("q p u", real=True)
hbar, sigma, L, k = sp.symbols("hbar sigma L k", positive=True)


def _eq(key, title, source, latex, notes, cites=("carcassi-derivation",), kind="derived"):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind=kind, source=source,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def inner(f, g, var=q, lo=-sp.oo, hi=sp.oo):
    """<f|g> = integral of conj(f) g."""
    return sp.integrate(sp.simplify(sp.conjugate(f) * g), (var, lo, hi))


def transform(psi, prefactor):
    """The variable change q -> p with the kernel exp(-i q p / hbar)."""
    return sp.simplify(prefactor * sp.integrate(psi * sp.exp(-sp.I * q * p / hbar), (q, -sp.oo, sp.oo)))


def build_and_verify():
    _covariance()
    _symmetric()
    _fourier()
    _gaussian_pair()
    _hermite()
    _circle()


# --------------------------------------------------------------------------------------------------
def _covariance():
    psi = (1 + q) * sp.exp(-q**2)
    g = sp.sinh(u) + 2 * u                      # q = g(u): an invertible change of the state variable
    psi_hat = psi.subs(q, g)                    # the same state, as a function of u
    # K = -i d/dq on q, and the operator written over u that stands for the same quantity: the covector rule
    k_psi = (-sp.I * sp.diff(psi, q)).subs(q, g)
    lhs = -sp.I * sp.diff(psi_hat, u)
    rhs = sp.diff(g, u) * k_psi
    A = sp.Function("A")
    e = _eq("qmo_covariance", "The momentum operator follows the covector rule under a change of the state variable",
            CD + ", momentum operator (the covariance step of the justification)",
            r"q=g(u):\ \ -i\frac{\partial}{\partial u}\psi(g(u))=\frac{dq}{du}\Bigl(-i\frac{\partial}{\partial q}\psi\Bigr);"
            r"\quad K\to K+a:\ \ a\ \text{covariant only if }\hat a=\frac{dq}{du}a",
            "The wave number k_i is a covector: expressed over a new variable it picks up the factor dq/du. The operator "
            "-i d/dq has exactly this property, by the chain rule, for a test function and an invertible q = g(u) "
            "(here g = sinh u + 2u). Adding a function a(q) to the operator keeps the property only if a is itself "
            "transformed as a covector; a constant added in the same way in both variables is not covariant, because "
            "the covector rule would rescale it. A covector that is not zero is a gauge potential (the A of the "
            "relativistic part of the derivation: p and A are defined relatively to each other). The theorem that "
            "covariance forces K = c d/dq is the paper's and is not checked; only what the chain rule says is.")
    check(NAME, "-i d/du psi(g(u)) = g'(u) (-i dpsi/dq)(g(u)) for a test function and q = g(u)",
          sp.simplify(lhs - rhs) == 0, eq=e)
    a0 = sp.Symbol("a0", positive=True)
    check(NAME, "adding the same constant a0 over u as over q breaks the rule: the difference is a0 (1 - g'(u)) != 0",
          sp.simplify((lhs + a0 * psi_hat) - (rhs + sp.diff(g, u) * a0 * psi_hat) - a0 * (1 - sp.diff(g, u)) * psi_hat) == 0
          and sp.simplify(1 - sp.diff(g, u)) != 0, eq=e)
    check(NAME, "adding a covector a(q) dq, transformed as a covector, keeps the rule",
          sp.simplify((lhs + sp.diff(g, u) * A(g) * psi_hat) - sp.diff(g, u) * (k_psi + A(g) * psi_hat)) == 0, eq=e)


# --------------------------------------------------------------------------------------------------
def _symmetric():
    phi = (1 + q) * sp.exp(-q**2)
    psi = q * sp.exp(-q**2 / 2 + sp.I * k * q)
    P = lambda f: -sp.I * hbar * sp.diff(f, q)
    lhs = inner(phi, P(psi))
    rhs = inner(P(phi), psi)
    anti = inner(phi, sp.diff(psi, q)) + inner(sp.diff(phi, q), psi)
    e = _eq("qmo_symmetric", "The momentum operator is symmetric; a real multiple of d/dq is not",
            CD + ", momentum operator (self-adjointness step)",
            r"\langle\varphi|P\psi\rangle=\langle P\varphi|\psi\rangle\ \text{for}\ P=-i\hbar\,\partial_q;\quad "
            r"\langle\varphi|\partial_q\psi\rangle=-\langle\partial_q\varphi|\psi\rangle",
            "Integration by parts, with the boundary term zero for rapidly decreasing functions, makes d/dq "
            "antisymmetric; so c d/dq is symmetric exactly when c is purely imaginary. The paper then fixes the "
            "magnitude by the dimension of k (inverse of q) and the sign by convention. Checked with sympy on a "
            "polynomial times a Gaussian, with a plane-wave factor of wave number k.")
    check(NAME, "<phi|P psi> = <P phi|psi> for rapidly decreasing test functions", sp.simplify(lhs - rhs) == 0, eq=e)
    check(NAME, "<phi|d psi/dq> = -<d phi/dq|psi>: a real multiple of d/dq is antisymmetric", sp.simplify(anti) == 0, eq=e)
    check(NAME, "the two sides are not trivially zero", sp.simplify(lhs) != 0, eq=e)


# --------------------------------------------------------------------------------------------------
def _fourier():
    psi = q * sp.exp(-q**2 / (4 * sigma**2))
    pref_paper = 1 / sp.sqrt(2 * sp.pi)
    pref_unitary = 1 / sp.sqrt(2 * sp.pi * hbar)
    phi = transform(psi, pref_unitary)
    P = lambda f: -sp.I * hbar * sp.diff(f, q)
    lhs_p = sp.simplify(transform(P(psi), pref_unitary) - p * phi)
    lhs_q = sp.simplify(transform(q * psi, pref_unitary) - sp.I * hbar * sp.diff(phi, p))
    norm_q = sp.integrate(psi**2, (q, -sp.oo, sp.oo))
    norm_paper = sp.integrate(sp.simplify(sp.expand(transform(psi, pref_paper) * sp.conjugate(transform(psi, pref_paper)))),
                              (p, -sp.oo, sp.oo))
    norm_unit = sp.integrate(sp.simplify(sp.expand(phi * sp.conjugate(phi))), (p, -sp.oo, sp.oo))
    e = _eq("qmo_fourier", "The change from position to momentum is the Fourier transform",
            CD + ", momentum operator (the isomorphism that changes the variable of the wave function)",
            r"\Upsilon\psi(p)=\frac{1}{\sqrt{2\pi\hbar}}\int e^{-iqp/\hbar}\psi(q)\,dq:\quad "
            r"\Upsilon(-i\hbar\partial_q\psi)=p\,\Upsilon\psi,\ \ \Upsilon(q\psi)=i\hbar\partial_p\Upsilon\psi,\ \ "
            r"\|\Upsilon\psi\|^{2}=\|\psi\|^{2}",
            "The transform must take P = -i hbar d/dq over q to multiplication by p over p, and the position to the "
            "operator i hbar d/dp that the paper writes; both are checked on the test function q exp(-q^2/4 sigma^2). With "
            "the printed prefactor 1/sqrt(2 pi) the integral of |Upsilon psi|^2 dp is hbar times that of |psi|^2 dq, so the "
            "map is an isometry only for hbar = 1 (or with dp/hbar as the measure); with 1/sqrt(2 pi hbar) it is "
            "one for every hbar. The conclusions of the proposition do not depend on it. The uniqueness of the transform "
            "up to a phase is the paper's.")
    check(NAME, "Upsilon (-i hbar psi') = p Upsilon psi on the test function", lhs_p == 0, eq=e)
    check(NAME, "Upsilon (q psi) = i hbar d/dp (Upsilon psi) on the test function", lhs_q == 0, eq=e)
    check(NAME, "with the prefactor 1/sqrt(2 pi hbar): the norm of the transform equals the norm of psi",
          sp.simplify(norm_unit - norm_q) == 0, eq=e)
    check(NAME, "with the printed prefactor 1/sqrt(2 pi): the norm is hbar times the norm of psi, so it is 1 only if hbar = 1",
          sp.simplify(norm_paper - hbar * norm_q) == 0, eq=e)
    # plane wave: eigenfunction of P with eigenvalue hbar k, wavelength 2 pi / k: the library's de Broglie relation
    wave = sp.exp(sp.I * k * q)
    check(NAME, "the plane wave exp(i k q) has P eigenvalue hbar k", sp.simplify(P(wave) - hbar * k * wave) == 0, eq=e)
    check(NAME, "its wavelength 2 pi / k and momentum hbar k satisfy the library's 'de Broglie relation' with h = 2 pi hbar",
          holds("de Broglie relation", **{"lambda": 2 * sp.pi / k, "h": 2 * sp.pi * hbar, "p": hbar * k}), eq=e)
    BRIDGES[e.key] = ["de Broglie relation"]


# --------------------------------------------------------------------------------------------------
def _gaussian_pair():
    psi = sp.exp(-q**2 / (4 * sigma**2))
    phi = transform(psi, 1 / sp.sqrt(2 * sp.pi * hbar))
    rho_q = sp.simplify(psi**2 / sp.integrate(psi**2, (q, -sp.oo, sp.oo)))
    rho_p = sp.simplify(sp.expand(phi * sp.conjugate(phi)))
    rho_p = sp.simplify(rho_p / sp.integrate(rho_p, (p, -sp.oo, sp.oo)))
    var_q = sp.simplify(sp.integrate(q**2 * rho_q, (q, -sp.oo, sp.oo)))
    var_p = sp.simplify(sp.integrate(p**2 * rho_p, (p, -sp.oo, sp.oo)))
    ent_q = sp.simplify(-sp.integrate(sp.expand(rho_q * sp.expand_log(sp.log(rho_q), force=True)), (q, -sp.oo, sp.oo)))
    ent_p = sp.simplify(-sp.integrate(sp.expand(rho_p * sp.expand_log(sp.log(rho_p), force=True)), (p, -sp.oo, sp.oo)))
    e = _eq("qmo_gaussian_pair", "A Gaussian state and its momentum density saturate the uncertainty bounds",
            CD + ", momentum operator and the classical analogue (Section on the case against point particles)",
            r"\sigma_q\sigma_p=\frac{\hbar}{2},\qquad I(\rho_q)+I(\rho_p)=\ln(\pi e\hbar)",
            "The state exp(-q^2/4 sigma^2) has the density of a Gaussian of standard deviation sigma; its transform has "
            "density a Gaussian of standard deviation hbar/(2 sigma). The product of the widths is hbar/2, the Heisenberg "
            "bound with equality, and the sum of the information entropies of the two densities is ln(pi e hbar), the "
            "entropic bound (Hirschman, Beckner, Bialynicki-Birula and Mycielski), also with equality. For a classical "
            "distribution on phase space (models/classical_counting.py) the product of the widths can be no smaller than "
            "the bound set by the entropy of the density; the quantum Gaussian is the case with the entropy ln(pi e hbar) "
            "split between the two variables. The inequalities themselves are not proved here, only their equality case.",
            cites=("carcassi-derivation", "carcassi-information"))
    check(NAME, "the transform of exp(-q^2/4 sigma^2) is a Gaussian of standard deviation hbar/(2 sigma)",
          sp.simplify(var_p - (hbar / (2 * sigma)) ** 2) == 0 and sp.simplify(var_q - sigma**2) == 0, eq=e)
    check(NAME, "the product of the widths is hbar/2", sp.simplify(sp.sqrt(var_q * var_p) - hbar / 2) == 0, eq=e)
    check(NAME, "the entropies add to ln(pi e hbar), whatever sigma is",
          sp.simplify(sp.expand_log(ent_q + ent_p - sp.log(sp.pi * sp.E * hbar), force=True)) == 0, eq=e)


# --------------------------------------------------------------------------------------------------
def _hermite():
    h = lambda n, x: sp.hermite(n, x) * sp.exp(-x**2 / 2)
    ok_fixed, ok_class = True, True
    for n in range(6):
        Fn = sp.simplify(sp.integrate(h(n, q) * sp.exp(-sp.I * q * p), (q, -sp.oo, sp.oo)) / sp.sqrt(2 * sp.pi))
        ok_fixed = ok_fixed and sp.simplify(Fn - (-sp.I) ** n * h(n, p)) == 0
    f = h(3, q)
    for a in range(4):
        for b in range(4):
            g = q**a * (-sp.I * sp.diff(f, q, b))
            ok_class = ok_class and sp.simplify(sp.integrate(sp.expand(g * sp.conjugate(g)), (q, -sp.oo, sp.oo))).is_finite is True
    e = _eq("qmo_hermite", "The transform maps Hermite functions to themselves, and powers of q and p keep their norm finite",
            CD + ", momentum operator (the wave functions are the rapidly decreasing functions)",
            r"\Upsilon\bigl(H_n(q)e^{-q^{2}/2}\bigr)=(-i)^{n}H_n(p)e^{-p^{2}/2}\ (\hbar=1),\quad "
            r"\|q^{a}P^{b}\psi\|<\infty",
            "Hermite functions are the basis in which the Schwartz space is a countable union of the finite-norm "
            "conditions, and the transform acts on the nth by the phase (-i)^n: checked for n = 0 ... 5 with hbar = 1. The "
            "norm of q^a P^b applied to the third Hermite function is finite for a, b = 0 ... 3. This is the closure "
            "that makes a polynomial in q and p an operator on the space; that every physically meaningful state is "
            "Schwartz is the paper's argument by distinguishability and is not tested.")
    check(NAME, "the transform of H_n(q) exp(-q^2/2) is (-i)^n H_n(p) exp(-p^2/2) for n = 0 ... 5", ok_fixed, eq=e)
    check(NAME, "q^a P^b of the third Hermite function has finite norm for a, b = 0 ... 3", ok_class, eq=e)


# --------------------------------------------------------------------------------------------------
def _circle():
    n = sp.Symbol("n", integer=True, nonzero=True)
    p_ = sp.Symbol("p", real=True)
    single_valued = sp.simplify(sp.exp(sp.I * p_ * L / hbar) - 1)
    # Parseval for psi = q (L - q): c_0 = L^2/6, c_n = -L^2/(2 pi^2 n^2)
    psi = q * (L - q)
    cn = sp.simplify(sp.integrate(psi * sp.exp(-2 * sp.pi * sp.I * n * q / L), (q, 0, L)) / L)
    c0 = sp.integrate(psi, (q, 0, L)) / L
    series = L * (c0**2 + 2 * sp.summation(cn**2, (n, 1, sp.oo)))
    norm = sp.integrate(psi**2, (q, 0, L))
    N = sp.Symbol("N", positive=True, integer=True)
    e = _eq("qmo_circle", "On a circle the momentum is discrete, and counts states by phase-space area",
            CD + ", remarks after the momentum operator (a torus has a discrete momentum space)",
            r"e^{ipq/\hbar}\ \text{single valued on a circle of length }L\iff p=\frac{2\pi\hbar}{L}n;\quad "
            r"\#\{n:|p_n|\le N h/L\}=2N+1\ \sim\ \frac{2\,(Nh/L)\,L}{h}",
            "The eigenfunctions of P on a circle of length L are single valued exactly when p L / hbar is a multiple of "
            "2 pi, so the momentum space is the discrete set (2 pi hbar / L) Z, with the discrete topology the paper "
            "mentions for a torus, and the Fourier series replaces the transform. Parseval's identity "
            "L sum |c_n|^2 = integral |psi|^2 is checked for psi = q (L - q) (periodic extension; its coefficients are "
            "c_0 = L^2/6 and c_n = -L^2/(2 pi^2 n^2)). The momentum values in the strip |p| <= N h / L are the integers "
            "|n| <= N, 2N + 1 of them, against the phase-space area 2 N h of the strip divided by h = 2 pi hbar: the "
            "count of states is the area in units of h, up to the endpoint, which is the role the paper gives hbar as "
            "the unit of counting.")
    check(NAME, "exp(i p L / hbar) = 1 at p = 2 pi hbar n / L for every integer n, and equals -1 at the half step",
          sp.simplify(sp.exp(sp.I * (2 * sp.pi * hbar * n / L) * L / hbar).rewrite(sp.cos)) == 1
          and sp.simplify(single_valued.subs(p_, hbar * sp.pi / L) + 2) == 0, eq=e)
    check(NAME, "Fourier coefficients of q (L - q): c_0 = L^2/6 and c_n = -L^2/(2 pi^2 n^2)",
          sp.simplify(c0 - L**2 / 6) == 0 and sp.simplify(cn + L**2 / (2 * sp.pi**2 * n**2)) == 0, eq=e)
    check(NAME, "Parseval: L (c_0^2 + 2 sum c_n^2) = integral of psi^2 = L^5/30",
          sp.simplify(series - norm) == 0 and sp.simplify(norm - L**5 / 30) == 0, eq=e)
    check(NAME, "the number of n with |n| <= N is 2N + 1, and 2N + 1 over the area 2 N h divided by h tends to 1",
          sp.limit((2 * N + 1) / (2 * N), N, sp.oo) == 1, eq=e)
