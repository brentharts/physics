"""The relativistic and kinematic parts of Carcassi's derivation, in the concrete cases a computer can check.

Source: Carcassi, Aidala, Baker and Bieri, "From physical assumptions to classical and quantum Hamiltonian and
Lagrangian particle mechanics" [CD], tiny edition: "Relativistic Hamiltonian mechanics", "Space-time manifold and
Lagrangian mechanics" and "Massive particles under scalar and vector potential forces".

Verified here:
  * The four equations of the invariant Hamiltonian are d xi/ds = omega^{ab} d_b H for omega = dq^dp - dt^dE, with
    p_t = -E; the flow preserves omega and the Hamiltonian, for a generic function.
  * For H_inv = lambda (H - E - h(t)), on its constraint E = H - h: dt/ds = lambda, dq/dt = dH/dp, dp/dt = -dH/dq,
    dE/dt = dH/dt - h'. The paper writes the constraint as E = H + h, which goes with lambda (H - E + h).
  * The free particle: the factorisation of the paper's invariant Hamiltonian; on the constraint lambda = E/(m c^2) is
    the Lorentz factor, so s is proper time; the anti-state E = -H has dt/ds < 0; the speed is p c^2/E < c.
  * The extended Hamiltonian (p - A) g (p - A)/2m + m c^2/2 in 2+1 dimensions: u = g(p - A)/m; its Hessian in the momenta
    is g^{-1}/m, non-degenerate but indefinite; the Legendre transform and its inverse; the brackets of the kinematic
    variables, {m u_a, m u_b} = F_ab; the force law d(m u^a)/ds = F^{ab} u_b from Hamilton's equations; u.u is conserved;
    the spatial part is the Lorentz force; gauge transformations leave u and F unchanged.
  * Reparametrising s -> -s reverses the sign of the force (an anti-state moves as the opposite charge), and a
    trajectory reflected in s and in space-time solves the same equation in the field reflected the same way.
  * The time-independent case: H = (p - A)^2/2m + V is convex in p, and its Lagrangian gives the library's
    'Lagrangian acceleration' with K = m.

Not tested: the propositions (that the state space is a hypersurface of a cotangent bundle, that a metric is induced
by the symplectic form, that kinematic equivalence forces this Hamiltonian), the uniqueness claims ("the most general
relationship"), and the physical readings of mass, of c and of anti-states.
"""
import sympy as sp

from eqlib import Equation, check, register
from models.carcassi_bridges import holds

NAME = "classical_relativistic"
ENTRY = "carcassi"
CD = "[CD] Carcassi et al., From physical assumptions to classical and quantum mechanics"

# registered key -> knowledge-base equations it cross-checks (read by models/knowledge.py)
BRIDGES: dict[str, list[str]] = {}


def _eq(key, title, source, latex, notes, cites, kind="paper"):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind=kind, source=source,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def build_and_verify():
    _invariant_equations()
    _lambda_form()
    _free_particle()
    _extended_hamiltonian()
    _kinematic_brackets()
    _antistates()
    _time_independent()


def _zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


def _mzero(M):
    return all(_zero(x) for x in M)


# --------------------------------------------------------------------------------------------------
def _invariant_equations():
    t, q, E, p = sp.symbols("t q E p", real=True)
    Hi = sp.Function("H")(t, q, E, p)
    # coordinates xi = (t, q, p_t, p) with p_t = -E; omega = dt ^ dp_t + dq ^ dp = dq ^ dp - dt ^ dE
    pt = sp.symbols("p_t", real=True)
    K = sp.Function("K")(t, q, pt, p)                                   # the same function in the canonical coordinates
    canon = {"t": sp.diff(K, pt), "q": sp.diff(K, p), "pt": -sp.diff(K, t), "p": -sp.diff(K, q)}
    e = _eq("crl_invariant_equations", "The equations of the invariant Hamiltonian", CD + ", relativistic Hamiltonian mechanics",
            r"d_st=-\partial_E\mathcal H,\quad d_sE=\partial_t\mathcal H,\quad d_sq=\partial_p\mathcal H,\quad d_sp=-\partial_q\mathcal H"
            r"\qquad\Longleftrightarrow\qquad d_s\xi^a=\omega^{ab}\partial_b\mathcal H,\ \ \omega=dq\wedge dp-dt\wedge dE",
            "With the time and minus the energy as a conjugate pair, q^alpha = (t, q), p_alpha = (-E, p), the four equations "
            "of the paper are Hamilton's equations on the extended phase space. Their flow preserves the two-form and the "
            "invariant Hamiltonian, for any function. One degree of freedom plus time; the general case is the same "
            "computation.", ["carcassi-derivation"])
    # K(t, q, p_t, p) = H(t, q, -p_t, p), so dK/dp_t = -dH/dE
    Kc = sp.Function("H")(t, q, -pt, p)
    eqs = {"t": sp.diff(Kc, pt).subs(pt, -E).doit(), "q": sp.diff(Kc, p).subs(pt, -E).doit(),
           "pt": -sp.diff(Kc, t).subs(pt, -E).doit(), "p": -sp.diff(Kc, q).subs(pt, -E).doit()}
    check(NAME, "Hamilton's equations for (t, p_t = -E) and (q, p) are the paper's four",
          _zero(eqs["t"] + sp.diff(Hi, E)) and _zero(-eqs["pt"] - sp.diff(Hi, t))        # dE/ds = -dp_t/ds
          and _zero(eqs["q"] - sp.diff(Hi, p)) and _zero(eqs["p"] + sp.diff(Hi, q)), eq=e)
    xi = [t, q, pt, p]
    X = sp.Matrix([canon["t"], canon["q"], canon["pt"], canon["p"]])
    Om = sp.Matrix([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]])
    DX = X.jacobian(xi)
    check(NAME, "the flow preserves omega: (DX)^T Omega + Omega DX = 0 for a generic function", _mzero(DX.T * Om + Om * DX), eq=e)
    check(NAME, "the invariant Hamiltonian is constant along the flow", _zero(sum(sp.diff(K, v) * X[i] for i, v in enumerate(xi))), eq=e)
    check(NAME, "in the coordinates (t, q, E, p) the form is dq ^ dp - dt ^ dE: the pullback under p_t = -E",
          sp.Matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]).T * Om
          * sp.Matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
          == sp.Matrix([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]]), eq=e)


# --------------------------------------------------------------------------------------------------
def _lambda_form():
    t, q, E, p = sp.symbols("t q E p", real=True)
    lam = sp.Function("lambda")(t, q, E, p)
    H = sp.Function("H")(t, q, p)
    h = sp.Function("h")(t)
    Hi = lam * (H - E - h)
    C = H - E - h                                                       # the constraint: zero on the state space
    ds = {"t": -sp.diff(Hi, E), "E": sp.diff(Hi, t), "q": sp.diff(Hi, p), "p": -sp.diff(Hi, q)}
    # each equation is its on-shell value plus a derivative of lambda times the constraint
    on_shell = lambda expr, value, dlam: _zero(expr - value - dlam * C)
    e = _eq("crl_lambda_form", "The invariant Hamiltonian as a multiple of the constraint", CD + ", relativistic Hamiltonian mechanics",
            r"\mathcal H=\lambda\,(H-E-\mathcal h(t)),\ \ E=H-\mathcal h\ \Longrightarrow\ d_st=\lambda,\quad "
            r"d_tq=\partial_pH,\quad d_tp=-\partial_qH,\quad d_tE=\partial_tH-\mathcal h'",
            "The paper states that the most general relation between an invariant Hamiltonian and a standard one is "
            "lambda (H - E - h(t)). The check is the direction 'this form gives the standard equations': each of the four "
            "equations is its value on the constraint plus a derivative of lambda times the constraint, so on the constraint "
            "surface the derivatives of lambda drop out, the time advances at the rate lambda, and the equations in t are "
            "Hamilton's. One sign: the paper writes the form with - h(t) and the constraint as E = H + h(t); the form as "
            "printed vanishes on E = H - h(t), and E = H + h(t) goes with lambda (H - E + h(t)). The function h is arbitrary "
            "and the paper sets it to zero, so nothing depends on it. That no other form gives the standard equations is "
            "the paper's claim and is not tested.", ["carcassi-derivation"])
    check(NAME, "dt/ds = lambda - (d lambda/dE)(H - E - h): on the constraint dt/ds = lambda",
          on_shell(ds["t"], lam, -sp.diff(lam, E)), eq=e)
    check(NAME, "dq/ds = lambda dH/dp and dp/ds = -lambda dH/dq on the constraint, so dq/dt = dH/dp and dp/dt = -dH/dq",
          on_shell(ds["q"], lam * sp.diff(H, p), sp.diff(lam, p)) and on_shell(ds["p"], -lam * sp.diff(H, q), -sp.diff(lam, q)), eq=e)
    check(NAME, "dE/ds = lambda (dH/dt - h') on the constraint, so dE/dt = dH/dt - h'",
          on_shell(ds["E"], lam * (sp.diff(H, t) - sp.diff(h, t)), sp.diff(lam, t)), eq=e)
    check(NAME, "with E = H + h the paper's sign: d(H + h)/dt along the flow is dH/dt + h', which needs the constraint H - E + h",
          _zero(sp.diff(lam * (H - E + h), t) - lam * (sp.diff(H, t) + sp.diff(h, t)) - sp.diff(lam, t) * (H - E + h)), eq=e)


# --------------------------------------------------------------------------------------------------
def _free_particle():
    m, c = sp.symbols("m c", positive=True)
    E, p, v = sp.symbols("E p v", real=True)
    H = c * sp.sqrt(m**2 * c**2 + p**2)
    Hi = (p**2 - (E / c)**2 + m**2 * c**2) / (2 * m)
    lam = (H + E) / (2 * m * c**2)
    e = _eq("crl_free_particle", "The free relativistic particle", CD + ", equation (cd:free_hamiltonians)",
            r"H=c\sqrt{m^2c^2+p^2},\qquad \mathcal H=\frac{1}{2m}\Big(p^2-\frac{E^2}{c^2}+m^2c^2\Big)=\lambda\,(H-E),\qquad "
            r"\lambda=\frac{H+E}{2mc^2};%%BR%%E=H:\ \ d_st=\lambda=\frac{E}{mc^2}=\gamma,\quad d_tq=\frac{pc^2}{E},\qquad E=-H:\ \ d_st=-\gamma",
            "The paper's example. The factorisation holds. On the constraint E = H the rate lambda is E/(m c^2), the Lorentz "
            "factor of the speed p c^2/E, so the parameter s is the proper time; the speed is below c. The other root of the "
            "constraint, E = -H, has time running against s at the same rate: the anti-states of the paper. There the "
            "factor lambda of this factorisation vanishes, so the form lambda (H - E) with lambda = ds t describes the "
            "standard states only; the anti-states have the factorisation with the two factors exchanged.",
            ["carcassi-derivation"])
    check(NAME, "the invariant Hamiltonian equals lambda (H - E)", _zero(Hi - lam * (H - E)), eq=e)
    dst = -sp.diff(Hi, E)
    check(NAME, "dt/ds = E/(m c^2); on E = H it equals lambda", _zero(dst - E / (m * c**2)) and _zero(dst.subs(E, H) - lam.subs(E, H)), eq=e)
    vel = sp.simplify((sp.diff(Hi, p) / dst).subs(E, H))
    gamma = 1 / sp.sqrt(1 - vel**2 / c**2)
    check(NAME, "the speed is p c^2/E = dH/dp, and E/(m c^2) is its Lorentz factor",
          _zero(vel - sp.diff(H, p)) and _zero(vel - p * c**2 / H) and _zero(sp.simplify(gamma**2 - (H / (m * c**2))**2)), eq=e)
    check(NAME, "the speed is below c: c^2 - v^2 = m^2 c^6 / E^2 > 0", _zero(c**2 - vel**2 - m**2 * c**6 / H**2), eq=e)
    check(NAME, "E = -H also satisfies the constraint, with dt/ds = -E_+/(m c^2) < 0, and lambda = 0 there",
          _zero(Hi.subs(E, -H)) and _zero(dst.subs(E, -H) + H / (m * c**2)) and _zero(lam.subs(E, -H)), eq=e)
    check(NAME, "the constraint is the library's 'Energy-momentum relation'", holds("Energy-momentum relation", E=H, p=p, c=c, m=m), eq=e)
    BRIDGES[e.key] = ["Energy-momentum relation"]


# --------------------------------------------------------------------------------------------------
def _setup():
    """2+1 dimensions: coordinates (t, x, y), momenta (p_t, p_x, p_y), g = dx^2 + dy^2 - c^2 dt^2."""
    m, c = sp.symbols("m c", positive=True)
    X = sp.symbols("t x y", real=True)
    P = sp.symbols("p_t p_x p_y", real=True)
    A = [sp.Function(n)(*X) for n in ("A_t", "A_x", "A_y")]
    ginv = sp.diag(-1 / c**2, 1, 1)
    k = sp.Matrix([P[i] - A[i] for i in range(3)])                      # kinetic momentum m u_alpha
    Hi = sp.expand(((k.T * ginv * k)[0] + m**2 * c**2) / (2 * m))
    F = sp.Matrix(3, 3, lambda a, b: sp.diff(A[b], X[a]) - sp.diff(A[a], X[b]))

    def pb(f, g):
        return sum(sp.diff(f, X[i]) * sp.diff(g, P[i]) - sp.diff(f, P[i]) * sp.diff(g, X[i]) for i in range(3))
    return m, c, X, P, A, ginv, k, Hi, F, pb


def _extended_hamiltonian():
    m, c, X, P, A, ginv, k, Hi, F, pb = _setup()
    U = sp.symbols("u^t u^x u^y", real=True)
    g = ginv.inv()
    u_up = sp.Matrix([sp.diff(Hi, P[i]) for i in range(3)])
    hess = sp.Matrix(3, 3, lambda a, b: sp.diff(Hi, P[a], P[b]))
    e = _eq("crl_extended_hamiltonian", "The extended Hamiltonian and its Legendre transform",
            CD + ", space-time manifold and Lagrangian mechanics; massive particles under potential forces",
            r"\mathcal H=\frac{1}{2m}\big((p_\alpha-A_\alpha)g^{\alpha\beta}(p_\beta-A_\beta)+m^2c^2\big),\quad "
            r"u^\alpha=\partial_{p_\alpha}\mathcal H=\frac{g^{\alpha\beta}(p_\beta-A_\beta)}{m},\quad p_\alpha=mu_\alpha+A_\alpha;%%BR%%"
            r"\frac{\partial^2\mathcal H}{\partial p_\alpha\partial p_\beta}=\frac{g^{\alpha\beta}}{m},\qquad "
            r"\mathcal L=u^\alpha p_\alpha-\mathcal H=\tfrac12 m\,u^\alpha u_\alpha+A_\alpha u^\alpha-\tfrac12mc^2",
            "Checked in two space dimensions and time, with g = dx^2 + dy^2 - c^2 dt^2 and a generic potential. The velocity "
            "is linear in the momentum and the relation inverts to p = m u + A. The paper says the invariant Hamiltonian is "
            "convex in the momenta, which is what it gives as the condition for the Legendre transform. Its Hessian is the "
            "inverse metric over m: non-degenerate, which is what the transform needs, but of signature (2, 1), so the "
            "function is not convex; it is convex in the time-independent case, where the Hessian is 1/m. The transform and "
            "its inverse exist all the same, and the extended Lagrangian is as displayed.", ["carcassi-derivation"])
    check(NAME, "u^alpha = dH/dp_alpha = g^{alpha beta}(p_beta - A_beta)/m", _mzero(u_up - ginv * k / m), eq=e)
    check(NAME, "the Hessian in the momenta is g^{-1}/m: determinant -1/(m^3 c^2), one negative and two positive eigenvalues",
          hess == ginv / m and _zero(hess.det() + 1 / (m**3 * c**2))
          and sorted(sp.sign(x) for x in hess.eigenvals()) == [-1, 1], eq=e)
    p_of_u = [m * (g * sp.Matrix(U))[i] + A[i] for i in range(3)]
    check(NAME, "the relation inverts to p_alpha = m u_alpha + A_alpha",
          _mzero(u_up.subs({P[i]: p_of_u[i] for i in range(3)}, simultaneous=True) - sp.Matrix(U)), eq=e)
    Lag = sp.expand((sum(U[i] * p_of_u[i] for i in range(3)) - Hi.subs({P[i]: p_of_u[i] for i in range(3)}, simultaneous=True)))
    uu = (sp.Matrix(U).T * g * sp.Matrix(U))[0]
    check(NAME, "the extended Lagrangian is (m/2) u.u + A.u - m c^2/2",
          _zero(Lag - (m * uu / 2 + sum(A[i] * U[i] for i in range(3)) - m * c**2 / 2)), eq=e)
    back = sum(P[i] * U[i] for i in range(3)) - Lag
    check(NAME, "dL/du^alpha = p_alpha, and the transform of L is H again",
          all(_zero(sp.diff(Lag, U[i]) - p_of_u[i]) for i in range(3))
          and _zero(back.subs({U[i]: u_up[i] for i in range(3)}, simultaneous=True) - Hi), eq=e)


# --------------------------------------------------------------------------------------------------
def _kinematic_brackets():
    m, c, X, P, A, ginv, k, Hi, F, pb = _setup()
    g = ginv.inv()
    chi = sp.Function("chi")(*X)
    u_up = ginv * k / m
    e = _eq("crl_kinematic_brackets", "Brackets of the kinematic variables and the Lorentz force",
            CD + ", massive particles under scalar and vector potential forces",
            r"\{x^\alpha,mu_\beta\}=\delta^\alpha_\beta,\qquad \{mu_\alpha,mu_\beta\}=\partial_\alpha A_\beta-\partial_\beta A_\alpha=F_{\alpha\beta},"
            r"\qquad d_s(mu^\alpha)=\{mu^\alpha,\mathcal H\}=F^{\alpha\beta}u_\beta,\qquad d_s(u^\alpha u_\alpha)=0",
            "With the canonical bracket on (x, p), the kinetic momenta m u = p - A have the field tensor as their bracket, "
            "and Hamilton's equations for the extended Hamiltonian give the covariant force law. The norm of the velocity is "
            "conserved because F is antisymmetric, so the choice u.u = -c^2 is consistent. With A_t = -phi the spatial part is "
            "the Lorentz force: the electric field times dt/ds plus the velocity crossed with the magnetic field (the charge "
            "is absorbed in A, as in the paper). A gauge transformation A -> A + d chi with p -> p + d chi is canonical and "
            "changes neither u nor F. Two space dimensions and time.", ["carcassi-derivation"])
    check(NAME, "{x^a, x^b} = 0 and {x^a, m u_b} = delta^a_b",
          all(pb(X[a], X[b]) == 0 and pb(X[a], k[b]) == (1 if a == b else 0) for a in range(3) for b in range(3)), eq=e)
    check(NAME, "{m u_a, m u_b} = d_a A_b - d_b A_a = F_ab, and the paper's middle line {p_a, -A_b} + {-A_a, p_b}",
          all(_zero(pb(k[a], k[b]) - F[a, b]) and _zero(pb(P[a], -A[b]) + pb(-A[a], P[b]) - F[a, b])
              for a in range(3) for b in range(3)), eq=e)
    mu_up = ginv * k                                                    # m u^alpha
    force = sp.Matrix([pb(mu_up[a], Hi) for a in range(3)])
    u_low = k / m
    F_up = ginv * F * ginv                                              # F^{alpha beta}
    check(NAME, "d(m u^a)/ds = {m u^a, H} = F^{ab} u_b", _mzero(force - F_up * u_low), eq=e)
    check(NAME, "d(x^a)/ds = {x^a, H} = u^a", _mzero(sp.Matrix([pb(X[a], Hi) for a in range(3)]) - u_up), eq=e)
    check(NAME, "d(u.u)/ds = {u.u, H} = 0", _zero(pb((u_up.T * g * u_up)[0], Hi)), eq=e)
    Ex = -sp.diff(-A[0], X[1]) - sp.diff(A[1], X[0])                    # E_x = -d_x phi - d_t A_x with phi = -A_t
    Bz = sp.diff(A[2], X[1]) - sp.diff(A[1], X[2])
    check(NAME, "the x component is E_x u^t + B_z u^y, the Lorentz force with phi = -A_t",
          _zero(force[1] - (Ex * u_up[0] + Bz * u_up[2])), eq=e)
    k_new = sp.Matrix([P[i] - (A[i] + sp.diff(chi, X[i])) for i in range(3)])
    F_new = sp.Matrix(3, 3, lambda a, b: sp.diff(A[b] + sp.diff(chi, X[b]), X[a]) - sp.diff(A[a] + sp.diff(chi, X[a]), X[b]))
    newP = [P[i] + sp.diff(chi, X[i]) for i in range(3)]
    check(NAME, "A -> A + d chi leaves F unchanged; with p -> p + d chi it leaves m u unchanged and is canonical",
          _mzero(F_new - F) and _mzero(k_new.subs({P[i]: newP[i] for i in range(3)}, simultaneous=True) - k)
          and all(_zero(pb(newP[a], newP[b])) and pb(X[a], newP[b]) == (1 if a == b else 0) for a in range(3) for b in range(3)), eq=e)


# --------------------------------------------------------------------------------------------------
def _antistates():
    m, c = sp.symbols("m c", positive=True)
    s = sp.symbols("s", real=True)
    T, Xf = sp.Function("T"), sp.Function("X")
    a0, a1, a2 = sp.symbols("a_0 a_1 a_2", real=True)
    f = lambda t_, x_: a0 + a1 * t_ * x_ + a2 * x_**2 + t_           # a field F_tx with no symmetry under reflection

    def residual(tt, xx, field, d):
        """m u' - F u for the trajectory (tt, xx) in 1+1 dimensions; d is the derivative with respect to the parameter."""
        return (m * d(d(tt)) + field(tt, xx) * d(xx) / c**2, m * d(d(xx)) + field(tt, xx) * d(tt))
    d = lambda F_: sp.diff(F_, s)
    base = residual(T(s), Xf(s), f, d)
    e = _eq("crl_antistates", "Anti-states, and reflection in the parameter and in space-time",
            CD + ", massive particles under scalar and vector potential forces",
            r"d_s(mu^\alpha)=F^{\alpha}{}_{\beta}u^\beta:\qquad s\to-s\ \Rightarrow\ F\to-F;\qquad "
            r"x^\alpha(s)\to-x^\alpha(-s)\ \text{solves the equation for}\ \tilde F(x)=-F(-x)",
            "In one space dimension and time the force law is m t'' = -(F_tx/c^2) x', m x'' = -F_tx t'. Running the "
            "parameter backwards turns a solution into a solution of the equation with the opposite sign of the field: an "
            "anti-state moves as the opposite charge, as the paper says. Reflecting the parameter and the space-time point "
            "together turns a solution into a solution for the field -F(-x), which is the image of the field under charge "
            "conjugation, parity and time reversal: the classical counterpart of the CPT theorem that the paper describes. "
            "The paper's sentence that C and PT 'have the same net effect' is checked in this sense, on the equations; C "
            "alone and PT alone map to different fields (-F(x) and F(-x)). Checked for a field with no reflection symmetry.",
            ["carcassi-derivation"])
    uu = sp.diff(Xf(s), s)**2 - c**2 * sp.diff(T(s), s)**2
    check(NAME, "u.u is constant on solutions: d(u.u)/ds = (2/m)(x' R_x - c^2 t' R_t) vanishes with the residuals",
          _zero(sp.diff(uu, s) - (2 / m) * (sp.diff(Xf(s), s) * base[1] - c**2 * sp.diff(T(s), s) * base[0])), eq=e)
    sg = sp.symbols("sigma", real=True)                                  # sigma = -s, so d/ds = -d/dsigma
    dm = lambda F_: -sp.diff(F_, sg)
    at_sigma = lambda expr: expr.subs(s, sg)
    C_img = residual(T(sg), Xf(sg), lambda t_, x_: -f(t_, x_), dm)        # x(-s) in the field -F
    check(NAME, "C: x(-s) solves the equation with -F", all(_zero(C_img[i] - at_sigma(base[i])) for i in range(2)), eq=e)
    CPT_img = residual(-T(sg), -Xf(sg), lambda t_, x_: -f(-t_, -x_), dm)  # -x(-s) in the field -F(-x)
    check(NAME, "CPT: -x(-s) solves the equation with -F(-x)", all(_zero(CPT_img[i] + at_sigma(base[i])) for i in range(2)), eq=e)
    PT_img = residual(-T(s), -Xf(s), lambda t_, x_: f(-t_, -x_), d)       # -x(s) in the field F(-x)
    check(NAME, "PT: -x(s) solves the equation with F(-x), a different field from -F(x) unless F(-x) = -F(x)",
          all(_zero(PT_img[i] + base[i]) for i in range(2)) and not _zero(f(-T(s), -Xf(s)) + f(T(s), Xf(s))), eq=e)


# --------------------------------------------------------------------------------------------------
def _time_independent():
    m = sp.symbols("m", positive=True)
    q, p, v, acc = sp.symbols("q p v a", real=True)
    A, V = sp.Function("A")(q), sp.Function("V")(q)
    H = (p - A)**2 / (2 * m) + V
    vel = sp.diff(H, p)
    p_of_v = sp.solve(sp.Eq(vel, v), p)[0]
    L = sp.expand(v * p_of_v - H.subs(p, p_of_v))
    e = _eq("crl_time_independent", "The time-independent Hamiltonian and its Lagrangian",
            CD + ", massive particles under scalar and vector potential forces",
            r"H=\frac{(p-A)^2}{2m}+V,\quad \frac{\partial^2H}{\partial p^2}=\frac1m>0,\quad L=vp-H=\tfrac12mv^2+Av-V,\quad ma=-V'",
            "The time-independent case in one degree of freedom. Here the Hamiltonian is convex in the momentum, the "
            "Legendre transform gives the Lagrangian, and the Euler-Lagrange equation in the form of the library's "
            "'Lagrangian acceleration' has K = m, G = A'v - V' and B = A', so the potential A drops out: in one dimension it "
            "is a pure gauge.", ["carcassi-derivation", "carcassi-lagrangian"])
    check(NAME, "d2H/dp2 = 1/m, positive", sp.diff(H, p, 2) == 1 / m, eq=e)
    check(NAME, "L = v p - H = m v^2/2 + A v - V", _zero(L - (m * v**2 / 2 + A * v - V)), eq=e)
    K, G, B = sp.diff(L, v, 2), sp.diff(L, q), sp.diff(L, q, v)
    check(NAME, "the library's 'Lagrangian acceleration' with K = m, G = A'v - V', B = A' gives m a = -V'",
          holds("Lagrangian acceleration", K=K, a=-sp.diff(V, q) / m, G=G, B=B, v=v) and K == m, eq=e)
    qdot, pdot = sp.diff(H, p), -sp.diff(H, q)
    accel = sp.diff(qdot, q) * qdot + sp.diff(qdot, p) * pdot            # d/dt of dq/dt along the Hamiltonian flow
    check(NAME, "Hamilton's equations give the same: m d2q/dt2 = -V'", _zero(m * accel + sp.diff(V, q)), eq=e)
    BRIDGES[e.key] = ["Lagrangian acceleration"]
