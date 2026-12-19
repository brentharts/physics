"""The Dirac equation and the covariant field equations in Carcassi's notes on field theory.

Source: [GCF] Carcassi, "Notes on Field Theory" (2015, revised 2020): "The Dirac (spin) equation" and "Classical
field theory". models/carcassi.py checks the spin-1/2 brackets, the energy-momentum tensor along the evolution
and when the evolution direction is minus the gradient of s. This model checks the rest of the notes' concrete
statements:

  * The free invariant Hamiltonian (1/2m)(mu^{ab} p_a p_b + m^2 c^2) is minus (1/2m) (gamma.p + mc)(gamma.p - mc),
    for the Dirac matrices with {gamma^a, gamma^b} = -2 eta^{ab} (signature -+++), so the notes' operator
    c (gamma^a i hbar d_a + mc) squares into the Klein-Gordon operator. Its determinant is the square of the
    on-shell polynomial, and its kernel is two-dimensional at +E and at -E on the mass shell, none off it: the
    two spin states of a particle and of an anti-state.
  * The notes' u^a = (c/2)(n_R + n_L), s^a = (hbar/4)(n_R - n_L) with n_R, n_L the null vectors of the two
    chiralities give u.s = 0 identically; u.u = -c^2 and s.s = hbar^2/4 exactly when the two chiralities have
    the same normalised spin direction, as in the rest frame, where u = (c, 0) and s = (0, hbar n/2).
  * A spin in a field, H = B.s, precesses: ds/dt = B x s on the sphere, theta at the rate |B| about B.
  * The time-based field equations (partial_t phi = partial_pi H, partial_t pi = -partial_phi H + partial_i
    partial_{partial_i phi} H), the covariant ones (partial_a phi = partial_{pi^a} H, partial_a pi^a = -partial_phi
    H) and the Euler-Lagrange equation of a scalar field with a potential give the same wave equation.
  * The discretised form of omega = integral of delta phi ^ delta pi is preserved by the flow of any quadratic
    field Hamiltonian with a symmetric coupling matrix, and only then.
  * The link to the covariant equations: with pi^a = pi d_s x^a, d_a pi^a = d_s pi + pi d_a(d_s x^a). The note
    sets the last term to zero by exchanging d_a and d_s. That holds for a rigid foliation by parallel
    hyperplanes and fails for the hyperbolae of constant proper time (the Milne foliation), where the unit
    gradient condition of the note holds and the divergence is 1/s, the logarithmic growth of the volume element:
    the equation along s acquires a friction term.

Not tested: the Dirac equation as a model of anything (nothing here derives the spin structure from the derivation
of the notes), the identification of the two chiralities of the note with the chiral components of a solution
beyond the rest frame, field theories with derivative couplings beyond a scalar, and the claim that the symplectic
form on a hypersurface of constant s is independent of the hypersurface.
"""
import sympy as sp

import knowledgebase as kb
from eqlib import Equation, check, register
from models.carcassi_bridges import holds

NAME = "carcassi_field"
ENTRY = "carcassi"
GCF = "[GCF] Carcassi, Notes on Field Theory"

# registered key -> knowledge-base equations it cross-checks (read by models/knowledge.py)
BRIDGES: dict[str, list[str]] = {}


def _eq(key, title, source, latex, notes, cites=("carcassi-field",), kind="derived"):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind=kind, source=source,
                                   latex_str=latex, notes=notes, cites=list(cites)))


ETA = sp.diag(-1, 1, 1, 1)


def dirac_matrices():
    """The Dirac matrices (Dirac representation): {g^a, g^b} = -2 eta^{ab} for eta = diag(-1, 1, 1, 1)."""
    I2, Z = sp.eye(2), sp.zeros(2)
    sx = sp.Matrix([[0, 1], [1, 0]])
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz = sp.Matrix([[1, 0], [0, -1]])
    blk = lambda a, b, c, d: sp.Matrix(sp.BlockMatrix([[a, b], [c, d]]))
    return [blk(I2, Z, Z, -I2)] + [blk(Z, s, -s, Z) for s in (sx, sy, sz)]


def build_and_verify():
    _dirac()
    _spin()
    _precession()
    _field_equations()
    _field_symplectic()
    _foliation()


# --------------------------------------------------------------------------------------------------
def _dirac():
    g = dirac_matrices()
    m, c, E = sp.symbols("m c E", positive=True)
    p1, p2, p3 = sp.symbols("p1 p2 p3", real=True)
    p_low = [-E / c, p1, p2, p3]                          # p_a = (-E/c, p_i)
    gp = sum((g[a] * p_low[a] for a in range(4)), sp.zeros(4))
    I4 = sp.eye(4)
    pp = sum(ETA[a, a] * p_low[a] ** 2 for a in range(4))   # eta^{ab} p_a p_b = -E^2/c^2 + p^2
    D_plus = gp + m * c * I4
    D_minus = gp - m * c * I4
    H_free = (pp + m**2 * c**2) / (2 * m)
    e = _eq("gcf_dirac_factor", "The Dirac operator squares into the free invariant Hamiltonian",
            GCF + ", \"The Dirac (spin) equation\" and \"To quantum (Klein Gordon)\"",
            r"\{\gamma^{a},\gamma^{b}\}=-2\eta^{ab},\ \ \mathcal H=c(\gamma^{a}p_a+mc):\quad "
            r"\frac1{2m}\bigl(\eta^{ab}p_ap_b+m^{2}c^{2}\bigr)\mathbb 1=-\frac1{2m}(\gamma\!\cdot\!p+mc)(\gamma\!\cdot\!p-mc),"
            r"%%BR%%\det(\gamma\!\cdot\!p+mc)=(\eta^{ab}p_ap_b+m^{2}c^{2})^{2}",
            "With the Dirac matrices in the convention {gamma^a, gamma^b} = -2 eta^{ab} for the signature (-+++), the "
            "square of gamma.p is minus the invariant eta^{ab} p_a p_b, so (gamma.p + mc)(gamma.p - mc) = -(eta p p + "
            "m^2 c^2): the free invariant Hamiltonian of the notes times -2m. The determinant of gamma.p + mc is the square "
            "of that polynomial, so the equation has a nonzero solution exactly on the mass shell, "
            "E^2 = p^2 c^2 + m^2 c^4. With the opposite convention, {gamma^a, gamma^b} = +2 eta^{ab}, the operator "
            "gamma.p + mc does not factor this way and the mass term needs an i; the notes' printed form "
            "H = c (gamma^a i hbar d_a + mc) goes with the first convention. The Dirac representation is used.")
    check(NAME, "{gamma^a, gamma^b} = -2 eta^{ab} for the four Dirac matrices",
          all(sp.simplify(g[a] * g[b] + g[b] * g[a] + 2 * ETA[a, b] * I4) == sp.zeros(4) for a in range(4) for b in range(4)), eq=e)
    check(NAME, "(gamma.p)^2 = -eta^{ab} p_a p_b times the identity",
          sp.simplify(gp * gp + pp * I4) == sp.zeros(4), eq=e)
    check(NAME, "(gamma.p + mc)(gamma.p - mc) = -2 m H_free times the identity, with H_free = (eta p p + m^2 c^2) / 2m",
          sp.simplify(D_plus * D_minus + 2 * m * H_free * I4) == sp.zeros(4), eq=e)
    det = sp.factor(sp.simplify(D_plus.det()))
    check(NAME, "det(gamma.p + mc) = (eta^{ab} p_a p_b + m^2 c^2)^2", sp.simplify(det - (pp + m**2 * c**2) ** 2) == 0, eq=e)
    E_sol = sp.solve(sp.Eq(pp + m**2 * c**2, 0), E)
    P2 = p1**2 + p2**2 + p3**2
    check(NAME, "the determinant vanishes at E^2 = p^2 c^2 + m^2 c^4, the library's 'Energy-momentum relation'",
          holds("Energy-momentum relation", E=sp.sqrt(c**2 * P2 + m**2 * c**4), p=sp.sqrt(P2), c=c, m=m)
          and any(sp.simplify(sol - sp.sqrt(c**2 * P2 + m**2 * c**4)) == 0 for sol in E_sol), eq=e)
    BRIDGES[e.key] = ["Energy-momentum relation"]

    # kernel dimension at a rational on-shell point: m = c = 1, p = (3/4, 0, 0), E = +-5/4
    sub = {m: 1, c: 1, p1: sp.Rational(3, 4), p2: 0, p3: 0}
    dim = lambda En: len(D_plus.subs(sub).subs(E, En).nullspace())
    e2 = _eq("gcf_dirac_states", "Two states at each sign of the energy on the mass shell",
             GCF + ", \"The Dirac (spin) equation\"; anti-states of [CD]",
             r"\dim\ker(\gamma\!\cdot\!p+mc)=\begin{cases}2&E=\pm\sqrt{p^{2}c^{2}+m^{2}c^{4}}\\0&\text{otherwise}\end{cases}",
             "At m = c = 1 and p = (3/4, 0, 0), where the energy is 5/4, the kernel of gamma.p + mc is two dimensional at "
             "E = +5/4 and at E = -5/4, and zero at E = 1 (off the shell). That is the four states of a four-component "
             "spinor: two spin states of a particle and two of the anti-state of the relativistic Hamiltonian "
             "(the sign of E in the constraint, see classical_relativistic). At rest the kernel at E = +mc^2 is the vectors "
             "(phi, 0): the lower two components vanish, which is why the two chiral parts of the rest-frame spinor are "
             "equal in the next statement.", cites=("carcassi-field", "carcassi-derivation"))
    check(NAME, "the kernel has dimension 2 at E = +5/4", dim(sp.Rational(5, 4)) == 2, eq=e2)
    check(NAME, "the kernel has dimension 2 at E = -5/4 (the anti-states)", dim(-sp.Rational(5, 4)) == 2, eq=e2)
    check(NAME, "the kernel is zero off the shell, at E = 1", dim(1) == 0, eq=e2)
    rest = D_plus.subs({m: 1, c: 1, p1: 0, p2: 0, p3: 0, E: 1})
    ker = rest.nullspace()
    check(NAME, "at rest and E = mc^2 the kernel is spanned by vectors with zero lower components",
          len(ker) == 2 and all(v[2] == 0 and v[3] == 0 for v in ker), eq=e2)


# --------------------------------------------------------------------------------------------------
def _spin():
    c, hbar = sp.symbols("c hbar", positive=True)
    a1, a2, b1, b2 = sp.symbols("a1 a2 b1 b2", real=True)           # a spinor xi = (a1 + i a2, b1 + i b2)
    d1, d2, f1, f2 = sp.symbols("d1 d2 f1 f2", real=True)           # another spinor eta
    sig = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
    xi = sp.Matrix([a1 + sp.I * a2, b1 + sp.I * b2])
    et = sp.Matrix([d1 + sp.I * d2, f1 + sp.I * f2])
    dag = lambda v: v.H

    def vec(sp_inor, sign):
        return sp.Matrix([sp.simplify((dag(sp_inor) * sp_inor)[0])] + [sp.simplify(sign * (dag(sp_inor) * s * sp_inor)[0]) for s in sig])

    nR, nL = vec(xi, 1), vec(et, -1)
    dot = lambda x, y: sp.expand((x.T * ETA * y)[0])
    u = c * (nR + nL) / 2
    s = hbar * (nR - nL) / 4
    nrm = lambda sp_inor: sp.expand((dag(sp_inor) * sp_inor)[0])
    e = _eq("gcf_dirac_spin", "Velocity and spin of the Dirac note from two null vectors",
            GCF + ", \"For spin 1/2 (Dirac)\"",
            r"n_R=\xi^{\dagger}(1,\boldsymbol\sigma)\xi,\ n_L=\eta^{\dagger}(1,-\boldsymbol\sigma)\eta:\quad n^2=0,\ \ "
            r"u=\tfrac c2(n_R+n_L),\ s=\tfrac\hbar4(n_R-n_L):\ \ u\!\cdot\!s=0;%%BR%%"
            r"\xi=\eta,\ \xi^{\dagger}\xi=1\ \Longrightarrow\ u=(c,\mathbf 0),\ \ s=(0,\tfrac\hbar2\hat n),\ \ "
            r"u\!\cdot\!u=-c^{2},\ s\!\cdot\!s=\tfrac{\hbar^{2}}4",
            "The vector xi^dagger (1, sigma) xi of a two-component spinor is null: its time component is the norm and its "
            "spatial part has the same length. For u = (c/2)(n_R + n_L) and s = (hbar/4)(n_R - n_L), u.s is a difference "
            "of two null squares and vanishes for any two spinors. The note's normalisation u.u = -c^2 needs n_R.n_L = "
            "-2: with each spinor of unit norm that is n_R.n_L = -1 - n_R-hat.n_L-hat in the notation of the spin "
            "directions, so it holds exactly when the two chiralities point the same way (checked with xi = eta). Then "
            "u = (c, 0) and s = (0, hbar n/2), a spin of magnitude hbar/2 at rest. This is the form of the relation at "
            "rest; a boosted spinor has n_R^0 != n_L^0 and is not checked.")
    check(NAME, "n_R and n_L are null: -(xi^dagger xi)^2 + |xi^dagger sigma xi|^2 = 0 for a generic spinor",
          dot(nR, nR) == 0 and dot(nL, nL) == 0, eq=e)
    check(NAME, "u.s = (c hbar / 8)(n_R.n_R - n_L.n_L) = 0 for any two spinors", sp.expand(dot(u, s)) == 0, eq=e)
    same = {d1: a1, d2: a2, f1: b1, f2: b2}
    norm1 = {b2: sp.sqrt(1 - a1**2 - a2**2 - b1**2)}
    uu = sp.simplify(dot(u, u).subs(same).subs(norm1))
    ss = sp.simplify(dot(s, s).subs(same).subs(norm1))
    check(NAME, "with xi = eta and xi^dagger xi = 1: u.u = -c^2 and s.s = hbar^2/4", sp.simplify(uu + c**2) == 0 and sp.simplify(ss - hbar**2 / 4) == 0, eq=e)
    check(NAME, "then u = (c, 0, 0, 0) and the spatial part of s has length hbar/2",
          sp.simplify(u.subs(same).subs(norm1) - sp.Matrix([c, 0, 0, 0])) == sp.zeros(4, 1)
          and sp.simplify((s[1:, 0].T * s[1:, 0])[0].subs(same).subs(norm1) - hbar**2 / 4) == 0, eq=e)
    check(NAME, "u.u = -c^2 needs both spinors normalised: (xi^dagger xi, eta^dagger eta) = (1, 1) is used",
          sp.simplify((nrm(xi).subs(norm1)) - 1) == 0, eq=e)
    # the two chiralities with opposite spin directions: u.u is no longer -c^2
    xi_up = sp.Matrix([1, 0])
    et_dn = sp.Matrix([0, 1])
    n_up, n_dn = vec(xi_up, 1), vec(et_dn, -1)
    u_ud = c * (n_up + n_dn) / 2
    check(NAME, "for opposite spin directions u.u = -(c^2/2)(1 + n_R-hat.n_L-hat) = 0, a null vector, not -c^2",
          dot(u_ud, u_ud) == 0, eq=e)


# --------------------------------------------------------------------------------------------------
def _precession():
    th, sz, tau = sp.symbols("theta s_z t", real=True)
    b = sp.Symbol("b", positive=True)
    sx_ = sp.sqrt(1 - sz**2) * sp.cos(th)
    sy_ = sp.sqrt(1 - sz**2) * sp.sin(th)
    s_vec = sp.Matrix([sx_, sy_, sz])
    pb = lambda f, g: sp.diff(f, th) * sp.diff(g, sz) - sp.diff(g, th) * sp.diff(f, sz)
    Bx, By, Bz = sp.symbols("B_x B_y B_z", real=True)
    B = sp.Matrix([Bx, By, Bz])
    H = (B.T * s_vec)[0]
    flow = sp.Matrix([pb(si, H) for si in s_vec])               # d s_i / dt = {s_i, H}
    cross = B.cross(s_vec)
    e = _eq("gcf_spin_precession", "A classical spin in a field precesses",
            GCF + ", \"For non relativistic spin 1/2\", H = B^i s_i",
            r"\frac{d\mathbf s}{dt}=\{\mathbf s,H\}=\mathbf B\times\mathbf s,\qquad \mathbf B=b\,\hat z:\ \ \dot\theta=b,\ \dot s_z=0",
            "On the sphere with the form d theta ^ d s_z, Hamilton's equation for H = B.s is ds/dt = B x s: the spin turns "
            "about B at the rate |B|, keeping its length and the component along B. For B = b z the angle advances as "
            "theta = theta_0 + b t and s_z is constant. This is the equation of motion that the note's \\{s_i, H\\} gives "
            "once its index is corrected (models/carcassi.py).")
    check(NAME, "{s_i, H} = (B x s)_i for H = B.s and every component", sp.simplify(flow - cross) == sp.zeros(3, 1), eq=e)
    Hz = b * sz
    check(NAME, "for B = b z: d theta/dt = {theta, H} = b and d s_z/dt = {s_z, H} = 0",
          pb(th, Hz) == b and pb(sz, Hz) == 0, eq=e)
    check(NAME, "H and the length of s are conserved along the flow: {H, H} = 0 and {s.s, H} = 0",
          pb(H, H) == 0 and sp.simplify(pb(s_vec.dot(s_vec), H)) == 0, eq=e)


# --------------------------------------------------------------------------------------------------
def _field_equations():
    t, x = sp.symbols("t x", real=True)
    phi = sp.Function("phi")(t, x)
    V = sp.Function("V")
    # time-based: H = pi^2/2 + (d_x phi)^2/2 + V(phi); d_t phi = pi, d_t pi = -dH/dphi + d_x dH/d(phi_x)
    ph, px, pi_ = sp.symbols("ph px pi_")
    Hd = pi_**2 / 2 + px**2 / 2 + V(ph)
    dt_phi = sp.diff(Hd, pi_)
    dt_pi = -sp.diff(Hd, ph) + sp.diff(sp.diff(Hd, px).subs({px: sp.diff(phi, x)}), x)
    dt_pi = dt_pi.subs({ph: phi, px: sp.diff(phi, x), pi_: sp.diff(phi, t)})
    time_based = sp.simplify(sp.diff(dt_phi.subs(pi_, sp.diff(phi, t)), t) - dt_pi)     # d_t(d_t phi) - d_t pi = 0
    # covariant: pi^a = -eta^{ab} d_b phi, equation d_a pi^a = -V'(phi)
    coords = (t, x)
    eta_inv = sp.diag(-1, 1)
    pi_up = [-sum(eta_inv[a, b] * sp.diff(phi, coords[b]) for b in range(2)) for a in range(2)]
    cov = sp.simplify(sum(sp.diff(pi_up[a], coords[a]) for a in range(2)) + sp.diff(V(phi), phi))
    # Euler-Lagrange for L = phi_t^2/2 - phi_x^2/2 - V(phi)
    from sympy.calculus.euler import euler_equations
    L = sp.diff(phi, t) ** 2 / 2 - sp.diff(phi, x) ** 2 / 2 - V(phi)
    el = euler_equations(L, phi, [t, x])[0].lhs
    wave = sp.diff(phi, t, 2) - sp.diff(phi, x, 2) + sp.diff(V(phi), phi)
    e = _eq("gcf_field_equations", "The time-based, covariant and Lagrangian field equations agree",
            GCF + ", \"Classical field theory\" (textbook, covariant and what is needed)",
            r"\partial_t\phi=\partial_\pi\mathcal H,\ \partial_t\pi=-\partial_\phi\mathcal H+\partial_i\partial_{\partial_i\phi}\mathcal H;\ \ "
            r"\partial_a\phi=\partial_{\pi^a}\mathcal H,\ \partial_a\pi^a=-\partial_\phi\mathcal H:\ \ "
            r"\Box\phi=V'(\phi)\ \text{in both}",
            "For the scalar field with density (1/2)pi^2 + (1/2)(grad phi)^2 + V(phi), the textbook equations of the "
            "note give d_t^2 phi = d_x^2 phi - V'(phi) in one space dimension. The covariant ones, with the De Donder-Weyl "
            "Hamiltonian -(1/2) eta_{ab} pi^a pi^b + V and pi^a = -eta^{ab} d_b phi (so pi^t is the time-based momentum), "
            "give the same wave equation, and so does the Euler-Lagrange equation of L = (1/2) phi_t^2 - (1/2) phi_x^2 - V. "
            "Checked in one space dimension with c = 1 and an arbitrary V.")
    check(NAME, "the textbook equations give phi_tt - phi_xx + V'(phi) = 0", sp.simplify(time_based - wave) == 0, eq=e)
    check(NAME, "the covariant equations d_a pi^a = -V' with pi^a = -eta^{ab} d_b phi give the same equation",
          sp.simplify(cov - wave) == 0, eq=e)
    check(NAME, "the Euler-Lagrange equation of L = phi_t^2/2 - phi_x^2/2 - V is minus the same equation (sympy's sign convention)",
          sp.simplify(el + wave) == 0, eq=e)
    check(NAME, "the time component pi^t of the covariant momentum is d_t phi, the momentum of the time-based version",
          sp.simplify(pi_up[0] - sp.diff(phi, t)) == 0, eq=e)


# --------------------------------------------------------------------------------------------------
def _field_symplectic():
    n = 3
    K = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"K{min(i, j)}{max(i, j)}"))
    Kns = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"M{i}{j}"))
    I, Z = sp.eye(n), sp.zeros(n)
    Omega = sp.Matrix(sp.BlockMatrix([[Z, I], [-I, Z]]))
    gen = lambda M: sp.Matrix(sp.BlockMatrix([[Z, I], [-M, Z]]))     # d phi/dt = pi, d pi/dt = -M phi
    sym = (gen(K).T * Omega + Omega * gen(K)).applyfunc(sp.expand)
    non = (gen(Kns).T * Omega + Omega * gen(Kns)).applyfunc(sp.expand)
    e = _eq("gcf_field_symplectic", "The form of a lattice field is preserved by a quadratic Hamiltonian with symmetric coupling",
            GCF + ", \"What I need\": omega = integral of delta phi ^ delta pi",
            r"H=\tfrac12\pi^{T}\pi+\tfrac12\phi^{T}K\phi,\ \ \dot\phi=\pi,\ \dot\pi=-K\phi:\quad "
            r"A^{T}\Omega+\Omega A=0\iff K=K^{T}",
            "On a lattice of three sites the field is the vector (phi, pi) and the form the sum of dphi_i ^ dpi_i, the "
            "discrete counterpart of the note's integral. The flow of the Hamiltonian (1/2) pi.pi + (1/2) phi K phi has the "
            "generator A with blocks (0, 1; -K, 0), and A^T Omega + Omega A = 0, which is preservation of the form, "
            "holds for a symmetric K and fails for a generic matrix: the antisymmetric part of K is a force that does "
            "not derive from a Hamiltonian. Three sites only, with a generic symmetric K of six independent symbols.")
    check(NAME, "A^T Omega + Omega A = 0 for a generic symmetric 3 x 3 coupling K", sym == sp.zeros(2 * n), eq=e)
    check(NAME, "for a generic matrix the same expression is nonzero, and it is built from M - M^T",
          non != sp.zeros(2 * n) and sp.expand(non[:n, :n] - (Kns.T - Kns)).is_zero_matrix, eq=e)


# --------------------------------------------------------------------------------------------------
def _foliation():
    t, x = sp.symbols("t x", real=True)
    s_, y_ = sp.symbols("s y", positive=True)
    # Milne coordinates in 1 + 1 dimensions: t = s cosh y, x = s sinh y
    T, X = s_ * sp.cosh(y_), s_ * sp.sinh(y_)
    jac = sp.Matrix([[sp.diff(T, s_), sp.diff(T, y_)], [sp.diff(X, s_), sp.diff(X, y_)]])
    J = sp.simplify(jac.det())
    V = sp.Matrix([sp.diff(T, s_), sp.diff(X, s_)])                       # d_s x^a at fixed y
    s_of = sp.sqrt(t**2 - x**2)
    # V as a field on spacetime
    Vtx = sp.Matrix([t / s_of, x / s_of])
    div = sp.simplify(sp.diff(Vtx[0], t) + sp.diff(Vtx[1], x))
    grad_up = sp.Matrix([-sp.diff(s_of, t), sp.diff(s_of, x)])            # d^a s = eta^{ab} d_b s, eta = diag(-1, 1)
    norm = sp.simplify(-sp.diff(s_of, t) ** 2 + sp.diff(s_of, x) ** 2)
    # a test function pi(s, y) and its divergence along V
    Pi = s_**2 * y_ + s_ * y_**2
    Pi_tx = Pi.subs({s_: s_of, y_: sp.atanh(x / t)})
    pi_up = Pi_tx * Vtx
    lhs = sp.diff(pi_up[0], t) + sp.diff(pi_up[1], x)
    rhs = (sp.diff(Pi, s_) + Pi / s_).subs({s_: s_of, y_: sp.atanh(x / t)})
    # the wave operator in Milne coordinates: -d_t^2 + d_x^2 = -(d_s^2 + d_s/s - d_y^2/s^2)
    Phi = s_**3 * y_**2 + s_ * y_
    Phi_tx = Phi.subs({s_: s_of, y_: sp.atanh(x / t)})
    box = -sp.diff(Phi_tx, t, 2) + sp.diff(Phi_tx, x, 2)
    milne = (-(sp.diff(Phi, s_, 2) + sp.diff(Phi, s_) / s_ - sp.diff(Phi, y_, 2) / s_**2)).subs({s_: s_of, y_: sp.atanh(x / t)})
    # a rigid foliation: s = gamma (t - v x), d^a s = (-gamma, -gamma v), V = -d^a s = (gamma, gamma v)
    v = sp.Symbol("v", positive=True)
    gam = 1 / sp.sqrt(1 - v**2)
    s_rigid = gam * (t - v * x)
    V_rigid = sp.Matrix([sp.diff(s_rigid, t), -sp.diff(s_rigid, x)])              # -d^a s = (d_t s, -d_x s)
    div_rigid = sp.simplify(sp.diff(V_rigid[0], t) + sp.diff(V_rigid[1], x))
    e = _eq("gcf_foliation_divergence", "The divergence of the evolution direction: zero for a rigid foliation, 1/s for constant proper time",
            GCF + ", \"Possible link to covariant field theory\" (the step d_a d_s x^a = d_s d_a x^a = 0)",
            r"\pi^{a}=\pi\,\partial_sx^{a}\ \Longrightarrow\ \partial_a\pi^{a}=\partial_s\pi+\pi\,\partial_a\partial_sx^{a},\quad "
            r"\partial_a\partial_sx^{a}=\partial_s\ln\Bigl|\frac{\partial x}{\partial(s,s_\perp)}\Bigr|;%%BR%%"
            r"\text{parallel hyperplanes: }0;\ \ t=s\cosh y,\ x=s\sinh y:\ \ \frac1s,\ \ \Box\phi=-\Bigl(\phi_{ss}+\frac{\phi_s}{s}-\frac{\phi_{yy}}{s^{2}}\Bigr)",
            "The note writes pi^a = pi d_s x^a and takes d_a pi^a = d_s pi because \"d_a d_s x^a = d_s d_a x^a = d_s "
            "delta^a_a = 0\". The derivative d_s is taken at fixed s_perp and d_a is the space-time derivative, and they "
            "do not commute. The correct statement is d_a pi^a = d_s pi + pi d_a(d_s x^a), with the divergence of the "
            "evolution direction, which Liouville's formula identifies with d_s ln J, the logarithmic rate at which the "
            "volume element of the foliation grows along s. It is zero for a foliation by parallel hyperplanes with the "
            "same time direction (checked for a boosted one) and 1/s for the hyperbolae t^2 - x^2 = s^2, where "
            "d^a s = -d_s x^a and d_a s d^a s = -1 both hold, so the note's earlier \"is this true\" is answered yes and "
            "the step above is not. In that foliation the covariant equation along s has the friction term pi/s: the "
            "wave operator reads -(phi_ss + phi_s/s - phi_yy/s^2), as in an expanding universe. The note's equations "
            "of motion in s are right for the foliations in which the divergence vanishes; for the others a term must be "
            "added. One space dimension; the general statement is Liouville's formula.")
    check(NAME, "Milne coordinates: the Jacobian of (t, x) with respect to (s, y) is s", sp.simplify(J - s_) == 0, eq=e)
    check(NAME, "the unit gradient: d_a s d^a s = -1 and d^a s = -d_s x^a on the hyperbolae (the note's 'is this true': yes)",
          norm == -1 and sp.simplify(grad_up + Vtx) == sp.zeros(2, 1), eq=e)
    check(NAME, "the divergence d_a(d_s x^a) is 1/s, not 0, and equals d_s ln J = 1/s",
          sp.simplify(div - 1 / s_of) == 0 and sp.simplify(sp.diff(sp.log(J), s_) - 1 / s_) == 0, eq=e)
    check(NAME, "d_a(pi V^a) = d_s pi + pi/s for a test function pi(s, y), not d_s pi",
          sp.simplify(lhs - rhs) == 0 and sp.simplify(lhs - sp.diff(Pi, s_).subs({s_: s_of, y_: sp.atanh(x / t)})) != 0, eq=e)
    check(NAME, "the wave operator in Milne coordinates is -(phi_ss + phi_s/s - phi_yy/s^2), with the friction term phi_s/s",
          sp.simplify(box - milne) == 0, eq=e)
    check(NAME, "for the boosted rigid foliation s = gamma (t - v x) the divergence is 0 and d^a s = -d_s x^a",
          div_rigid == 0 and sp.simplify(-sp.diff(s_rigid, t) ** 2 + sp.diff(s_rigid, x) ** 2 + 1) == 0, eq=e)
