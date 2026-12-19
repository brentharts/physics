"""The quantum half of Carcassi's derivation, in the finite and concrete cases a computer can check.

Source: Carcassi, Aidala, Baker and Bieri, "From physical assumptions to classical and quantum Hamiltonian and
Lagrangian particle mechanics" [CD], tiny edition, section "Irreducible systems": the subsections on the inner product
and operators, quantum mechanics, and time dependence and the kinematic assumption.

Verified here:
  * The projection P_psi(phi) = <psi|phi> psi / |psi|^2 on C^2: linear and idempotent, the same fraction of each state
    is prepared like the other, and projecting there and back returns a non-negative multiple of the state. A product
    without the conjugation fails the last property, which is the property the paper uses for conjugate symmetry.
  * The Schroedinger equation on C^2 with a Hermitian H is Hamilton's equations for h = <psi|H|psi> in the coordinates
    psi_k = (q_k + i p_k)/sqrt(2 hbar); the norm is conserved exactly when H is Hermitian; the evolution, made real,
    preserves the metric and the symplectic form of models/complex_inner_product.py.
  * Two unit states are joined by a unitary evolution exp(O alpha / (i hbar)) with O Hermitian.
  * The invariant Hamiltonian in 1+1 dimensions with the book's metric dx^2 - c^2 dt^2: on a plane wave the free
    equation is E^2 = p^2 c^2 + m^2 c^4, it is the library's Klein-Gordon equation up to a factor, the commutator
    m [Q, H]/(i hbar) is the kinetic momentum, -i hbar D = P - A, and D is gauge covariant. The momentum conjugate to
    time acts on the plane wave as -E, the convention models/carcassi.py found the boost note to need.

Not tested: every proposition (that deterministic and reversible evolution of an irreducible material is unitary, that
a continuous one admits a Hamiltonian), anything in infinite dimension (Schwartz space, self-adjointness of unbounded
operators, the projection postulate), and the physical reading. The paper only sketches the time-dependent case, and
the checks follow the sketch.
"""
import sympy as sp

import knowledgebase as kb
from eqlib import Equation, check, register
from models.carcassi_bridges import holds
from models.complex_inner_product import realify

NAME = "irreducible_evolution"
ENTRY = "carcassi"
CD = "[CD] Carcassi et al., From physical assumptions to classical and quantum mechanics"

# registered key -> knowledge-base equations it cross-checks (read by models/knowledge.py)
BRIDGES: dict[str, list[str]] = {}


def _eq(key, title, source, latex, notes, cites, kind="paper"):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind=kind, source=source,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def build_and_verify():
    _projections()
    _schroedinger_is_hamilton()
    _joining_two_states()
    _invariant_hamiltonian()


def _zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


def _vec(name):
    re_, im_ = sp.symbols(f"{name}_1r {name}_2r", real=True), sp.symbols(f"{name}_1i {name}_2i", real=True)
    return sp.Matrix([re_[0] + sp.I * im_[0], re_[1] + sp.I * im_[1]])


# --------------------------------------------------------------------------------------------------
def _projections():
    psi, phi, chi = _vec("psi"), _vec("phi"), _vec("chi")
    lam, mu = sp.symbols("lambda mu")
    ip = lambda u, v: sp.expand((u.H * v)[0])
    nrm = lambda u: ip(u, u)
    P = lambda u, v: (ip(u, v) / nrm(u)) * u                         # the component of v prepared like u
    mzero = lambda m: all(_zero(x) for x in m)
    e = _eq("qev_projection", "The projection on a state and the inner product", CD + ", inner product and operators",
            r"\mathsf P_{\psi}(\phi)=\frac{\langle\psi|\phi\rangle}{|\psi|^2}\,\psi,\qquad "
            r"\frac{|\mathsf P_{\psi}(\phi)|^2}{|\phi|^2}=\frac{|\mathsf P_{\phi}(\psi)|^2}{|\psi|^2},\qquad "
            r"\mathsf P_{\psi}(\mathsf P_{\phi}(\psi))=\frac{|\langle\psi|\phi\rangle|^2}{|\psi|^2|\phi|^2}\,\psi",
            "The paper defines the inner product through the projection on a state and two physical requirements: the "
            "fraction of phi prepared like psi equals the fraction of psi prepared like phi, and projecting psi on phi and "
            "back gives psi times a non-negative number, with no change of phase. Both hold for the Hermitian product on "
            "C^2, for generic vectors. A bilinear product without the conjugation fails the second: the factor is complex. "
            "This is the direction 'the inner product has the properties'; that the properties force an inner product is "
            "the paper's proposition and is not tested.", ["carcassi-derivation"])
    check(NAME, "P_psi is linear and idempotent",
          mzero(P(psi, lam * phi + mu * chi) - lam * P(psi, phi) - mu * P(psi, chi)) and mzero(P(psi, P(psi, phi)) - P(psi, phi)), eq=e)
    check(NAME, "P_psi(c psi) = c psi", mzero(P(psi, lam * psi) - lam * psi), eq=e)
    check(NAME, "the two fractions are equal: |P_psi phi|^2 |psi|^2 = |P_phi psi|^2 |phi|^2",
          _zero(nrm(P(psi, phi)) * nrm(psi) - nrm(P(phi, psi)) * nrm(phi)), eq=e)
    r = sp.expand(ip(psi, phi) * ip(phi, psi))
    check(NAME, "P_psi(P_phi(psi)) = r psi with r = |<psi|phi>|^2 / (|psi|^2 |phi|^2), real and non-negative",
          mzero(P(psi, P(phi, psi)) - r / (nrm(psi) * nrm(phi)) * psi) and sp.im(r) == 0
          and _zero(r - sp.Abs(ip(psi, phi))**2), eq=e)
    bil = lambda u, v: sp.expand((u.T * v)[0])
    a_, b_ = sp.Matrix([1, 0]), sp.Matrix([1 + sp.I, 1])
    factor = sp.simplify(bil(a_, b_) * bil(b_, a_) / (bil(a_, a_) * bil(b_, b_)))
    check(NAME, "without the conjugation the factor is complex: 2i/(1 + 2i) for psi = (1, 0), phi = (1 + i, 1)",
          sp.simplify(factor - 2 * sp.I / (1 + 2 * sp.I)) == 0 and sp.im(factor) != 0, eq=e)


# --------------------------------------------------------------------------------------------------
def _schroedinger_is_hamilton():
    hbar, t, w, E0 = sp.symbols("hbar t w E_0", positive=True)
    h11, h22, u, v, g1, g2 = sp.symbols("h_11 h_22 u v gamma_1 gamma_2", real=True)
    q1, q2, p1, p2 = sp.symbols("q_1 q_2 p_1 p_2", real=True)
    H = sp.Matrix([[h11, u + sp.I * v], [u - sp.I * v, h22]])
    psi = sp.Matrix([q1 + sp.I * p1, q2 + sp.I * p2]) / sp.sqrt(2 * hbar)
    h = sp.expand((psi.H * H * psi)[0])
    dpsi = (H * psi) / (sp.I * hbar)                                     # i hbar d psi/dt = H psi
    qdot = [sp.expand(sp.sqrt(2 * hbar) * sp.re(sp.expand(x))) for x in dpsi]
    pdot = [sp.expand(sp.sqrt(2 * hbar) * sp.im(sp.expand(x))) for x in dpsi]
    e = _eq("qev_schroedinger_hamilton", "The Schroedinger equation is Hamilton's equations", CD + ", quantum mechanics",
            r"\imath\hbar\,\partial_t\psi=H\psi,\ \ \psi_k=\frac{q_k+\imath p_k}{\sqrt{2\hbar}},\ \ h=\langle\psi|H|\psi\rangle"
            r"\ \Longrightarrow\ \dot q_k=\frac{\partial h}{\partial p_k},\ \ \dot p_k=-\frac{\partial h}{\partial q_k};%%BR%%"
            r"\frac{d}{dt}\langle\psi|\psi\rangle=\frac{1}{\imath\hbar}\langle\psi|H-H^\dagger|\psi\rangle",
            "The paper remarks that deterministic and reversible evolution preserves the structure that defines a state: a "
            "symplectic form in the classical case, an inner product in the quantum one. On C^2 the two are the same "
            "equations. With the real and imaginary parts of the wave function as coordinates and momenta, the Schroedinger "
            "equation for a Hermitian H is Hamilton's equations for the expectation of H, so its flow preserves the "
            "symplectic form (the imaginary part of the inner product); it also preserves the metric (the real part), "
            "which a general Hamiltonian flow does not. The norm is conserved exactly when H is Hermitian. The paper's "
            "propositions are stated for function spaces and are not tested.", ["carcassi-derivation"])
    check(NAME, "h = <psi|H|psi> is real for Hermitian H", sp.im(h) == 0, eq=e)
    check(NAME, "dq_k/dt = dh/dp_k and dp_k/dt = -dh/dq_k for a generic Hermitian 2 x 2 H",
          all(_zero(qd - sp.diff(h, p)) and _zero(pd + sp.diff(h, q)) for qd, pd, q, p in zip(qdot, pdot, (q1, q2), (p1, p2))), eq=e)
    norm_rate = lambda Hm: sp.expand(((Hm * psi / (sp.I * hbar)).H * psi + psi.H * (Hm * psi / (sp.I * hbar)))[0])
    check(NAME, "the norm is constant for Hermitian H", _zero(norm_rate(H)), eq=e)
    Hn = H - sp.I * sp.diag(g1, g2)                                       # an anti-Hermitian part: decay
    check(NAME, "with H - i Gamma the norm changes at the rate -2 <psi|Gamma|psi> / hbar",
          _zero(norm_rate(Hn) + 2 * sp.expand((psi.H * sp.diag(g1, g2) * psi)[0]) / hbar), eq=e)
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    Hc = E0 * sp.eye(2) + hbar * w * sy
    U = sp.exp(-sp.I * E0 * t / hbar) * (sp.cos(w * t) * sp.eye(2) - sp.I * sp.sin(w * t) * sy)
    check(NAME, "U(t) = exp(-i E0 t/hbar)(cos wt - i sigma_y sin wt) solves i hbar dU/dt = H U for H = E0 + hbar w sigma_y, U(0) = 1",
          sp.simplify(sp.I * hbar * sp.diff(U, t) - Hc * U) == sp.zeros(2) and U.subs(t, 0) == sp.eye(2), eq=e)
    Ur = realify(U.applyfunc(sp.expand_complex))
    n = 2
    J = sp.Matrix(sp.BlockMatrix([[sp.zeros(n), -sp.eye(n)], [sp.eye(n), sp.zeros(n)]]))
    check(NAME, "U is unitary; made real, it preserves the Euclidean metric and the symplectic form and commutes with J",
          sp.simplify(U.H * U - sp.eye(2)) == sp.zeros(2) and sp.simplify(Ur.T * Ur - sp.eye(4)) == sp.zeros(4)
          and sp.simplify(Ur.T * J.T * Ur - J.T) == sp.zeros(4) and sp.simplify(Ur * J - J * Ur) == sp.zeros(4), eq=e)
    BRIDGES[e.key] = ["Schrodinger equation (time-dependent)"]


# --------------------------------------------------------------------------------------------------
def _joining_two_states():
    al, be = sp.symbols("alpha beta", real=True)
    hbar = sp.symbols("hbar", positive=True)
    psi1 = sp.Matrix([1, 0])
    psi2 = sp.Matrix([sp.cos(al), sp.exp(sp.I * be) * sp.sin(al)])       # any unit vector, up to a phase
    K = sp.Matrix([[0, -sp.exp(-sp.I * be)], [sp.exp(sp.I * be), 0]])    # the rotation of the plane of psi1, psi2
    O = sp.I * hbar * K
    e = _eq("qev_joining_states", "Two states are joined by a unitary evolution", CD + ", irreducible material",
            r"\psi_2=e^{\frac{O\alpha}{\imath\hbar}}\psi_1,\qquad \frac{O}{\imath\hbar}=|e_2\rangle\langle\psi_1|-|\psi_1\rangle\langle e_2|,"
            r"\quad O=O^\dagger",
            "The paper argues that two quantum particle states, being at equilibrium with the same entropy, can always be "
            "joined by a deterministic and reversible evolution: the rotation in the plane they span. On C^2, with the first "
            "state (1, 0) and the second any unit vector (a common phase is not physical), the generator is Hermitian and "
            "its exponential takes one state to the other. The classical contrast, that two distributions of different "
            "entropy cannot be joined by a canonical map, is the check of models/carcassi.py that a canonical linear map "
            "leaves the entropy of a Gaussian unchanged.", ["carcassi-derivation"])
    check(NAME, "O is Hermitian and (O/(i hbar))^2 = -1", sp.simplify(O - O.H) == sp.zeros(2) and sp.simplify(K * K + sp.eye(2)) == sp.zeros(2), eq=e)
    Uk = sp.cos(al) * sp.eye(2) + sp.sin(al) * K                          # exp(alpha K), since K^2 = -1
    check(NAME, "exp(alpha K) = cos(alpha) + K sin(alpha): it satisfies dU/d alpha = K U with U(0) = 1",
          sp.simplify(sp.diff(Uk, al) - K * Uk) == sp.zeros(2) and Uk.subs(al, 0) == sp.eye(2), eq=e)
    check(NAME, "it is unitary and takes psi_1 to psi_2", sp.simplify(Uk.H * Uk - sp.eye(2)) == sp.zeros(2)
          and sp.simplify(Uk * psi1 - psi2) == sp.zeros(2, 1), eq=e)
    check(NAME, "both states have unit norm, so both have zero entropy in the count of cip_entropy",
          sp.simplify((psi2.H * psi2)[0] - 1) == 0 and (psi1.H * psi1)[0] == 1, eq=e)


# --------------------------------------------------------------------------------------------------
def _invariant_hamiltonian():
    t, x = sp.symbols("t x", real=True)
    hbar, m, c = sp.symbols("hbar m c", positive=True)
    E, p = sp.symbols("E p", real=True)
    f = sp.Function("f")(t, x)
    At, Ax, chi = sp.Function("A_t")(t, x), sp.Function("A_x")(t, x), sp.Function("chi")(t, x)
    gtt, gxx = -1 / c**2, sp.Integer(1)                                   # inverse of g = dx^2 - c^2 dt^2
    Pt = lambda F: -sp.I * hbar * sp.diff(F, t)
    Px = lambda F: -sp.I * hbar * sp.diff(F, x)

    def Hinv(F, A_t=At, A_x=Ax):
        kt = lambda G: Pt(G) - A_t * G
        kx = lambda G: Px(G) - A_x * G
        return (gtt * kt(kt(F)) + gxx * kx(kx(F)) + m**2 * c**2 * F) / (2 * m)
    wave = sp.exp(sp.I * (p * x - E * t) / hbar)
    free = sp.simplify(Hinv(wave, 0, 0) / wave)
    e = _eq("qev_invariant_hamiltonian", "The invariant Hamiltonian and the Klein-Gordon equation",
            CD + ", time dependence and kinematic assumption (a sketch in the paper)",
            r"\mathcal H=\frac{1}{2m}\big((P_\alpha-A_\alpha)g^{\alpha\beta}(P_\beta-A_\beta)+m^2c^2\big),\quad \mathcal H\tilde\psi=0;"
            r"\qquad \tilde\psi=e^{\imath(px-Et)/\hbar}:\ E^2=p^2c^2+m^2c^4;%%BR%%"
            r"m\frac{[Q^\alpha,\mathcal H]}{\imath\hbar}=g^{\alpha\beta}(P_\beta-A_\beta),\qquad "
            r"-\imath\hbar D_\alpha=P_\alpha-A_\alpha,\ \ D_\alpha=\partial_\alpha+\frac{A_\alpha}{\imath\hbar}",
            "Checked in one space and one time dimension with the paper's metric g = dx^2 - c^2 dt^2 and P = -i hbar d. On a "
            "plane wave the free constraint is the energy-momentum relation; with the opposite signature the printed "
            "equation would have the wrong relative sign, so the equation and the metric of the paper agree. The free "
            "operator is the library's Klein-Gordon operator times hbar^2/2m. The commutator of a coordinate with the "
            "invariant Hamiltonian is the kinetic momentum with its index raised, the paper's linear relation between "
            "velocity and conjugate momentum; the gauge covariant derivative is the kinetic momentum up to -i hbar, and it "
            "is covariant under psi -> exp(i chi/hbar) psi, A -> A + d chi. The momentum conjugate to time acts on the "
            "plane wave as -E, while the paper's operator E = i hbar d/dt gives +E: the sign convention E = -p_t that the "
            "boost note needs (models/carcassi.py). The paper gives this part as a sketch.",
            ["carcassi-derivation", "carcassi-boosts"])
    check(NAME, "on a plane wave the free invariant Hamiltonian is (p^2 - E^2/c^2 + m^2 c^2)/2m",
          _zero(free - (p**2 - E**2 / c**2 + m**2 * c**2) / (2 * m)), eq=e)
    Epos = sp.sqrt(p**2 * c**2 + m**2 * c**4)
    check(NAME, "it vanishes exactly on the library's 'Energy-momentum relation'",
          _zero(free.subs(E, Epos)) and holds("Energy-momentum relation", E=Epos, p=p, c=c, m=m)
          and sp.factor(free) == sp.factor(-(E**2 - Epos**2) / (2 * m * c**2)), eq=e)
    wrong = sp.simplify(((1 / c**2) * Pt(Pt(wave)) - Px(Px(wave)) + m**2 * c**2 * wave) / (2 * m * wave))
    check(NAME, "with the signature (+,-) the printed form would be (E^2/c^2 - p^2 + m^2 c^2)/2m, which is m c^2 on the relation and not zero",
          _zero(wrong - (E**2 / c**2 - p**2 + m**2 * c**2) / (2 * m)) and _zero(wrong.subs(E, Epos) - m * c**2), eq=e)
    box_lib = sp.diff(f, t, 2) / c**2 - sp.diff(f, x, 2)                   # the library's d'Alembertian, signature (+,-)
    check(NAME, "the free operator is hbar^2/(2m) times the library's Klein-Gordon operator (box + m^2 c^2/hbar^2)",
          _zero(Hinv(f, 0, 0) - hbar**2 / (2 * m) * (box_lib + m**2 * c**2 / hbar**2 * f)), eq=e)
    comm = lambda Q: sp.expand(m * (Q * Hinv(f) - Hinv(Q * f)) / (sp.I * hbar))
    check(NAME, "m [x, H]/(i hbar) f = (P_x - A_x) f and m [t, H]/(i hbar) f = -(P_t - A_t) f / c^2",
          _zero(comm(x) - (Px(f) - Ax * f)) and _zero(comm(t) - gtt * (Pt(f) - At * f)), eq=e)
    D = lambda F, A, var: sp.diff(F, var) + A * F / (sp.I * hbar)
    check(NAME, "-i hbar D_x f = (P_x - A_x) f", _zero(-sp.I * hbar * D(f, Ax, x) - (Px(f) - Ax * f)), eq=e)
    phase = sp.exp(sp.I * chi / hbar)
    check(NAME, "D is covariant: D'(e^{i chi/hbar} f) = e^{i chi/hbar} D f for A' = A + d chi, in x and in t",
          _zero(D(phase * f, Ax + sp.diff(chi, x), x) - phase * D(f, Ax, x))
          and _zero(D(phase * f, At + sp.diff(chi, t), t) - phase * D(f, At, t)), eq=e)
    check(NAME, "so the gauged invariant Hamiltonian is covariant: H'(e^{i chi/hbar} f) = e^{i chi/hbar} H f",
          _zero(Hinv(phase * f, At + sp.diff(chi, t), Ax + sp.diff(chi, x)) - phase * Hinv(f)), eq=e)
    check(NAME, "on the plane wave P_t = -E and i hbar d/dt = +E: the energy is minus the momentum conjugate to time",
          _zero(Pt(wave) / wave + E) and _zero(sp.I * hbar * sp.diff(wave, t) / wave - E), eq=e)
    rest = kb.equation("Energy-momentum relation").relation().subs(sp.Symbol("p"), 0)
    check(NAME, "at p = 0 the relation is the square of the library's 'Mass-energy equivalence'",
          sp.simplify(rest.lhs - rest.rhs - (sp.Symbol("E")**2 - kb.equation("Mass-energy equivalence").relation().rhs**2)) == 0, eq=e)
    BRIDGES[e.key] = ["Energy-momentum relation", "Klein-Gordon equation", "Mass-energy equivalence"]
