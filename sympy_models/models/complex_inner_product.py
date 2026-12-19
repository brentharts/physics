"""The complex inner product and the relabelling of fragments, checked in sympy.

Sources, both in the physics repository:

  [RC]  G. Carcassi, reference card "Complex inner product" (ReferenceCards/ComplexInnerProduct.tex, 2015)
  [CD]  Carcassi, Aidala, Baker and Bieri, "From physical assumptions to classical and quantum Hamiltonian and
        Lagrangian particle mechanics", subsection "Irreducible material and complex vector spaces" (tiny edition)

Verified here:
  * [RC] conj(c2) c1 = c1 . c2 + (c1 ^ c2)/i, in Cartesian and polar form, and the two area constructions of the card.
    The quarter-turn in the card's figure for the real part is counterclockwise (it is i c2); the label reads -90 degrees.
  * [CD] The relabelling C = aA + bB, D = -bA + aB: it is the only orientation-preserving linear map taking a square to
    a square, it scales area by a^2 + b^2, and it composes as complex numbers multiply.
  * [CD] For labels A, B independent and uniform, C and D are uncorrelated with equal variance and the pair is uniform
    on a square; the marginal of C is uniform only when a b = 0 (its fourth cumulant differs otherwise).
  * [CD] The Pearson coefficient of the labels of tau(c1) psi and tau(c2) psi is exactly cos(theta_2 - theta_1), so the
    variance law and the interference law, which the paper calls formally identical, are the same statement in its model.
  * On C^2 the real part of the inner product is a Euclidean metric, the imaginary part a symplectic form, and
    multiplication by i ties them; a real-linear map preserving two of the three structures preserves the third.
  * [CD] A uniform distribution over a unit area has zero entropy; relabelling by c shifts it by ln |c|^2; the entropy of
    a mixture of two orthogonal states is the Shannon entropy of its weights.

Not tested: the propositions themselves (that the state space of an irreducible material is a complex vector space, an
inner product space); the argument that a relabelling must preserve the square; anything in infinite dimension.
"""
import sympy as sp

from eqlib import Equation, check, register
from models.carcassi_bridges import holds

NAME = "complex_inner_product"
ENTRY = "carcassi"
RC = "[RC] Carcassi, reference card 'Complex inner product'"
CD = "[CD] Carcassi et al., From physical assumptions to classical and quantum mechanics"

# registered key -> knowledge-base equations it cross-checks (read by models/knowledge.py)
BRIDGES: dict[str, list[str]] = {}


def _eq(key, title, source, latex, notes, cites, kind="paper"):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind=kind, source=source,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def build_and_verify():
    _card()
    _relabelling()
    _correlation()
    _three_structures()
    _entropy()


def _zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


# --------------------------------------------------------------------------------------------------
def _card():
    a1, b1, a2, b2 = sp.symbols("a_1 b_1 a_2 b_2", real=True)
    r1, r2 = sp.symbols("r_1 r_2", positive=True)
    t1, t2 = sp.symbols("theta_1 theta_2", real=True)
    c1, c2 = a1 + sp.I * b1, a2 + sp.I * b2
    dot, wedge = a1 * a2 + b1 * b2, a1 * b2 - a2 * b1
    e = _eq("cip_card", "The complex product as a dot and a wedge", RC,
            r"\overline{c_2}\,c_1=c_1\cdot c_2+\frac{c_1\wedge c_2}{\imath},\quad c_1\cdot c_2=a_1a_2+b_1b_2=r_1r_2\cos\theta,"
            r"\quad c_1\wedge c_2=a_1b_2-a_2b_1=r_1r_2\sin\theta,\ \ \theta=\theta_2-\theta_1",
            "The product of one complex number with the conjugate of another has the scalar product of the two plane vectors "
            "as its real part and minus their oriented area as its imaginary part. The angle is measured from c1 to c2. The "
            "card obtains both parts as areas by cutting triangles from a rectangle, and both constructions check. In the "
            "figure for the real part the second vector is turned a quarter-turn counterclockwise (it is i c2, drawn at "
            "(-b2, a2)), which is what makes the parallelogram's area the scalar product; the label on it reads -90 degrees, "
            "and the clockwise turn would give minus the scalar product.", ["carcassi-card"])
    check(NAME, "conj(c2) c1 = (a1 a2 + b1 b2) + (a1 b2 - a2 b1)/i", _zero(sp.conjugate(c2) * c1 - (dot + wedge / sp.I)), eq=e)
    p1, p2 = r1 * sp.exp(sp.I * t1), r2 * sp.exp(sp.I * t2)
    check(NAME, "in polar form conj(c2) c1 = r1 r2 exp(-i (theta2 - theta1))",
          _zero(sp.conjugate(p2) * p1 - r1 * r2 * sp.exp(-sp.I * (t2 - t1))), eq=e)
    pol = {a1: r1 * sp.cos(t1), b1: r1 * sp.sin(t1), a2: r2 * sp.cos(t2), b2: r2 * sp.sin(t2)}
    check(NAME, "the dot is r1 r2 cos(theta2 - theta1) and the wedge r1 r2 sin(theta2 - theta1)",
          sp.simplify(dot.subs(pol) - r1 * r2 * sp.cos(t2 - t1)) == 0
          and sp.simplify(wedge.subs(pol) - r1 * r2 * sp.sin(t2 - t1)) == 0, eq=e)
    check(NAME, "the card's area for the real part: (a1 + b2)(a2 + b1) - a1 b1 - a2 b2 = a1 a2 + b1 b2",
          _zero((a1 + b2) * (a2 + b1) - a1 * b1 - a2 * b2 - dot), eq=e)
    check(NAME, "the card's area for the imaginary part: (a1 + a2)(b1 + b2) - a1 b1 - a2 b2 - 2 a2 b1 = a1 b2 - a2 b1",
          _zero((a1 + a2) * (b1 + b2) - a1 * b1 - a2 * b2 - 2 * a2 * b1 - wedge), eq=e)
    w = lambda u, v: sp.re(u) * sp.im(v) - sp.re(v) * sp.im(u)
    check(NAME, "the wedge of c1 with i c2 is the dot of c1 and c2; with -i c2 it is minus the dot",
          _zero(w(c1, sp.expand(sp.I * c2)) - dot) and _zero(w(c1, sp.expand(-sp.I * c2)) + dot), eq=e)


# --------------------------------------------------------------------------------------------------
def _M(a, b):
    return sp.Matrix([[a, b], [-b, a]])


def _relabelling():
    a, b, c, d, k = sp.symbols("a b c d k", real=True)
    L = sp.symbols("L", positive=True)
    A, B = sp.symbols("A B", real=True)
    e = _eq("cip_relabelling", "Relabelling the fragments of one degree of freedom", CD + ", irreducible material",
            r"\begin{pmatrix}C\\D\end{pmatrix}=\begin{pmatrix}a&b\\-b&a\end{pmatrix}\begin{pmatrix}A\\B\end{pmatrix},"
            r"\quad \det=a^2+b^2=|c|^2,\quad \tau(c)\,\tau(c')=\tau(cc'),\ \ c=a+\imath b",
            "The paper labels the fragment configurations of one degree of freedom by two independent uniform variables "
            "(A, B) on a square whose area is the amount of material, and argues that a relabelling is C = aA + bB, "
            "D = -bA + aB. The check: a linear map whose rows are orthogonal and of equal length, with positive "
            "determinant, has this form and no other; it multiplies area by a^2 + b^2; and two of them compose as the "
            "complex numbers a + ib multiply. That a relabelling has to take the square to a square is the paper's "
            "argument and is not tested.", ["carcassi-derivation"])
    general = sp.Matrix([[a, b], [-k * b, k * a]])                      # second row orthogonal to the first: k (-b, a)
    check(NAME, "a second row orthogonal to (a, b) is k(-b, a); equal length forces k^2 = 1 and a positive determinant k = 1",
          _zero(general.row(0).dot(general.row(1)))
          and sp.factor(general.row(1).dot(general.row(1)) - a**2 - b**2) == sp.factor((k**2 - 1) * (a**2 + b**2))
          and sp.factor(general.det()) == k * (a**2 + b**2), eq=e)
    check(NAME, "the determinant is a^2 + b^2 and M M^T = (a^2 + b^2) 1",
          _zero(_M(a, b).det() - a**2 - b**2) and sp.simplify(_M(a, b) * _M(a, b).T - (a**2 + b**2) * sp.eye(2)) == sp.zeros(2), eq=e)
    prod = sp.expand((a + sp.I * b) * (c + sp.I * d))
    check(NAME, "M(a, b) M(c, d) = M(Re, Im) of (a + ib)(c + id)",
          sp.simplify(_M(a, b) * _M(c, d) - _M(sp.re(prod), sp.im(prod))) == sp.zeros(2), eq=e)

    # moments of C = aA + bB, D = -bA + aB for A, B independent and uniform on [0, L]
    def mean(f):
        return sp.integrate(sp.integrate(f, (A, 0, L)), (B, 0, L)) / L**2
    C, D = a * A + b * B, -b * A + a * B
    var = lambda X: sp.expand(mean(X**2) - mean(X)**2)
    cov = sp.expand(mean(C * D) - mean(C) * mean(D))
    e2 = _eq("cip_relabelled_labels", "The relabelled pair is uniform on a square; its marginals are not uniform",
             "derived from " + CD + ", irreducible material",
             r"\mathrm{Cov}(C,D)=0,\quad \sigma_C^2=\sigma_D^2=(a^2+b^2)\frac{L^2}{12},\quad "
             r"\kappa_4(C)=-(a^4+b^4)\frac{L^4}{120}\ \neq\ -(a^2+b^2)^2\frac{L^4}{120}\ \text{unless}\ ab=0",
             "With A and B independent and uniform on an interval of length L, the new labels are uncorrelated and have the "
             "variance of a uniform variable on an interval of length |c| L, and the pair (C, D) is uniform on a square of "
             "area |c|^2 L^2 because the map has a constant Jacobian. Taken one at a time they are not uniform when both a "
             "and b are non-zero: the sum of two uniform variables has a trapezoidal density, and the fourth cumulant shows "
             "it. So 'uniform distributions (C, D)' in the paper holds for the pair, on the turned square, and not for each "
             "label separately; C and D are then uncorrelated and not independent. The paper's conclusion uses only the "
             "area and the angle, which are not affected.", ["carcassi-derivation"], kind="derived")
    check(NAME, "Cov(C, D) = 0 and Var(C) = Var(D) = (a^2 + b^2) L^2 / 12",
          cov == 0 and _zero(var(C) - (a**2 + b**2) * L**2 / 12) and _zero(var(D) - var(C)), eq=e2)
    m = mean(C)
    k4 = sp.expand(mean((C - m)**4) - 3 * var(C)**2)
    check(NAME, "the fourth cumulant of C is -(a^4 + b^4) L^4 / 120", _zero(k4 + (a**4 + b**4) * L**4 / 120), eq=e2)
    check(NAME, "it equals that of a uniform variable of the same variance only if a b = 0",
          sp.factor(k4 + (a**2 + b**2)**2 * L**4 / 120) == sp.factor(a**2 * b**2 * L**4 / 60), eq=e2)
    check(NAME, "the Jacobian of (A, B) -> (C, D) is the constant a^2 + b^2, so the pair's density stays uniform",
          _zero(sp.Matrix([C, D]).jacobian([A, B]).det() - a**2 - b**2), eq=e2)


# --------------------------------------------------------------------------------------------------
def _correlation():
    a1, b1, a2, b2 = sp.symbols("a_1 b_1 a_2 b_2", real=True)
    r1, r2, L = sp.symbols("r_1 r_2 L", positive=True)
    t1, t2 = sp.symbols("theta_1 theta_2", real=True)
    A, B = sp.symbols("A B", real=True)

    def mean(f):
        return sp.integrate(sp.integrate(f, (A, 0, L)), (B, 0, L)) / L**2
    cov = lambda X, Y: sp.expand(mean(X * Y) - mean(X) * mean(Y))
    C1, C2 = a1 * A + b1 * B, a2 * A + b2 * B
    s2 = L**2 / 12
    pol = {a1: r1 * sp.cos(t1), b1: r1 * sp.sin(t1), a2: r2 * sp.cos(t2), b2: r2 * sp.sin(t2)}
    e = _eq("cip_interference", "Interference is the variance law of the labels", CD + ", equations (correlation) and (correlation_state)",
            r"\sigma^2_{X+Y}=\sigma^2_X+\sigma^2_Y+2\sigma_X\sigma_Y\rho_{X,Y},\qquad "
            r"|c_1+c_2|^2=|c_1|^2+|c_2|^2+2|c_1||c_2|\cos(\theta_{c_2}-\theta_{c_1});%%BR%%"
            r"\rho_{C_1,C_2}=\cos(\theta_{c_2}-\theta_{c_1}),\qquad \sigma^2_{C_1+C_2}=|c_1+c_2|^2\,\sigma_A^2",
            "The paper sets the law for the variance of a sum beside the law for the squared modulus of a sum and calls them "
            "formally identical, with the cosine of the phase difference in the place of the Pearson coefficient. In the "
            "paper's own model the two are one statement: take the first label of tau(c1) psi and of tau(c2) psi, both built "
            "from the same (A, B). Their Pearson coefficient is exactly the cosine of the phase difference, and the variance "
            "of their sum is |c1 + c2|^2 times the variance of A. This is a computation in the model of uniform labels; "
            "that quantum interference is such a correlation is the paper's reading.", ["carcassi-derivation"])
    c12 = cov(C1, C2)
    check(NAME, "Cov(C1, C2) = (a1 a2 + b1 b2) Var(A): the real part of conj(c2) c1", _zero(c12 - (a1 * a2 + b1 * b2) * s2), eq=e)
    rho = c12.subs(pol) / sp.sqrt(cov(C1, C1).subs(pol) * cov(C2, C2).subs(pol))
    check(NAME, "the Pearson coefficient of C1 and C2 is cos(theta2 - theta1)", sp.simplify(rho - sp.cos(t2 - t1)) == 0, eq=e)
    check(NAME, "Var(C1 + C2) = |c1 + c2|^2 Var(A)",
          _zero(cov(C1 + C2, C1 + C2) - ((a1 + a2)**2 + (b1 + b2)**2) * s2), eq=e)
    lhs = sp.Abs(r1 * sp.exp(sp.I * t1) + r2 * sp.exp(sp.I * t2))**2
    check(NAME, "|c1 + c2|^2 = |c1|^2 + |c2|^2 + 2 |c1| |c2| cos(theta2 - theta1)",
          sp.simplify(sp.expand_complex(lhs) - (r1**2 + r2**2 + 2 * r1 * r2 * sp.cos(t2 - t1))) == 0, eq=e)
    n1, n2, th = sp.symbols("N_1 N_2 theta", positive=True)
    check(NAME, "'Interference of amounts' of the library holds for N_i = |c_i|^2",
          holds("Interference of amounts", N=n1 + n2 + 2 * sp.sqrt(n1 * n2) * sp.cos(th), N_1=n1, N_2=n2, theta=th), eq=e)
    BRIDGES[e.key] = ["Interference of amounts"]


# --------------------------------------------------------------------------------------------------
def realify(Mc):
    """The real 2n x 2n matrix of a complex n x n matrix in the coordinates (x_1..x_n, y_1..y_n), z = x + i y."""
    X, Y = Mc.applyfunc(sp.re), Mc.applyfunc(sp.im)
    return sp.Matrix(sp.BlockMatrix([[X, -Y], [Y, X]]))


def _three_structures():
    n = 2
    xs = sp.symbols("x_1 x_2 y_1 y_2 u_1 u_2 v_1 v_2", real=True)
    x1, x2, y1, y2, u1, u2, v1, v2 = xs
    z = sp.Matrix([x1 + sp.I * y1, x2 + sp.I * y2])
    w = sp.Matrix([u1 + sp.I * v1, u2 + sp.I * v2])
    ip = sp.expand((z.H * w)[0])
    zr, wr = sp.Matrix([x1, x2, y1, y2]), sp.Matrix([u1, u2, v1, v2])
    G = sp.eye(2 * n)
    J = sp.Matrix(sp.BlockMatrix([[sp.zeros(n), -sp.eye(n)], [sp.eye(n), sp.zeros(n)]]))    # multiplication by i
    Om = J.T * G                                                                              # omega(z, w) = g(Jz, w)
    e = _eq("cip_three_structures", "Metric, symplectic form and complex structure of an inner product",
            "derived: the card's identity [RC] on C^2, with the inner product of [CD]",
            r"\langle z|w\rangle=g(z,w)+\imath\,\omega(z,w),\qquad \omega(z,w)=g(\imath z,w),\qquad "
            r"M^{T}M=1,\ M^{T}\Omega M=\Omega\ \Longrightarrow\ MJ=JM",
            "For one complex number the card splits the product into a dot and a wedge. On C^2, written in four real "
            "coordinates, the same split gives a Euclidean metric g (the real part) and a symplectic form omega (the "
            "imaginary part), tied by multiplication by i. A real-linear map that preserves the metric and the form "
            "commutes with multiplication by i, so it is complex-linear and unitary: the unitary group is the orthogonal "
            "group meeting the symplectic group. The identity behind it holds for every 4 x 4 real matrix. It is the "
            "finite-dimensional content of the paper's remark that the evolution of the classical case preserves a "
            "symplectic form and that of the quantum case an inner product; the paper's propositions concern function "
            "spaces and are not tested.", ["carcassi-card", "carcassi-derivation"], kind="derived")
    check(NAME, "Re<z|w> = z^T G w with G the identity: the Euclidean metric of R^4", _zero(sp.re(ip) - (zr.T * G * wr)[0]), eq=e)
    check(NAME, "Im<z|w> = z^T Omega w with Omega = J^T G antisymmetric and non-degenerate",
          _zero(sp.im(ip) - (zr.T * Om * wr)[0]) and Om.T == -Om and Om.det() == 1, eq=e)
    check(NAME, "J is multiplication by i and J^2 = -1", realify(sp.I * sp.eye(n)) == J and J * J == -sp.eye(2 * n), eq=e)
    M = sp.Matrix(4, 4, sp.symbols("m:16", real=True))
    ident = (M.T * J.T * M - J.T) - (M.T * (J.T * M - M * J.T) + (M.T * M - sp.eye(4)) * J.T)
    check(NAME, "for every real M: M^T J^T M - J^T = M^T (J^T M - M J^T) + (M^T M - 1) J^T, so two of the three conditions give the third",
          sp.expand(ident) == sp.zeros(4), eq=e)
    al, be, ga, s = sp.symbols("alpha beta gamma s", real=True)
    U = sp.exp(sp.I * ga) * sp.Matrix([[sp.cos(al), -sp.exp(-sp.I * be) * sp.sin(al)], [sp.exp(sp.I * be) * sp.sin(al), sp.cos(al)]])
    Ur = realify(U.applyfunc(sp.expand_complex))
    check(NAME, "a unitary matrix, made real, preserves the metric and the form",
          sp.simplify(Ur.T * Ur - sp.eye(4)) == sp.zeros(4) and sp.simplify(Ur.T * Om * Ur - Om) == sp.zeros(4), eq=e)
    R = sp.eye(4)
    R[0, 0], R[0, 3], R[3, 0], R[3, 3] = sp.cos(al), -sp.sin(al), sp.sin(al), sp.cos(al)     # a rotation of the (x_1, y_2) plane
    check(NAME, "a rotation of the (x_1, y_2) plane preserves the metric, not the form, and does not commute with J",
          sp.simplify(R.T * R - sp.eye(4)) == sp.zeros(4) and sp.simplify(R.T * Om * R - Om) != sp.zeros(4)
          and sp.simplify(R * J - J * R) != sp.zeros(4), eq=e)
    S = sp.diag(sp.exp(s), 1, sp.exp(-s), 1)                                                  # a squeeze of (x_1, y_1)
    check(NAME, "a squeeze of (x_1, y_1) preserves the form, not the metric, and does not commute with J",
          sp.simplify(S.T * Om * S - Om) == sp.zeros(4) and sp.simplify(S.T * S - sp.eye(4)) != sp.zeros(4)
          and sp.simplify(S * J - J * S) != sp.zeros(4), eq=e)


# --------------------------------------------------------------------------------------------------
def _entropy():
    a, p = sp.symbols("a p", positive=True)
    A, B = sp.symbols("A B", real=True)
    ca, cb = sp.symbols("c_a c_b", real=True)
    side = sp.sqrt(a)
    rho = 1 / a
    I_a = -sp.integrate(sp.integrate(rho * sp.log(rho), (A, 0, side)), (B, 0, side))
    e = _eq("cip_entropy", "The entropy of a quantum particle state and of a mixture", CD + ", irreducible material",
            r"I(\psi)=-\int\rho\ln\rho\,dA\,dB=\ln a_m\ \ (=0\ \text{for}\ a_m=1),\qquad "
            r"I(\tilde\rho)=-\sum_i\tilde\rho_i\ln\tilde\rho_i=-\mathrm{tr}(\tilde\rho\ln\tilde\rho)",
            "A uniform density over a square of area a_m has information entropy ln a_m, which is zero for the unit amount "
            "of a quantum particle; relabelling by c multiplies the area by |c|^2 and shifts the entropy by ln |c|^2, the "
            "library's law for a change of variables. For a mixture of two orthogonal states with weights p and 1 - p "
            "the eigenvalues of the density matrix are the weights, so the trace formula is the Shannon entropy of the "
            "weights; a pure state gives zero and equal weights give ln 2. The paper's sum, in which every pure state "
            "contributes zero, is this. Checked on C^2; that all pure states carry the same entropy is the paper's "
            "premise.", ["carcassi-derivation", "carcassi-information"])
    check(NAME, "a uniform density over area a has entropy ln a; zero for a = 1",
          sp.simplify(sp.expand_log(I_a, force=True) - sp.log(a)) == 0 and I_a.subs(a, 1) == 0, eq=e)
    c2 = ca**2 + cb**2
    check(NAME, "relabelling by c: ln(|c|^2 a) = ln a + ln |c|^2, the library's 'Entropy under change of variables' with J = |c|^2",
          holds("Entropy under change of variables", I_x=sp.log(a), I_y=sp.log(c2 * a), J=c2), eq=e)
    al, be = sp.symbols("alpha beta", real=True)
    U = sp.Matrix([[sp.cos(al), -sp.exp(-sp.I * be) * sp.sin(al)], [sp.exp(sp.I * be) * sp.sin(al), sp.cos(al)]])
    dm = (U * sp.diag(p, 1 - p) * U.H).applyfunc(sp.simplify)
    check(NAME, "a mixture of two orthogonal states has a density matrix of trace 1 with eigenvalues p and 1 - p",
          sp.simplify(dm.trace() - 1) == 0 and sp.simplify(dm.det() - p * (1 - p)) == 0, eq=e)
    vn = lambda q: -sum(x * sp.log(x) for x in (q, 1 - q) if x != 0)
    check(NAME, "its entropy is -p ln p - (1-p) ln(1-p): zero for a pure state, ln 2 at p = 1/2, where it is largest",
          vn(sp.Integer(1)) == 0 and sp.simplify(vn(sp.Rational(1, 2)) - sp.log(2)) == 0
          and sp.solve(sp.diff(vn(p), p), p) == [sp.Rational(1, 2)], eq=e)
    BRIDGES[e.key] = ["Entropy under change of variables", "Shannon entropy"]
