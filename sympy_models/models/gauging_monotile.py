"""'Gauging the Monotile' (Hartshorn and Romanov, 2026), recomputed.

The paper [HRG] builds a model on the Spectre and hat tilings: a register of one bit per cone point of a sphere, a
gauge constraint, a family of levels from a skein quantisation, and bounds on the entropy of a region by its boundary.
Every result of the paper carries a label (Exact, Numeric, Negative, Definition, Argument). Recomputed here are
statements that are arithmetic or algebra:

  * the dimensions of the gauge-invariant spaces, as closed walks on a path, ending at the Catalan number 132;
  * the fixed point of the recursion that bounds a hole in a Spectre tiling, with the library's inflation factor;
  * the exact count behind the boundary bound, set beside the library's Bekenstein-Hawking count;
  * the action of mirror and complex conjugation on handedness and flux;
  * the recurrence of the pair counts, whose characteristic polynomial has the Spectre factor and the cube of the
    golden ratio among its roots;
  * the area of the tile Tile(a, b) from its fourteen edges, its flat vertex, and the vertex count of the register,
    with the projection of the count on the singlets checked on the tetrahedron;
  * the loop values d_k = 2 cos(pi/(k+2)) as the Perron eigenvalues of the fusion paths, and the Temperley-Lieb
    relations of e = 1/2 - 2 S.S on three spins.

Not tested: every Numeric result of the paper, its Arguments, its gap assumption, that the model is the skein
quantisation away from the icosahedron, and any physical reading. The paper says it does not derive the Einstein
equations, and nothing here does.
"""
import sympy as sp

from eqlib import Equation, check, register
from models.carcassi_bridges import holds as _holds

NAME = "gauging_monotile"
ENTRY = "spectre-chair44"

# registered key -> knowledge-base equations it cross-checks (read by models/knowledge.py)
BRIDGES: dict[str, list[str]] = {}


def _eq(key, title, source, latex, notes, cites, kind="paper"):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind=kind, source=source,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def build_and_verify():
    _hartshorn_romanov()
    _pairs_and_loops()
    _tile_and_register()


def _hartshorn_romanov():
    """Four statements of 'Gauging the Monotile' [HRG] recomputed here, and their place in the graph (Appendix C)."""
    # (1) the levels: dim H_k = invariants of 12 spin-1/2 punctures at level k = closed 12-step walks on the path A_{k+1}
    def invariants(k, n=12):
        A = sp.zeros(k + 1, k + 1)
        for i in range(k):
            A[i, i + 1] = A[i + 1, i] = 1
        return (A**n)[0, 0]
    quoted = [1, 32, 89, 122, 131, 132]
    got = [invariants(k) for k in range(1, 7)]
    e = _eq("ghr_levels", "The gauge-invariant space at each level",
            "derived: the dimensions quoted in [HRG] Eq. (2), recomputed from the fusion rule of spin 1/2",
            r"\dim\mathcal H_k=(A_{k+1}^{12})_{00}:\ 1,\,32,\,89,\,122,\,131,\,132=C_6,\ \ k=1,\dots,6;\quad "
            r"\dim\mathcal H_2=2^5,\ \ S_{\max}=\ln\dim\mathcal H_k",
            "The paper reads each of twelve cone-point bits as a spin-1/2 puncture and keeps the SU(2)-invariant states, with a "
            "level k from the skein quantisation. The number of invariant states is the number of closed walks of twelve steps "
            "from the end node of the path with k+1 nodes (the fusion graph of spin 1/2 at level k). The graph recomputes the "
            "six numbers the paper gives, the limit 132 = C_6 (the Catalan number, the invariants of twelve spins without a level), "
            "and level 2: 32 = 2^5, the even-parity half of 2^6, the Fock space of the six complex fermions of twelve "
            "Majorana modes, as the paper says. Whether the model is the skein quantisation away from the icosahedron is assumed "
            "in the paper and not tested here. The logarithm of a dimension is the entropy of the uniform state of the register, "
            "the finite counterpart of the entropy of [GCI], which is relative to a measure.",
            ["hr-gauging-monotile", "carcassi-information"], kind="derived")
    check(NAME, "closed 12-step walks on the paths A_2 ... A_7 are 1, 32, 89, 122, 131, 132, the paper's dimensions", got == quoted, eq=e)
    check(NAME, "the limit is the Catalan number C_6 = 132, and k = 7 adds nothing", sp.catalan(6) == 132 and invariants(7) == 132, eq=e)
    check(NAME, "level 2: 32 = 2^5, half of the 2^6 states of six fermion modes", invariants(2) == 2**5, eq=e)
    check(NAME, "the largest entropy of the register falls from ln 132 to ln 32 to ln 1 as the level falls",
          float(sp.log(132)) > float(sp.log(32)) > float(sp.log(1)) == 0, eq=e)
    BRIDGES[e.key] = ["Entropy under change of variables"]

    # (2) the radius of Result 2: R_{n+1} = R_n + r lam^n + D lam^{n+1}, lam^2 = 4 + sqrt 15
    lam = sp.sqrt(4 + sp.sqrt(15))
    r_, D_ = 10, sp.Rational(7, 2)
    x_ = sp.symbols("x")
    fixed = sp.solve(sp.Eq(x_, x_ / lam + r_ / lam + D_), x_)[0]            # x_n = R_n / lam^n
    rho = sp.simplify((r_ + D_ * lam) / (lam - 1))
    e2 = _eq("ghr_hole_radius", "The radius of a hole that fixes a Spectre tiling",
             "derived: Eq. (3) of [HRG], recomputed; the Spectre factor is the library's",
             r"R_{n+1}=R_n+r\lambda^n+D\lambda^{n+1},\ \ \lambda^2=\mu=4+\sqrt{15}\ \Longrightarrow\ "
             r"\lim_{n\to\infty}\frac{R_n}{\lambda^n}\le\rho_*=\frac{r+D\lambda}{\lambda-1}\approx 11.0\ (r=10,\ D=3.5)",
             "A finite difference of two tilings at level n has a radius that grows with the length factor lambda, the square "
             "root of the library's area factor mu; the ratio of the radius to lambda^n settles at the fixed point of a "
             "linear map, which is the paper's bound 11.0. The graph checks the algebra and the tie to the library's factor. "
             "The constants r = 10 and D = 3.5 are the paper's numerical estimates (r a lower estimate), and the step that "
             "a hole of that size has one filling is the paper's, searched in floating point, not proved.",
             ["hr-gauging-monotile", "hartshorn-romanov"], kind="derived")
    check(NAME, "the fixed point of x -> x/lam + r/lam + D is (r + D lam)/(lam - 1)", sp.simplify(fixed - rho) == 0, eq=e2)
    check(NAME, "rho_* = 10.98, which the paper rounds to 11.0", 10.97 < float(rho) < 10.98, eq=e2)
    check(NAME, "lam^2 is the library's inflation factor 4 + sqrt 15, a root of mu^2 = 8 mu - 1",
          _holds("Spectre inflation factor", mu=lam**2) and _holds("Spectre inflation quadratic", mu=lam**2), eq=e2)
    check(NAME, "the map is a contraction for lam > 1, so the limit exists: 1/lam < 1", float(1 / lam) < 1, eq=e2)
    BRIDGES[e2.key] = ["Spectre inflation factor", "Spectre inflation quadratic"]

    # (3) the boundary bound of Result 20 against the library's area law
    n_, G, hbar, c, A = sp.symbols("n G hbar c A", positive=True)
    e3 = _eq("ghr_boundary_bound", "The bound on a region's entropy by its boundary",
             "derived: Eq. (44)-(45) of [HRG] counted exactly; set beside the library's Bekenstein-Hawking count",
             r"\#\{\text{flux configurations at fixed charge}\}=2^{|\partial R|-1}\ \Rightarrow\ S\le(|\partial R|-1)\ln2;"
             r"%%BR%%\ \ \ln W=\frac{A}{4\ell_P^2}\ \Rightarrow\ \ln 2\ \text{per edge}\iff A_{\rm edge}=4\ln2\,\ell_P^2",
             "Taking the product of the gauge constraint over a region leaves the boundary link parities as the only free "
             "bits, with one fixed by the enclosed charge: 2^(n-1) configurations for n cut edges, hence an entropy of at most "
             "(n-1) ln 2. The count is exact; that the ground states saturate it is the paper's numerical result on the states "
             "tested, and the bound for the geometric sector rests on its gap assumption. Beside the library's count of states "
             "of a region, A/(4 l_P^2), one edge carries ln 2 when it has area 4 ln 2 Planck areas. That is a reading of the "
             "two formulas side by side, not a derivation of the area law and not a claim of the papers; the speculative "
             "proposal of [HBT] is of this kind and is not tested here.",
             ["hr-gauging-monotile", "hartshorn-bit-threads", "banks-observers"], kind="derived")
    check(NAME, "the free boundary bits at fixed charge: even-parity strings of n bits number 2^(n-1)",
          all(sum(1 for b in range(2**m) if bin(b).count("1") % 2 == 0) == 2**(m - 1) for m in range(1, 9)), eq=e3)
    check(NAME, "ln 2^(n-1) = (n - 1) ln 2", sp.simplify(sp.expand_log(sp.log(2**(n_ - 1)), force=True) - (n_ - 1) * sp.log(2)) == 0, eq=e3)
    lP2 = hbar * G / c**3
    check(NAME, "ln W = c^3 A / (4 G hbar) = ln 2 exactly when A = 4 ln 2 l_P^2",
          sp.simplify((c**3 * (4 * sp.log(2) * lP2) / (4 * G * hbar)) - sp.log(2)) == 0, eq=e3)
    BRIDGES[e3.key] = ["Boltzmann entropy", "Bekenstein-Hawking entropy"]

    # (4) mirror and conjugation on the pair (chi4, Phi): Eq. (12)
    chi, Phi = sp.symbols("chi Phi")
    R = lambda f: f.subs({chi: -chi, Phi: -Phi}, simultaneous=True)
    K = lambda f: f.subs({Phi: -Phi}, simultaneous=True)
    e4 = _eq("ghr_reflections", "Mirror and complex conjugation on handedness and flux",
             "derived: Eq. (12) of [HRG], computed on the monomials",
             r"R:(\chi,\Phi)\mapsto(-\chi,-\Phi),\ \ K:(\chi,\Phi)\mapsto(\chi,-\Phi),\ \ RK:(\chi,\Phi)\mapsto(-\chi,\Phi);"
             r"\quad K(c\,\chi\Phi)=-c\,\chi\Phi",
             "Two involutions on the pair (the handedness of the tiling, the flux of the quantised theory): the mirror R flips "
             "both, the complex conjugation K of the tiling basis flips the flux only. Their product flips the handedness only, "
             "and a term linear in both is odd under K and so absent from a description symmetric under K. If K is read as time "
             "reversal, the tiling gives a hand and no arrow, which agrees in kind with the paper's own negative on an arrow. "
             "It is a statement about the symmetry assignments, which are the paper's.",
             ["hr-gauging-monotile", "kiefer-time"], kind="derived")
    check(NAME, "R and K are involutions that commute", all(sp.expand(f(f(m)) - m) == 0 for f in (R, K) for m in (chi, Phi, chi * Phi))
          and sp.expand(R(K(chi * Phi)) - K(R(chi * Phi))) == 0, eq=e4)
    check(NAME, "R K flips chi and keeps Phi", sp.expand(R(K(chi)) + chi) == 0 and sp.expand(R(K(Phi)) - Phi) == 0, eq=e4)
    check(NAME, "the product chi Phi is even under R and odd under K", sp.expand(R(chi * Phi) - chi * Phi) == 0
          and sp.expand(K(chi * Phi) + chi * Phi) == 0, eq=e4)


# --------------------------------------------------------------------------------------------------
def _pairs_and_loops():
    x = sp.symbols("x")
    phi = (1 + sp.sqrt(5)) / 2
    mu = 4 + sp.sqrt(15)
    poly = sp.Poly(sp.expand((x - 1) * (x**2 - 8 * x + 1) * (x**2 - 4 * x - 1)), x)
    c = poly.all_coeffs()                                              # x^5 - 13 x^4 + 44 x^3 - 28 x^2 - 5 x + 1
    P = [0, 0, 6, 82, 804, 7012]                                       # pairs in the level-k patch, as printed
    P_repo = P + [58106, 469766]                                       # levels 6 and 7, from MATH_GAPS.md of the repository
    nxt = -sum(ci * Pi for ci, Pi in zip(c[1:], reversed(P[1:])))
    e = _eq("ghr_pair_recurrence", "The recurrence of the pair counts",
            "derived: Section 2 of [HRG], recomputed; the Spectre quadratic is the library's",
            r"P_k=0,0,6,82,804,7012:\quad (x-1)(x^2-8x+1)(x^2-4x-1)=x^5-13x^4+44x^3-28x^2-5x+1;%%BR%%"
            r"x^2-8x+1:\ \mu=4+\sqrt{15},\qquad x^2-4x-1:\ \varphi^3=2+\sqrt5",
            "The paper counts the bump-and-dent pairs of the level-k substitution patch and gives a recurrence by its "
            "characteristic polynomial. The six printed numbers satisfy it; with a recurrence of order five that is one "
            "linear relation. The companion repository lists two more counts, 58106 and 469766, and they satisfy it as "
            "well, three relations in all; the repository marks the recurrence as checked and its proof as open. The roots tie "
            "the count to the library: one quadratic factor is the Spectre inflation quadratic, with root 4 + sqrt 15, and "
            "the other has the cube of the golden ratio as its root, the number whose fourth power is the hat's inflation "
            "factor. The count grows as the larger of the two, the Spectre factor. Why the golden ratio appears in a count "
            "on the Spectre is not explained in the paper, and not here.", ["hr-gauging-monotile", "spectre-monotile-py", "hartshorn-romanov"], kind="derived")
    check(NAME, "the expanded polynomial is x^5 - 13 x^4 + 44 x^3 - 28 x^2 - 5 x + 1", c == [1, -13, 44, -28, -5, 1], eq=e)
    check(NAME, "the six printed counts satisfy the recurrence: 7012 = 13*804 - 44*82 + 28*6 + 5*0 - 0",
          sum(ci * Pi for ci, Pi in zip(c, reversed(P))) == 0, eq=e)
    check(NAME, "the next term of the recurrence is 58106, the level-6 count of the repository; its level-7 count 469766 satisfies it too",
          nxt == 58106 and all(sum(ci * Pi for ci, Pi in zip(c, reversed(P_repo[i:i + 6]))) == 0 for i in range(3)), eq=e)
    rho0 = (5 - sp.sqrt(15)) / 5
    check(NAME, "the repository's limiting density of pairs (5 - sqrt 15)/5 = 0.2254 lies in the field of the Spectre factor: 5 rho_0 = 9 - mu",
          sp.simplify(5 * rho0 - (9 - mu)) == 0 and abs(float(rho0) - 0.2254) < 1e-4, eq=e)
    check(NAME, "4 + sqrt 15 is a root of x^2 - 8x + 1, the library's 'Spectre inflation quadratic'",
          sp.simplify(mu**2 - 8 * mu + 1) == 0 and _holds("Spectre inflation quadratic", mu=mu), eq=e)
    check(NAME, "phi^3 = 2 + sqrt 5 is a root of x^2 - 4x - 1, and phi^4 is a root of the hat's x^2 - 7x + 1",
          sp.simplify(phi**3 - 2 - sp.sqrt(5)) == 0 and sp.simplify(sp.expand((phi**3)**2 - 4 * phi**3 - 1)) == 0
          and sp.simplify(sp.expand((phi**4)**2 - 7 * phi**4 + 1)) == 0, eq=e)
    check(NAME, "the Spectre factor is the largest root: 7.873 > 4.236 > 1", float(mu) > float(phi**3) > 1, eq=e)
    BRIDGES[e.key] = ["Spectre inflation quadratic", "Spectre inflation factor"]

    # loop values and the Temperley-Lieb generator
    d = lambda k: 2 * sp.cos(sp.pi / (k + 2))

    def path(n):
        A = sp.zeros(n, n)
        for i in range(n - 1):
            A[i, i + 1] = A[i + 1, i] = 1
        return A
    half = sp.Rational(1, 2)
    sx = sp.Matrix([[0, 1], [1, 0]]) * half
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]]) * half
    sz = sp.Matrix([[1, 0], [0, -1]]) * half
    I2 = sp.eye(2)
    kron = lambda *ms: sp.kronecker_product(*ms)
    SS12 = sum((kron(s_, s_, I2) for s_ in (sx, sy, sz)), sp.zeros(8))
    SS23 = sum((kron(I2, s_, s_) for s_ in (sx, sy, sz)), sp.zeros(8))
    e1, e2 = sp.eye(8) * half - 2 * SS12, sp.eye(8) * half - 2 * SS23     # S.S = 1/4 - e/2
    e2_ = _eq("ghr_loop_values", "Loop values and the Temperley-Lieb form of the spin coupling",
              "derived: Eq. (2) of [HRG], recomputed",
              r"\vec S_p\cdot\vec S_q=\tfrac14-\tfrac12e_{pq},\quad e^2=d\,e,\quad e_1e_2e_1=e_1\ \ (d=2);\qquad "
              r"d_k=2\cos\frac{\pi}{k+2}:\ 1,\ \sqrt2,\ \varphi,\ \sqrt3,\ \dots\to2",
              "For two spins 1/2 the coupling is a quarter minus half of e, twice the projector on the singlet, and e obeys "
              "the Temperley-Lieb relations with loop value 2; the paper's levels replace 2 by d_k. The loop value d_k is the "
              "largest eigenvalue of the path with k+1 nodes whose closed walks count the invariant states (the dimensions "
              "above), so the dimensions grow as d_k^12 at most. At level 2 it is the square root of 2, the value for "
              "Majorana modes, and at level 3 it is the golden ratio. The relations are checked on three spins at d = 2; the "
              "level-k representation is the paper's and is not built here. The generator e is one minus the exchange of the two "
              "spins, so the coupling of the register is the operator that permutes two labels: it is zero on states "
              "symmetric under the exchange and 2 on the antisymmetric one.", ["hr-gauging-monotile", "kastner-symmetrization"], kind="derived")
    check(NAME, "e = 1/2 - 2 S.S is Hermitian with e^2 = 2e, twice the singlet projector (trace 2 on two spins, 4 with a spectator)",
          e1.H == e1 and e1 * e1 == 2 * e1 and e1.trace() == 4, eq=e2_)
    swap12 = sp.eye(8) * half + 2 * SS12                                   # exchanges the first two spins
    basis = lambda bits: sp.Matrix([1 if i == int("".join(map(str, bits)), 2) else 0 for i in range(8)])
    check(NAME, "e = 1 - (exchange of the two spins): the coupling is the operator that permutes two labels",
          all(swap12 * basis((x, y, z)) == basis((y, x, z)) for x in (0, 1) for y in (0, 1) for z in (0, 1))
          and e1 == sp.eye(8) - swap12, eq=e2_)
    check(NAME, "the Temperley-Lieb relations on three spins: e1 e2 e1 = e1 and e2 e1 e2 = e2", e1 * e2 * e1 == e1 and e2 * e1 * e2 == e2, eq=e2_)
    check(NAME, "d_1 = 1, d_2 = sqrt 2, d_3 = the golden ratio, d_4 = sqrt 3, and d_k -> 2",
          d(1) == 1 and sp.simplify(d(2) - sp.sqrt(2)) == 0 and sp.simplify(d(3) - phi) == 0
          and sp.simplify(d(4) - sp.sqrt(3)) == 0 and sp.limit(d(sp.Symbol("k", positive=True)), sp.Symbol("k", positive=True), sp.oo) == 2, eq=e2_)
    check(NAME, "d_k is a root of the characteristic polynomial of the path with k+1 nodes (to 30 digits) and its largest root, for k = 1..5",
          all(abs(sp.N(path(k + 1).charpoly(x).as_expr().subs(x, d(k)), 40)) < sp.Float("1e-30")
              and max(float(sp.re(r)) for r in sp.Poly(path(k + 1).charpoly(x).as_expr(), x).nroots()) < float(d(k)) + 1e-9
              for k in range(1, 6)), eq=e2_)
    check(NAME, "the singlets of twelve spins 1/2 number C(12,6) - C(12,5) = 132, below d^12 = 4096",
          sp.binomial(12, 6) - sp.binomial(12, 5) == 132 and 132 < 2**12, eq=e2_)


# --------------------------------------------------------------------------------------------------
def tile_vertices(a, b):
    """The fourteen vertices of Tile(a, b), from the edge directions of spectre.py in the companion repository."""
    ch, sh = sp.Rational(1, 2), sp.sqrt(3) / 2
    steps = [(ch * b, sh * b), (b, 0), (0, a), (sh * a, ch * a), (ch * b, -sh * b), (-ch * b, -sh * b), (sh * a, -ch * a),
             (0, -a), (0, -a), (-sh * a, -ch * a), (-ch * b, sh * b), (-b, 0), (0, a), (-sh * a, ch * a)]
    pts = [(sp.Integer(0), sp.Integer(0))]
    for dx, dy in steps:
        pts.append((pts[-1][0] + dx, pts[-1][1] + dy))
    return pts, steps


def _tile_and_register():
    a, b, h = sp.symbols("a b h", positive=True)
    pts, steps = tile_vertices(a, b)
    shoelace = lambda P: sp.Rational(1, 2) * sum(P[i][0] * P[i + 1][1] - P[i + 1][0] * P[i][1] for i in range(len(P) - 1))
    area = sp.expand(-shoelace(pts))                                   # the outline runs clockwise
    e = _eq("ghr_tile", "The tile, its flat vertex and its area",
            "derived: the edge directions of spectre.py in the companion repository, and Section 2 of [HRG]",
            r"A(a,b)=2\sqrt3\,a^2+3ab+\sqrt3\,b^2,\qquad A_\pm=A\pm ah;\qquad "
            r"\text{Spectre}=\mathrm{Tile}(1,1):\ A=3+3\sqrt3,\qquad \text{Hat}=\mathrm{Tile}(1,\sqrt3):\ A=8\sqrt3",
            "The tile is a closed polygon of fourteen edges, eight of length a and six of length b, with directions that "
            "are multiples of 30 degrees. Its area is the quadratic form displayed, by the shoelace formula. Two consecutive "
            "edges have the same direction, so one of the fourteen vertices is flat; moving it out or in by h, with its "
            "neighbours fixed, changes the area by a h, which is the bit of the paper. The Hat is sixteen halves of an "
            "equilateral triangle of side 2, that is eight kites, area 8 sqrt 3 in these units. That the Spectre is "
            "Tile(1, 1) and the Hat Tile(1, sqrt 3) is taken from the repository and the papers of Smith, Myers, Kaplan and "
            "Goodman-Strauss; the checks are of the polygon.", ["spectre-monotile-py", "hr-gauging-monotile"], kind="derived")
    check(NAME, "the fourteen edges close up, eight of length a and six of length b",
          sp.simplify(pts[-1][0]) == 0 and sp.simplify(pts[-1][1]) == 0
          and [sp.simplify(sp.sqrt(dx**2 + dy**2)) for dx, dy in steps].count(a) == 8
          and [sp.simplify(sp.sqrt(dx**2 + dy**2)) for dx, dy in steps].count(b) == 6, eq=e)
    check(NAME, "the area is 2 sqrt3 a^2 + 3ab + sqrt3 b^2", sp.simplify(area - (2 * sp.sqrt(3) * a**2 + 3 * a * b + sp.sqrt(3) * b**2)) == 0, eq=e)
    flat = [i for i in range(13) if sp.simplify(steps[i][0] * steps[i + 1][1] - steps[i][1] * steps[i + 1][0]) == 0]
    check(NAME, "exactly one vertex is flat: P_8, between the two edges (0, -a)", flat == [7] and steps[7] == steps[8] == (0, -a), eq=e)
    pushed = list(pts)
    pushed[8] = (pts[8][0] + h, pts[8][1])                              # the outward normal of a clockwise outline heading down is +x
    check(NAME, "moving P_8 by h along the normal changes the area by a h, in either direction",
          sp.simplify(-shoelace(pushed) - area - a * h) == 0
          and sp.simplify(-shoelace(pushed).subs(h, -h) - area + a * h) == 0, eq=e)
    kite = sp.sqrt(3)                                                   # a kite of the hat: two 30-60-90 triangles with legs 1 and sqrt 3
    check(NAME, "Tile(1, 1) has area 3 + 3 sqrt3 and Tile(1, sqrt3) has area 8 sqrt3, eight kites",
          sp.simplify(area.subs({a: 1, b: 1}) - 3 - 3 * sp.sqrt(3)) == 0
          and sp.simplify(area.subs({a: 1, b: sp.sqrt(3)}) - 8 * kite) == 0, eq=e)

    # the register on a closed triangulated surface
    F_, n11 = sp.symbols("F n_11", nonnegative=True)
    V = 7 * F_ - n11
    half = sp.Rational(1, 2)
    paulis = [sp.Matrix([[0, 1], [1, 0]]) * half, sp.Matrix([[0, -sp.I], [sp.I, 0]]) * half, sp.Matrix([[1, 0], [0, -1]]) * half]
    I2 = sp.eye(2)

    def site(op, i, n=4):
        return sp.kronecker_product(*[op if j == i else I2 for j in range(n)])
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]         # the tetrahedron: every pair is an edge
    SS = sum((site(s_, i) * site(s_, j) for i, j in edges for s_ in paulis), sp.zeros(16))
    num = lambda i: sp.eye(16) * half + site(paulis[2], i)              # the bit: sigma = 1/2 + S^z
    n11_op = sum((num(i) * num(j) for i, j in edges), sp.zeros(16))
    S_tot = [sum((site(s_, i) for i in range(4)), sp.zeros(16)) for s_ in paulis]
    S2 = sum((m * m for m in S_tot), sp.zeros(16))
    Pi = (S2 - 2 * sp.eye(16)) * (S2 - 6 * sp.eye(16)) / 12             # projector on total spin 0 (S^2 = 0, 2, 6)
    e2 = _eq("ghr_register", "The register of a closed surface and its gauge-invariant part",
             "derived: Results 6 and 10 of [HRG] (register, punctures), recomputed in part",
             r"V(\sigma)=7|F|-\sum_{\langle pq\rangle}\sigma_p\sigma_q;\qquad \text{icosahedron}:\ 60\ \text{hats},\ 2^{12}\ \text{tilings},\ V=140-n_{11};"
             r"%%BR%%\Pi\,n_{11}\,\Pi=\Big(\frac{|E|}{4}+\frac13\sum_{\langle pq\rangle}\vec S_p\cdot\vec S_q\Big)\Pi,\qquad \frac{|E|}{4}=\frac{15}{2}\ \text{for}\ |E|=30",
             "The paper finds that the hat tilings of a closed triangulated surface are one bit per vertex, with a vertex "
             "count that drops by one for each edge whose two bits are set; the enumeration is the paper's and is not redone. "
             "The numbers for the icosahedron follow from its 20 faces, 30 edges and 12 vertices. Reading a bit as "
             "1/2 + S^z, the count of set edges projected on the rotation-invariant states is a constant plus a third of the "
             "Heisenberg coupling: the terms linear in S^z vanish and S^z S^z becomes a third of the scalar product. This is "
             "checked on the tetrahedron, four spins and six edges, where it can be done exactly; the paper's case is the "
             "icosahedron, with 15/2, and its lowest level is not recomputed.", ["hr-gauging-monotile"], kind="derived")
    check(NAME, "icosahedron: 3|F| = 60 hats, 2^12 = 4096 tilings, V between 110 and 140",
          3 * 20 == 60 and 2**12 == 4096 and V.subs({F_: 20, n11: 0}) == 140 and V.subs({F_: 20, n11: 30}) == 110
          and 12 - 30 + 20 == 2, eq=e2)
    check(NAME, "Pi is the projector on the two singlets of four spins 1/2", Pi * Pi == Pi and Pi.trace() == 2 and S2 * Pi == sp.zeros(16), eq=e2)
    check(NAME, "on the tetrahedron Pi n_11 Pi = (6/4 + (1/3) sum S.S) Pi",
          sp.simplify(Pi * n11_op * Pi - (sp.Rational(6, 4) * sp.eye(16) + SS / 3) * Pi) == sp.zeros(16), eq=e2)
    check(NAME, "the constant is |E|/4: 3/2 on the tetrahedron, 15/2 on the icosahedron", sp.Rational(6, 4) == sp.Rational(3, 2) and sp.Rational(30, 4) == sp.Rational(15, 2), eq=e2)
