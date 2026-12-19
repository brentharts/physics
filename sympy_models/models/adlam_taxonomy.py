"""Examples under the definitions of the 'Taxonomy for Physics Beyond Quantum Mechanics', checked in sympy.

Source: [AHHP] E. Adlam, J. R. Hance, S. Hossenfelder and T. N. Palmer, Proc. R. Soc. A 480, 20230779 (2024),
arXiv:2309.12293v2, read in full. The paper proposes terminology and proves nothing about any model; it has one
displayed equation, the definition of a class of equivalent models. What is computed here are small models that fall
under its definitions, so that each term has a worked case in the graph.

Verified here:
  * Statistical independence, P(lambda | X, Y) = P(lambda), with outcomes that are local deterministic functions of
    lambda, bounds the CHSH combination by 2: all sixteen deterministic assignments give +2 or -2 ([CHSH]).
  * The singlet state reaches 2 sqrt 2, and no state exceeds it for these observables (the square of the CHSH
    operator is 4 minus a product of commutators).
  * A model that violates statistical independence and keeps everything else: lambda is a pair of preset outcomes
    whose distribution depends on both settings. It reproduces the singlet correlations at the four settings, has
    uniform marginals (no signalling), and the settings carry 0.31 bit about lambda. The same construction reaches 4,
    so the requirement of the paper's definition of superdeterminism that the model be empirically equivalent to
    quantum mechanics is a further condition, not a consequence of the others.
  * Time-reversible, in the paper's sense, on a finite set of states is a bijection, the deterministic and
    reversible evolution of Carcassi's derivation: a final input can then be traded for an initial one (future input
    dependence without a future input requirement), and the number of labels is conserved. A map that is not
    injective is deterministic forwards only.
  * Time-reversible is weaker than invariant under time reversal: the flow of the library's Galilean-shifted
    Hamiltonian p^2/2m - w p is a bijection that preserves area, and its reverse under p -> -p differs from its
    inverse by 2 w t.

Not tested: any claim about which interpretations fall in which class, the definitions of continuity of action and
local causality (they concern beables in space-time regions, which these finite models do not have), and whether the
model of the third item is superdeterministic or retrocausal: the table P(lambda | X, Y) is the same in both cases,
and the paper places that distinction in how the model is calculated.
"""
import itertools

import sympy as sp

from eqlib import Equation, check, register
from models.carcassi_bridges import holds

NAME = "adlam_taxonomy"
ENTRY = "carcassi"
AHHP = "[AHHP] Adlam, Hance, Hossenfelder and Palmer, Taxonomy for physics beyond quantum mechanics"
CD = "[CD] Carcassi et al., From physical assumptions to classical and quantum mechanics"

# registered key -> knowledge-base equations it cross-checks (read by models/knowledge.py)
BRIDGES: dict[str, list[str]] = {}

Z, X = sp.Matrix([[1, 0], [0, -1]]), sp.Matrix([[0, 1], [1, 0]])
SINGLET = sp.Matrix([0, 1, -1, 0]) / sp.sqrt(2)
SIGN = {(0, 0): 1, (0, 1): 1, (1, 0): 1, (1, 1): -1}                           # S = E11 + E12 + E21 - E22
OUTCOMES = list(itertools.product((1, -1), repeat=2))


def _eq(key, title, source, latex, notes, cites, kind="derived"):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind=kind, source=source,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def _zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


def chsh_observables():
    """Alice's and Bob's observables for which the singlet gives the largest CHSH value."""
    A = [Z, X]
    B = [-(Z + X) / sp.sqrt(2), -(Z - X) / sp.sqrt(2)]
    return A, B


def singlet_correlations() -> dict:
    A, B = chsh_observables()
    return {(x, y): sp.simplify((SINGLET.H * sp.kronecker_product(A[x], B[y]) * SINGLET)[0]) for x in (0, 1) for y in (0, 1)}


def dependent_model(E: dict) -> dict:
    """P(lambda | x, y) for lambda = (a, b), a pair of preset outcomes: (1 + a b E_xy) / 4."""
    return {xy: {(a, b): (1 + a * b * e) / 4 for a, b in OUTCOMES} for xy, e in E.items()}


def chsh(E: dict):
    return sp.simplify(sum(SIGN[xy] * e for xy, e in E.items()))


def entropy_bits(probabilities) -> float:
    return float(-sum(p * sp.log(p, 2) for p in probabilities if p != 0))


def build_and_verify():
    _local_bound()
    _tsirelson()
    _dependent()
    _reversible()
    _reversal_invariance()


# --------------------------------------------------------------------------------------------------
def _local_bound():
    values = [a1 * b1 + a1 * b2 + a2 * b1 - a2 * b2 for a1, a2, b1, b2 in itertools.product((1, -1), repeat=4)]
    e = _eq("atx_local_bound", "Statistical independence and local outcomes bound the CHSH combination by 2",
            "derived: " + AHHP + ", the definition of statistical independence; [CHSH]",
            r"P(\lambda\,|\,X,Y)=P(\lambda),\ \ A=A(X,\lambda),\ B=B(Y,\lambda)\in\{\pm1\}:\qquad "
            r"A_1B_1+A_1B_2+A_2B_1-A_2B_2=\pm2,\qquad |S|\le2",
            "The paper defines statistical independence as the distribution of the local beables lambda not depending on "
            "the two settings, and says every local model with additional variables that determine the outcomes must "
            "violate it. The content of that sentence is this bound. If the outcomes are functions of the local setting "
            "and of lambda, each lambda fixes four signs, and the combination is +2 or -2 for each of the sixteen "
            "assignments; an average with weights that do not depend on the settings lies between. In the terms of the "
            "derivation, lambda labels the states and the bound says that one set of labels with one distribution cannot "
            "carry the four correlations.", ["ahhp-taxonomy", "chsh"])
    check(NAME, "the sixteen deterministic assignments give +2 or -2, eight each", sorted(set(values)) == [-2, 2] and values.count(2) == 8, eq=e)
    w = sp.symbols("w0:16", nonnegative=True)
    mix = sum(wi * v for wi, v in zip(w, values))
    check(NAME, "a mixture with settings-independent weights is 2 (sum of eight weights) - 2 (sum of the other eight), within [-2, 2] for weights summing to one",
          _zero(mix - 2 * (sum(wi for wi, v in zip(w, values) if v == 2) - sum(wi for wi, v in zip(w, values) if v == -2))), eq=e)


# --------------------------------------------------------------------------------------------------
def _tsirelson():
    A, B = chsh_observables()
    S = sp.kronecker_product(A[0], B[0] + B[1]) + sp.kronecker_product(A[1], B[0] - B[1])
    comm = lambda P, Q: P * Q - Q * P
    E = singlet_correlations()
    e = _eq("atx_tsirelson", "The singlet state reaches 2 sqrt 2",
            "derived: the quantum value the models of " + AHHP + " must reproduce to be in the empirical class of quantum mechanics",
            r"S=A_1\otimes(B_1+B_2)+A_2\otimes(B_1-B_2):\qquad S^2=4-[A_1,A_2]\otimes[B_1,B_2],\qquad "
            r"\langle S\rangle_{\rm singlet}=2\sqrt2,\quad \mathrm{spec}\,S=\{\pm2\sqrt2,0,0\}",
            "For spin measurements along two directions at a right angle on one side and the two diagonals on the other, "
            "the singlet gives three correlations of 1/sqrt 2 and one of -1/sqrt 2, so the combination is 2 sqrt 2, the "
            "largest eigenvalue of the operator. The square of the operator is 4 minus the product of the two "
            "commutators: commuting observables on either side give back the bound 2. This is the number a model must "
            "reproduce at these settings to be, in the paper's words, an interpretation or completion and not a "
            "modification.", ["ahhp-taxonomy", "chsh"])
    check(NAME, "the four singlet correlations are 1/sqrt 2, 1/sqrt 2, 1/sqrt 2 and -1/sqrt 2",
          [E[k] for k in ((0, 0), (0, 1), (1, 0), (1, 1))] == [1 / sp.sqrt(2)] * 3 + [-1 / sp.sqrt(2)], eq=e)
    check(NAME, "the CHSH combination of the singlet is 2 sqrt 2", _zero(chsh(E) - 2 * sp.sqrt(2)) and _zero((SINGLET.H * S * SINGLET)[0] - 2 * sp.sqrt(2)), eq=e)
    check(NAME, "S^2 = 4 - [A1, A2] x [B1, B2]", sp.simplify(S * S - 4 * sp.eye(4) + sp.kronecker_product(comm(A[0], A[1]), comm(B[0], B[1]))) == sp.zeros(4, 4), eq=e)
    check(NAME, "the eigenvalues of S are 2 sqrt 2, -2 sqrt 2 and 0 twice", {sp.simplify(k): v for k, v in S.eigenvals().items()} == {2 * sp.sqrt(2): 1, -2 * sp.sqrt(2): 1, 0: 2}, eq=e)


# --------------------------------------------------------------------------------------------------
def _dependent():
    E = singlet_correlations()
    P = dependent_model(E)
    corr = lambda table: sum(a * b * p for (a, b), p in table.items())
    marg_a = lambda table, a: sum(p for (a_, _), p in table.items() if a_ == a)
    marg_b = lambda table, b: sum(p for (_, b_), p in table.items() if b_ == b)
    mean = {lam: sum(P[xy][lam] for xy in P) / 4 for lam in OUTCOMES}          # P(lambda) for settings chosen uniformly
    info = entropy_bits(mean.values()) - sum(entropy_bits(P[xy].values()) for xy in P) / 4
    box = dependent_model({xy: sp.Integer(s) for xy, s in SIGN.items()})
    e = _eq("atx_dependent", "A model that gives up statistical independence only",
            "derived: an example under the definitions of " + AHHP + " (statistical independence, superdeterminism)",
            r"\lambda=(a,b)\in\{\pm1\}^2,\quad A=a,\ B=b,\qquad P(\lambda\,|\,X,Y)=\tfrac14\big(1+ab\,E_{XY}\big):%%BR%%"
            r"\langle AB\rangle=E_{XY},\quad P(a\,|\,X,Y)=\tfrac12,\quad S=2\sqrt2,\quad I(\lambda:XY)\approx0.31\ \text{bit};"
            r"\qquad E_{XY}=\pm1:\ S=4",
            "Let lambda be a pair of preset outcomes, each read off by its own detector, and let the distribution of "
            "lambda depend on both settings as printed. The outcomes are deterministic and local functions of lambda, "
            "each marginal is uniform whatever the other setting is, and the correlations are those of the singlet, so "
            "the combination is 2 sqrt 2. What is given up is statistical independence alone: for settings chosen with "
            "equal chances, the settings carry 0.31 bit about lambda. The construction is not economical and smaller "
            "dependences are known to suffice. It is also not restricted to quantum values: with correlations of plus "
            "and minus one it gives 4. So in the paper's definition of a superdeterministic model the clause that it be "
            "empirically equivalent to quantum mechanics is an independent requirement. The table does not say whether "
            "the dependence comes from a common past or from a future input; the paper places that difference in the "
            "calculational model, and nothing here decides it. With the average distribution in place of the dependent "
            "one the combination falls to 1/sqrt 2.", ["ahhp-taxonomy"])
    check(NAME, "each P(lambda | x, y) is a probability distribution with positive entries",
          all(_zero(sum(t.values()) - 1) and all(p > 0 for p in t.values()) for t in P.values()), eq=e)
    check(NAME, "the correlations are the singlet's and the CHSH combination is 2 sqrt 2",
          all(_zero(corr(P[xy]) - E[xy]) for xy in P) and _zero(chsh({xy: corr(P[xy]) for xy in P}) - 2 * sp.sqrt(2)), eq=e)
    check(NAME, "both marginals are 1/2 for every pair of settings: no signalling",
          all(marg_a(t, a) == sp.Rational(1, 2) and marg_b(t, a) == sp.Rational(1, 2) for t in P.values() for a in (1, -1)), eq=e)
    check(NAME, "statistical independence fails: P(lambda | 1, 1) differs from P(lambda | 2, 2)", P[(0, 0)] != P[(1, 1)], eq=e)
    check(NAME, "the settings carry between 0.30 and 0.31 bit about lambda", 0.30 < info < 0.31, eq=e)
    check(NAME, "with the settings-independent average distribution the combination is 1/sqrt 2, below 2",
          _zero(chsh({xy: corr(mean) for xy in P}) - 1 / sp.sqrt(2)), eq=e)
    check(NAME, "the same construction with correlations +1, +1, +1, -1 is a valid no-signalling model with S = 4",
          all(sum(t.values()) == 1 and all(p >= 0 for p in t.values()) and marg_a(t, 1) == sp.Rational(1, 2) for t in box.values())
          and chsh({xy: corr(box[xy]) for xy in box}) == 4, eq=e)


# --------------------------------------------------------------------------------------------------
def _reversible():
    states = list(range(5))
    f = {0: 2, 1: 4, 2: 3, 3: 0, 4: 1}                                          # a bijection
    g = {0: 2, 1: 2, 2: 3, 3: 0, 4: 1}                                          # deterministic, not injective
    inv = {v: k for k, v in f.items()}
    power = lambda mp, k, x: x if k == 0 else power(mp, k - 1, mp[x])
    T = 3
    e = _eq("atx_reversible", "Time-reversible is a bijection: a future input can be traded for a past one",
            "derived: " + AHHP + ", the definitions of time-reversible, future input dependence and requirement; the bijections of " + CD,
            r"f\ \text{bijective}:\quad x_t=f^{\,t}(x_0)=f^{-(T-t)}(x_T),\qquad \#f(\mathcal A)=\#\mathcal A;\qquad "
            r"g\ \text{not injective}:\quad \#g(\mathcal S)<\#\mathcal S",
            "The paper calls a model time-reversible when it is deterministic in both directions of time, and remarks "
            "that in such a model a future input can be replaced by a past one: future input dependence is then a choice "
            "of how to calculate, and not a future input requirement. On a finite set of states a map that is "
            "deterministic both ways is a bijection, which is the derivation's deterministic and reversible evolution. "
            "Computed for five states: every intermediate state is the same whether calculated from the initial or from "
            "the final one, and the number of labels of any set is conserved. A map that sends two states to one is "
            "deterministic forwards, loses a label, and its final state leaves two histories open. Models of this second "
            "kind are where the derivation places measurement.", ["ahhp-taxonomy", "carcassi-derivation"])
    check(NAME, "f is a bijection of five states and g is not", sorted(f.values()) == states and len(set(g.values())) == 4, eq=e)
    check(NAME, "for f the state at each time is the same from the initial state and from the final one",
          all(power(f, t, x) == power(inv, T - t, power(f, T, x)) for x in states for t in range(T + 1)), eq=e)
    check(NAME, "f conserves the number of labels of every subset", all(len({f[x] for x in sub}) == len(sub)
          for k in range(6) for sub in itertools.combinations(states, k)), eq=e)
    check(NAME, "g loses a label, and the final state 2 leaves two initial states open",
          len({g[x] for x in states}) == 4 and sorted(x for x in states if g[x] == 2) == [0, 1], eq=e)


# --------------------------------------------------------------------------------------------------
def _reversal_invariance():
    q, p, t = sp.symbols("q p t", real=True)
    m, w = sp.symbols("m w", positive=True)
    H = p**2 / (2 * m) - w * p
    flow = lambda s, qq, pp: (qq + (pp / m - w) * s, pp)
    reverse = lambda qq, pp: (qq, -pp)
    there = flow(t, q, p)
    back = flow(-t, *there)
    conj = reverse(*flow(t, *reverse(q, p)))                                    # T phi_t T
    e = _eq("atx_reversal", "Time-reversible is weaker than invariant under time reversal",
            "derived: " + AHHP + ", the remark after the definition of time-reversible; the library's 'Galilean shift of the Hamiltonian'",
            r"H=\frac{p^2}{2m}-wp:\quad \varphi_t(q,p)=\Big(q+\big(\tfrac pm-w\big)t,\ p\Big),\quad \varphi_{-t}\varphi_t=1,\ \ \det D\varphi_t=1;"
            r"%%BR%%T(q,p)=(q,-p):\qquad T\varphi_tT-\varphi_{-t}=(-2wt,\ 0)",
            "The paper warns that a time-reversible model need not be the same as its time-reversed version. The library "
            "has a case: the Hamiltonian of a free particle seen from a frame moving at speed w, from the note on boosts. "
            "Its flow is a bijection with inverse the flow for the opposite time and it preserves the area, so it is "
            "deterministic and reversible in the derivation's sense. Reversing the momentum, evolving and reversing "
            "again does not give the inverse flow: the two differ by 2 w t in position, and agree only in the rest frame.",
            ["ahhp-taxonomy", "carcassi-boosts"])
    check(NAME, "'Galilean shift of the Hamiltonian' holds for H_b = p^2 / 2m", holds("Galilean shift of the Hamiltonian", H=H, H_b=p**2 / (2 * m), w=w, p=p), eq=e)
    check(NAME, "the flow solves Hamilton's equations for H", _zero(sp.diff(there[0], t) - sp.diff(H, p)) and _zero(sp.diff(there[1], t) + sp.diff(H, q)), eq=e)
    check(NAME, "the flow for -t is the inverse, and the Jacobian determinant is 1",
          _zero(back[0] - q) and _zero(back[1] - p) and sp.Matrix(there).jacobian([q, p]).det() == 1, eq=e)
    check(NAME, "T phi_t T differs from phi_(-t) by (-2 w t, 0), zero only for w = 0",
          _zero(conj[0] - flow(-t, q, p)[0] + 2 * w * t) and _zero(conj[1] - p), eq=e)
    BRIDGES[e.key] = ["Galilean shift of the Hamiltonian"]
