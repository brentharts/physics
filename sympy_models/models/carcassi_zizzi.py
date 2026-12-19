"""Zizzi's register tied to the library and to Carcassi's counting, and the copying statements beside it.

models/zizzi_qubits.py checks the arithmetic of [ZH] and [ZC]. This module registers what connects it to the graph
and to the derivation [CD]:

  * the register as a count of labels: N independent two-label variables have 2^N joint labels, whose logarithm is
    the library's Boltzmann entropy; a step between horizons multiplies the count, so it is not a bijection;
  * the entropy step as the entropy law of [GCI], with the Jacobian read as the factor by which the count of states
    grows, set against the logarithm of the area factor and against the library's Bekenstein-Hawking entropy;
  * the step operator of [ZH] is an isometry and not a unitary: a a+ = 1, a+ a = P_1;
  * the level energy as the library's Planck relation, with the Planck time from the library's Planck length;
  * copying. A bijection copies labels (a controlled NOT on bits) and cannot copy a distribution over them, because
    it conserves the entropy and two independent copies have twice the entropy; the same permutation of basis labels
    is a unitary that copies basis states and sends a superposition to an entangled state (no cloning); after a
    measurement in that basis the state is diagonal and the same map gives two copies with the original as marginal,
    which is the elementary content of the 'way out' of [ZC], section 3 (iv).

Not tested: autopoiesis, organisational invariance, the 'principle of alternating computational modes' and anything
about consciousness in [ZC]; that the copies made after a measurement 'reproduce' the register in the paper's sense
(they are perfectly correlated classical records, not independent systems); the general theorems of [WZ], [DPP] and
[BCF], of which only the smallest cases are computed.
"""
import itertools

import sympy as sp

from eqlib import Equation, check, register
from models.carcassi_bridges import holds
from models.zizzi_qubits import qubits

NAME = "carcassi_zizzi"
ENTRY = "carcassi"
CD = "[CD] Carcassi et al., From physical assumptions to classical and quantum mechanics"
ZH = "[ZH] Zizzi, Holography, quantum geometry and quantum information theory"
ZC = "[ZC] Zizzi, Emergent consciousness: from the early universe to our mind"

# registered key -> knowledge-base equations it cross-checks (read by models/knowledge.py)
BRIDGES: dict[str, list[str]] = {}

CNOT = sp.Matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])      # basis 00, 01, 10, 11: |s, b> -> |s, b + s>


def _eq(key, title, source, latex, notes, cites, kind="derived"):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind=kind, source=source,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def _zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


def entropy(probabilities):
    """Shannon entropy in nats of exact probabilities; zero terms are dropped."""
    return sp.simplify(sp.expand_log(-sum(p * sp.log(p) for p in probabilities if p != 0), force=True))


def marginals(rho):
    """The two one-qubit marginals of a 4 x 4 density matrix in the basis 00, 01, 10, 11."""
    first = sp.Matrix(2, 2, lambda i, j: rho[2 * i, 2 * j] + rho[2 * i + 1, 2 * j + 1])
    second = sp.Matrix(2, 2, lambda i, j: rho[i, j] + rho[2 + i, 2 + j])
    return first, second


def build_and_verify():
    _counting()
    _entropy_law()
    _isometry()
    _planck()
    _classical_copy()
    _no_cloning()
    _way_out()


# --------------------------------------------------------------------------------------------------
def _counting():
    n = sp.symbols("n", integer=True, nonnegative=True)
    N, kB = sp.symbols("N k_B", positive=True)
    bits = 3
    states = list(itertools.product((0, 1), repeat=bits))
    variables = [[frozenset(s for s in states if s[i] == v) for v in (0, 1)] for i in range(bits)]   # one two-label variable per qubit
    joint = {a & b & c for a in variables[0] for b in variables[1] for c in variables[2]}
    e = _eq("cz_counting", "The register as a count of labels",
            "derived: " + ZH + ", (2.3) and (3.7), read with the counting of labels of " + CD,
            r"\#(\mathcal A_1\times\dots\times\mathcal A_N)=2^N,\qquad S=k_B\ln W,\ W=2^N\ \Rightarrow\ S=k_BN\ln2;"
            r"%%BR%%\frac{W_{n+1}}{W_n}=2^{\,2n+3}\neq1",
            "In the derivation a state variable is a set of disjoint labels and independent variables multiply their "
            "counts. A register of N qubits read in one basis is N independent variables of two labels each, so it has 2^N "
            "joint labels, and the logarithm of the count is the library's Boltzmann entropy with W = 2^N: the quantum "
            "entropy N ln 2 of the papers. Checked exhaustively for three bits. A bijection conserves the number of labels "
            "(models/classical_counting.py), and the step from one horizon to the next multiplies it by 2^(2n+3). So in "
            "the derivation's terms the growth of the register is not the deterministic and reversible evolution of one "
            "system: each step is a larger system. This agrees with the derivation's remark that such evolution cannot by "
            "itself define time, and with the paper, which takes time from the growth of the entropy. It is a reading of "
            "one text in the terms of the other and not a result of either.", ["zizzi-holography", "carcassi-derivation"])
    check(NAME, "three two-label variables on eight states are partitions, each label of one meets each label of the others",
          all(len(v[0] | v[1]) == 8 and not v[0] & v[1] for v in variables)
          and all(a & b for i, j in itertools.combinations(range(bits), 2) for a in variables[i] for b in variables[j]), eq=e)
    check(NAME, "the joint labels are 2 x 2 x 2 = 8 nonempty sets, one state each", len(joint) == 2**bits and all(len(x) == 1 for x in joint), eq=e)
    check(NAME, "'Boltzmann entropy' with W = 2^N gives S = k_B N ln 2", holds("Boltzmann entropy", S=kB * N * sp.log(2), k_B=kB, W=2**N), eq=e)
    check(NAME, "W_{n+1} / W_n = 2^(2n+3): 8, 32, 128 for n = 0, 1, 2, never 1",
          _zero(sp.log(sp.Integer(2) ** qubits(n + 1) / sp.Integer(2) ** qubits(n)) / sp.log(2) - (2 * n + 3))
          and [2 ** (qubits(i + 1) - qubits(i)) for i in range(3)] == [8, 32, 128], eq=e)
    BRIDGES[e.key] = ["Boltzmann entropy"]


# --------------------------------------------------------------------------------------------------
def _entropy_law():
    N, M = sp.symbols("N M", positive=True)
    n, m = sp.symbols("n m", integer=True, nonnegative=True)
    G, hbar, c, kB = sp.symbols("G hbar c k_B", positive=True)
    ln2 = sp.log(2)
    e = _eq("cz_entropy_law", "The entropy step as the entropy law, and the area",
            "derived: " + ZH + ", (6.6), in the library's 'Entropy under change of variables' and 'Bekenstein-Hawking entropy'",
            r"I_x=I_y-\ln J:\quad J=2^{M-N}\ \Rightarrow\ \Delta S=(M-N)\ln2;\qquad "
            r"J=\frac{A_m}{A_n}\ \Rightarrow\ \Delta I=2\ln\frac{m+1}{n+1};%%BR%%"
            r"A=N\ell_P^2\ \Rightarrow\ S_{BH}=\frac{k_BN}{4}",
            "The entropy law of the note on information shifts the entropy by the logarithm of the Jacobian, the factor by "
            "which the count of states grows. The paper's entropy step is that law with the factor 2^(M-N), the growth of "
            "the number of configurations of the cells. A distribution over the horizon itself, one marker on a surface of "
            "N cells, grows by the logarithm of the area factor instead, which is how the library's bridge to the tilings "
            "counts an inflation step: ln N against N ln 2, the entropy of 'which cell' against that of 'which "
            "configuration of all cells'. Both are instances of the law; they differ in what is being counted, and only the "
            "second is proportional to the area, as the library's Bekenstein-Hawking entropy is. With one cell per Planck "
            "area that entropy is k_B N / 4 (see the remark on 4 ln 2 in models/zizzi_qubits.py). The first step shows the "
            "difference: three more qubits, 3 ln 2, against the area factor four, 2 ln 2.",
            ["zizzi-holography", "carcassi-information"])
    check(NAME, "'Entropy under change of variables' with I_x = N ln 2, I_y = M ln 2 holds for J = 2^(M-N)",
          holds("Entropy under change of variables", I_x=N * ln2, I_y=M * ln2, J=2 ** (M - N)), eq=e)
    check(NAME, "the same law for a uniform distribution over the horizon: I = ln A, J = A_m / A_n, a step of 2 ln((m+1)/(n+1))",
          holds("Entropy under change of variables", I_x=sp.log(qubits(n)), I_y=sp.log(qubits(m)), J=qubits(m) / qubits(n))
          and _zero(sp.expand_log(sp.log(qubits(m) / qubits(n)) - 2 * sp.log((m + 1) / (n + 1)), force=True)), eq=e)
    check(NAME, "from the first horizon to the second: 3 ln 2 for the register, ln 4 = 2 ln 2 for the area",
          (qubits(1) - qubits(0)) * ln2 == 3 * ln2 and _zero(sp.expand_log(sp.log(sp.Rational(qubits(1), qubits(0))), force=True) - 2 * ln2), eq=e)
    ell2 = hbar * G / c**3
    check(NAME, "'Planck length' squared is hbar G / c^3", holds("Planck length", ell_P=sp.sqrt(ell2), hbar=hbar, G=G, c=c), eq=e)
    check(NAME, "'Bekenstein-Hawking entropy' for A = N l_P^2 is k_B N / 4",
          holds("Bekenstein-Hawking entropy", S=kB * N / 4, k_B=kB, c=c, A=N * ell2, G=G, hbar=hbar), eq=e)
    check(NAME, "ln N < N ln 2 for every horizon: the two counts agree only in being monotone",
          all(sp.log(qubits(i)) < qubits(i) * ln2 for i in range(50)), eq=e)
    BRIDGES[e.key] = ["Entropy under change of variables", "Bekenstein-Hawking entropy", "Planck length"]


# --------------------------------------------------------------------------------------------------
def _isometry():
    one = sp.Matrix([1, 1]) / sp.sqrt(2)                                       # the paper's |1> = (|on> + |off>)/sqrt 2
    create = sp.kronecker_product(sp.eye(2), one)                              # a+ on a one-qubit space: 4 x 2
    P1 = create * create.H
    e = _eq("cz_isometry", "The step operator is an isometry and not a unitary",
            "derived: " + ZH + ", (4.36), (4.40)-(4.48), read with the bijections of " + CD,
            r"a^+=|1\rangle\otimes,\ \ a=\langle1|:\qquad aa^+=\mathbb 1,\qquad a^+a=P_1,\quad P_1^2=P_1\neq\mathbb 1,"
            r"\qquad \operatorname{rank}P_1=2^N<2^{N+1}",
            "The paper adds a qubit by tensoring with the state |1>, calls this a creation operator and prints a a+ = 1 and "
            "a+ a = P_1, a projector. Computed for the step from one qubit to two: the map preserves inner products and "
            "its image is half of the larger space. An inner-product-preserving map onto the whole space is what the "
            "derivation obtains for deterministic and reversible evolution of irreducible material; the step operator "
            "is one way only, since nothing in the smaller space is sent to the complement of the image. Within one horizon "
            "the paper's gates are unitary, and that is the part the derivation's assumptions describe.",
            ["zizzi-holography", "carcassi-derivation"])
    check(NAME, "a a+ = 1 on the smaller space: inner products are preserved", create.H * create == sp.eye(2), eq=e)
    check(NAME, "a+ a = P_1 is a Hermitian projector of rank 2 on a space of dimension 4, not the identity",
          sp.simplify(P1 * P1 - P1) == sp.zeros(4, 4) and P1.H == P1 and P1.rank() == 2 and P1 != sp.eye(4), eq=e)
    check(NAME, "a state orthogonal to |1> in the new factor is outside the image: P_1 annihilates it",
          P1 * sp.kronecker_product(sp.Matrix([1, 0]), sp.Matrix([1, -1]) / sp.sqrt(2)) == sp.zeros(4, 1), eq=e)
    check(NAME, "dimensions: 2^N -> 2^(N+1) is injective and cannot be onto", create.shape == (4, 2) and create.rank() == 2, eq=e)


# --------------------------------------------------------------------------------------------------
def _planck():
    n = sp.symbols("n", integer=True, nonnegative=True)
    G, hbar, c = sp.symbols("G hbar c", positive=True)
    ell = sp.sqrt(hbar * G / c**3)
    tP = ell / c
    t_n, E_n = (n + 1) * tP, hbar / ((n + 1) * tP)
    e = _eq("cz_planck", "The level energy in the library's Planck relation",
            "derived: " + ZH + ", (9.5) and (9.10), in the library's 'Planck relation' and 'Planck length'",
            r"t^*=\frac{\ell_P}{c}=\sqrt{\frac{\hbar G}{c^5}},\qquad E_n=h\nu_n,\ \ \nu_n=\frac{1}{2\pi(n+1)t^*};"
            r"\qquad \frac{E_n}{c}\,(n+1)\ell_P=\hbar\ \ge\ \frac{\hbar}{2}",
            "The Planck time is the library's Planck length over the speed of light, and the level energy of the n-th "
            "horizon is the library's Planck relation at the frequency of one oscillation per 2 pi horizon times. The "
            "energy over c times the horizon length is hbar on every horizon, twice the bound of the library's uncertainty "
            "relation when the two are read as a spread of momentum and of position; that reading is ours, and the paper "
            "uses the time-energy form.", ["zizzi-holography"])
    check(NAME, "'Planck length' gives t* = sqrt(hbar G / c^5) and E* = hbar / t* = sqrt(hbar c^5 / G)",
          holds("Planck length", ell_P=ell, hbar=hbar, G=G, c=c) and _zero(tP - sp.sqrt(hbar * G / c**5))
          and _zero(hbar / tP - sp.sqrt(hbar * c**5 / G)), eq=e)
    check(NAME, "'Planck relation' holds for E_n = hbar / t_n with h = 2 pi hbar and nu_n = 1 / (2 pi t_n)",
          holds("Planck relation", E=E_n, h=2 * sp.pi * hbar, nu=1 / (2 * sp.pi * t_n)), eq=e)
    check(NAME, "(E_n / c) (n+1) l_P = hbar for every n, twice hbar / 2", _zero(E_n / c * (n + 1) * ell - hbar), eq=e)
    BRIDGES[e.key] = ["Planck relation", "Planck length"]


# --------------------------------------------------------------------------------------------------
def _classical_copy():
    values = range(4)                                                           # a source s and a blank b, two bits each
    states = list(itertools.product(values, values))
    copy = {(s, b): (s, b ^ s) for s, b in states}
    rho = dict(zip(values, (sp.Rational(1, 2), sp.Rational(1, 4), sp.Rational(1, 8), sp.Rational(1, 8))))
    before = {(s, 0): p for s, p in rho.items()}
    after = {copy[k]: p for k, p in before.items()}
    H = entropy(rho.values())
    marg = lambda joint, i: [sum(p for k, p in joint.items() if k[i] == v) for v in values]
    e = _eq("cz_classical_copy", "A bijection copies labels and not distributions",
            "derived: the counting of labels of " + CD + "; the classical no-cloning theorem [DPP] in a finite case",
            r"T(s,b)=(s,\,b\oplus s):\ \ T\ \text{bijective},\ \ T(s,0)=(s,s);\qquad "
            r"H\big(T_*(\rho\otimes\delta_0)\big)=H(\rho)\ \neq\ 2H(\rho)=H(\rho\otimes\rho)%%BR%%"
            r"\text{unless}\ H(\rho)=0;\qquad I(\text{copy}:\text{original})=H(\rho)",
            "On sixteen states, a source of four values and a blank, adding the source to the blank is a bijection and "
            "writes the source on the blank: classical labels can be copied by a deterministic and reversible map. Applied "
            "to a distribution over the source it gives two perfectly correlated copies, each with the original as its "
            "marginal, and not two independent ones. It could not: a bijection conserves the number of labels, so the four "
            "labels of the support go to four and an independent pair has sixteen; in entropy, H against 2H. For the "
            "distribution (1/2, 1/4, 1/8, 1/8) these are 7/4 ln 2 and 7/2 ln 2, and the mutual information of the copies "
            "is the whole entropy. This is the finite form of the statement that Liouville evolution copies a point and "
            "not a distribution. In the derivation the classical state of a unit of material is such a distribution, and "
            "its parts are the points.", ["carcassi-derivation", "daffertshofer-classical-cloning"])
    check(NAME, "(s, b) -> (s, b xor s) is a bijection of the sixteen states and sends (s, 0) to (s, s)",
          len(set(copy.values())) == len(states) and all(copy[(s, 0)] == (s, s) for s in values), eq=e)
    check(NAME, "the copies have the original as marginal: (1/2, 1/4, 1/8, 1/8) twice",
          marg(after, 0) == list(rho.values()) == marg(after, 1), eq=e)
    check(NAME, "the entropy is conserved, 7/4 ln 2, where an independent pair has 7/2 ln 2",
          _zero(entropy(after.values()) - H) and _zero(H - sp.Rational(7, 4) * sp.log(2))
          and _zero(entropy([p * q for p in rho.values() for q in rho.values()]) - 2 * H), eq=e)
    check(NAME, "the mutual information of the two copies is the whole entropy",
          _zero(entropy(marg(after, 0)) + entropy(marg(after, 1)) - entropy(after.values()) - H), eq=e)
    check(NAME, "counting: the four labels of the support go to four, an independent pair would occupy sixteen",
          len(after) == len(before) == 4 and len(values) ** 2 == 16, eq=e)
    check(NAME, "a point is copied exactly: for a distribution on one value, H = 0 = 2H", entropy([sp.Integer(1)]) == 0, eq=e)


# --------------------------------------------------------------------------------------------------
def _no_cloning():
    a, b, x = sp.symbols("a b x")
    th, ph = sp.symbols("theta varphi", real=True)
    psi = sp.Matrix([a, b])
    blank = sp.Matrix([1, 0])
    out = CNOT * sp.kronecker_product(psi, blank)
    clone = sp.kronecker_product(psi, psi)
    e = _eq("cz_no_cloning", "The same map on superpositions: no cloning",
            "derived: [WZ] in two dimensions; " + ZC + ", section 3 (iv); the inner product of " + CD,
            r"U|s\rangle|0\rangle=|s\rangle|s\rangle\ (s=0,1):\quad U(a|0\rangle+b|1\rangle)|0\rangle=a|00\rangle+b|11\rangle"
            r"\ \neq\ (a|0\rangle+b|1\rangle)^{\otimes2}\ \ \text{unless}\ ab=0;%%BR%%"
            r"\langle\psi|\varphi\rangle=\langle\psi|\varphi\rangle^2\ \Rightarrow\ \langle\psi|\varphi\rangle\in\{0,1\}",
            "The permutation of basis labels that copies a bit is a unitary, the controlled NOT. By linearity it sends a "
            "superposition to an entangled state, which equals two copies only when one amplitude vanishes. More "
            "generally a map that preserves inner products and copies two states needs their inner product to equal its "
            "own square, so it is zero or one: only states told apart with certainty can be copied together. In the "
            "derivation the inner product is what deterministic and reversible evolution of irreducible material "
            "preserves, so the theorem is a consequence of that assumption, and the paper is right that the register "
            "cannot reproduce itself while it evolves unitarily. Each half of the entangled output is the diagonal state "
            "with the weights |a|^2 and |b|^2: the same marginals as a classical copy, with the phase gone from each "
            "part and kept in the pair.", ["wootters-zurek-cloning", "zizzi-consciousness", "carcassi-derivation"])
    check(NAME, "the controlled NOT is a permutation matrix, unitary, and copies both basis states",
          CNOT * CNOT.T == sp.eye(4) and all(CNOT * sp.kronecker_product(v, blank) == sp.kronecker_product(v, v)
                                             for v in (sp.Matrix([1, 0]), sp.Matrix([0, 1]))), eq=e)
    check(NAME, "it sends (a|0> + b|1>)|0> to a|00> + b|11>", out == sp.Matrix([a, 0, 0, b]), eq=e)
    sols = sp.solve(list(out - clone), [a, b], dict=True)
    check(NAME, "the output equals two copies only for (a, b) = (1, 0), (0, 1) or the zero vector",
          {(s[a], s[b]) for s in sols} == {(0, 0), (1, 0), (0, 1)}, eq=e)
    check(NAME, "x = x^2 has the solutions 0 and 1: copied states are orthogonal or equal", set(sp.solve(sp.Eq(x, x**2), x)) == {0, 1}, eq=e)
    v = sp.Matrix([sp.cos(th), 0, 0, sp.sin(th) * sp.exp(sp.I * ph)])            # the entangled output, normalised
    rho = v * v.H
    r1, r2 = marginals(rho)
    diag = sp.diag(sp.cos(th) ** 2, sp.sin(th) ** 2)
    check(NAME, "each half of a|00> + b|11> is diag(|a|^2, |b|^2), whatever the phase",
          sp.simplify(r1 - diag) == sp.zeros(2, 2) and sp.simplify(r2 - diag) == sp.zeros(2, 2), eq=e)
    check(NAME, "its purity is 1 - sin^2(2 theta)/2, less than one unless ab = 0",
          _zero((r1 * r1).trace() - (1 - sp.sin(2 * th) ** 2 / 2)), eq=e)


# --------------------------------------------------------------------------------------------------
def _way_out():
    th, ph = sp.symbols("theta varphi", real=True)
    p = sp.symbols("p", positive=True)
    psi = sp.Matrix([sp.cos(th), sp.sin(th) * sp.exp(sp.I * ph)])
    rho = psi * psi.H
    measured = sp.diag(rho[0, 0], rho[1, 1])                                    # the state after a measurement in the basis, outcome not kept
    blank = sp.diag(1, 0)
    d = sp.diag(p, 1 - p)
    copied = CNOT * sp.kronecker_product(d, blank) * CNOT.T
    m1, m2 = marginals(copied)
    half = sp.Rational(1, 2)
    e = _eq("cz_way_out", "After a measurement the record can be copied",
            "derived: " + ZC + ", section 3 (iv); the commuting case of [BCF]; measurement in " + CD,
            r"\rho=|\psi\rangle\langle\psi|\ \mapsto\ \mathrm{diag}(|a|^2,|b|^2):\quad \operatorname{Tr}\rho^2:\ 1\to"
            r"1-\tfrac12\sin^22\theta,\quad S:\ 0\to H(|a|^2);%%BR%%"
            r"U\,\big(\mathrm{diag}(p,1-p)\otimes|0\rangle\langle0|\big)\,U^\dagger=\mathrm{diag}(p,0,0,1-p),\qquad "
            r"\rho_1=\rho_2=\mathrm{diag}(p,1-p)",
            "The paper's way out is that the register collapses to classical bits, which can then reproduce. The elementary "
            "content is this. A measurement in the basis, with the outcome not kept, replaces the state by its diagonal: "
            "every phase is sent to the same diagonal state, so the map is many to one, it lowers the purity and raises "
            "the entropy from zero to that of the weights, one bit for equal weights. It is not a bijection and not "
            "unitary; the derivation likewise leaves measurement outside deterministic and reversible evolution. The "
            "diagonal state is a distribution over labels, and the controlled NOT now gives two systems each in that "
            "state. They are the perfectly correlated copies of the classical case and not two independent registers, and "
            "what is copied is the record of the outcome: the phases, which made the register quantum, are in neither. "
            "Whether such a copy has 'the same organization' as the register, and anything said about experience, is the "
            "paper's argument and is not a statement that can be checked here.",
            ["zizzi-consciousness", "barnum-broadcasting", "carcassi-derivation"])
    check(NAME, "the measured state does not depend on the phase, so the map is many to one",
          sp.simplify(sp.diff(measured, ph)) == sp.zeros(2, 2) and sp.simplify(sp.diff(rho[0, 1], ph)) != 0, eq=e)
    check(NAME, "the purity falls from 1 to 1 - sin^2(2 theta)/2",
          _zero((rho * rho).trace() - 1) and _zero((measured * measured).trace() - (1 - sp.sin(2 * th) ** 2 / 2)), eq=e)
    check(NAME, "for equal weights the entropy rises from 0 to ln 2, one bit",
          entropy([sp.Integer(1)]) == 0 and _zero(entropy([half, half]) - sp.log(2))
          and sp.simplify(measured.subs(th, sp.pi / 4)) == sp.diag(half, half), eq=e)
    check(NAME, "the controlled NOT sends diag(p, 1-p) and a blank to diag(p, 0, 0, 1-p)", copied == sp.diag(p, 0, 0, 1 - p), eq=e)
    check(NAME, "both marginals are diag(p, 1-p): the diagonal state is broadcast", m1 == d and m2 == d, eq=e)
    check(NAME, "the pair differs from the product of its marginals by p(1-p) in every diagonal entry, zero only for p = 0 or 1",
          all(_zero(x - sign * p * (1 - p)) for x, sign in zip((copied - sp.kronecker_product(d, d)).diagonal(), (1, -1, -1, 1))), eq=e)
    check(NAME, "the same map on the unmeasured state gives a pure entangled pair, not this mixture",
          (CNOT * sp.kronecker_product(rho, blank) * CNOT.T)[0, 3] != 0 and copied[0, 3] == 0, eq=e)
