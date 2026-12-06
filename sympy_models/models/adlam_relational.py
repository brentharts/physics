"""Small exact models under three papers of E. Adlam on relational observables and on Wigner's friend.

Sources, read on the publisher's pages through automated summaries that stopped before the end of each text:
  [Ad5] "How Do We Observe Relational Observables?", J. Gen. Philos. Sci. 57, 285 (2025);
  [Ad6] "What do black holes teach us about Wigner's Friend?", Eur. J. Philos. Sci. 16, 38 (2026);
  [Ad7] "Relational observables, quiddities, and structural realism", Synthese 206, 104 (2025).
The papers are philosophical and have almost no equations. As in models/adlam_kastner.py, what is computed here are
the elementary mathematical facts their examples rest on, not their arguments. Each statement says what it does not
show.

Verified here:
  * Partial and complete observables ([Ad5], [Ad7], Rovelli). For the parametrised free particle with the constraint
    C = p_t + p^2/2m, position and time do not commute with the constraint and 'the position when the time is tau'
    does; it is constant along every solution, for any choice of the parameter. The momentum conjugate to time is
    minus the energy, the convention of Carcassi's extended phase space.
  * Clock-relative states ([Ad5], [Ad7], Page and Wootters). A stationary state of a four-tick clock and a qubit whose
    conditional states follow the evolution; without the clock the qubit is in the diagonal, stationary state.
  * Changes of quantum reference frame ([Ad5], [Ad7], de la Hamette and Galley) for the cyclic groups of order 2 and
    3: a permutation of labels, its own inverse, that turns a superposition relative to one frame into entanglement
    relative to the other. For order 2 it is the controlled NOT of models/carcassi_zizzi.py.
  * The Frauchiger-Renner state ([Ad6], paradox 2-WF, in its original form): three vanishing amplitudes, a chain of
    certain inferences, and the probability 1/12 of the outcome the chain excludes, below Hardy's maximum, which is
    the golden ratio to the power -5.
  * The Page curve in the smallest cases ([Ad6], the 'old' black hole): the mean entropy of one qubit of a random
    two-qubit state is 1/3 nat by direct integration, as Page's formula gives, and for four qubits the mean entropy
    of the radiation rises and falls symmetrically.
  * Monogamy ([Ad6], paradox 2-BH): a qubit maximally entangled with a second has no correlation with a third.
  * The final-state proposal ([Ad6], Horowitz and Maldacena) for one qubit: projecting matter and interior on a
    maximally entangled state hands the state to the outside unchanged, with amplitude 1/2; a final state that is not
    maximally entangled gives a map that does not preserve inner products.

Not tested: every philosophical claim of the three papers (the schematisation of the observer, agency, structural
realism, which relational view the paradoxes favour); the analogy of Hausmann and Renner between black holes and
Wigner's friend, whose paper was not read; unitarity of black-hole evaporation, the horizon and effective field
theory, which [Ad6] takes as granted; the paper's own four-observer variant of the second paradox, for which the
original state of Frauchiger and Renner is used instead; and Page's formula beyond the cases integrated or evaluated.
"""
import itertools

import sympy as sp

from eqlib import Equation, check, register
from models.carcassi_zizzi import CNOT, entropy

NAME = "adlam_relational"
ENTRY = "carcassi"
AD5 = "[Ad5] Adlam, How do we observe relational observables?"
AD6 = "[Ad6] Adlam, What do black holes teach us about Wigner's friend?"
AD7 = "[Ad7] Adlam, Relational observables, quiddities, and structural realism"
CD = "[CD] Carcassi et al., From physical assumptions to classical and quantum mechanics"

PHI = (1 + sp.sqrt(5)) / 2


def _eq(key, title, source, latex, notes, cites, kind="derived"):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind=kind, source=source,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def _zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


def page_entropy(m: int, n: int):
    """Page's mean entropy, in nats, of a subsystem of dimension m <= n in a random pure state of dimension m n."""
    assert m <= n
    return sum(sp.Rational(1, k) for k in range(n + 1, m * n + 1)) - sp.Rational(m - 1, 2 * n)


def reduced(rho, dims, keep):
    """Partial trace of a density matrix over the factors not in `keep` (dims: the dimension of each factor)."""
    index = list(itertools.product(*[range(d) for d in dims]))
    pos = {ix: i for i, ix in enumerate(index)}
    kept = list(itertools.product(*[range(dims[k]) for k in keep]))
    rest = [k for k in range(len(dims)) if k not in keep]
    out = sp.zeros(len(kept), len(kept))
    for i, a in enumerate(kept):
        for j, b in enumerate(kept):
            total = 0
            for r in itertools.product(*[range(dims[k]) for k in rest]):
                ia, ib = [0] * len(dims), [0] * len(dims)
                for k, v in zip(keep, a):
                    ia[k] = v
                for k, v in zip(keep, b):
                    ib[k] = v
                for k, v in zip(rest, r):
                    ia[k] = ib[k] = v
                total += rho[pos[tuple(ia)], pos[tuple(ib)]]
            out[i, j] = total
    return sp.simplify(out)


def spectrum_entropy(rho):
    return entropy([sp.nsimplify(k) for k, mult in rho.eigenvals().items() for _ in range(mult)])


def build_and_verify():
    _complete_observable()
    _clock()
    _frame_change()
    _frauchiger_renner()
    _page()
    _monogamy()
    _final_state()


# --------------------------------------------------------------------------------------------------
def _complete_observable():
    q, p, t, pt, tau, tau2, s, q0, t0 = sp.symbols("q p t p_t tau tau_2 s q_0 t_0", real=True)
    m = sp.symbols("m", positive=True)
    lapse = sp.Function("N")(s)
    pb = lambda f, g: sp.diff(f, q) * sp.diff(g, p) - sp.diff(f, p) * sp.diff(g, q) + sp.diff(f, t) * sp.diff(g, pt) - sp.diff(f, pt) * sp.diff(g, t)
    C = pt + p**2 / (2 * m)
    Q = lambda x: q - p / m * (t - x)
    qs, ts = sp.Function("q")(s), sp.Function("t")(s)
    e = _eq("arl_complete_observable", "Partial and complete observables of a parametrised particle",
            "derived: the example behind " + AD5 + " and " + AD7 + " ([RoP]); the extended phase space of " + CD,
            r"C=p_t+\frac{p^2}{2m}\approx0:\qquad \{q,C\}=\frac pm,\ \ \{t,C\}=1,\qquad Q_\tau=q-\frac pm\,(t-\tau),\ \ "
            r"\{Q_\tau,C\}=0;%%BR%%\{Q_\tau,p\}=1,\qquad Q_{\tau}-Q_{\tau'}=\frac pm(\tau-\tau')",
            "The papers take from Rovelli that in a theory with a constraint the quantities one measures, such as a "
            "position and a clock reading, are partial observables, and that what the theory predicts is a complete "
            "observable, the value of one when the other takes a given value. For a free particle with time among the "
            "coordinates the constraint is p_t + p^2/2m. Position and time each fail to commute with it; the position "
            "when the clock reads tau commutes, is constant along every solution whatever the parameter along it, and "
            "equals q where t = tau. With the momentum it forms a canonical pair, so the complete observables carry the "
            "one degree of freedom, and the family over tau is the motion. The constraint is the derivation's invariant "
            "Hamiltonian H - E with p_t = -E. That such observables are 'timeless' and how they are experienced is the "
            "papers' question and is not addressed by this computation.",
            ["adlam-observing-relational", "adlam-quiddities", "rovelli-partial-observables", "carcassi-derivation"])
    check(NAME, "{q, C} = p/m and {t, C} = 1: the partial observables do not commute with the constraint",
          _zero(pb(q, C) - p / m) and pb(t, C) == 1, eq=e)
    check(NAME, "{Q_tau, C} = 0 and {p, C} = 0: complete observables", _zero(pb(Q(tau), C)) and pb(p, C) == 0, eq=e)
    check(NAME, "{Q_tau, p} = 1, and Q_tau - Q_tau' = (p/m)(tau - tau')", pb(Q(tau), p) == 1 and _zero(Q(tau) - Q(tau2) - p / m * (tau - tau2)), eq=e)
    along = (qs - p / m * (ts - tau)).diff(s).subs({qs.diff(s): lapse * p / m, ts.diff(s): lapse})
    check(NAME, "along dq/ds = N p/m, dt/ds = N the observable is constant for every function N(s)", _zero(along), eq=e)
    check(NAME, "on the solution through (q0, t0), Q_tau is the position at t = tau",
          _zero(Q(tau).subs({q: q0 + p / m * s, t: t0 + s}) - (q0 + p / m * (tau - t0))), eq=e)
    E = sp.symbols("E", real=True)
    check(NAME, "with p_t = -E the constraint is H - E for H = p^2 / 2m", _zero(C.subs(pt, -E) - (p**2 / (2 * m) - E)), eq=e)


# --------------------------------------------------------------------------------------------------
def _clock():
    a, b = sp.symbols("a b")
    ticks = 4
    U = sp.diag(1, sp.I)                                                         # U^4 = 1
    shift = sp.Matrix(ticks, ticks, lambda i, j: 1 if i == (j + 1) % ticks else 0)
    psi0 = sp.Matrix([a, b])
    basis = lambda k: sp.Matrix([1 if i == k else 0 for i in range(ticks)])
    Psi = sum((sp.kronecker_product(basis(k), U**k * psi0) for k in range(ticks)), sp.zeros(2 * ticks, 1)) / 2
    cond = lambda k: sp.kronecker_product(basis(k).T, sp.eye(2)) * Psi
    th, ph = sp.symbols("theta varphi", real=True)
    psi_n = sp.Matrix([sp.cos(th), sp.sin(th) * sp.exp(sp.I * ph)])
    mixed = sum((U**k * psi_n * psi_n.H * (U**k).H for k in range(ticks)), sp.zeros(2, 2)) / ticks
    e = _eq("arl_clock", "A stationary state whose conditional states evolve",
            "derived: the clock-relative states of " + AD5 + " and " + AD7 + " ([PW]), for a clock of four ticks",
            r"|\Psi\rangle=\tfrac12\sum_{t=0}^{3}|t\rangle\otimes U^t|\psi_0\rangle:\qquad (S\otimes U)|\Psi\rangle=|\Psi\rangle,\qquad "
            r"\langle t+1|\Psi\rangle=U\,\langle t|\Psi\rangle;%%BR%%\mathrm{Tr}_{\rm clock}|\Psi\rangle\langle\Psi|=\mathrm{diag}(|a|^2,|b|^2)",
            "The papers describe states of the form 'the system is in psi_t relative to the clock reading t'. In the "
            "smallest case, a clock with four readings and a qubit whose evolution has period four, the joint state is "
            "unchanged when the clock advances and the system evolves together: nothing happens to it. The state of the "
            "system given the reading t is the evolved state, and consecutive readings are related by the evolution. "
            "Without the clock the system is in the diagonal state with the weights of psi_0, which is stationary; it is "
            "the state models/carcassi_zizzi.py finds after a measurement in that basis. So the deterministic and "
            "reversible evolution of the derivation appears here as a relation between the parts of a state that does "
            "not evolve. Whether this accounts for the experience of time is the papers' question; they call the "
            "programme open, with the choice of clock among its problems.",
            ["adlam-observing-relational", "adlam-quiddities", "page-wootters", "carcassi-derivation"])
    check(NAME, "U^4 = 1 and the shift is a cyclic permutation of the four readings", U**ticks == sp.eye(2) and shift**ticks == sp.eye(ticks) and shift != sp.eye(ticks), eq=e)
    check(NAME, "(S x U) Psi = Psi: the joint state is stationary", sp.simplify(sp.kronecker_product(shift, U) * Psi - Psi) == sp.zeros(8, 1), eq=e)
    check(NAME, "the state given the reading t is U^t psi_0 / 2, and the next reading is U times it",
          all(sp.simplify(cond(k) - U**k * psi0 / 2) == sp.zeros(2, 1) and sp.simplify(cond((k + 1) % ticks) - U * cond(k)) == sp.zeros(2, 1) for k in range(ticks)), eq=e)
    check(NAME, "without the clock the system is diag(cos^2 theta, sin^2 theta), whatever the phase",
          sp.simplify(mixed - sp.diag(sp.cos(th) ** 2, sp.sin(th) ** 2)) == sp.zeros(2, 2), eq=e)


# --------------------------------------------------------------------------------------------------
def _frame_change():
    def change(n):
        """The frame change for Z_n as a permutation of the labels (b, c) -> (-b, c - b)."""
        labels = list(itertools.product(range(n), repeat=2))
        image = {(b, c): ((-b) % n, (c - b) % n) for b, c in labels}
        M = sp.zeros(n * n, n * n)
        for src, dst in image.items():
            M[labels.index(dst), labels.index(src)] = 1
        return labels, image, M

    results = {}
    for n in (2, 3):
        labels, image, M = change(n)
        uniform = sp.Matrix([1] * n) / sp.sqrt(n)
        blank = sp.Matrix([1] + [0] * (n - 1))
        before = sp.kronecker_product(uniform, blank)
        after = M * before
        rho = after * after.H
        results[n] = dict(labels=labels, image=image, M=M, before=before, after=after,
                          s_before=spectrum_entropy(reduced(before * before.H, [n, n], [1])),
                          s_after=spectrum_entropy(reduced(rho, [n, n], [1])))
    e = _eq("arl_frame_change", "A change of quantum reference frame turns superposition into entanglement",
            "derived: the reference-frame construction described in " + AD5 + " and " + AD7 + " ([dHG]), for the cyclic groups of order 2 and 3",
            r"\mathbb Z_n:\quad |b\rangle_B|c\rangle_C\ \mapsto\ |{-b}\rangle_A|c-b\rangle_C,\qquad "
            r"\tfrac{1}{\sqrt n}\sum_b|b\rangle_B\,|0\rangle_C\ \mapsto\ \tfrac{1}{\sqrt n}\sum_b|{-b}\rangle_A|{-b}\rangle_C;%%BR%%"
            r"S(C):\ 0\ \to\ \ln n,\qquad n=2:\ \text{the controlled NOT}",
            "The papers use the construction in which the state relative to a frame is the one where the frame sits at the "
            "identity of the symmetry group, and say that a particle is in a superposition only relative to a frame. For "
            "positions on a cycle of n points, passing from the frame A to the frame B relabels the pair (position of B, "
            "position of C) as (position of A, position of C) by subtracting. It is a bijection of the n^2 labels and its "
            "own inverse, hence unitary. A state in which B is spread over all positions and C is sharp, relative to A, "
            "becomes one in which A and C are perfectly correlated, relative to B: the entropy of C goes from zero to ln "
            "n. A sharp state stays sharp. For n = 2 the map is the controlled NOT, the map that copies a bit in "
            "models/carcassi_zizzi.py: the change of frame and the copying of a label are the same permutation. The "
            "classical counterpart is in models/adlam_kastner.py, where describing two systems relative to a reference of "
            "finite spread correlates them. That quantum reference frames lack what is needed to model agency is the "
            "claim of the first paper and is not tested.",
            ["adlam-observing-relational", "adlam-quiddities", "hamette-galley-frames"])
    for n, r in results.items():
        check(NAME, f"Z_{n}: (b, c) -> (-b, c - b) is a bijection of the {n * n} labels and its own inverse",
              sorted(r["image"].values()) == r["labels"] and all(r["image"][r["image"][x]] == x for x in r["labels"])
              and r["M"] * r["M"] == sp.eye(n * n) and r["M"] * r["M"].T == sp.eye(n * n), eq=e)
        check(NAME, f"Z_{n}: a uniform superposition of B with C sharp becomes the perfectly correlated state of A and C",
              r["after"] == sum((sp.kronecker_product(sp.Matrix([1 if i == k else 0 for i in range(n)]), sp.Matrix([1 if i == k else 0 for i in range(n)]))
                                 for k in range(n)), sp.zeros(n * n, 1)) / sp.sqrt(n), eq=e)
        check(NAME, f"Z_{n}: the entropy of C goes from 0 to ln {n}", r["s_before"] == 0 and _zero(r["s_after"] - sp.log(n)), eq=e)
    check(NAME, "for n = 2 the frame change is the controlled NOT", results[2]["M"] == CNOT, eq=e)
    check(NAME, "a sharp state stays sharp: basis labels go to basis labels", all(sum(results[3]["M"].col(j)) == 1 for j in range(9)), eq=e)


# --------------------------------------------------------------------------------------------------
def _frauchiger_renner():
    # basis: (heads, tails) x (down, up)
    psi = sp.Matrix([1, 0, 1, 1]) / sp.sqrt(3)
    heads, tails = sp.Matrix([1, 0]), sp.Matrix([0, 1])
    down, up = sp.Matrix([1, 0]), sp.Matrix([0, 1])
    ok = sp.Matrix([1, -1]) / sp.sqrt(2)
    amp = lambda u, v: sp.simplify((sp.kronecker_product(u, v).H * psi)[0])
    hardy_max = (5 * sp.sqrt(5) - 11) / 2
    e = _eq("arl_frauchiger_renner", "The Frauchiger-Renner state: three zeros and one twelfth",
            "derived: [FR], the original of the paradox 2-WF of " + AD6,
            r"|\psi\rangle=\tfrac{1}{\sqrt3}\big(|h\rangle|{\downarrow}\rangle+|t\rangle|{\downarrow}\rangle+|t\rangle|{\uparrow}\rangle\big):"
            r"\quad \langle h,{\uparrow}|\psi\rangle=\langle\overline{\rm ok},{\downarrow}|\psi\rangle=\langle t,{\rm ok}|\psi\rangle=0;%%BR%%"
            r"P(\overline{\rm ok},{\rm ok})=\tfrac1{12}\ <\ \tfrac{5\sqrt5-11}{2}=\varphi^{-5}",
            "The second Wigner's-friend paradox of the paper is a variant of the argument of Frauchiger and Renner; the "
            "original state is used here. Three amplitudes vanish, so three inferences are certain, each for one pair of "
            "measurements: the outside result 'ok' on the first laboratory implies spin up, spin up implies tails, and "
            "tails implies that the second outside result is not 'ok'. The pair ('ok', 'ok') nevertheless has "
            "probability 1/12. The chain combines statements made from different descriptions, which is the step the "
            "paper's distinction between first-person and third-person universality is about. No assignment of four "
            "preset values satisfies the three certainties and allows the fourth event, the same obstruction as in the "
            "CHSH bound of models/adlam_taxonomy.py. The probability is below the largest that any two-qubit state "
            "allows for this pattern, Hardy's (5 sqrt 5 - 11)/2, which is the golden ratio to the power -5. Which "
            "assumption to give up is the paper's subject and is not decided by the numbers.",
            ["adlam-black-holes-friend", "frauchiger-renner"])
    check(NAME, "the state is normalised", sp.simplify((psi.H * psi)[0]) == 1, eq=e)
    check(NAME, "three amplitudes vanish: (heads, up), (ok-bar, down), (tails, ok)",
          amp(heads, up) == 0 and amp(ok, down) == 0 and amp(tails, ok) == 0, eq=e)
    check(NAME, "the amplitude of (ok-bar, ok) is 1/(2 sqrt 3): probability 1/12", sp.simplify(amp(ok, ok) ** 2) == sp.Rational(1, 12), eq=e)
    allowed = [v for v in itertools.product((0, 1), repeat=4)                   # (coin tails, spin up, ok-bar, ok)
               if not (v[0] == 0 and v[1] == 1) and not (v[2] == 1 and v[1] == 0) and not (v[0] == 1 and v[3] == 1)]
    check(NAME, "no assignment of four preset values has the three certainties together with (ok-bar, ok)",
          all(not (v[2] == 1 and v[3] == 1) for v in allowed) and len(allowed) > 0, eq=e)
    check(NAME, "Hardy's maximum (5 sqrt 5 - 11)/2 is the golden ratio to the power -5, about 0.0902, above 1/12",
          _zero(hardy_max - PHI ** (-5)) and 0.0901 < float(hardy_max) < 0.0903 and hardy_max > sp.Rational(1, 12), eq=e)


# --------------------------------------------------------------------------------------------------
def _page():
    r = sp.symbols("r", positive=True)
    h = lambda x: -x * sp.log(x)
    density = 3 * r**2                                                           # of r = lambda_1 - lambda_2 for a random two-qubit state
    mean_entropy = sp.simplify(sp.integrate(density * (h((1 + r) / 2) + h((1 - r) / 2)), (r, 0, 1)))
    mean_purity = sp.integrate(density * (1 + r**2) / 2, (r, 0, 1))
    curve = [page_entropy(2, 8), page_entropy(4, 4), page_entropy(2, 8)]        # 1, 2, 3 qubits of radiation out of 4
    e = _eq("arl_page", "The Page curve in the smallest cases",
            "derived: [Pag], the formula behind the 'old' black hole of " + AD6,
            r"S_{m,n}=\sum_{k=n+1}^{mn}\frac1k-\frac{m-1}{2n}\ (m\le n):\qquad S_{2,2}=\frac13=\int_0^1 3r^2\,"
            r"H\!\big(\tfrac{1+r}{2}\big)\,dr;%%BR%%4\ \text{qubits}:\ \ S_{2,8}=\tfrac{21635}{36036}\approx0.60,\quad "
            r"S_{4,4}=\tfrac{664789}{720720}\approx0.92,\quad S_{2,8}",
            "The first black-hole paradox of the paper needs a black hole past its Page time, when the radiation already "
            "emitted holds more than half of the total. The time is named after Page's formula for the mean entropy of a "
            "part of a random pure state. For two qubits the formula gives 1/3 nat, and so does the integral over the "
            "distribution of the two eigenvalues, whose difference r has density 3 r^2; the mean purity from the same "
            "density is 4/5, the known value (m + n)/(mn + 1). For four qubits the mean entropy of the radiation after "
            "one, two and three qubits rises and falls symmetrically, with its turning point at half, and it stays below "
            "the largest value possible by 0.09 nat for one qubit and 0.46 nat at the half-way point. That a black hole evaporates unitarily like a random "
            "state is the assumption the paper takes as granted, and is not tested.", ["adlam-black-holes-friend", "page-entropy"])
    check(NAME, "Page's formula gives S(2,2) = 1/3", page_entropy(2, 2) == sp.Rational(1, 3), eq=e)
    check(NAME, "the integral of the entropy over the density 3 r^2 is 1/3", mean_entropy == sp.Rational(1, 3), eq=e)
    check(NAME, "the density 3 r^2 is normalised and gives the mean purity 4/5 = (m + n)/(mn + 1)",
          sp.integrate(density, (r, 0, 1)) == 1 and mean_purity == sp.Rational(4, 5) == sp.Rational(2 + 2, 2 * 2 + 1), eq=e)
    check(NAME, "four qubits: S(2,8) = 21635/36036 and S(4,4) = 664789/720720",
          curve[0] == sp.Rational(21635, 36036) and curve[1] == sp.Rational(664789, 720720), eq=e)
    check(NAME, "the curve rises to the half-way point and falls back symmetrically", curve[0] < curve[1] and curve[2] == curve[0], eq=e)
    check(NAME, "the values are below the maxima ln 2 and 2 ln 2 by 0.09 and 0.46 nat",
          0.09 < float(sp.log(2) - curve[0]) < 0.10 and 0.46 < float(2 * sp.log(2) - curve[1]) < 0.47, eq=e)


# --------------------------------------------------------------------------------------------------
def _monogamy():
    c, d = sp.symbols("c d")
    th, ph = sp.symbols("theta varphi", real=True)
    bell = sp.Matrix([1, 0, 0, 1]) / sp.sqrt(2)                                 # R and A
    beta = sp.Matrix([sp.cos(th), sp.sin(th) * sp.exp(sp.I * ph)])              # B, any pure state
    state = sp.kronecker_product(bell, beta)                                    # order R, A, B
    rho = state * state.H
    rho_RB = reduced(rho, [2, 2, 2], [0, 2])
    rho_RA = reduced(rho, [2, 2, 2], [0, 1])
    e = _eq("arl_monogamy", "A qubit maximally entangled with one system has no correlation with another",
            "derived: the monogamy used in the paradox 2-BH of " + AD6,
            r"\rho_{RA}=|\Phi\rangle\langle\Phi|\ \Longrightarrow\ \rho_{RAB}=|\Phi\rangle\langle\Phi|\otimes\rho_B,\qquad "
            r"\rho_{RB}=\tfrac12\mathbb 1\otimes\rho_B,\quad I(R:B)=0",
            "The second black-hole paradox reaches a description in which one qubit is maximally entangled with two "
            "others at once, and the paper notes that no quantum state does that. The reason in the smallest case: if the "
            "pair R, A is in a pure state, the three together are a product of that state with a state of B, so R and B "
            "are uncorrelated; computed for a Bell state and any state of B. This is the pure-state counterpart of the "
            "classical statement in models/carcassi_zizzi.py that perfectly correlated copies are not independent ones. "
            "Whether the two descriptions of the paradox belong to one observer, and what to relativise, is the paper's "
            "subject.", ["adlam-black-holes-friend"])
    check(NAME, "the pair R, A is in the Bell state: its reduced state is pure", sp.simplify(rho_RA - bell * bell.H) == sp.zeros(4, 4), eq=e)
    check(NAME, "the pair R, B is in the product (1/2) 1 x rho_B",
          sp.simplify(rho_RB - sp.kronecker_product(sp.eye(2) / 2, beta * beta.H)) == sp.zeros(4, 4), eq=e)
    check(NAME, "R alone is maximally mixed, with entropy ln 2, all of it shared with A",
          reduced(rho, [2, 2, 2], [0]) == sp.eye(2) / 2 and _zero(entropy([sp.Rational(1, 2)] * 2) - sp.log(2)), eq=e)
    check(NAME, "the purity of the pair R, B is 1/2: it is not a pure entangled state", _zero((rho_RB * rho_RB).trace() - sp.Rational(1, 2)), eq=e)


# --------------------------------------------------------------------------------------------------
def _final_state():
    a, b, al, be = sp.symbols("a b alpha beta")
    th = sp.symbols("theta", real=True)
    psi = sp.Matrix([a, b])                                                      # infalling matter M
    bell = sp.Matrix([1, 0, 0, 1]) / sp.sqrt(2)                                 # interior I and outside O
    state = sp.kronecker_product(psi, bell)                                     # order M, I, O
    project = lambda final: sp.simplify(sp.kronecker_product(final.T, sp.eye(2)) * state)   # <final|_{MI} x 1_O, real final states
    V = sp.Matrix([[sp.cos(th), -sp.sin(th)], [sp.sin(th), sp.cos(th)]])
    twisted = sp.kronecker_product(sp.eye(2), V) * bell
    skew = sp.Matrix([al, 0, 0, be])
    e = _eq("arl_final_state", "The final-state condition for one qubit",
            "derived: [HM], the final-state proposal discussed in " + AD6,
            r"\big(\langle\Phi|_{MI}\otimes\mathbb 1_O\big)\,|\psi\rangle_M|\Phi\rangle_{IO}=\tfrac12|\psi\rangle_O;\qquad "
            r"(\mathbb 1\otimes V)|\Phi\rangle,\ V\ \text{a rotation}:\ \tfrac12V|\psi\rangle;%%BR%%"
            r"\big(\alpha\langle00|+\beta\langle11|\big):\ \tfrac{1}{\sqrt2}\,(\alpha a,\ \beta b),\ \ \text{an isometry only for}\ |\alpha|=|\beta|",
            "In the proposal the infalling matter and the interior partner of the outgoing radiation are required to end "
            "in a maximally entangled state. For one qubit: the outside is left in the state of the matter, with "
            "amplitude 1/2 for every input, so after normalisation the map from inside to outside is the identity, or a "
            "fixed unitary if the final state is twisted by one. The amplitude is that of one outcome of a teleportation, "
            "probability 1/4; imposed as a condition and not obtained as an outcome, it needs no message, which is why "
            "the paper counts it among retrocausal options. If the final state is not maximally entangled the map "
            "rescales the two components differently and does not preserve inner products, so the unitarity that the "
            "proposal is meant to save, and that the derivation obtains for deterministic and reversible evolution, "
            "depends on that condition holding exactly. Nothing about black holes is tested.",
            ["adlam-black-holes-friend", "horowitz-maldacena"])
    check(NAME, "projecting M and I on the Bell state leaves the outside in psi / 2", project(bell) == psi / 2, eq=e)
    check(NAME, "the amplitude 1/2 is the same for every input: probability 1/4, the weight of one teleportation outcome",
          sp.simplify((project(bell).T * project(bell))[0] - (a**2 + b**2) / 4) == 0, eq=e)
    check(NAME, "a final state twisted by a rotation V on the interior gives V psi / 2, a unitary map",
          sp.simplify(project(twisted) - V * psi / 2) == sp.zeros(2, 1) and sp.simplify(V.T * V) == sp.eye(2), eq=e)
    out = project(skew)
    check(NAME, "a final state alpha <00| + beta <11| gives (alpha a, beta b) / sqrt 2", sp.simplify(out - sp.Matrix([al * a, be * b]) / sp.sqrt(2)) == sp.zeros(2, 1), eq=e)
    gram = sp.diag(al, be) * sp.diag(al, be)                                    # the map diag(alpha, beta)/sqrt 2 preserves inner products iff this is a multiple of 1
    check(NAME, "that map is proportional to an isometry only when alpha^2 = beta^2", sp.solve(sp.Eq(gram[0, 0], gram[1, 1]), al) == [-be, be], eq=e)
