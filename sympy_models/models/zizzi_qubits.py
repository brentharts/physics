"""The arithmetic of P. A. Zizzi's quantum register on de Sitter horizons, checked in sympy.

Sources, both read in full from the arXiv PDFs:
  [ZH] P. A. Zizzi, "Holography, Quantum Geometry, and Quantum Information Theory", gr-qc/9907063v3, Entropy 2, 39 (2000);
  [ZC] P. A. Zizzi, "Emergent Consciousness: From the Early Universe to Our Mind", gr-qc/0007006v1.

The model of [ZH]: the n-th de Sitter horizon, at time t_n = (n+1) t*, has area (n+1)^2 L*^2 and is punctured by
N = (n+1)^2 spin-1/2 edges, read as N qubits. [ZC] reads the decoherence of the superposed history, placed at
n = 10^9, as an objective reduction in Penrose's sense.

Verified here:
  * The register: N = 1, 4, 9, 16, 25, the odd increments, the exponents (m-n)(m+n+2) of the step operators and their
    composition, and the time step read off the entropy step ([ZH] (3.5)-(3.7), (4.54), (6.4)-(6.8), (7.3)).
  * The two entropies S_Q = N ln 2 and S_G = N/4 differ by the factor 4 ln 2, and N = A/(4 ln 2) of [ZH] (2.4) is not
    N = A/L*^2 of (3.5), (3.7).
  * The spectrum E_n = E*/(n+1): E_n t_n = hbar for every n and the uncertainty estimate of [ZC]; the relation
    E_m - E_n = E*/(m-n) of [ZH] (9.7) holds from the reference level n = -1 and not between two levels in general.
  * The decoherence estimate: 10^120, 10^101, 10^19, the step 10^9 and the entropy of a world of [ZC].
  * The numbers in SI units: 10^9 Planck times is 5.4e-35 s; E*/10^9 is 1.2e10 GeV, which is the 10^23 K printed
    and not the 10^11 GeV printed with it; hbar/T for T = 10^-34 s is 6.6e9 GeV; the tubulin figure of [ZC].
  * The quantised cosmological constant 1/(N L*^2) is H^2/c^2 when t_n is the Hubble time.

Not tested: that horizons carry qubits, that the history decoheres, that decoherence is an objective reduction or a
conscious event, the comparison with the brain beyond its two numbers, and the present entropy 10^101, which is
quoted. The checks are arithmetic on the formulas as printed. models/carcassi_zizzi.py ties the register to the
library and to Carcassi's counting; it is a separate module because a model with BRIDGES must sort before
models/knowledge.py.
"""
import math

import sympy as sp

from eqlib import Equation, check, register

NAME = "zizzi_qubits"
ENTRY = "carcassi"
ZH = "[ZH] Zizzi, Holography, quantum geometry and quantum information theory"
ZC = "[ZC] Zizzi, Emergent consciousness: from the early universe to our mind"

N_DECOHERENCE = 10**9          # the step n at which [ZH] (8.6) and [ZC] place decoherence
N_NOW = 10**60                 # the present, in Planck times, as both papers round it
H0_KM_S_MPC, OMEGA_LAMBDA = 67.7, 0.69   # quoted values of the Hubble constant and the dark-energy fraction


def qubits(n):
    """Number of qubits on the n-th horizon, [ZH] (3.7)."""
    return (n + 1) ** 2


def planck_units() -> dict:
    """Planck time, length and energy from CODATA values, with the conversions the checks need."""
    import scipy.constants as sc
    t = math.sqrt(sc.hbar * sc.G / sc.c**5)
    gev = 1e9 * sc.e
    return dict(t=t, L=sc.c * t, E_GeV=sc.hbar / t / gev, hbar_GeVs=sc.hbar / gev, h_GeVs=sc.h / gev,
                K_per_GeV=gev / sc.k, kg_per_GeV=gev / sc.c**2, m_planck_kg=math.sqrt(sc.hbar * sc.c / sc.G))


def _eq(key, title, source, latex, notes, cites, kind="paper"):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind=kind, source=source,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def _zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


def build_and_verify():
    _register()
    _steps()
    _entropies()
    _spectrum()
    _decoherence()
    _threshold()
    _cosmological_constant()


# --------------------------------------------------------------------------------------------------
def _register():
    n = sp.symbols("n", integer=True, nonnegative=True)
    e = _eq("zq_register", "The register on the n-th de Sitter horizon", ZH + ", equations (3.5)-(3.7), (4.49)-(4.54)",
            r"t_n=(n+1)\,t^*,\qquad A_n=(n+1)^2L^{*2},\qquad N=(n+1)^2,\qquad \dim\mathcal H_N=2^N;%%BR%%"
            r"N_{n+1}-N_n=2n+3,\qquad |\Psi(t_n)\rangle=|1\rangle^{\,n(n+2)}\,|\Psi(t_0)\rangle",
            "The horizon at the n-th Planck time has an area of (n+1)^2 Planck areas and one qubit for each. The numbers "
            "printed for the first horizons, 1, 4, 9, 16, are the squares; each step adds an odd number of qubits, 2n + 3, "
            "and the state at step n is the one-qubit state with n(n+2) further factors. The horizon length grows by one "
            "Planck length per Planck time, so A_n = (c t_n)^2. That a horizon carries one qubit per Planck area is the "
            "paper's proposal and is not tested.", ["zizzi-holography"])
    check(NAME, "N = 1, 4, 9, 16, 25 for n = 0, ..., 4, as printed", [qubits(i) for i in range(5)] == [1, 4, 9, 16, 25], eq=e)
    check(NAME, "N_{n+1} - N_n = 2n + 3, an odd number of new qubits at each step", _zero(qubits(n + 1) - qubits(n) - (2 * n + 3)), eq=e)
    check(NAME, "1 + n(n+2) = (n+1)^2: the exponent of (4.54) builds the state of N qubits from one", _zero(1 + n * (n + 2) - qubits(n)), eq=e)
    tP, LP, c = sp.symbols("t_P L_P c", positive=True)
    check(NAME, "A_n = (c t_n)^2 with L* = c t*", _zero(((n + 1) * LP) ** 2 - (c * (n + 1) * tP).subs(tP, LP / c) ** 2), eq=e)
    check(NAME, "the Hilbert space of step n has dimension 2^N: 2, 16, 512 for n = 0, 1, 2", [2 ** qubits(i) for i in range(3)] == [2, 16, 512], eq=e)


# --------------------------------------------------------------------------------------------------
def _steps():
    n, m, k = sp.symbols("n m k", integer=True, nonnegative=True)
    tP = sp.symbols("t_P", positive=True)
    gap = lambda a, b: (b - a) * (b + a + 2)                                    # the exponent of E_nm
    e = _eq("zq_steps", "Steps between horizons: information, entropy and time", ZH + ", equations (6.4)-(6.8) and (7.3)",
            r"M-N=(m-n)(m+n+2),\qquad \Delta S_{MN}=(M-N)\ln2\ \ge 0,\qquad E_{nm}=|1\rangle^{(m-n)(m+n+2)};%%BR%%"
            r"E_{nm}E_{mk}=E_{nk},\qquad \Delta t=\frac{\Delta S\,t^*}{(m+n+2)\ln2}=t_m-t_n",
            "The number of qubits added between the horizons n and m is (m-n)(m+n+2), the difference of two squares; the "
            "paper calls it the information lost and its multiple by ln 2 the entropy step. The exponents add along a chain "
            "n, m, k, which is the transitivity the paper states for its causal relation, and the entropy step divided by "
            "(m+n+2) ln 2 is the number of Planck times between the two horizons, so the paper's time is the entropy step "
            "per qubit of the mean horizon size. The three overlaps printed, 3, 8 and 5, are instances.",
            ["zizzi-holography"])
    check(NAME, "M - N = (m-n)(m+n+2)", _zero(qubits(m) - qubits(n) - gap(n, m)), eq=e)
    check(NAME, "the printed overlaps: 4 - 1 = 3, 9 - 1 = 8, 9 - 4 = 5 ((6.1)-(6.3))",
          [gap(0, 1), gap(0, 2), gap(1, 2)] == [3, 8, 5], eq=e)
    check(NAME, "the exponents add along a chain: (m-n)(m+n+2) + (k-m)(k+m+2) = (k-n)(k+n+2)", _zero(gap(n, m) + gap(m, k) - gap(n, k)), eq=e)
    check(NAME, "the exponent vanishes for m = n and changes sign under exchange (reflexive, antisymmetric)",
          gap(n, n) == 0 and _zero(gap(n, m) + gap(m, n)), eq=e)
    dS = gap(n, m) * sp.log(2)
    check(NAME, "Delta t = Delta S t* / ((m+n+2) ln 2) = (m - n) t* = t_m - t_n ((6.8))",
          _zero(dS * tP / ((m + n + 2) * sp.log(2)) - ((m + 1) * tP - (n + 1) * tP)), eq=e)


# --------------------------------------------------------------------------------------------------
def _entropies():
    N, A, L = sp.symbols("N A L", positive=True)
    S_Q, S_G = N * sp.log(2), N / 4
    e = _eq("zq_entropies", "The quantum and the gravitational entropy of the register", ZC + ", section 4.1; " + ZH + ", equations (2.1)-(2.4)",
            r"S_Q=N\ln2,\qquad S_G=\frac{A}{4L^{*2}}=\frac N4,\qquad \frac{S_Q}{S_G}=4\ln2\approx2.77;%%BR%%"
            r"S_Q=S_G\iff A=4\ln2\;N\,L^{*2}",
            "The second paper sets the entropy of N qubits, N ln 2, beside the Bekenstein-Hawking entropy of a horizon of "
            "N Planck areas, N/4, and calls them 'mostly equivalent'. Their ratio is 4 ln 2 for every N. The two are equal "
            "when a qubit takes 4 ln 2 Planck areas, which is equation (2.4) of the first paper, N = A/(4 ln 2); the same "
            "paper then takes one qubit per Planck area, N = A/L*^2, in (3.5) and (3.7). The two countings differ by the "
            "constant 2.77, which the first paper absorbs in the Immirzi parameter at (3.9); no power of ten printed "
            "depends on it.", ["zizzi-consciousness", "zizzi-holography"])
    check(NAME, "S_Q / S_G = 4 ln 2, between 2.77 and 2.78", _zero(S_Q / S_G - 4 * sp.log(2)) and 2.77 < float(4 * sp.log(2)) < 2.78, eq=e)
    sol = sp.solve(sp.Eq(N * sp.log(2), A / (4 * L**2)), N)
    check(NAME, "N ln 2 = A / (4 L*^2) gives N = A / (4 ln 2 L*^2), equation (2.4)", len(sol) == 1 and _zero(sol[0] - A / (4 * sp.log(2) * L**2)), eq=e)
    check(NAME, "with one qubit per Planck area, N = A / L*^2, the two entropies are not equal",
          not _zero((S_Q - A / (4 * L**2)).subs(N, A / L**2)), eq=e)
    check(NAME, "for n = 0: S_Q = ln 2, the entropy the paper assigns to a Planckian black hole ((3.9))", S_Q.subs(N, qubits(0)) == sp.log(2), eq=e)


# --------------------------------------------------------------------------------------------------
def _spectrum():
    n, m = sp.symbols("n m", integer=True, nonnegative=True)
    Es, ts, hbar = sp.symbols("E_P t_P hbar", positive=True)
    E = lambda i: Es / (i + 1)
    t = lambda i: (i + 1) * ts
    e = _eq("zq_spectrum", "The energy of the n-th horizon state", ZH + ", equations (9.5)-(9.10); " + ZC + ", section 4.1",
            r"E_n=\hbar\omega_n=\frac{E^*}{n+1},\qquad E_n\,t_n=E^*t^*=\hbar;\qquad "
            r"\Delta E=E_0-E_n=nE_n,\quad \Delta E\,\Delta t=\frac{n^2}{n+1}\hbar\approx n\hbar;%%BR%%"
            r"(E_n-E_m)(t_m-t_n)=\frac{(m-n)^2}{(m+1)(n+1)}\,\hbar",
            "With the period 2 pi (n+1) t* the level energy is the Planck energy over n + 1, so energy times time is hbar "
            "on every horizon. The second paper's estimate Delta E Delta t = n hbar is n^2/(n+1) hbar exactly, which is "
            "n hbar to one part in n. The first paper obtains the spectrum from (E_m - E_n)(t_m - t_n) = hbar, equation "
            "(9.6), and E_m - E_n = E*/(m-n), equation (9.7). With the spectrum it arrives at, the energy falls as n grows, "
            "and the product of the two differences is hbar (m-n)^2 / ((m+1)(n+1)): it equals hbar from the reference level "
            "n = -1, where the paper sets the energy to zero and which is how (9.10) is reached, and between two levels "
            "it would need (m+1)/(n+1) to be the square of the golden ratio, which no two integers give. So (9.6) and (9.7) are relations to the reference level and not between any "
            "two horizons. The conclusion E_n = E*/(n+1) is unaffected.", ["zizzi-holography", "zizzi-consciousness"])
    w = 2 * sp.pi / (2 * sp.pi * (n + 1) * ts)
    check(NAME, "E_n = hbar omega_n with T_n = 2 pi (n+1) t* is E*/(n+1), for E* = hbar/t*", _zero(hbar * w - E(n).subs(Es, hbar / ts)), eq=e)
    check(NAME, "E_n t_n = E* t* for every n", _zero(E(n) * t(n) - Es * ts), eq=e)
    dE, dt = E(0) - E(n), t(n) - t(0)
    check(NAME, "Delta E = E_0 - E_n = n E_n and Delta t = n t*", _zero(dE - n * E(n)) and _zero(dt - n * ts), eq=e)
    check(NAME, "Delta E Delta t = n^2/(n+1) E* t*, which differs from n E* t* by the factor n/(n+1)",
          _zero(dE * dt - n**2 / (n + 1) * Es * ts) and _zero(dE * dt / (n * Es * ts) - n / (n + 1)), eq=e)
    prod = (E(n) - E(m)) * (t(m) - t(n))
    check(NAME, "(E_n - E_m)(t_m - t_n) = (m-n)^2 / ((m+1)(n+1)) E* t*", _zero(prod - (m - n) ** 2 / ((m + 1) * (n + 1)) * Es * ts), eq=e)
    check(NAME, "for adjacent levels the product is E* t* / ((n+1)(n+2)), not E* t*: 1/2 for n = 0",
          _zero(prod.subs(m, n + 1) - Es * ts / ((n + 1) * (n + 2))) and prod.subs({m: 1, n: 0}) == Es * ts / 2, eq=e)
    check(NAME, "(9.7) holds from the level of zero energy: E_n - 0 = E*/(n - (-1))", _zero(E(n) - Es / (n - (-1))), eq=e)
    a_, b_ = sp.symbols("a b", positive=True)                                  # a = n + 1, b = m + 1
    roots = sp.solve(sp.Eq((b_ - a_) ** 2, a_ * b_), b_)
    phi = (1 + sp.sqrt(5)) / 2
    check(NAME, "the product is E* t* only for (m+1)/(n+1) = phi^2 or 1/phi^2, the golden ratio squared, so for no two integer levels",
          {sp.simplify(r / a_) for r in roots} == {sp.simplify(phi**2), sp.simplify(1 / phi**2)}
          and all((j - i) ** 2 != (j + 1) * (i + 1) for i in range(60) for j in range(60)), eq=e)


# --------------------------------------------------------------------------------------------------
def _decoherence():
    ln2 = sp.log(2)
    N_now = qubits(N_NOW - 1)                                                  # n + 1 = 10^60
    e = _eq("zq_decoherence", "Where the history must have decohered", ZH + ", equations (8.4)-(8.7); " + ZC + ", sections 4.1 and 6.3",
            r"t_{\rm now}=10^{60}t^*:\ N=10^{120},\ \ \bar S=10^{120}\ln2;\qquad \frac{\bar S}{S_{\rm now}}=10^{19}\ln2"
            r"\ \ (S_{\rm now}\approx10^{101});%%BR%%N_C\approx10^{19}\ \text{or}\ 10^{18},\quad n_C=\sqrt{N_C}\approx10^9,"
            r"\qquad S_W=\frac{\mathcal E^2}{10^{18}}=10^{102}\ \ (\mathcal E=10^{60})",
            "If the register had kept growing until now it would hold 10^120 qubits. The papers divide this by the present "
            "entropy, quoted as 10^101 to 10^102, and read the quotient, 10^19 to 10^18, as the number of qubits at "
            "decoherence, so that the step is its square root. The square root of 10^18 is 10^9 exactly; that of 10^19 is "
            "3.2 x 10^9, which the first paper rounds to 10^9. The entropy of a world in the second paper, the square of "
            "the epoch over 10^18, is the present count over the count at decoherence and gives 10^102. The arithmetic "
            "holds; why the quotient of two entropies should be the size of the register at decoherence is the papers' "
            "argument and is not tested, and the present entropy is quoted.", ["zizzi-holography", "zizzi-consciousness"])
    check(NAME, "n + 1 = 10^60 gives N = 10^120 qubits", N_now == 10**120, eq=e)
    check(NAME, "10^120 ln 2 / 10^101 = 10^19 ln 2 ((8.4))", sp.Integer(10) ** 120 * ln2 / sp.Integer(10) ** 101 == sp.Integer(10) ** 19 * ln2, eq=e)
    check(NAME, "S_max / S_decoh = S_now: 10^120 / 10^19 = 10^101 and 10^120 / 10^18 = 10^102",
          10**120 // 10**19 == 10**101 and 10**120 // 10**18 == 10**102, eq=e)
    check(NAME, "the square root of 10^18 is 10^9; the integer square root of 10^19 is 3162277660",
          math.isqrt(10**18) == N_DECOHERENCE and math.isqrt(10**19) == 3162277660, eq=e)
    check(NAME, "at n + 1 = 10^9 the register has 10^18 qubits, the count printed in the second paper", qubits(N_DECOHERENCE - 1) == 10**18, eq=e)
    check(NAME, "S_W = E^2 / 10^18 = 10^102 at the epoch 10^60, the present count over the count at decoherence",
          N_NOW**2 // 10**18 == 10**102 == N_now // qubits(N_DECOHERENCE - 1), eq=e)


# --------------------------------------------------------------------------------------------------
def _threshold():
    P = planck_units()
    t_dec = N_DECOHERENCE * P["t"]                       # seconds
    E_dec = P["E_GeV"] / N_DECOHERENCE                   # GeV
    T_cosmic, T_brain = 1e-34, 0.5                       # the two coherence times of [ZC], in seconds
    e = _eq("zq_threshold", "The threshold at the end of inflation, in numbers", ZC + ", sections 4.1 and 5; " + ZH + ", equation (9.11)",
            r"t_{10^9}=10^9t^*\approx5.4\times10^{-35}\,\mathrm s,\qquad E_{10^9}=\frac{E^*}{10^9}\approx1.2\times10^{10}\,"
            r"\mathrm{GeV}\approx1.4\times10^{23}\,\mathrm K;%%BR%%E=\frac{\hbar}{T}:\quad T=10^{-34}\,\mathrm s\ \Rightarrow\ "
            r"E\approx6.6\times10^{9}\,\mathrm{GeV},\qquad T=0.5\,\mathrm s\ \Rightarrow\ E\approx1.3\times10^{-15}\,\mathrm{eV}",
            "With CODATA values the Planck time is 5.39 x 10^-44 s and the Planck energy 1.22 x 10^19 GeV. Step 10^9 is then "
            "5.4 x 10^-35 s, which the papers round to 10^-34 s, and its energy is 1.2 x 10^10 GeV. Both papers print "
            "10^11 GeV, eight times larger than their own formula gives; the temperature printed beside it in the first "
            "paper, 10^23 K, is the 1.4 x 10^23 K of 1.2 x 10^10 GeV, and 10^11 GeV would be 1.2 x 10^24 K. So the slip is "
            "in the power of ten of the energy, by one. Penrose's relation with T = 10^-34 s gives 6.6 x 10^9 GeV with "
            "hbar and 4.1 x 10^10 GeV with h. This energy is 2 x 10^-17 kg, a billionth of the Planck mass: it is the level "
            "energy of the model and not a mass of the universe, as a secondary summary has it. For the brain the second "
            "paper quotes 10^9 tubulins and 500 ms, for which hbar/T is 1.3 x 10^-15 eV. What coincides in the two cases is "
            "the number 10^9, which is the step index n on one side (the register has 10^18 qubits) and a count of tubulins "
            "on the other; the energies differ by the ratio of the times, 5 x 10^33. In Penrose's proposal E is the "
            "gravitational self-energy of the difference of two mass distributions, which neither number is computed from "
            "here. Nothing about reduction or consciousness is tested.",
            ["zizzi-consciousness", "zizzi-holography", "penrose-reduction"])
    check(NAME, "the Planck time is 5.39e-44 s (the paper prints 5.3e-44) and the Planck length 1.616e-33 cm",
          5.38e-44 < P["t"] < 5.40e-44 and 1.615e-35 < P["L"] < 1.617e-35, eq=e)
    check(NAME, "the Planck energy hbar/t* is 1.22e19 GeV (the paper prints 1.2e19)", 1.22e19 < P["E_GeV"] < 1.23e19, eq=e)
    check(NAME, "10^9 t* is 5.4e-35 s, within a factor two of the 10^-34 s printed", 5.3e-35 < t_dec < 5.5e-35 and 1 < 1e-34 / t_dec < 2, eq=e)
    check(NAME, "E*/10^9 is 1.2e10 GeV; the 10^11 GeV printed is 8.2 times larger", 1.22e10 < E_dec < 1.23e10 and 8.1 < 1e11 / E_dec < 8.3, eq=e)
    check(NAME, "1.2e10 GeV is 1.4e23 K, the 10^23 K printed; 10^11 GeV would be 1.2e24 K",
          1.4e23 < E_dec * P["K_per_GeV"] < 1.5e23 and 1.1e24 < 1e11 * P["K_per_GeV"] < 1.2e24, eq=e)
    check(NAME, "hbar / (10^-34 s) is 6.6e9 GeV and h / (10^-34 s) is 4.1e10 GeV, neither 10^11 GeV",
          6.5e9 < P["hbar_GeVs"] / T_cosmic < 6.7e9 and 4.1e10 < P["h_GeVs"] / T_cosmic < 4.2e10, eq=e)
    check(NAME, "E_n t_n = hbar numerically at n + 1 = 10^9", abs(E_dec * t_dec / P["hbar_GeVs"] - 1) < 1e-12, eq=e)
    check(NAME, "the level energy 1.2e10 GeV is 2.2e-17 kg, 1e-9 of the Planck mass",
          2.1e-17 < E_dec * P["kg_per_GeV"] < 2.3e-17 and abs(E_dec * P["kg_per_GeV"] / P["m_planck_kg"] * N_DECOHERENCE - 1) < 1e-9, eq=e)
    check(NAME, "hbar / (500 ms) is 1.3e-15 eV", 1.3e-15 < P["hbar_GeVs"] * 1e9 / T_brain < 1.4e-15, eq=e)
    check(NAME, "the two thresholds differ by the ratio of the times, 5e33", abs((T_brain / T_cosmic) / 5e33 - 1) < 1e-9, eq=e)
    check(NAME, "the common number: 10^9 is the step index, whose register has (10^9)^2 = 10^18 qubits", qubits(N_DECOHERENCE - 1) == N_DECOHERENCE**2, eq=e)


# --------------------------------------------------------------------------------------------------
def _cosmological_constant():
    n = sp.symbols("n", integer=True, nonnegative=True)
    H, c, tP, Om = sp.symbols("H c t_P Omega_Lambda", positive=True)
    lam_N = 1 / (qubits(n) * (c * tP) ** 2)                                     # 1 / (N L*^2)
    at_hubble = lam_N.subs(n, 1 / (H * tP) - 1)                                # t_n = 1/H
    lam_obs = 3 * Om * H**2 / c**2                                              # from Omega_Lambda = Lambda c^2 / (3 H^2)
    e = _eq("zq_lambda", "The quantised cosmological constant", ZC + ", section 4.1",
            r"\Lambda_N\approx\frac{1}{N\,L^{*2}}=\frac{1}{(c\,t_n)^2};\qquad t_n=\frac1H\ \Rightarrow\ \Lambda_N=\frac{H^2}{c^2}"
            r"=\frac{\Lambda}{3\,\Omega_\Lambda};%%BR%%N=10^{120}:\ \ \Lambda_N\approx3.8\times10^{-55}\,\mathrm{cm}^{-2}",
            "The cosmological constant of the model is the inverse horizon area. For N = 10^120 it is 3.8 x 10^-55 cm^-2, "
            "about 38 times the 10^-56 cm^-2 printed, because 10^60 Planck times is 5.4 x 10^16 s and the Hubble time is "
            "eight times longer. With t_n equal to the Hubble time the formula is H^2/c^2 exactly, which is the observed "
            "constant divided by three times the dark-energy fraction: 5.4 x 10^-57 cm^-2 against 1.1 x 10^-56 cm^-2 for "
            "the quoted H_0 = 67.7 km/s/Mpc and fraction 0.69. So the agreement the paper notes is the statement that the "
            "dark-energy fraction is of order one today; the formula makes the constant fall as 1/t^2, and the model does "
            "not say why it should be evaluated now. The Hubble constant and the fraction are quoted, not derived.",
            ["zizzi-consciousness"], kind="derived")
    check(NAME, "1 / (N L*^2) = 1 / (c t_n)^2", _zero(lam_N - 1 / (c * (n + 1) * tP) ** 2), eq=e)
    check(NAME, "with t_n = 1/H the formula is H^2 / c^2", _zero(at_hubble - H**2 / c**2), eq=e)
    check(NAME, "H^2 / c^2 is the observed constant over 3 Omega_Lambda", _zero(at_hubble / lam_obs - 1 / (3 * Om)), eq=e)
    import scipy.constants as sc
    P = planck_units()
    L_cm = P["L"] * 100
    lam_120 = 1 / (1e120 * L_cm**2)
    H0 = H0_KM_S_MPC * 1e3 / (sc.parsec * 1e6)                                  # 1/s
    lam_h = (H0 / sc.c) ** 2 * 1e-4                                             # cm^-2
    lam_o = 3 * OMEGA_LAMBDA * lam_h
    check(NAME, "for N = 10^120 the formula gives 3.8e-55 cm^-2, 38 times the 1e-56 printed", 3.8e-55 < lam_120 < 3.9e-55 and 38 < lam_120 / 1e-56 < 39, eq=e)
    check(NAME, "10^60 t* is 5.4e16 s; the Hubble time for H_0 = 67.7 is 4.6e17 s, 8.5e60 Planck times",
          5.3e16 < N_NOW * P["t"] < 5.5e16 and 4.5e17 < 1 / H0 < 4.6e17 and 8.4e60 < 1 / (H0 * P["t"]) < 8.6e60, eq=e)
    check(NAME, "H_0^2 / c^2 is 5.4e-57 cm^-2 and the observed constant 1.1e-56 cm^-2, their ratio 1 / (3 x 0.69) = 0.48",
          5.3e-57 < lam_h < 5.4e-57 and 1.1e-56 < lam_o < 1.2e-56 and abs(lam_h / lam_o - 1 / (3 * OMEGA_LAMBDA)) < 1e-12, eq=e)
