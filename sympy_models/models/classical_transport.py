"""Transported variables, the clock that Hamiltonian evolution cannot be, time changes and units, in Carcassi's derivation.

Source: Carcassi, Aidala, Baker and Bieri [CD], tiny edition: "Evolution of state variables" (evolving and
transporting the state variables), "Invariant densities and differentiability" (the density changes with the
units), the remark "Time" at the end of "Infinitesimal reducibility", and "Time changes" at the start of the
section on time-dependent evolution. Source of the transported distributions: [GCI], "Transported distributions".
models/classical_counting.py checks the counting argument, models/carcassi.py one degree of freedom, and
models/classical_relativistic.py the extended phase space once it exists. This model checks the steps before it:

  * Transported variables are canonical: for the harmonic oscillator and for a particle in a uniform field, the
    initial values q0(q, p, t), p0(q, p, t) are conjugate, {q0, p0} = 1; for any Hamiltonian the Jacobian of the
    flow of the variational equation has determinant 1 (Jacobi's formula with a trace-free matrix).
  * A distribution is transported: rho(q, p, t) = rho_0(q0, p0) solves the Liouville equation d_t rho + {rho, H} = 0,
    for a Gaussian rho_0 and the harmonic oscillator.
  * A system cannot tell time by phase-space volume: under Hamiltonian flow the volume is constant; under a flow
    with friction, q' = p, p' = -kq - gamma p, which is not Hamiltonian, the area of a region falls as exp(-gamma t),
    a coordinate-invariant quantity that is a clock. The paper's footnote makes this point.
  * Time changes: for t^ = f(t), the equations of motion in t^ come from H^ = H / f'(t), which depends on t^
    unless f is linear, so the energy is not conserved (the fictitious forces of the paper); and the extended
    two-form dq ^ dp - dt ^ dE is preserved with E^ = E / f'(t), which is why the extended phase space treats time
    changes. For H = p^2/2m + m w^2 q^2/2 and f = t^2 the exact solution satisfies the new equations.
  * Units: under q^ = q / 1000 a density in 1/m becomes 1000 times larger in 1/km, its integral is unchanged, and
    the entropy of a uniform density on [0, L] falls by ln 1000, the paper's example and its entropy law.

Not tested: the propositions (that the state variables of an infinitesimally reducible system are differentiable,
that transported coordinates exist for every deterministic and reversible evolution), the claim about the time of
the universe as a whole, and any Hamiltonian other than the quadratic ones and the generic variational equation.
"""
import numpy as np
import sympy as sp
from scipy.linalg import expm

from eqlib import Equation, check, register
from models.carcassi import two_form_pullback
from models.carcassi_bridges import holds

NAME = "classical_transport"
ENTRY = "carcassi"
CD = "[CD] Carcassi et al., From physical assumptions to classical and quantum mechanics"
GCI = "[GCI] Carcassi and Aidala, Hamiltonian Mechanics Is Conservation of Information"

# registered key -> knowledge-base equations it cross-checks (read by models/knowledge.py)
BRIDGES: dict[str, list[str]] = {}


def _eq(key, title, source, latex, notes, cites=("carcassi-derivation",), kind="derived"):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind=kind, source=source,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def bracket(f, g, q, p):
    return sp.diff(f, q) * sp.diff(g, p) - sp.diff(g, q) * sp.diff(f, p)


def build_and_verify():
    _transported_variables()
    _transported_distribution()
    _clock()
    _time_change()
    _units()


# --------------------------------------------------------------------------------------------------
def _transported_variables():
    q, p, t = sp.symbols("q p t", real=True)
    m, w, g = sp.symbols("m omega g", positive=True)
    # harmonic oscillator: the initial values as functions of the present state
    q0 = q * sp.cos(w * t) - p / (m * w) * sp.sin(w * t)
    p0 = p * sp.cos(w * t) + m * w * q * sp.sin(w * t)
    H = p**2 / (2 * m) + m * w**2 * q**2 / 2
    # the flow maps (q0, p0) to (q, p): check by evolving the initial values
    q_ev = sp.Symbol("a") * sp.cos(w * t) + sp.Symbol("b") / (m * w) * sp.sin(w * t)
    p_ev = sp.Symbol("b") * sp.cos(w * t) - m * w * sp.Symbol("a") * sp.sin(w * t)
    inv = {q: q_ev, p: p_ev}
    # free fall
    q0g = q - p * t / m - g * t**2 / 2
    p0g = p + m * g * t
    Hg = p**2 / (2 * m) + m * g * q
    # generic Hamiltonian: d/dt J = A J with A trace free, so d/dt det J = 0
    A = sp.Matrix([[sp.Symbol("Hpq"), sp.Symbol("Hpp")], [-sp.Symbol("Hqq"), -sp.Symbol("Hpq")]])
    Jm = sp.Matrix(2, 2, lambda i, j: sp.Function(f"J{i}{j}")(t))
    dJ = A * Jm
    ddet = sp.expand(sp.diff(Jm.det(), t).subs({sp.Derivative(Jm[i, j], t): dJ[i, j] for i in range(2) for j in range(2)}))
    e = _eq("ctt_transported_canonical", "Transported variables are canonical",
            CD + ", \"Evolution of state variables\"; " + GCI + ", \"Transported distributions\"",
            r"\{q_0,p_0\}=1:\quad \text{oscillator: }q_0=q\cos\omega t-\tfrac{p}{m\omega}\sin\omega t,\ p_0=p\cos\omega t+m\omega q\sin\omega t;"
            r"%%BR%%\text{uniform field: }q_0=q-\tfrac{pt}{m}-\tfrac{gt^{2}}2,\ p_0=p+mgt;\quad \tfrac{d}{dt}\det J=\operatorname{tr}(A)\det J=0",
            "The transported variables of the paper label a state by the value its variables had at the start. For the "
            "harmonic oscillator and for a particle in a uniform field they are written out and found conjugate for every t. "
            "For a general Hamiltonian the Jacobian of the flow obeys the variational equation dJ/dt = A J, and A has the "
            "form (H_pq, H_pp; -H_qq, -H_pq), whose trace is zero: by Jacobi's formula d(det J)/dt = tr(A) det J = 0, so "
            "the determinant stays 1 for one degree of freedom, where it is the bracket {q0, p0}. This is the "
            "single-degree-of-freedom case of the statement that the evolution is a symplectomorphism. The converse and the "
            "existence of the transported variables for every evolution are the paper's.")
    check(NAME, "oscillator: {q0, p0} = 1 for every t", sp.simplify(bracket(q0, p0, q, p) - 1) == 0, eq=e)
    check(NAME, "oscillator: q0 and p0 are constants of the motion: they are the initial values of the evolved state",
          sp.simplify(q0.subs(inv, simultaneous=True) - sp.Symbol("a")) == 0
          and sp.simplify(p0.subs(inv, simultaneous=True) - sp.Symbol("b")) == 0, eq=e)
    check(NAME, "the energy of the oscillator in terms of q0, p0 is the same form: H(q0, p0) = H(q, p)",
          sp.simplify(H.subs({q: q0, p: p0}, simultaneous=True) - H) == 0, eq=e)
    check(NAME, "uniform field: {q0, p0} = 1", sp.simplify(bracket(q0g, p0g, q, p) - 1) == 0, eq=e)
    check(NAME, "uniform field: q0 and p0 are constants along the flow dq/dt = p/m, dp/dt = -m g",
          sp.simplify(sp.diff(q0g, t) + (p / m) * sp.diff(q0g, q) - m * g * sp.diff(q0g, p)) == 0
          and sp.simplify(sp.diff(p0g, t) + (p / m) * sp.diff(p0g, q) - m * g * sp.diff(p0g, p)) == 0, eq=e)
    check(NAME, "generic H: d(det J)/dt = tr(A) det J with tr(A) = 0, so det J is constant",
          sp.simplify(ddet - A.trace() * Jm.det()) == 0 and A.trace() == 0, eq=e)


# --------------------------------------------------------------------------------------------------
def _transported_distribution():
    q, p, t = sp.symbols("q p t", real=True)
    m, w, a, b = sp.symbols("m omega a b", positive=True)
    q0 = q * sp.cos(w * t) - p / (m * w) * sp.sin(w * t)
    p0 = p * sp.cos(w * t) + m * w * q * sp.sin(w * t)
    rho0 = lambda x, y: sp.exp(-x**2 / (2 * a**2) - y**2 / (2 * b**2)) / (2 * sp.pi * a * b)
    rho = rho0(q0, p0)
    H = p**2 / (2 * m) + m * w**2 * q**2 / 2
    liouville = sp.diff(rho, t) + sp.diff(rho, q) * sp.diff(H, p) - sp.diff(rho, p) * sp.diff(H, q)
    e = _eq("ctt_liouville", "A transported distribution solves the Liouville equation",
            GCI + ", \"Transported distributions\"",
            r"\rho(q,p,t)=\rho_0(q_0,p_0):\quad \partial_t\rho+\{\rho,H\}=0,\quad "
            r"\{\rho,H\}=\partial_q\rho\,\partial_pH-\partial_p\rho\,\partial_qH",
            "The distribution is a function of the point, so it keeps its value along each trajectory, and expressed "
            "through the transported variables it is just the initial distribution. For a Gaussian initial distribution "
            "of widths a and b and the harmonic oscillator, this satisfies the Liouville equation, and its integral, "
            "which does not depend on t, is 1. The same function is the density in the coordinates (q0, p0) with "
            "Jacobian 1.")
    check(NAME, "d_t rho + {rho, H} = 0 for rho_0(q0, p0) and the oscillator", sp.simplify(liouville) == 0, eq=e)
    total = sp.integrate(sp.integrate(sp.simplify(rho.subs(t, 0)), (q, -sp.oo, sp.oo)), (p, -sp.oo, sp.oo))
    check(NAME, "the initial Gaussian is normalised to 1", sp.simplify(total - 1) == 0, eq=e)
    Q, P = sp.symbols("Q P", real=True)
    detJ = sp.simplify(sp.Matrix([[sp.diff(q0, q), sp.diff(q0, p)], [sp.diff(p0, q), sp.diff(p0, p)]]).det())
    check(NAME, "the change of variables (q, p) -> (q0, p0) has Jacobian 1, so the integral is the same at every time",
          detJ == 1, eq=e)


# --------------------------------------------------------------------------------------------------
def _clock():
    t = sp.Symbol("t", real=True)
    gam, k = sp.symbols("gamma k", positive=True)
    A = sp.Matrix([[0, 1], [-k, -gam]])
    Jm = sp.Matrix(2, 2, lambda i, j: sp.Function(f"J{i}{j}")(t))
    dJ = A * Jm
    ddet = sp.expand(sp.diff(Jm.det(), t).subs({sp.Derivative(Jm[i, j], t): dJ[i, j] for i in range(2) for j in range(2)}))
    sol = sp.dsolve(sp.Eq(sp.Function("D")(t).diff(t), -gam * sp.Function("D")(t)), sp.Function("D")(t), ics={sp.Function("D")(0): 1})
    # numerical: the area of the image of the unit square under the damped flow
    vals = []
    for gv, kv, tv in ((0.5, 1.0, 1.7), (0.2, 4.0, 3.0), (1.0, 2.0, 0.6)):
        Phi = expm(np.array([[0, 1], [-kv, -gv]]) * tv)
        vals.append((np.linalg.det(Phi), np.exp(-gv * tv)))
    Hflow = sp.Matrix([[0, 1], [-k, 0]])      # the undamped oscillator (gamma = 0)
    Hflow_area = [np.linalg.det(expm(np.array([[0, 1], [-kv, 0]]) * tv)) for kv, tv in ((1.0, 1.7), (4.0, 3.0), (2.0, 0.6))]
    e = _eq("ctt_clock", "Hamiltonian evolution keeps the phase-space volume, and a flow that does not is a clock",
            CD + ", \"Infinitesimal reducibility\", remark \"Time\"",
            r"\dot q=p,\ \dot p=-kq-\gamma p:\ \ \operatorname{area}(t)=e^{-\gamma t}\operatorname{area}(0);\qquad "
            r"\gamma=0:\ \ \operatorname{area}(t)=\operatorname{area}(0)",
            "The paper argues that an infinitesimally reducible system under deterministic and reversible evolution cannot tell "
            "time: a coordinate-invariant quantity that changed would be a clock, and none does under Hamiltonian evolution. "
            "Its footnote gives the volume as the example. For the damped oscillator the divergence of the flow is minus "
            "gamma, so the area of a region falls as exp(-gamma t): that flow is deterministic but not reversible in the "
            "paper's sense (it does not conserve the information that identifies a state), and it has a clock. With gamma = 0 "
            "the area is constant. Checked symbolically through the equation d(det J)/dt = tr(A) det J = -gamma det J and "
            "numerically with the matrix exponential at three parameter sets.")
    check(NAME, "d(det J)/dt = tr(A) det J = -gamma det J for the damped oscillator", sp.simplify(ddet + gam * Jm.det()) == 0 and A.trace() == -gam, eq=e)
    check(NAME, "the area then falls as exp(-gamma t): dsolve of D' = -gamma D, D(0) = 1", sp.simplify(sol.rhs - sp.exp(-gam * t)) == 0, eq=e)
    check(NAME, "numerically det exp(A t) = exp(-gamma t) at three parameter sets, to 1e-12",
          all(abs(d - ex) < 1e-12 for d, ex in vals), eq=e)
    check(NAME, "with gamma = 0 the area is constant: det exp(A t) = 1 at three parameter sets",
          all(abs(d - 1) < 1e-12 for d in Hflow_area) and Hflow.trace() == 0, eq=e)


# --------------------------------------------------------------------------------------------------
def _time_change():
    q, p, t, E = sp.symbols("q p t E", real=True)
    m, w = sp.symbols("m omega", positive=True)
    f = sp.Function("f")(t)
    omega = sp.zeros(4, 4)                             # dq ^ dp - dt ^ dE in the basis (q, t, p, E)
    omega[0, 2], omega[2, 0] = 1, -1
    omega[1, 3], omega[3, 1] = -1, 1
    pulled = two_form_pullback(omega, [q, t, p, E], [q, f, p, E / sp.diff(f, t)])
    # the exact oscillator solution in the new time that = t^2 (t > 0)
    th = sp.Symbol("th", positive=True)               # t^
    tt = sp.sqrt(th)
    a0, b0 = sp.symbols("a0 b0", real=True)
    q_t = a0 * sp.cos(w * tt) + b0 / (m * w) * sp.sin(w * tt)
    p_t = b0 * sp.cos(w * tt) - m * w * a0 * sp.sin(w * tt)
    Hosc = p**2 / (2 * m) + m * w**2 * q**2 / 2
    Hhat = Hosc / (2 * sp.sqrt(th))                    # H / f'(t) with f' = 2t = 2 sqrt(th)
    eqq = sp.diff(q_t, th) - sp.diff(Hhat, p).subs({q: q_t, p: p_t})
    eqp = sp.diff(p_t, th) + sp.diff(Hhat, q).subs({q: q_t, p: p_t})
    e = _eq("ctt_time_change", "A change of the time variable: H^ = H / f'(t), and the extended form is preserved with E^ = E / f'(t)",
            CD + ", \"Time changes\" and \"Complete state space\"",
            r"\hat t=f(t):\ \ \frac{dq}{d\hat t}=\frac{\partial\hat H}{\partial p},\ \frac{dp}{d\hat t}=-\frac{\partial\hat H}{\partial q},\ \ "
            r"\hat H=\frac{H}{f'(t)};%%BR%%d\hat t\wedge d\hat E=dt\wedge dE\ \text{for}\ \hat E=E/f'(t);\quad "
            r"\frac{d\hat H}{d\hat t}=\partial_{\hat t}\hat H\neq0\ \text{unless}\ f''=0",
            "The paper notes that a time change introduces forces that no Hamiltonian of the state alone can express, since "
            "d_t^ q = (1/f') dH/dp. They are Hamiltonian if the Hamiltonian is allowed to depend on t^: H^ = H/f'. It does "
            "depend on it unless f is linear, so the energy of the new description is not conserved. In the extended "
            "phase space the change is canonical when the energy transforms as E^ = E/f'(t): the pullback of "
            "dq ^ dp - dt ^ dE is itself, for any f. For the harmonic oscillator and t^ = t^2 the exact solution, written in "
            "t^, satisfies the new equations. This is the sense in which the extended phase space handles the second case of "
            "\"Time changes\" and the plain one does not.")
    check(NAME, "the pullback of dq ^ dp - dt ^ dE under (t, E) -> (f(t), E/f'(t)) is itself for any f",
          sp.simplify(pulled - omega) == sp.zeros(4, 4), eq=e)
    check(NAME, "the oscillator solution in t^ = t^2 satisfies dq/dt^ = dH^/dp and dp/dt^ = -dH^/dq with H^ = H/(2 sqrt t^)",
          sp.simplify(eqq) == 0 and sp.simplify(eqp) == 0, eq=e)
    check(NAME, "H^ depends on t^: d H^/d t^ at fixed (q, p) is -H/(4 t^(3/2)), nonzero where H != 0",
          sp.simplify(sp.diff(Hhat, th) + Hosc / (4 * th ** sp.Rational(3, 2))) == 0, eq=e)


# --------------------------------------------------------------------------------------------------
def _units():
    L = sp.Symbol("L", positive=True)
    x, y = sp.symbols("x y", positive=True)
    rho_x = 1 / L                                         # uniform on [0, L] metres: 1/m
    rho_y = 1000 / L                                      # on [0, L/1000] kilometres: 1/km
    J = sp.Rational(1, 1000)                               # |dy/dx| for y = x / 1000
    m_x = sp.integrate(rho_x, (x, 0, L))
    m_y = sp.integrate(rho_y, (y, 0, L / 1000))
    I_x = -sp.integrate(rho_x * sp.log(rho_x), (x, 0, L))
    I_y = -sp.integrate(rho_y * sp.log(rho_y), (y, 0, L / 1000))
    e = _eq("ctt_units", "A density depends on the units: 1/m becomes 1000/km, the entropy shifts by ln 1000",
            CD + ", \"Invariant densities and differentiability\" (the example of g/m and g/km)",
            r"\hat q=q/1000:\ \ \rho_{\hat q}=1000\,\rho_q,\ \ \int\rho\,dq\ \text{unchanged};\quad "
            r"I(\rho_q)=\ln L\ \longmapsto\ \ln\frac{L}{1000}=I(\rho_q)-\ln 1000",
            "The paper's example: a density in grams per metre becomes a density a thousand times larger in grams per "
            "kilometre, so a density is not a function of the state alone. A uniform density on [0, L] metres has the "
            "value 1/L and entropy ln L; in kilometres it is 1000/L on [0, L/1000], the integral is 1 in both, and the "
            "entropy is ln(L/1000), which is the shift -ln J^-1 of the entropy law with J = 1/1000. The checks "
            "substitute the two densities in the library's density law and entropy law.")
    check(NAME, "the integral of the density is 1 in metres and in kilometres", sp.simplify(m_x - 1) == 0 and sp.simplify(m_y - 1) == 0, eq=e)
    check(NAME, "the library's 'Density under change of variables': rho_x = rho_y J with J = 1/1000",
          holds("Density under change of variables", rho_x=rho_x, rho_y=rho_y, J=J), eq=e)
    check(NAME, "the entropy is ln L in metres and ln(L/1000) in kilometres",
          sp.simplify(sp.expand_log(I_x - sp.log(L), force=True)) == 0
          and sp.simplify(sp.expand_log(I_y - sp.log(L / 1000), force=True)) == 0, eq=e)
    check(NAME, "the entropy difference I_x - I_y is ln 1000 = -ln J, the shift of the library's 'Entropy under change of variables'",
          sp.simplify(sp.expand_log((I_x - I_y) - sp.log(1000), force=True)) == 0, eq=e)
    BRIDGES[e.key] = ["Density under change of variables", "Entropy under change of variables"]
