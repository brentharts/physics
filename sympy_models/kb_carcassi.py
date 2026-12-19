"""Gabriele Carcassi's results, as data for the knowledge graph (knowledgebase.py).

Data only. knowledgebase.py appends these tables to its EXTRA_* lists, so the equations below
are nodes of the same graph as the rest: each has a readings table (which quantity each letter
denotes), and two of them may be joined only on a quantity both declare. The sympy-checked
versions of the same statements are in models/carcassi.py.

Sources are the chapters of the book in this repository (the physics repository), in their tiny_
editions: the Hamiltonian-information paper (2017), the notes on the Lagrangian and on Galilean
and Lorentz transformations in phase space (2017), the field-theory notes (which include the Dirac equation
and the classical spin) and the fluid-dynamics notes (the Madelung form of the Schroedinger equation). Letters are renamed where the book's letter would collide with another reading in the
graph (the boost speed is w, not v, so that it is never confused with a particle's speed).
"""

REPO = "brentharts/physics: "

ENTRY = "carcassi"
ENTRY_TITLE = ("GC", "The foundations of physics: Gabriele Carcassi's derivation, notes and Hamiltonian information "
                     "(the physics repository)")

QUANTITIES = [
    ("coordinate density", "1",
     "A density written in a chosen coordinate system: probability or mass per unit coordinate volume. It is not a "
     "function of the point, because it changes with the coordinates by the Jacobian. Its dimension is bookkept as 1 "
     "here because the ratio of the two coordinate volumes is carried by the Jacobian.",
     "Probability_density_function"),
    ("jacobian determinant", "1",
     "The absolute value of the determinant of the matrix of partial derivatives of the new coordinates with respect "
     "to the old: the factor by which a volume element is scaled. It is 1 exactly for the canonical transformations "
     "of a phase space with one degree of freedom.", "Jacobian_matrix_and_determinant"),
    ("information entropy", "1",
     "minus the integral of a density times its logarithm, in nats. For a density over a continuous variable it is "
     "relative to the coordinates, so it changes by the logarithm of the Jacobian when they change.",
     "Entropy_(information_theory)"),
    ("wave number", "L^-1", "The rate at which the phase of a wave advances with position.", "Wavenumber"),
    ("winding number", "1", "The number of times a phase goes round a closed loop.", "Winding_number"),
    ("quantum potential", "M L^2 T^-2",
     "The term -hbar^2 (laplacian r) / (2 m r) of the Madelung form of the Schroedinger equation, where r is the "
     "amplitude of the wavefunction. It has the dimension of an energy.", "Quantum_potential"),
    ("potential energy", "M L^2 T^-2", "The energy a system has by virtue of its position in a field.",
     "Potential_energy"),
    ("time-unit scale", "1",
     "The factor a in a change of time unit t' = a t. The Hamiltonian is not invariant under it; it changes like the "
     "time component of a covector.", "Units_of_measurement"),
    ("kinetic Hessian", "M",
     "The second derivative of the Lagrangian with respect to the velocity, d2L/dv2. When it vanishes the "
     "Euler-Lagrange equation no longer determines the acceleration.", "Hessian_matrix"),
    ("generalised force", "M L T^-2", "The derivative of the Lagrangian with respect to the coordinate, dL/dq.",
     "Generalized_forces"),
    ("velocity coupling", "M T^-1", "The mixed derivative of the Lagrangian, d2L/dq dv.", "Lagrangian_mechanics"),
    ("amount of material", "1",
     "The squared modulus of a state of an irreducible material in Carcassi's derivation: the area over which the labels "
     "of its fragment configurations are spread. It is 1 for a quantum particle.", "Wave_function"),
    ("correlation angle", "1",
     "The difference of the phases of two states, which the derivation reads as the angle whose cosine is the "
     "correlation of their fragment labels.", "Phase_factor"),
]

# (name, field, latex, source, wikipedia slug, blurb)
EQUATIONS = [
    ("Density under change of variables", "Information theory", r"\rho_x = \rho_y J",
     REPO + "2017HamiltonianInformation/tiny_hamiltonianInformation.tex, equation (info:density_transformation)",
     "Probability_density_function",
     "A density changes with the coordinates: the density in x is the density in y times the Jacobian of y with "
     "respect to x. A distribution is a number attached to a point only if the Jacobian is 1."),
    ("Entropy under change of variables", "Information theory", r"I_x = I_y - \ln J",
     REPO + "2017HamiltonianInformation/tiny_hamiltonianInformation.tex, equation (info:entropy_transformation), "
            "for a Jacobian that is constant",
     "Entropy_(information_theory)",
     "Information entropy of a continuous density is not absolute. For a constant Jacobian the entropy in x is the "
     "entropy in y minus the logarithm of J; in general the correction is the y-average of ln J."),
    ("Madelung velocity", "Quantum mechanics", r"u = \frac{\hbar k}{m}",
     REPO + "2018FluidDynamicsQuantumNotes/tiny_notes.tex (u = hbar grad theta / m, for theta = k x)",
     "Quantum_potential",
     "Writing the wavefunction as r exp(i theta), the gradient of the phase over the mass is a velocity. Here the "
     "phase is a plane wave of wave number k."),
    ("Madelung circulation", "Quantum mechanics", r"m u L = 2 \pi n \hbar",
     REPO + "2018FluidDynamicsQuantumNotes/tiny_notes.tex (the circulation of m u is 2 pi n hbar)",
     "Quantum_potential",
     "A single-valued wavefunction on a loop of length L has a phase that winds an integer number of times, so the "
     "circulation of the Madelung velocity is quantised."),
    ("Madelung energy", "Quantum mechanics", r"E = Q + \frac{1}{2} m u^{2} + V",
     REPO + "2018FluidDynamicsQuantumNotes/tiny_notes.tex (the real part of the Schroedinger equation)",
     "Quantum_potential",
     "The real part of the Schroedinger equation in polar form: the energy E = -hbar d theta / dt is a quantum "
     "potential, the kinetic energy of the flow velocity, and the potential."),
    ("Galilean shift of the Hamiltonian", "Classical mechanics", r"H = H_b - w p",
     REPO + "Notes/tiny_GalileanLorentzTransformationInPhaseSpace.tex, standard phase space",
     "Galilean_transformation",
     "Under a Galilean boost of speed w, with the momentum transformed as a covector, the Hamiltonian cannot be "
     "invariant: the old one is the boosted one minus w p."),
    ("Time-unit change of the Hamiltonian", "Classical mechanics", r"H_s = \frac{H}{a}",
     REPO + "Notes/tiny_GalileanLorentzTransformationInPhaseSpace.tex, standard phase space",
     "Units_of_measurement",
     "Changing the unit of time by a factor a is canonical in the sense that dq and dp are untouched, but the "
     "Hamiltonian changes by 1/a, as the time component of a covector does."),
    ("Unit spin vector", "Quantum mechanics", r"s_x^{2} + s_y^{2} + s_z^{2} = 1",
     REPO + "2015FieldTheory/tiny_fieldTheory.tex, non relativistic spin 1/2",
     "Bloch_sphere",
     "The classical spin-1/2 state space is the sphere with coordinates (theta, s_z); the components of the unit "
     "vector satisfy the constraint, and their Poisson brackets close as the so(3) algebra."),
    ("Lagrangian acceleration", "Classical mechanics", r"K a = G - B v",
     REPO + "Notes/tiny_UnderstandingLagrangian.tex, one degree of freedom",
     "Euler%E2%80%93Lagrange_equation",
     "The Euler-Lagrange equation for one degree of freedom, written as an equation in the acceleration a: K is "
     "d2L/dv2, G is dL/dq and B is d2L/dq dv. It determines a only when K does not vanish."),
    ("Interference of amounts", "Quantum mechanics", r"N = N_1 + N_2 + 2 \sqrt{N_1 N_2} \cos\theta",
     REPO + "2015CompleteDerivation/tiny_completeDerivation.tex, equation (cd:eqn:correlation_state)",
     "Wave_interference",
     "The squared modulus of a sum of two states with the same wave function: the amounts add, with a term in the "
     "cosine of the difference of their phases. It has the form of the law for the variance of a sum of two random "
     "variables, with the cosine in the place of the correlation coefficient."),
    ("Energy-momentum relation", "Relativity", r"E^{2} = p^{2} c^{2} + m^{2} c^{4}",
     REPO + "2015CompleteDerivation/tiny_completeDerivation.tex, the free invariant Hamiltonian (Klein-Gordon) on a plane wave",
     "Energy%E2%80%93momentum_relation",
     "The constraint that the invariant Hamiltonian of a free particle vanishes, read on a plane wave of energy E and "
     "momentum p. It is the statement that the four-velocity has the norm of the speed of light."),
]

READINGS = {
    "Density under change of variables": {"rho_x": "coordinate density", "rho_y": "coordinate density",
                                          "J": "jacobian determinant"},
    "Entropy under change of variables": {"I_x": "information entropy", "I_y": "information entropy",
                                          "J": "jacobian determinant"},
    "Madelung velocity": {"u": "speed", "hbar": "reduced planck constant", "k": "wave number", "m": "mass"},
    "Madelung circulation": {"m": "mass", "u": "speed", "L": "length", "pi": "pi", "n": "winding number",
                             "hbar": "reduced planck constant"},
    "Madelung energy": {"E": "energy", "Q": "quantum potential", "m": "mass", "u": "speed",
                        "V": "potential energy"},
    "Galilean shift of the Hamiltonian": {"H": "energy", "H_b": "energy", "w": "speed", "p": "momentum"},
    "Time-unit change of the Hamiltonian": {"H_s": "energy", "H": "energy", "a": "time-unit scale"},
    "Unit spin vector": {"s_x": "spin variable", "s_y": "spin variable", "s_z": "spin variable"},
    "Lagrangian acceleration": {"K": "kinetic Hessian", "a": "acceleration", "G": "generalised force",
                                "B": "velocity coupling", "v": "speed"},
    "Interference of amounts": {"N": "amount of material", "N_1": "amount of material", "N_2": "amount of material",
                                "theta": "correlation angle"},
    "Energy-momentum relation": {"E": "energy", "p": "momentum", "c": "speed of light", "m": "mass"},
}

LINKS = [
    ("Density under change of variables", "DEFINES", "Entropy under change of variables",
     "the density equation fixes the Jacobian that the entropy shift then uses"),
    ("Madelung velocity", "DEFINES", "Madelung circulation", "the velocity whose circulation is quantised"),
    ("Madelung energy", "FIELD", "Schrodinger equation (time-dependent)",
     "the real part of the Schroedinger equation, in polar form"),
    ("Madelung velocity", "FIELD", "Continuity equation",
     "the imaginary part of the Schroedinger equation is the continuity equation for rho = r^2 and the flow u"),
    ("Lagrangian acceleration", "SPECIALISES", "Euler-Lagrange equation",
     "one degree of freedom, expanded with the chain rule"),
    ("Galilean shift of the Hamiltonian", "FIELD", "Time-unit change of the Hamiltonian",
     "two changes of coordinates under which the Hamiltonian is not invariant"),
    ("Energy-momentum relation", "FIELD", "Klein-Gordon equation",
     "the Klein-Gordon equation on a plane wave is the energy-momentum relation"),
    ("Mass-energy equivalence", "SPECIALISES", "Energy-momentum relation", "at zero momentum the energy is m c^2"),
    ("Interference of amounts", "FIELD", "Schrodinger equation (time-dependent)",
     "the linearity of the equation is what lets amounts interfere"),
    ("Entropy under change of variables", "FIELD", "Shannon entropy",
     "the entropy of a density over a continuous variable and of a discrete distribution"),
]

# the manuscripts and notes themselves, as references (kind "article" in the bibliography)
REFERENCES = {
    "carcassi-derivation": dict(
        tag="GCD", entry=ENTRY, authors="G. Carcassi, C. A. Aidala, D. J. Baker and L. Bieri",
        title="From Physical Assumptions to Classical and Quantum Hamiltonian and Lagrangian Particle Mechanics",
        year=2018, url="https://github.com/brentharts/physics/tree/master/2015CompleteDerivation",
        note="Chapter 1 of the physics repository's book; first written in 2015, last revised 25 April 2018.",
        status="Manuscript as kept in the repository."),
    "carcassi-information": dict(
        tag="GCI", entry=ENTRY, authors="G. Carcassi and C. A. Aidala",
        title="Hamiltonian Mechanics Is Conservation of Information",
        year=2017, url="https://github.com/brentharts/physics/tree/master/2017HamiltonianInformation",
        note="Work in progress, 14 November 2017.", status="Manuscript as kept in the repository."),
    "carcassi-lagrangian": dict(
        tag="GCL", entry=ENTRY, authors="G. Carcassi",
        title="Notes on Understanding the Lagrangian",
        year=2017, url="https://github.com/brentharts/physics/blob/master/Notes/UnderstandingLagrangian.tex",
        note="Notes, 16 February 2017.", status="Notes as kept in the repository."),
    "carcassi-boosts": dict(
        tag="GCB", entry=ENTRY, authors="G. Carcassi",
        title="Notes on Galilean and Lorentz Transformations in Phase Space",
        year=2017, url="https://github.com/brentharts/physics/blob/master/Notes/GalileanLorentzTransformationInPhaseSpace.tex",
        note="Notes, 18 March 2017; the extended-phase-space part is marked TODO in the source.",
        status="Notes as kept in the repository."),
    "carcassi-field": dict(
        tag="GCF", entry=ENTRY, authors="G. Carcassi",
        title="Notes on Field Theory",
        year=2020, url="https://github.com/brentharts/physics/tree/master/2015FieldTheory",
        note="Notes, last revised 4 August 2020.", status="Notes as kept in the repository."),
    "carcassi-fluid": dict(
        tag="GCQ", entry=ENTRY, authors="G. Carcassi",
        title="Fluid Dynamics Quantum Notes",
        year=2018, url="https://github.com/brentharts/physics/tree/master/2018FluidDynamicsQuantumNotes",
        note="Notes, 12 December 2018.", status="Notes as kept in the repository."),
    "carcassi-card": dict(
        tag="GCC", entry=ENTRY, authors="G. Carcassi",
        title="Complex inner product (reference card)",
        year=2015, url="https://github.com/brentharts/physics/blob/master/ReferenceCards/ComplexInnerProduct.tex",
        note="Reference card, copyright 2015.", status="Card as kept in the repository."),
    "carcassi-reverse-physics": dict(
        tag="GCR", entry=ENTRY, authors="G. Carcassi and C. A. Aidala",
        title="Reverse Physics: From Laws to Physical Assumptions",
        year=2021, url="https://arxiv.org/abs/2111.09107", doi="10.1007/s10701-022-00555-z",
        note="Foundations of Physics; arXiv:2111.09107.", status="Published."),
}

# works cited in the tiny edition of the derivation that the graph ties to (see models/carcassi_bridges.py)
REFERENCES.update({
    "kiefer-time": dict(
        tag="KCT", entry=ENTRY, authors="C. Kiefer, L. Chataignier and M. Tyagi",
        title="Time and its arrow from quantum geometrodynamics?",
        year=2024, url="https://arxiv.org/abs/2407.01727", doi="10.1088/1742-6596/2883/1/012008",
        note="arXiv:2407.01727. Classical time and an arrow from the Wheeler-DeWitt equation, with the arrow as growing "
             "entanglement and a boundary condition of zero initial entanglement; presented as tentative.",
        status="Cited in the tiny edition of the derivation; no equation of the graph."),
    "eroshenko-warp": dict(
        tag="Ero", entry=ENTRY, authors="Yu. N. Eroshenko",
        title="Escape from a black hole with spherical warp drive",
        year=2022, url="https://arxiv.org/abs/2210.17468", doi="10.1142/S0217751X23500161",
        note="arXiv:2210.17468. A warp-drive layer crossing the horizon outwards; requires matter violating the energy "
             "conditions; the escape of information is called highly hypothetical.",
        status="Cited in the tiny edition of the derivation, as a proposal about information."),
    "banks-observers": dict(
        tag="Ban", entry=ENTRY, authors="T. Banks",
        title="Physics, Philosophy, Observers and Multiverses",
        year=2024, url="https://arxiv.org/abs/2411.05893",
        note="arXiv:2411.05893. A finite detector accesses exponentially fewer states than the region it probes, so some "
             "quantum-gravity models are untestable.",
        status="Cited in the tiny edition of the derivation."),
})

# the Hartshorn-Romanov works tied to the graph in Appendix C of the concise paper (see models/gauging_monotile.py)
REFERENCES.update({
    "hr-gauging-monotile": dict(
        tag="HRG", entry="spectre-chair44", authors="B. Hartshorn and T. Romanov",
        title="Gauging the Monotile: Cone-Point Registers, a Gauss Law, and Boundary Bounds on Entanglement",
        year=2026, url="https://ai.vixra.org/abs/2611.0076",
        note="viXra:2611.0076, version of 2 December 2026 (the PDF read here); the listing of the fork gives the title "
             "'Gauging the Monotile: Cone-Point Registers, Skein Levels, Phason Ribbons, Chirality, and Area Bounds'. "
             "Every result carries a label (Exact, Numeric, Negative, Definition, Argument); the paper says it does not derive the Einstein equations.",
        status="Not peer reviewed; read from the PDF, the abstract page could not be fetched."),
    "spectre-monotile-py": dict(
        tag="SMP", entry="spectre-chair44", authors="B. Hartshorn and T. Romanov (spectre-monotile-py repository)",
        title="The Spectre monotile: code, notes and toy models behind 'Gauging the Monotile'",
        year=2026, url="https://github.com/brentharts/spectre-monotile-py",
        note="Repository (a fork of J. Piotraschke's spectre-monotile-py) with the tile geometry, the Spectre-Hat flow, the "
             "registers and their gauging, and ledgers of what is proved, checked and open (MATH_GAPS.md).",
        status="Code and notes; not peer reviewed."),
    "smith-hat": dict(
        tag="SMKG1", entry="spectre-chair44", authors="D. Smith, J. S. Myers, C. S. Kaplan and C. Goodman-Strauss",
        title="An aperiodic monotile",
        year=2024, url="https://arxiv.org/abs/2303.10798",
        note="Combinatorial Theory 4 (1), 2024; arXiv:2303.10798. The hat.", status="Published."),
    "smith-spectre": dict(
        tag="SMKG2", entry="spectre-chair44", authors="D. Smith, J. S. Myers, C. S. Kaplan and C. Goodman-Strauss",
        title="A chiral aperiodic monotile",
        year=2024, url="https://arxiv.org/abs/2305.17743",
        note="Combinatorial Theory 4 (2), 2024; arXiv:2305.17743. The Spectre.", status="Published."),
    "seifnashri-shao": dict(
        tag="SS", entry="spectre-chair44", authors="S. Seifnashri and S.-H. Shao",
        title="Non-invertible quantum cellular automata I: Microscopic definition of non-invertible symmetries",
        year=2026, url="https://arxiv.org/abs/2611.22928",
        note="arXiv:2611.22928. Cited in the tiny edition and by the gauging note of the companion repository.",
        status="arXiv preprint; cited as described in those sources."),
    "hartshorn-hopf-trees": dict(
        tag="HHT", entry="spectre-chair44", authors="B. Hartshorn",
        title="From Horned Spheres to Hopf Trees: Linking Graphs, Mobius Invariants, and Coxeter Reflection Families",
        year=2026, url="https://ai.vixra.org/abs/2611.0040",
        note="viXra:2611.0040. Cited by title only: the page could not be read, and nothing of its content is used.",
        status="Not peer reviewed; not read."),
    "hartshorn-bit-threads": dict(
        tag="HBT", entry="spectre-chair44", authors="B. Hartshorn",
        title="Holographic Bit Threads on Aperiodic Joints: A Geometric Origin for the Area Law",
        year=2025, url="https://doi.org/10.20944/preprints202601.1726.v1", doi="10.20944/preprints202601.1726.v1",
        note="Preprints.org, preprints202601.1726.v1. A speculative framework in which the area law is proposed to follow from "
             "bit threads on the joints of an aperiodic tiling; its claims are not separated from its hypotheses.",
        status="Not peer reviewed; abstract page read, not checked."),
})

# philosophy of physics: works tied to the book in Section 1 of the combined book (book/micro_philosophy.tex).
# Each was read as an abstract only; the notes say what the abstract says.
REFERENCES.update({
    "adlam-retrocausality": dict(
        tag="Ad1", entry=ENTRY, authors="E. Adlam", title="Two Roads to Retrocausality",
        year=2022, url="https://arxiv.org/abs/2201.12934",
        note="arXiv:2201.12934. Argues that an 'all-at-once' conception of retrocausality, with probabilities assigned to "
             "whole histories, is more coherent than a dynamical one, and that accepting nonlocality without a preferred "
             "frame leads to it.", status="arXiv preprint; text read through an automated summary of its first 100000 of 112450 "
        "characters (the end, with the discussion of Kent's model, was not seen)."),
    "adlam-collapse": dict(
        tag="Ad2", entry=ENTRY, authors="E. Adlam",
        title="Why does the wavefunction 'collapse' in relational approaches to quantum mechanics?",
        year=2026, url="https://arxiv.org/abs/2604.12094",
        note="arXiv:2604.12094. Quantum events as a discontinuity of description when a system interacts with the "
             "reference system relative to which it is described, since a reference system is not described relative to "
             "itself; quantum mechanics then does not describe all physical facts.",
        status="arXiv preprint; text of v2 read through an automated summary."),
    "adlam-relationality": dict(
        tag="Ad3", entry=ENTRY, authors="E. Adlam", title="What kind of relationality does quantum mechanics exhibit?",
        year=2026, url="https://link.springer.com/article/10.1007/s13194-025-00709-6", doi="10.1007/s13194-025-00709-6",
        note="European Journal for Philosophy of Science 16, 8. Develops the relational quantum mechanics of Adlam and "
             "Rovelli (2023), in which the quantum relations are part of the theory and dynamical.",
        status="Published; text read through an automated summary of its first 100000 of 135320 characters (the discussion of "
        "extended Wigner's-friend theorems and the conclusion were not seen)."),
    "adlam-indiscernibility": dict(
        tag="Ad4", entry=ENTRY, authors="E. Adlam", title="Quantum Indiscernibility and Perspectivalism",
        year=2026, url="https://digitalcommons.chapman.edu/scs_articles/1180/", doi="10.53941/hihep.2026.100004",
        note="Highlights in High-Energy Physics 2 (1), 4. An internal physical perspective can discern entities that "
             "external reference frames cannot, a reading of weak discernibility under which the identity of "
             "indiscernibles can probably be kept.", status="Published; abstract read."),
    "kastner-time": dict(
        tag="Ka1", entry=ENTRY, authors="R. E. Kastner", title="Physical Time as Human Time",
        year=2023, url="https://arxiv.org/abs/2307.07668",
        note="arXiv:2307.07668. Rejects the 'two times problem': physical theory can support temporal dynamism if "
             "spacetime supervenes on quantum processes.", status="arXiv preprint; abstract read."),
    "kastner-photons": dict(
        tag="Ka2", entry=ENTRY, authors="R. E. Kastner",
        title="Where Photons Have Been: Nowhere Without All Components of Their Wavefunctions",
        year=2025, url="https://arxiv.org/abs/2507.06362",
        note="arXiv:2507.06362. On the nested-interferometer experiment of Danan et al.: an account using only the "
             "first-order component of the wavefunction does not match the data; the transactional interpretation is "
             "argued to account for it.", status="arXiv preprint; abstract read."),
    "kastner-demon": dict(
        tag="Ka3", entry=ENTRY, authors="R. E. Kastner",
        title="Maxwell's Demon Is Foiled by the Entropy Cost of Measurement, Not Erasure",
        year=2025, url="https://arxiv.org/abs/2503.18186", doi="10.3390/foundations5020016",
        note="arXiv:2503.18186. Argues that the entropy cost that protects the second law is that of measurement, and that "
             "localising a molecule in a Szilard engine costs the quantity associated with Landauer's principle.",
        status="Published (DOI as listed on arXiv); abstract read."),
    "schlatter-kastner": dict(
        tag="SK", entry=ENTRY, authors="A. Schlatter and R. E. Kastner", title="A Model of Entropy Production",
        year=2024, url="https://arxiv.org/abs/2412.20554", doi="10.1038/s41598-024-81671-w",
        note="arXiv:2412.20554. In the transactional interpretation the absorption of a photon localises the absorber and "
             "lowers its information entropy, which must be balanced by entropy production; a model of that production.",
        status="Published (DOI as listed on arXiv); abstract read."),
    "palmer-raqm": dict(
        tag="Pa", entry=ENTRY, authors="T. Palmer",
        title="Solving the Mysteries of Quantum Mechanics: Why Nature Abhors a Continuum",
        year=2026, url="https://arxiv.org/abs/2602.16382",
        note="arXiv:2602.16382 (v1, 18 February 2026; listed as under review at Proc. R. Soc. A). Proposes Rational Quantum Mechanics: "
             "a discretised Hilbert space in which squared amplitudes and phases are rational with a common denominator L, with "
             "Niven's theorem on rational cosines as the source of complementarity, and a failure of measurement independence "
             "for exact settings in place of nonlocality.",
        status="arXiv preprint, not peer reviewed; read through an automated summary of the full text, in which several equations were garbled. "
               "Its companion papers were not read."),
    "kastner-ti-overview": dict(
        tag="Ka5", entry=ENTRY, authors="R. E. Kastner",
        title="The Transactional Interpretation and its Evolution into the 21st Century: An Overview",
        year=2016, url="https://arxiv.org/abs/1608.00660",
        note="arXiv:1608.00660. Describes the transactional interpretation: the quantum state as an offer wave, the "
             "adjoint response of an absorber as a confirmation wave, after the half-retarded, half-advanced emitter field of "
             "Wheeler and Feynman.", status="arXiv preprint; read as the preprint, not checked against a published version."),
    "kasner-1921": dict(
        tag="Ks", entry=ENTRY, authors="E. Kasner", title="Geometrical theorems on Einstein's cosmological equations",
        year=1921, url="https://doi.org/10.1007/s10714-007-0574-4",
        note="American Journal of Mathematics 43, 217-221 (1921); republished in General Relativity and Gravitation 40, 865 (2008) "
             "(the DOI is that of the republication). The first derivation of the vacuum solutions with power-law exponents, whose "
             "exponents are the Kasner exponents.", status="Published; cited from the bibliographic record of the republication."),
    "kastner-symmetrization": dict(
        tag="Ka4", entry=ENTRY, authors="R. E. Kastner", title="The Physics Behind Symmetrization",
        year=2026, url="https://arxiv.org/abs/2606.22298",
        note="arXiv:2606.22298. Disputes that states of same-type particles must be symmetrised because labels are "
             "redundant: in electron scattering two distinct channels correspond to permuting the labels.",
        status="arXiv preprint; abstract read."),
})

# P. A. Zizzi's quantum register on de Sitter horizons (models/zizzi_qubits.py) and the works the no-cloning
# statements of models/carcassi_zizzi.py rest on. The two Zizzi papers were read in full (arXiv PDFs); the others are
# standard results cited from their bibliographic records.
REFERENCES.update({
    "zizzi-holography": dict(
        tag="ZH", entry=ENTRY, authors="P. A. Zizzi",
        title="Holography, Quantum Geometry, and Quantum Information Theory",
        year=1999, url="https://arxiv.org/abs/gr-qc/9907063", doi="10.3390/e2010039",
        note="arXiv:gr-qc/9907063v3; Entropy 2 (1), 39-69 (2000). An N-qubit state is a surface punctured in N points by "
             "spin-1/2 edges; the n-th de Sitter horizon, at time (n+1) Planck times, carries (n+1)^2 qubits; decoherence "
             "of the superposed history is placed at n about 10^9. The paper says its results do not establish that "
             "causality is recovered at the Planck scale.",
        status="Published; the PDF was read. Its arithmetic is checked in models/zizzi_qubits.py, its physics is not."),
    "zizzi-consciousness": dict(
        tag="ZC", entry=ENTRY, authors="P. A. Zizzi",
        title="Emergent Consciousness: From the Early Universe to Our Mind",
        year=2000, url="https://arxiv.org/abs/gr-qc/0007006",
        note="arXiv:gr-qc/0007006v1. Reads the end of inflation as an objective reduction in Penrose's sense, at the step "
             "n = 10^9 of the register of [ZH], and compares the number with the 10^9 tubulins of the Hameroff-Penrose "
             "model; argues that a quantum register cannot reproduce itself (no cloning) and that the classical automaton "
             "left by its collapse can.",
        status="arXiv preprint; the PDF was read. Only its arithmetic and the elementary statements about copying are "
               "checked; the claims about consciousness are not statements the graph can hold."),
    "wootters-zurek-cloning": dict(
        tag="WZ", entry=ENTRY, authors="W. K. Wootters and W. H. Zurek",
        title="A single quantum cannot be cloned",
        year=1982, url="https://doi.org/10.1038/299802a0", doi="10.1038/299802a0",
        note="Nature 299, 802-803 (1982). No linear map copies every state of a system; a map that copies two "
             "orthogonal states sends their superpositions to entangled states.",
        status="Published; cited from the bibliographic record, the two-level case is recomputed in models/carcassi_zizzi.py."),
    "daffertshofer-classical-cloning": dict(
        tag="DPP", entry=ENTRY, authors="A. Daffertshofer, A. R. Plastino and A. Plastino",
        title="Classical No-Cloning Theorem",
        year=2002, url="https://doi.org/10.1103/PhysRevLett.88.210601", doi="10.1103/PhysRevLett.88.210601",
        note="Physical Review Letters 88, 210601 (2002). Liouville evolution cannot copy an arbitrary probability "
             "distribution over phase space, although it can copy a point.",
        status="Published; cited from the bibliographic record, a finite case is computed in models/carcassi_zizzi.py."),
    "barnum-broadcasting": dict(
        tag="BCF", entry=ENTRY, authors="H. Barnum, C. M. Caves, C. A. Fuchs, R. Jozsa and B. Schumacher",
        title="Noncommuting Mixed States Cannot Be Broadcast",
        year=1996, url="https://doi.org/10.1103/PhysRevLett.76.2818", doi="10.1103/PhysRevLett.76.2818",
        note="Physical Review Letters 76, 2818 (1996). A set of states can be broadcast, each copy having the original as "
             "its marginal, exactly when the states commute.",
        status="Published; cited from the bibliographic record, the diagonal case is computed in models/carcassi_zizzi.py."),
    "penrose-reduction": dict(
        tag="Pen", entry=ENTRY, authors="R. Penrose",
        title="On gravity's role in quantum state reduction",
        year=1996, url="https://doi.org/10.1007/BF02105068", doi="10.1007/BF02105068",
        note="General Relativity and Gravitation 28, 581-600 (1996). A superposition of two mass distributions is taken to "
             "decay in a time hbar / E_G, with E_G the gravitational self-energy of their difference.",
        status="Published; cited from the bibliographic record. Only the relation T = hbar / E is used."),
})

# the taxonomy of Adlam, Hance, Hossenfelder and Palmer and three papers of Adlam on relational observables and on
# Wigner's friend (models/adlam_taxonomy.py, models/adlam_relational.py), with the standard results those models
# compute. [AHHP] was read in full from the arXiv PDF; the three Adlam papers were read from the publisher's pages
# through automated summaries that did not reach the end of each text.
REFERENCES.update({
    "ahhp-taxonomy": dict(
        tag="AHHP", entry=ENTRY, authors="E. Adlam, J. R. Hance, S. Hossenfelder and T. N. Palmer",
        title="Taxonomy for Physics Beyond Quantum Mechanics",
        year=2024, url="https://arxiv.org/abs/2309.12293", doi="10.1098/rspa.2023.0779",
        note="Proceedings of the Royal Society A 480, 20230779 (2024); arXiv:2309.12293v2. Terminology for models that "
             "modify or complete quantum mechanics: calculational, mathematical, physical and empirical models, continuity "
             "of action, temporal determinism and time-reversibility, future input dependence and requirement, statistical "
             "independence, superdeterminism and the kinds of retrocausality. It has one displayed equation and proves "
             "nothing about any model, as it says.",
        status="Published; the arXiv PDF was read in full. The models compute examples of its definitions."),
    "adlam-observing-relational": dict(
        tag="Ad5", entry=ENTRY, authors="E. Adlam", title="How Do We Observe Relational Observables?",
        year=2025, url="https://doi.org/10.1007/s10838-024-09703-7", doi="10.1007/s10838-024-09703-7",
        note="Journal for General Philosophy of Science 57 (2), 285-309 (online 2025). Asks how relational observables of "
             "diffeomorphism-invariant theories connect to experience; argues for an agential schematisation of the observer "
             "and that quantum reference frames as usually formulated do not suffice for it. No equations.",
        status="Published; read on the publisher's page up to the start of its section 6."),
    "adlam-black-holes-friend": dict(
        tag="Ad6", entry=ENTRY, authors="E. Adlam", title="What do black holes teach us about Wigner's Friend?",
        year=2026, url="https://doi.org/10.1007/s13194-026-00744-x", doi="10.1007/s13194-026-00744-x",
        note="European Journal for Philosophy of Science 16, 38 (2026). Takes the analogy of Hausmann and Renner between "
             "black-hole and Wigner's-friend paradoxes and asks what it implies: first-person and third-person "
             "universality, effective and inherent relationality, the final-state proposal as a retrocausal option. Its "
             "conclusions rest on unitarity, a global horizon and effective field theory outside the stretched horizon.",
        status="Published; read on the publisher's page through automated summaries, with a gap in section 4."),
    "adlam-quiddities": dict(
        tag="Ad7", entry=ENTRY, authors="E. Adlam", title="Relational observables, quiddities, and structural realism",
        year=2025, url="https://doi.org/10.1007/s11229-025-05190-5", doi="10.1007/s11229-025-05190-5",
        note="Synthese 206, 104 (2025). Reads the partial and complete observables formalism and quantum reference frames "
             "as modal ontic structural realism; non-modal features appear relative to an internal view. Calls both "
             "formalisms research programmes with open problems.",
        status="Published; read on the publisher's page up to its section 5."),
    "hausmann-renner-firewall": dict(
        tag="HaR", entry=ENTRY, authors="L. Hausmann and R. Renner", title="The firewall paradox is Wigner's friend paradox",
        year=2025, url="https://arxiv.org/abs/2504.03835",
        note="arXiv:2504.03835. The paper analysed in [Ad6].", status="arXiv preprint; not read, cited as in [Ad6]."),
    "frauchiger-renner": dict(
        tag="FR", entry=ENTRY, authors="D. Frauchiger and R. Renner", title="Quantum theory cannot consistently describe the use of itself",
        year=2018, url="https://doi.org/10.1038/s41467-018-05739-8", doi="10.1038/s41467-018-05739-8",
        note="Nature Communications 9, 3711 (2018). Four agents, a state with three vanishing amplitudes, and an outcome of "
             "probability 1/12 that a chain of certain inferences excludes.",
        status="Published; cited from the bibliographic record, its state is recomputed in models/adlam_relational.py."),
    "page-entropy": dict(
        tag="Pag", entry=ENTRY, authors="D. N. Page", title="Average entropy of a subsystem",
        year=1993, url="https://doi.org/10.1103/PhysRevLett.71.1291", doi="10.1103/PhysRevLett.71.1291",
        note="Physical Review Letters 71, 1291 (1993). The mean entropy of a subsystem of dimension m <= n of a random pure "
             "state: the sum of 1/k from n+1 to mn, minus (m-1)/(2n).",
        status="Published; cited from the bibliographic record, the smallest case is integrated in models/adlam_relational.py."),
    "horowitz-maldacena": dict(
        tag="HM", entry=ENTRY, authors="G. T. Horowitz and J. Maldacena", title="The black hole final state",
        year=2004, url="https://doi.org/10.1088/1126-6708/2004/02/008", doi="10.1088/1126-6708/2004/02/008",
        note="Journal of High Energy Physics 2004 (02), 008. A boundary condition at the singularity that projects infalling "
             "matter and interior radiation on a maximally entangled state, so that the state leaves in the outside radiation.",
        status="Published; cited as in [Ad6], the two-level case is computed in models/adlam_relational.py."),
    "hamette-galley-frames": dict(
        tag="dHG", entry=ENTRY, authors="A.-C. de la Hamette and T. D. Galley", title="Quantum reference frames for general symmetry groups",
        year=2020, url="https://doi.org/10.22331/q-2020-11-30-367", doi="10.22331/q-2020-11-30-367",
        note="Quantum 4, 367 (2020). The state relative to a frame is the one for which the frame sits at the identity of "
             "the group; changes of frame are unitary.",
        status="Published; cited from the bibliographic record, the cyclic groups of order 2 and 3 are computed in models/adlam_relational.py."),
    "page-wootters": dict(
        tag="PW", entry=ENTRY, authors="D. N. Page and W. K. Wootters", title="Evolution without evolution: Dynamics described by stationary observables",
        year=1983, url="https://doi.org/10.1103/PhysRevD.27.2885", doi="10.1103/PhysRevD.27.2885",
        note="Physical Review D 27, 2885 (1983). A stationary state of clock and system whose conditional states, given the "
             "clock reading, follow the Schrodinger equation.",
        status="Published; cited from the bibliographic record, a four-tick clock is computed in models/adlam_relational.py."),
    "rovelli-partial-observables": dict(
        tag="RoP", entry=ENTRY, authors="C. Rovelli", title="Partial observables",
        year=2002, url="https://doi.org/10.1103/PhysRevD.65.124013", doi="10.1103/PhysRevD.65.124013",
        note="Physical Review D 65, 124013 (2002). A partial observable can be measured and not predicted; a complete "
             "observable, the value of one when another takes a given value, commutes with the constraints.",
        status="Published; cited from the bibliographic record."),
    "chsh": dict(
        tag="CHSH", entry=ENTRY, authors="J. F. Clauser, M. A. Horne, A. Shimony and R. A. Holt",
        title="Proposed experiment to test local hidden-variable theories",
        year=1969, url="https://doi.org/10.1103/PhysRevLett.23.880", doi="10.1103/PhysRevLett.23.880",
        note="Physical Review Letters 23, 880 (1969). The combination of four correlations bounded by 2 for local models "
             "with settings independent of the hidden variables.",
        status="Published; cited from the bibliographic record."),
})

REPOSITORY = {
    "authors": "Gabriele Carcassi and co-authors, collected by brentharts", "tag": "physics",
    "title": "physics: the papers and notes of Gabriele Carcassi",
    "year": 2026, "repo": "brentharts/physics", "url": "https://github.com/brentharts/physics",
    "note": "The repository whose unified book this knowledge base extends. Chapters and notes are cited individually.",
}
