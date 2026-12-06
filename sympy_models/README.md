# sympy_models/: the knowledge base

Symbolic models, a graph of equations and quantities, and one paper built from them, merged from the
[openai_math_yang_mills](https://github.com/brentharts/openai_math_yang_mills) fork (same author, MIT-licensed tables from RosettaMath).
Each model builds its equations as sympy expressions, checks them symbolically and registers them. The checks test that
formulas are consistent with each other; they do not re-prove any paper.

    pip install -r sympy_models/requirements.txt
    python3 sympy_models/export.py          # run every model, write sympy_models/build/
    python3 sympy_models/export.py --pdf    # also build equations_document.pdf and concise_document.pdf (pdflatex)
    make kb                                 # the same, from the repository root

## What is here

| file | role |
|---|---|
| `knowledgebase.py` | the graph: equations, quantities, DENOTES "readings", repository entries, `solve_for`, `join`, `all_joins`, `families`, `collisions`, `dimension_report`, `refusals`, `selftest` |
| `eqlib.py` | the `Equation` registry (`REGISTRY`, `SOURCE_KINDS`, `latex_str`) that models register into |
| `document.py`, `kbdoc.py` | turn the registry and the graph into LaTeX (`build/`) |
| `concise.py`, `carcassi_paper.py`, `concise_document.tex` | the paper "A Generated Knowledge Base: Building on G. Carcassi" (49 pages); `carcassi_paper.py` writes the sections on Carcassi, `concise.py` the rest and the appendices |
| `kb_carcassi.py` | Carcassi's equations as graph data: quantities, eleven equations, readings, links, references |
| `explore/` | eight exploration scripts, each returns a `Result` with checks; `concise.py` runs them all |
| `models/` | 42 models. From the book (45 statements, 188 checks in six models, and 44 statements, 187 checks in nine more: see below): `carcassi.py` (the notes, 16 statements), `carcassi_bridges.py` (library readings, joins, the tilings bridge, recent references, 7), `classical_counting.py` (counting labels, the classical uncertainty relation, 5), `classical_relativistic.py` (invariant Hamiltonian, kinematics, Lorentz force, anti-states, 7), `complex_inner_product.py` (the reference card and the relabelling of fragments, 6), `irreducible_evolution.py` (projections, Schroedinger as Hamilton, the Klein-Gordon sketch, 4). The three added later: `classical_multi_dof.py` (several degrees of freedom: the volume form, symplectic Gaussians, marginal and mutual information, a canonical coupling that correlates, linear non-squeezing, 5), `irreducible_momentum.py` (the momentum operator, the Fourier transform and its normalisation, Gaussian and Hermite states, the circle, 6) and `carcassi_field.py` (the Dirac operator and its states, the null-vector spin, precession, the scalar field in three forms, the divergence of the evolution direction, 7). `gauging_monotile.py` recomputes eight statements of the Hartshorn-Romanov paper and its repository (among them the area of the tile and the vertex count of the register). `zizzi_qubits.py` (7 statements, 45 checks) checks the arithmetic of Zizzi's register on de Sitter horizons and `carcassi_zizzi.py` (7 statements, 36 checks) ties it to the library and to the counting of labels, with the copying and no-cloning statements; the second holds the `BRIDGES` because `zizzi_qubits` sorts after `knowledge`. `adlam_taxonomy.py` (5 statements, 21 checks) has worked cases for the taxonomy of Adlam, Hance, Hossenfelder and Palmer (CHSH and statistical independence, time-reversibility) and `adlam_relational.py` (7 statements, 38 checks) the mathematics under Adlam's examples of relational observables, reference frames, Wigner's friend and black holes. All four are in `concise.CARCASSI_MODELS` and have subsections in the paper (`carcassi_paper.py`: `sec:carcassi-taxonomy`, `sec:carcassi-relational`, `sec:carcassi-zizzi`), which Section 1 of the combined book points to. The rest are the ones the paper and the knowledge base need (tilings, Yang-Mills scaling, E8, gauge, Hopf). A model that exports `BRIDGES` must be listed in `knowledge.BRIDGE_MODELS` and sort before `knowledge` |
| `pictures.py` | the two figures of the paper's appendix on the Hopf material and gauge couplings (needs matplotlib) |
| `pictures_carcassi.py` | five figures for the Carcassi results (several degrees of freedom, the momentum operator, foliations, the Dirac note, boosts and the clock); each plotted number is asserted from the models before it is drawn. `python3 sympy_models/pictures_carcassi.py` writes them to `sympy_models/build/` (needs matplotlib) |
| `pictures_hr.py` | four figures for the Hartshorn and Romanov models (the tile and the levels, the hole and boundary bounds, the forest gauge, the Hessian bounds and plaquette types); each plotted number is asserted from the models before it is drawn |
| `pictures_spectre.py` | five teaching figures that tie the monotile to the rest of the graph (the bit at the 14th vertex as an area, the turning number, the Mixmaster orbit and Pell unit behind 4 + sqrt 15, the E8 shells, the orbifold S^2(2,3,6)); recomputed independently of the companion repository and asserted before drawing |
| `pictures_philosophy.py` | five figures for the philosophy chapter (end conditions and conjugate points, retarded and advanced waves, exchange of identical particles, the Kasner circle, Palmer's rational sphere and Niven's angles); asserted from `models/adlam_kastner.py` before drawing |
| `pictures_counting.py` | five figures on counting (fluctuations in windows, sharp against Gaussian window, the Chair44 slice and its boundary and orientation sums, the Spectre to Hat flow, relative descriptions) and the paper section that holds the statements of `models/hyperuniform_counting.py`, `chair44_slices.py` and `flow_spectre_hat.py` |
| `equations_document.tex` | the long document: every registered equation, by source entry |

## What was left out

The quantum-gravity (`qg_*`) and SU(2) lattice (`su2_*`) models and their paper `qgravity_document.tex` were not copied, so `export.py` no longer builds that document. Some knowledge-base entries still name those models in their source strings (for example `models/qg_einstein4.py`); the names are provenance notes, and nothing imports them.

## Paths into the OpenAI release

`knowledgebase.py` cites entries of the OpenAI math release by number, with links into `https://github.com/openai/math`. `PREPRINTS` and `CONTENTS.md` (expected next to this directory) are the release's own files; they are not part of this repository, so the code that looks for them finds nothing and the build does not depend on them. The entry numbers and links are as in the fork and were not rechecked against the release here.
