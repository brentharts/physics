"""The Chair44 hierarchy rebuilt from its eight child poses: patch, boundary, contacts, slices, projection, orientation sum.

Source of the data: the eight children of the chair (frame and offset), from I. Tsiokos, six-birds-tiles (CC BY 4.0,
arXiv:2609.19214), as listed in chair44_core.py of github.com/brentharts/spectre-monotile-py. Only those eight poses are
taken; the geometry is re-implemented here. The questions are those of chair44_slice.py of that repository.

Conventions (needed to use the data): a frame is (perm, signs) with (g x)_i = signs[i] x[perm[i]]; a pose is (frame, t);
the chair is the 2 x 2 x 2 cube minus the corner cell (1, 1, 1); children refine as (G, t) -> (G H, 2 t + G u).

Checked, by enumeration at depths 1 to 4 (8, 64, 512 and 4096 chairs):
  * the 8^n chairs do not overlap and fill the chair scaled by 2^n: 7 * 8^n cells, the cube of side 2^(n+1) minus a corner cube;
  * the boundary has 24 * 4^n unit faces and the pairs of chairs sharing a face number (29/8) 8^n - 3 * 4^n - 1, the two
    formulae of the knowledge base (SPECTRE_CHAIR44.md), which were quoted there and are recomputed here;
  * every slice z = c is tiled by 2 x 2 squares and L-trominoes, the two cross-sections of a chair, with 4 * 4^n cells
    below the notch and 3 * 4^n above; the projection along z has heights 2^(n+1) and 2^n;
  * the notch vectors (the missing corner of each chair) sum to 2^n (1, 1, 1), so the orientation structure factor at zero
    wavevector is 3 * 4^n, against 3 * 8^n for independent orientations: I(0)/N falls as 2^-n, exponent -1/3 in the volume.

The last item is the hyperuniformity of the orientation field in the sense of models/hyperuniform_counting.py: a sum over
a volume that grows like the boundary. Not checked: aperiodicity, matching rules, or diffraction away from zero wavevector.
"""
import collections
import itertools

import sympy as sp

from eqlib import Equation, check, register
from models.carcassi_bridges import holds

NAME = "chair44_slices"
ENTRY = "spectre-chair44"
SRC = "derived: recomputed from the eight child poses of Tsiokos (six-birds-tiles, CC BY 4.0) as listed in brentharts/spectre-monotile-py"
BRIDGES: dict[str, list[str]] = {}

CHAIR = [c for c in itertools.product((0, 1), repeat=3) if c != (1, 1, 1)]
CHILDREN = (
    (((0, 1, 2), (1, 1, 1)), (0, 0, 0)), (((1, 0, 2), (1, 1, -1)), (0, 0, 4)), (((0, 2, 1), (1, -1, 1)), (0, 4, 0)),
    (((2, 0, 1), (1, -1, -1)), (0, 4, 4)), (((2, 1, 0), (-1, 1, 1)), (4, 0, 0)), (((1, 2, 0), (-1, 1, -1)), (4, 0, 4)),
    (((0, 1, 2), (-1, -1, 1)), (4, 4, 0)), (((0, 1, 2), (1, 1, 1)), (1, 1, 1)),
)


def apply(f, v):
    return tuple(f[1][i] * v[f[0][i]] for i in range(3))


def compose(a, b):
    """The frame of a(b(x))."""
    return (tuple(b[0][a[0][i]] for i in range(3)), tuple(a[1][i] * b[1][a[0][i]] for i in range(3)))


def poses(depth):
    out = [(((0, 1, 2), (1, 1, 1)), (0, 0, 0))]
    for _ in range(depth):
        out = [(compose(G, H), tuple(2 * t[i] + apply(G, u)[i] for i in range(3))) for G, t in out for H, u in CHILDREN]
    return out


def cells(pose):
    f, t = pose
    return [tuple(apply(f, c)[i] + t[i] - (1 if f[1][i] < 0 else 0) for i in range(3)) for c in CHAIR]


def patch(depth):
    """{cell: index of the chair that owns it}; raises if two chairs overlap."""
    own = {}
    for i, p in enumerate(poses(depth)):
        for c in cells(p):
            assert c not in own
            own[c] = i
    return own


def notch_sum(depth):
    return tuple(sum(p[0][1][k] for p in poses(depth)) for k in range(3))


def _eq(key, title, latex, notes, cites=("tsiokos-chair44", "spectre-monotile-py")):
    return register(NAME, Equation(key=key, entry=ENTRY, title=title, source_kind="derived", source=SRC,
                                   latex_str=latex, notes=notes, cites=list(cites)))


def build_and_verify():
    data = {}
    for n in range(1, 5):
        own = patch(n)
        N = 2**n
        full = {c for c in itertools.product(range(2 * N), repeat=3) if not all(v >= N for v in c)}
        bfaces, pairs = 0, set()
        for c, i in own.items():
            for ax in range(3):
                for sd in (-1, 1):
                    d = list(c)
                    d[ax] += sd
                    j = own.get(tuple(d))
                    if j is None:
                        bfaces += 1
                    elif j != i:
                        pairs.add((min(i, j), max(i, j)))
        slices = {}
        for z in range(2 * N):
            per = collections.Counter(own[c] for c in own if c[2] == z)
            slices[z] = (sum(per.values()), collections.Counter(per.values()))
        heights = collections.Counter(collections.Counter((c[0], c[1]) for c in own).values())
        data[n] = dict(n_cells=len(own), fills=set(own) == full, bfaces=bfaces, contacts=len(pairs), slices=slices,
                       heights=heights, notch=notch_sum(n))
    n_ = sp.Symbol("n", positive=True, integer=True)

    e = _eq("c44_patch", "The Chair44 patch: volume, boundary faces and contacts, recomputed",
            r"\#\text{cells}=7\cdot8^n,\qquad B=24\cdot4^n,\qquad C=\tfrac{29}8\,8^n-3\cdot4^n-1\quad(n=1,\dots,4)",
            "The depth-n patch has 8^n chairs that fill the chair scaled by 2^n without overlap. Its boundary has 24 4^n unit faces, "
            "a surface term, and the number of pairs of chairs that share a face is a volume term minus a boundary term minus one. "
            "The knowledge base holds both formulae as quoted from the companion notes; here they are counted from the "
            "substitution at four depths. Contacts are counted as pairs of chairs, which is the reading under which the formula "
            "holds; the formula is not an integer at n = 0 and is not used there.")
    check(NAME, "depths 1-4: 8^n chairs, no overlap, 7 * 8^n cells that fill the cube of side 2^(n+1) minus a corner cube of side 2^n",
          all(data[n]["n_cells"] == 7 * 8**n and data[n]["fills"] for n in data), eq=e)
    check(NAME, "depths 1-4: the boundary has 24 * 4^n unit faces, the library's 'Chair44 boundary faces'",
          all(data[n]["bfaces"] == 24 * 4**n and holds("Chair44 boundary faces", B=data[n]["bfaces"], n=n) for n in data), eq=e)
    check(NAME, "depths 1-4: the pairs of chairs sharing a face number 16, 183, 1663, 14079, the library's 'Chair44 contact count'",
          [data[n]["contacts"] for n in data] == [16, 183, 1663, 14079]
          and all(holds("Chair44 contact count", C=data[n]["contacts"], n=n) for n in data), eq=e)
    check(NAME, "the ratio of boundary faces to cells is (24/7) 2^-n: boundary dimension 2 in a volume of dimension 3",
          sp.simplify(24 * 4**n_ / (7 * 8**n_) - sp.Rational(24, 7) * 2**(-n_)) == 0, eq=e)
    BRIDGES[e.key] = ["Chair44 boundary faces", "Chair44 contact count", "Chair44 inflation"]

    e2 = _eq("c44_slices", "Slices and the projection of the Chair44 patch",
             r"z<2^n:\ 4\cdot4^n\ \text{cells},\quad z\ge2^n:\ 3\cdot4^n\ \text{cells};\quad \text{each chair meets a slice in a }2\times2"
             r"\text{ square or an L-tromino};\quad \text{heights }2^{n+1}\ \text{and}\ 2^n",
             "A horizontal slice of the patch is a two-dimensional tiling by the two cross-sections of a chair, a square of four "
             "cells and an L of three. The slice has 4 4^n cells below the level of the notch and 3 4^n above it. The projection "
             "along z, the number of cells above each point of the plane, takes two values, 2^(n+1) outside the shadow of the notch "
             "and 2^n inside. These are the two exact two-dimensional objects that the companion repository compares with the "
             "Spectre. A slice is a count of states on a lower-dimensional section, and the count of the whole is the sum of the "
             "slices, as the measure of a product is the integral of the measures of its sections.")
    check(NAME, "depths 1-4: every chair that meets a slice does so in 4 or 3 cells, and 4 s + 3 l is the slice's cell count",
          all(set(cnt) <= {3, 4} and 4 * cnt[4] + 3 * cnt[3] == tot for n in data for tot, cnt in data[n]["slices"].values()), eq=e2)
    check(NAME, "depths 1-4: the slice has 4 * 4^n cells for z < 2^n and 3 * 4^n for z >= 2^n",
          all(data[n]["slices"][z][0] == (4 if z < 2**n else 3) * 4**n for n in data for z in range(2 ** (n + 1))), eq=e2)
    check(NAME, "depths 1-4: the slices add up to the volume 7 * 8^n", all(sum(t for t, _ in data[n]["slices"].values()) == 7 * 8**n for n in data), eq=e2)
    check(NAME, "depths 1-4: the projection has height 2^(n+1) over 3 * 4^n columns and 2^n over 4^n columns",
          all(data[n]["heights"] == {2 ** (n + 1): 3 * 4**n, 2**n: 4**n} for n in data), eq=e2)

    e3 = _eq("c44_orientation", "The notch vectors of the Chair44 patch sum like a boundary",
             r"\sum_j d_j=2^n(1,1,1)\ \Longrightarrow\ \frac{I(0)}{N}=\frac{3\cdot4^n}{8^n}=3\cdot2^{-n},\qquad "
             r"\alpha(0)=\frac{\ln(I_{n+1}/I_n)}{\ln 8}-1=-\frac13",
             "Each chair has a missing corner, in one of eight directions. Over the patch the 8^n direction vectors sum to "
             "2^n (1, 1, 1): the sum grows like the length and its square like the boundary area 4^n, where 8^n independent "
             "directions would give a squared sum of order 8^n. So the orientation field is hyperuniform at zero wavevector, "
             "with I(0)/N falling by a factor of two per level. The same counting distinction as in hyperuniform_counting: a "
             "volume law for independent parts, a boundary law for an ordered whole. The companion repository states this sum; "
             "it is recomputed here from the substitution.",
             cites=("tsiokos-chair44", "spectre-monotile-py", "carcassi-derivation"))
    check(NAME, "depths 1-4: the notch vectors sum to 2^n (1, 1, 1)", all(data[n]["notch"] == (2**n,) * 3 for n in data), eq=e3)
    check(NAME, "then I(0) = 3 * 4^n, I(0)/N = 3 * 2^-n, and ln(I_{n+1}/I_n)/ln 8 - 1 = -1/3",
          sp.simplify(sp.log(4) / sp.log(8) - 1 + sp.Rational(1, 3)) == 0 and sp.simplify(3 * 4**n_ / 8**n_ - 3 * 2**(-n_)) == 0, eq=e3)
    check(NAME, "each of the eight notch directions (+-1, +-1, +-1) occurs at depth 3",
          len({p[0][1] for p in poses(3)}) == 8, eq=e3)
