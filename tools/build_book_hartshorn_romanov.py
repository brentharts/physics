#!/usr/bin/env python3
"""Build the combined book, book/micro_book.pdf.

The book is one LaTeX document made of three kinds of source, so that each part can refer to the others:

    generated   sympy_models/build/concise_body.tex     the knowledge-base paper (run by sympy_models/export.py)
    context     book/micro_philosophy.tex               Section 1, philosophical connections
    primer      book/micro_primer.tex                   Section 2
    background  book/micro_monotile.tex and the micro_*.tex files next to Carcassi's chapters

Steps:
    1. run sympy_models/export.py, which checks every model and writes the generated body (skip with --no-models);
    2. assemble the two full appendices (sympy_models/build/micro_equations.tex) from the fragments of the equations
       document, giving each entry the number under which the body shows it; collect every citation key of the book
       and write the bibliography from the knowledge base (micro_bibliography.tex); an unknown key stops the build;
    3. check the cross-references before compiling: every \\ref in a micro file must name a label that exists, and
       every background appendix must be referred to from the generated body and refer back to it;
    4. compile book/micro_book.tex with latexmk and report undefined references, if any.

    tools/build_book_hartshorn_romanov.py              # all four steps
    tools/build_book_hartshorn_romanov.py --no-models  # reuse sympy_models/build/ as it is
    tools/build_book_hartshorn_romanov.py --check      # steps 2 and 3 only, no LaTeX
    tools/build_book_hartshorn_romanov.py --force -v
"""
import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOOK_DIR = ROOT / "book"
KB_DIR = ROOT / "sympy_models"
BUILD = KB_DIR / "build"
BOOK_TEX = "micro_book.tex"
MICRO = [
    BOOK_DIR / "micro_primer.tex",
    BOOK_DIR / "micro_philosophy.tex",
    BOOK_DIR / "micro_monotile.tex",
    ROOT / "2015CompleteDerivation" / "micro_completeDerivation.tex",
    ROOT / "2017HamiltonianInformation" / "micro_hamiltonianInformation.tex",
    ROOT / "Notes" / "micro_notes.tex",
    ROOT / "2015FieldTheory" / "micro_fieldTheory.tex",
    ROOT / "2018FluidDynamicsQuantumNotes" / "micro_notes.tex",
]
GENERATED_PREFIXES = ("sec:", "ceq:", "app:", "fig:", "eq:", "kbeq:", "kbq:", "tab:", "me:")
MICRO_PREFIXES = ("mp:", "mf:", "mm:", "mc:")

LABEL = re.compile(r"\\label\{([^}]*)\}")
REF = re.compile(r"\\(?:eq)?ref\{([^}]*)\}")
CITE = re.compile(r"\\cite\w*\{([^}]*)\}")


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.splitlines())


def scan(path: Path):
    tex = strip_comments(path.read_text(encoding="utf-8"))
    labels = LABEL.findall(tex)
    refs = REF.findall(tex)
    cites = [k.strip() for group in CITE.findall(tex) for k in group.split(",")]
    return labels, refs, cites


def run_models(verbose: bool) -> int:
    proc = subprocess.run([sys.executable, str(KB_DIR / "export.py")], cwd=KB_DIR, capture_output=True, text=True)
    if verbose or proc.returncode:
        print(proc.stdout[-4000:])
        print(proc.stderr[-4000:], file=sys.stderr)
    else:
        print("  " + proc.stdout.strip().splitlines()[-1])
    return proc.returncode


def write_bibliography(keys) -> list[str]:
    sys.path.insert(0, str(KB_DIR))
    import kbdoc
    import knowledgebase as kb
    unknown = sorted(set(keys) - set(kb.references()))
    if unknown:
        return unknown
    (BUILD / "micro_bibliography.tex").write_text(kbdoc.bibliography(keys), encoding="utf-8")
    return []


EQUATIONS_INTRO = r"""
\section{The registered equations, in full}\label{me:equations}
\emph{Generated. The entries behind the displays of Sections~\ref{sec:carcassi} to~\ref{sec:related} and
Appendices~\ref{app:speculation} to~\ref{app:hr}.} Every registered equation is listed here, grouped by the entry of
the knowledge base it belongs to, with its source, a note that says what it does not claim, and the checks that passed
in this build. An equation that the body displays carries a line giving its number there. Every equation has a source
kind: \textsc{paper} (transcribed from a manuscript or from a chapter of the book, with the place given),
\textsc{repo-doc} (quoted from a repository's notes and not re-read from a paper), \textsc{textbook} (standard
background), \textsc{derived} (obtained by sympy from other registered equations, including the joins of the graph),
and \textsc{knowledge-base} (quoted from the library and cross-checked against a model). The checks test that the
stated formulas are consistent with one another and, where noted, against an independent computation; they do not
re-prove a theorem.

"""
GRAPH_INTRO = r"""
\clearpage
\section{The knowledge graph, in full}\label{me:graph}
\emph{Generated. The graph that Section~\ref{sec:kb} describes: its statistics, the readings of the library equations
(which quantity each letter denotes), and the physical quantities.}

"""


def demote(text: str) -> str:
    text = text.replace("\\subsection*{", "\\subsubsection*{").replace("\\subsection{", "\\subsubsection{")
    return text.replace("\\section*{", "\\subsection*{").replace("\\section{", "\\subsection{")


def write_equations(body: Path) -> tuple[Path, int, list[str]]:
    """Assemble build/micro_equations.tex from the fragments of the equations document: demote the headings, rename
    labels that the rest of the book already uses, and add to each entry the number under which the body shows it."""
    taken = set(scan(body)[0])
    for p in MICRO + [BOOK_DIR / BOOK_TEX]:
        taken |= set(scan(p)[0])
    parts = [(BUILD / "equations_summary.tex").read_text(encoding="utf-8"),
             demote((BUILD / "equations_by_entry.tex").read_text(encoding="utf-8")),
             GRAPH_INTRO, demote((BUILD / "knowledge_graph.tex").read_text(encoding="utf-8")).replace("\\appendix\n", "")]
    tex = EQUATIONS_INTRO + "\n".join(parts)
    renamed = sorted(set(LABEL.findall(tex)) & taken)
    for lab in renamed:                                   # e.g. sec:kb, used by the body for its own section
        new = "me:" + lab.replace(":", "-")
        tex = re.sub(r"(\\(?:label|ref|eqref|hyperref\[)\{?)" + re.escape(lab) + r"(\}|\])", lambda m: m.group(1) + new + m.group(2), tex)
        tex = tex.replace("\\hyperref[" + lab + "]", "\\hyperref[" + new + "]")
    shown = {lab[4:] for lab in taken if lab.startswith("ceq:")}
    count = 0

    def back(m):
        nonlocal count
        if m.group(2) not in shown:
            return m.group(0)
        count += 1
        return m.group(0) + "\\noindent{\\footnotesize\\textit{Shown in the body as Eq.~\\eqref{ceq:" + m.group(2) + "}.}}\\par\n"
    tex = re.sub(r"(\\begin\{equation\}\\label\{eq:([^}]*)\}.*?\\end\{equation\}\n)", back, tex, flags=re.S)
    out = BUILD / "micro_equations.tex"
    out.write_text("% Assembled by tools/build_book_hartshorn_romanov.py from equations_summary.tex, equations_by_entry.tex and\n"
                   "% knowledge_graph.tex. Do not edit by hand.\n" + tex, encoding="utf-8")
    return out, count, renamed


def cross_reference_report(body: Path) -> tuple[list[str], str]:
    """Problems (a list, empty if none) and a short report of how the parts refer to each other."""
    problems = []
    b_labels, b_refs, b_cites = scan(body)
    master_labels, master_refs, _ = scan(BOOK_DIR / BOOK_TEX)
    micro = {p: scan(p) for p in MICRO}
    e_labels, e_refs, _ = scan(BUILD / "micro_equations.tex")
    all_labels = set(b_labels) | set(master_labels) | set(e_labels)
    for r in sorted({r for r in b_refs if r not in all_labels and not r.startswith(MICRO_PREFIXES)}):
        problems.append(f"generated body: \\ref{{{r}}} has no label")
    for labels, _, _ in micro.values():
        all_labels |= set(labels)
    seen = {}
    for p, (labels, _, _) in list(micro.items()) + [(body, (b_labels, [], []))]:
        for lab in labels:
            if lab in seen:
                problems.append(f"label {lab} is defined in {seen[lab].name} and in {p.name}")
            seen[lab] = p
    lines = []
    into_micro = [r for r in b_refs if r.startswith(MICRO_PREFIXES)]
    lines.append(f"  generated body -> background: {len(into_micro)} references to {len(set(into_micro))} labels")
    to_entries = [r for r in b_refs if r in set(e_labels)]
    from_entries = [r for r in e_refs if r in set(b_labels)]
    lines.append(f"  generated body -> full entries: {len(to_entries)};  full entries -> generated body: {len(from_entries)}")
    for p, (labels, refs, cites) in micro.items():
        missing = sorted({r for r in refs if r not in all_labels})
        for r in missing:
            problems.append(f"{p.relative_to(ROOT)}: \\ref{{{r}}} has no label")
        bad_prefix = [lab for lab in labels if not lab.startswith(MICRO_PREFIXES)]
        for lab in bad_prefix:
            problems.append(f"{p.relative_to(ROOT)}: label {lab} should start with one of {MICRO_PREFIXES}")
        to_body = [r for r in refs if r.startswith(GENERATED_PREFIXES)]
        to_micro = [r for r in refs if r.startswith(MICRO_PREFIXES) and r not in labels]
        referred = sum(1 for r in b_refs + [x for q, (_, rr, _) in micro.items() if q != p for x in rr] if r in labels)
        lines.append(f"  {str(p.relative_to(ROOT)):<62} -> generated {len(to_body):>3}, -> other background {len(to_micro):>2}, "
                     f"referred to {referred:>2} times")
        if p != MICRO[0] and not to_body:
            problems.append(f"{p.relative_to(ROOT)}: no reference to a checked equation of the generated body")
        if p != MICRO[0] and not referred:
            problems.append(f"{p.relative_to(ROOT)}: nothing refers to it")
    return problems, "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-models", action="store_true", help="do not run sympy_models/export.py; reuse its build/")
    ap.add_argument("--check", action="store_true", help="bibliography and cross-reference check only, no LaTeX")
    ap.add_argument("--engine", choices=["pdflatex", "xelatex", "lualatex"], default="pdflatex")
    ap.add_argument("--force", action="store_true", help="rebuild even if up to date (latexmk -g)")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    start = time.monotonic()

    if not args.no_models:
        print("[1/4] running the models (sympy_models/export.py)")
        if run_models(args.verbose):
            print("error: a model failed; the book is not built.", file=sys.stderr)
            return 1
    body = BUILD / "concise_body.tex"
    if not body.exists():
        print(f"error: {body} not found; run without --no-models.", file=sys.stderr)
        return 1

    print("[2/4] full entries and bibliography from the knowledge base")
    eq_file, n_back, renamed = write_equations(body)
    print(f"  {eq_file.name}: {n_back} entries point back to the body; labels renamed: {renamed or 'none'}")
    keys = set(scan(body)[2]) | set(scan(eq_file)[2])
    for p in MICRO + [BOOK_DIR / BOOK_TEX]:
        keys |= set(scan(p)[2])
    unknown = write_bibliography(keys)
    if unknown:
        print(f"error: cited but not in the knowledge base: {unknown}", file=sys.stderr)
        return 1
    print(f"  {len(keys)} references")

    print("[3/4] cross-references")
    problems, report = cross_reference_report(body)
    print(report)
    if problems:
        for msg in problems:
            print("  problem: " + msg, file=sys.stderr)
        return 1
    if args.check:
        print("[ok] check only; no PDF built")
        return 0

    print("[4/4] latexmk")
    if shutil.which("latexmk") is None:
        print("error: latexmk not found on PATH (install TeX Live / MiKTeX).", file=sys.stderr)
        return 127
    flag = {"pdflatex": "-pdf", "xelatex": "-xelatex", "lualatex": "-lualatex"}[args.engine]
    cmd = ["latexmk", flag, "-interaction=nonstopmode", "-file-line-error", "-halt-on-error"]
    if args.force:
        cmd.append("-g")
    cmd.append(BOOK_TEX)
    try:
        proc = subprocess.run(cmd, cwd=BOOK_DIR, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              errors="replace", timeout=args.timeout)
    except subprocess.TimeoutExpired:
        print(f"error: latexmk timed out after {args.timeout}s", file=sys.stderr)
        return 124
    if args.verbose or proc.returncode:
        print(proc.stdout[-6000:])
    if proc.returncode:
        print("error: latexmk failed; see book/micro_book.log", file=sys.stderr)
        return proc.returncode
    log = (BOOK_DIR / "micro_book.log").read_text(errors="replace")
    undefined = sorted(set(re.findall(r"Reference `([^']*)' on page", log)) | set(re.findall(r"Citation `([^']*)' on page", log)))
    if undefined:
        print(f"error: undefined references or citations: {undefined}", file=sys.stderr)
        return 1
    pages = re.search(r"Output written on .*?\((\d+) pages", log)
    print(f"[ok] built {BOOK_DIR / 'micro_book.pdf'}  ({pages.group(1) if pages else '?'} pages, "
          f"{time.monotonic() - start:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
