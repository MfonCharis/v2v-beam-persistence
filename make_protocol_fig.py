"""Write the protocol diagram as a standalone LaTeX figure and compile it to PDF.

TMLCN asks for every figure as a separate file, so the diagram is not drawn
inline in the manuscript. Run from the experiments directory.
"""
import pathlib
import subprocess

OUT = pathlib.Path(__file__).parent / "results"

STEPS = [
    "Time-ordered measurements, grouped into driving sequences",
    r"Causal features: inputs use samples up to $t$ only; checked by corrupting "
    r"all data after a cut point",
    "Split by sequence: whole drives go to train, validation, or test "
    "(no sample-level split)",
    "Fit learned models; tune only on validation data; keep persistence as the "
    "zero-cost reference",
    r"Evaluate at every prediction horizon $H$, not only one sample ahead",
    "Report the paired margin over persistence, per scenario and pooled, with "
    "confidence intervals and significance tests",
]

nodes = []
for k, text in enumerate(STEPS):
    pos = "" if k == 0 else f", below=of n{k-1}"
    nodes.append(rf"\node[box{pos}] (n{k}) {{{text}}};")
arrows = [rf"\draw[arr] (n{k}) -- (n{k+1});" for k in range(len(STEPS) - 1)]

doc = "\n".join([
    r"\documentclass[border=2pt]{standalone}",
    r"\usepackage{amsmath}",
    r"\usepackage{tikz}",
    r"\usetikzlibrary{positioning,arrows.meta}",
    r"\begin{document}",
    r"\begin{tikzpicture}[node distance=3.2mm,",
    r"  box/.style={draw, rounded corners=2pt, align=center, font=\scriptsize,",
    r"              text width=208pt, minimum height=6.5mm, fill=gray!8},",
    r"  arr/.style={-{Stealth[length=2mm]}, thick}]",
    *nodes, *arrows,
    r"\end{tikzpicture}",
    r"\end{document}", ""])

(OUT / "fig_protocol.tex").write_text(doc, encoding="utf8")
subprocess.run(["pdflatex", "-interaction=nonstopmode", "fig_protocol.tex"],
               cwd=OUT, check=True, capture_output=True)
for ext in ("aux", "log"):
    (OUT / f"fig_protocol.{ext}").unlink(missing_ok=True)
print("wrote", OUT / "fig_protocol.pdf")
