# Building the manuscript

[Rendered paper](../docs/paper.pdf) · [LaTeX source](main.tex) · [References](references.bib) · [Results](../results/controls/ANALYSIS.md) · [Protocol](../results/controls/PROTOCOL.md)

The paper uses 1.25-inch margins, line numbers, 1.5 line spacing, numbered equations and numbered references. It is a project report without peer review.

## Recompute statistics and figures

Run these commands from the repository root. Python 3.11, NumPy 1.26.4, SciPy 1.17.1, Seaborn 0.13.2 and Matplotlib 3.7.1 were used for the archived analysis. The input logs are in Git. Additional training and GPU access are unnecessary.

```bash
python3.11 -m venv build/paper-env
. build/paper-env/bin/activate
python -m pip install -r paper/requirements.txt
python scripts/check_study.py
python scripts/controls_report.py --check
python scripts/paper_tables.py
python scripts/controls_figure.py
python scripts/paper_figures.py
```

[`paper_tables.py`](../scripts/paper_tables.py) writes the three result tables in `paper/tables` from the archived CSV files, so no number in them is typed by hand. [`controls_figure.py`](../scripts/controls_figure.py) draws the four figures of the matched controls. [`paper_figures.py`](../scripts/paper_figures.py) draws the benchmark figure and the design diagram shown in the benchmark documentation.

The first version of the paper (19 December 2026) also used [Holm-corrected tests](../results/horizon/paper_stats.csv) and a [map comparison](figures/map_effects.pdf). Both remain in the repository. Rebuild them with `scripts/paper_stats.py` and `scripts/map_figure.py`.

## Compile with LaTeX

Use a TeX distribution with pdfLaTeX, BibTeX, authblk, amsmath, caption, geometry, graphicx, hyperref, lineno, lmodern, setspace and biblatex. The source uses the [NEJM bibliography style](https://ctan.org/pkg/biblatex-nejm) when `nejm.bbx` is installed and a standard numeric style otherwise. The committed PDF was built with the numeric style. From the repository root, run

```bash
cd paper
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
cp main.pdf ../docs/paper.pdf
```

The template uses the BibTeX fallback backend. Biblatex may print a backend warning. Inspect the final log for missing citation keys, undefined labels or overfull boxes. With the numeric style, a final request to rerun BibTeX is harmless once all citations have numbers.
