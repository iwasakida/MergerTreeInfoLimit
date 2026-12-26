# Manuscript Build Guide

This directory contains the publication-ready LaTeX manuscript for **MergerTreeInfoLimit**:

- `manuscript.tex`: Complete English manuscript (Abstract, Sections 1–6, Tables 1–4, Figures 1–5).
- `references.bib`: BibTeX bibliography.
- `OUTLINE_JA.md`: Japanese abstract and section-by-section outline.

## Compiling to PDF

Upload `paper/manuscript.tex`, `paper/references.bib`, and `figures/fig*.pdf` to Overleaf (preserving relative path `../figures/` or placing PDFs alongside `manuscript.tex`), or compile locally with TeX Live / Tectonic:

```sh
cd paper
pdflatex manuscript.tex
bibtex manuscript
pdflatex manuscript.tex
pdflatex manuscript.tex
```
