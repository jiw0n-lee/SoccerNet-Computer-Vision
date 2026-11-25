# Paper (CVPR format, Korean draft)

Template: official CVPR author kit (https://github.com/cvpr-org/author-kit).

## Compile
- **Overleaf**: upload this folder (zip) → Menu → Compiler: **XeLaTeX** → Recompile.
- Local: `latexmk -xelatex main.tex` (needs TeX Live with `kotex`).

Korean is typeset with `kotex` (XeLaTeX). pdfLaTeX will not work.

## Structure
| file | content |
|---|---|
| `main.tex` | title, authors, section order |
| `preamble.tex` | packages, Korean caption/reference names, `\TODO{}` macro |
| `fig/pipeline.tex` | pipeline figure (TikZ, two-column) |
| `sec/0_abstract.tex` … `sec/5_conclusion.tex` | abstract, 서론, 관련 연구, 방법, 실험, 한계와 결론 |
| `sec/X_suppl.tex` | 부록: SIFT inter-frame propagation, implementation notes |
| `main.bib` | references |
| `figures/` | `confusion_matrix.png`, `best3.png` (**not in git**: contains SoccerNet frames, NDA — regenerate with notebook Part B8 or `visualization/visualize_best.py`, or get it from a teammate) |

## Open TODOs (shown in red in the PDF)
- authors / affiliation / email (`main.tex`)
- repository URL (`sec/X_suppl.tex`)
- remove `\clearpage\input{sec/X_suppl}` if the supplement must be a separate file
- before the final version: `\renewcommand{\TODO}[1]{}` in `preamble.tex`

All numbers come from `results/README.md`.
