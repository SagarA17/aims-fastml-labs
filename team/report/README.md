# report

The capstone report in LaTeX. **Hard limit: 3–4 pages.** `make` builds `trigger-team.pdf` and fails if it is not 3 or 4 pages.

```bash
make          # build + page check
make check    # list the placeholders still to fill, by file
make clean
```

## One file per owner: no merge conflicts

Edit **only your own files**. `trigger-team.tex` just includes them in order; nobody needs to touch it.

| File | Owner | Content |
|---|---|---|
| `sections/00_abstract.tex` | Waleed | abstract (send him your one-line result) |
| `sections/01_intro.tex` | Waleed | 1 Introduction |
| `sections/02_budget.tex` | **Uriel** | 2 Budget + Table 1 |
| `sections/03_inputs.tex` | Waleed | 3 Data and input representation + Table 2 |
| `sections/04_method.tex` | Waleed | 4 The scoring model + score figure |
| `sections/05_candidates.tex` | Waleed | 5 frame: intro, cost table, candidate A |
| `sections/candidates/vae.tex`, `vae_row.tex` | **Pape** | candidate B text, and its row in the cost table |
| `sections/candidates/final_row.tex` | **Pape** | the compressed final design's row in the cost table |
| `sections/candidates/qat.tex`, `qat_row.tex` | **Manasseh** | candidate C text, and its row in the cost table |
| `sections/06_front.tex` | **Pape** | 6 Compression and the trade-off front + figure |
| `sections/07_synthesis.tex` | **Manasseh** | 7 Prediction against synthesis + table |
| `sections/08_results.tex` | **Manasseh** | 8 Test results + table (everyone checks) |
| `sections/09_next.tex` | Waleed | 9 What didn't work, next steps, use of AI |
| `references.tex` | anyone | add a `\bibitem`; a clash here is a one-line fix |
| `preamble.tex`, `trigger-team.tex`, `Makefile` | Waleed | layout and macros: ask before changing |

A `*_row.tex` file holds exactly **one table row** ending in `\\`: no `\midrule`, no blank lines.
It is included with `\inputrow{...}`, not `\input`, because `\input` breaks inside a table.

## Conventions

- Placeholders are `\ph{...}` and show in **red**. Set `\finaltrue` in `preamble.tex` once everything is filled.
- Macros: `\Afl` (A→4ℓ), `\LQ`, `\hzero`, `\hpm`, `\pct` (thin space + %).
- Figures go in `figures/` (`front.pdf`, `scores.pdf`); each `\fbox` placeholder has the `\includegraphics` line to swap in, commented out above it.
- Numbers already in the text come from `results/part0.csv` and `results/part1.csv` (val, 3 seeds). Test numbers go in only after part 6.
- Overleaf works too: upload the whole folder.

If filling in pushes it past 4 pages: shorten the Introduction first, then tighten captions. Do not shrink margins or fonts.
