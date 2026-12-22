# BaBank — ACL LaTeX final-report source

Based on the supplied `_2026_1_BA.zip` (original `acl.sty` and `acl_natbib.bst` retained) and the 4-page Business Analytics Project Announcement. The main text uses the ACL 11-point two-column preprint layout; wide appendices use one column to keep the data dictionary readable. The report is in English. Repository revision: `d26a0376e9ba20834ad948da8cb1b0b8d3a7e9e6`.

## Build on Overleaf
1. Upload this ZIP as a new project (files at root). Choose `main.tex` as the main document.
2. Select pdfLaTeX and compile. Overleaf runs BibTeX automatically.
3. Edit the author names, student IDs and usernames in `main.tex`. The author block follows the Computer Vision ACL template (three authors on the first row, two on the second). Remove the fifth block for a four-person team. Group/course details are retained as comments. Keep the ACL style; use `[final]` instead of `[preprint]` only if the instructor requires camera-ready output without page numbers.

Local build: `latexmk -pdf main.tex` (requires a complete TeX Live installation with BibTeX). Alternatively run `pdflatex main.tex`, `bibtex main`, `pdflatex main.tex` twice.

## Files
- `sections/01_...` to `08_...`: the eight course modules in order.
- `sections/09_limitations.tex`: limitations.
- `sections/A_dictionary.tex`: all 36 synthetic fields, their types, units, ranges and rules.
- `sections/B_reproducibility.tex`: evidence paths, commands and submission checklist.
- `figures/`: six vector PDF graphics derived from committed aggregates, research outputs or architecture; the timeline is TikZ in the report.
- `scripts/make_figures.py`: rebuild the six PDFs using NumPy/Matplotlib. Values are recorded aggregates from the cited revision, not fresh model runs.
- `scripts/audit_snapshot.py`: recompute the snapshot EDA using pandas with a local checkout of the repository.
- `cite.bib`: project, course and model references.

## Before submission
- Fill in actual team members, student IDs and usernames. Confirm whether group/course/institution text must appear on the title page.
- Deployment screenshots are included in `figures/dashboard.png`, `figures/monitor1.png`, and `figures/monitor2.png`. Verify the exact deployed revision and endpoint-level integration.
- Add raw cleaning before/after counts and original generation notebook/manifest.
- Run RF evaluation using the same split and threshold-selection policy. Verify each served model's feature schema and end-to-end prediction.
- Export actual serving cluster profiles, assign interpretable persona names, and do not confuse them with the two research clusters.
- The deployed synthetic replay has independently simulated outcomes. Export measured feature-level training-reference drift and verify performance after the churn horizon using observed outcomes. Verify alert/retraining implementation rather than presenting its plan as operational.
- Check instructor expectations regarding the React implementation in place of Streamlit and original team code. This package does not modify the source repository or provide the separate PPTX deliverable.

The numbers in the report were transcribed from the repository's committed artifacts or computed from its official 10,000-row snapshot. No model training or monitoring experiment was executed during report preparation; the project team captured the running deployed dashboard and existing synthetic replay on 22 December 2026.
