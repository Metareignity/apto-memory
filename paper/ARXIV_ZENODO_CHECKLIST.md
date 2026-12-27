# arXiv & Zenodo Submission Checklist

Before uploading `paper/` to arXiv or Zenodo, complete these exact steps:

1. **Verify Author & Repo Metadata** (already populated with M Hammad Masood / Metareignity / `https://github.com/Metareignity/apto-memory` — add email/ORCID if desired):
   - `paper/main.tex`, `paper/CITATION.cff`, `paper/.zenodo.json`.
2. **Verify All Telemetry & Regenerate Assets**:
   ```bash
   python scripts/verify_paper_numbers.py
   python scripts/build_paper_assets.py
   ```
   Confirm `figures/fig1_architecture.pdf` through `figures/fig6_bfcl_boundary.pdf` and `tables/generated_tables.tex` build with exit code `0`.
3. **Compile LaTeX to Camera-Ready PDF** (choose any option):
   - **Option A — Overleaf (zero local install):** Upload `paper/` (`main.tex`, `references.bib`, `figures/`, `tables/`), set compiler to `pdfLaTeX`, compile, download `main.bbl` and `main.pdf`.
   - **Option B — Tectonic (single portable binary, ~50 MB):** `tectonic -X compile paper/main.tex --keep-intermediates`
   - **Option C — TeX Live / MiKTeX:** `make -C paper pdf`
4. **Inspect the Compiled PDF**:
   - Check every page visually: zero `[?]` citations, zero `??` references, zero overfull `\hbox` warnings > 2pt, zero clipped axis labels.
   - Confirm `main.log` contains no errors.
5. **Upload to arXiv** (categories: primary `cs.AI`; cross-lists `cs.LG`, `cs.SE`, `cs.CL`):
   - arXiv requires `main.bbl` alongside `main.tex` (arXiv does not run `bibtex` on upload).
   - Run `make -C paper arxiv` (or zip `main.tex`, `main.bbl`, `references.bib`, `figures/*.pdf`, `tables/*.tex` — do **not** include `.aux`, `.log`, or `main.pdf`).
   - Use **CC BY 4.0** or arXiv non-exclusive license.
6. **Archive Software + Paper on Zenodo (Mint DOI)**:
   - Connect the public GitHub repository to Zenodo and create release tag `v1.1.0` (Zenodo automatically reads `CITATION.cff` and `.zenodo.json`).
   - Attach the built `dist/apto_memory-1.1.0-py3-none-any.whl`, `dist/apto_memory-1.1.0.tar.gz`, compiled `main.pdf`, and `benchmarks/checksums.sha256`.
   - After Zenodo issues the DOI, add it to the arXiv paper's "Comments / Data availability" field and `CITATION.cff`.
