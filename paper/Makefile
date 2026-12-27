PYTHON   ?= python
TECTONIC ?= tectonic
LATEX    ?= pdflatex
BIBTEX   ?= bibtex

.PHONY: assets pdf tectonic arxiv clean

assets:
	$(PYTHON) ../scripts/build_paper_assets.py

tectonic: assets
	$(TECTONIC) -X compile main.tex --keep-intermediates

pdf: assets
	$(LATEX) -interaction=nonstopmode -halt-on-error main.tex
	$(BIBTEX) main
	$(LATEX) -interaction=nonstopmode -halt-on-error main.tex
	$(LATEX) -interaction=nonstopmode -halt-on-error main.tex

arxiv: pdf
	tar -czf apto_memory_arxiv.tar.gz main.tex main.bbl references.bib figures/*.pdf tables/*.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.fls *.fdb_latexmk apto_memory_arxiv.tar.gz
