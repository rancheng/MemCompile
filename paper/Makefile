.PHONY: all figures arxiv clean

SRC = main.tex neurips_2026.sty references.bib sections/*.tex figures/*.tex figures/data/*

all: main.pdf

# Rebuild every data file behind the figures from ../benchmarks/longmemeval_v2/per_item (stdlib only).
figures:
	python3 figures/build_figure_data.py

main.pdf: $(SRC)
	pdflatex -interaction=nonstopmode main.tex
	bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

# Self-contained source bundle for arXiv (includes main.bbl and the figure data).
arxiv: main.pdf
	tar czf arxiv_submission.tar.gz main.tex main.bbl neurips_2026.sty references.bib sections/*.tex \
	  figures/style.tex figures/fig_*.tex figures/data/*.dat figures/data/*.tex

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc main.pdf sections/*.aux
