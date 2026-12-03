.PHONY: all clean

all: main.pdf

main.pdf: main.tex neurips_2026.sty references.bib sections/*.tex
	pdflatex -interaction=nonstopmode main.tex
	bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc main.pdf sections/*.aux
