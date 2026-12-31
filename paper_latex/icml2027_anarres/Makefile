.PHONY: all
all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=target main.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=target 00_main_arxiv.tex
	cp target/main.pdf anarres_icml2027_draft.pdf
	cp target/00_main_arxiv.pdf 00_main_arxiv.pdf

.PHONY: check
check: all
	python3 check_paper.py
