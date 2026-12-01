# Build the thesis: regenerate results, macros, tables and figures from the
# stored result files, then compile. Run from the repository root with
#   make -C thesis
# or inside thesis/ with `make`. `make pdf` compiles without regenerating.

ROOT := ..
PY := $(abspath $(ROOT)/.venv/bin/python)
# The build writes the thesis under its final name; there is no second copy.
FINAL := Agentic_KG_Retrieval_Thesis_Final.pdf

.PHONY: all data pdf clean check leakcheck

all: data pdf

data:
	cd $(ROOT) && PYTHONPATH=. "$(PY)" -m scripts.thesis_data
	cd $(ROOT) && PYTHONPATH=. "$(PY)" -m scripts.make_examples
	cd $(ROOT) && "$(PY)" -m scripts.make_macros
	cd $(ROOT) && "$(PY)" -m scripts.make_tables
	cd $(ROOT) && PYTHONPATH=. "$(PY)" -m scripts.make_figures
	cd $(ROOT) && PYTHONPATH=. "$(PY)" -m scripts.make_prompts

pdf:
	printf '\\newcommand{\\BuildCommit}{%s}\n' "$$(git rev-parse --short HEAD)" > generated/build_commit.tex
	printf '\\newcommand{\\CommitCount}{%s}\n' "$$(git rev-list --all --count)" >> generated/build_commit.tex
	printf '\\newcommand{\\CommitAuthors}{%s}\n' "$$(git log --all --format=%an | sort -u | paste -sd ';' -)" >> generated/build_commit.tex
	printf '\\newcommand{\\FirstCommitDate}{%s}\n' "$$(git log --all --reverse --date=format:'%e %B %Y' --format=%ad | head -1 | sed 's/^ //')" >> generated/build_commit.tex
	printf '\\newcommand{\\LastCommitDate}{%s}\n' "$$(git log --all --date=format:'%e %B %Y' --format=%ad | head -1 | sed 's/^ //')" >> generated/build_commit.tex
	pdflatex -interaction=nonstopmode -halt-on-error mythesis.tex
	bibtex mythesis
	pdflatex -interaction=nonstopmode -halt-on-error mythesis.tex
	pdflatex -interaction=nonstopmode -halt-on-error mythesis.tex
	mv mythesis.pdf $(FINAL)
	$(MAKE) leakcheck

# Fail the build if LaTeX source text leaked into the PDF (a broken \ref or
# command prints its name), or if a reference is unresolved.
leakcheck:
	@if pdftotext $(FINAL) - | grep -nE 'reftab|reffig|setminus|\?\?|tab:|fig:|eq:'; then \
		echo "leakcheck: LaTeX source text or unresolved references found in $(FINAL)"; exit 1; \
	else echo "leakcheck: clean"; fi

check:
	cd $(ROOT) && "$(PY)" -m scripts.style_check thesis/chapters/*.tex

clean:
	rm -f *.aux *.log *.toc *.lof *.lot *.bbl *.blg *.out chapters/*.aux
