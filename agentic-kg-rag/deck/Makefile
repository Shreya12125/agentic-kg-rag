# Build the examination deck from the thesis's own results and figures.
#   make          macros + slide figures + main.pdf, handout.pdf, notes.pdf, checks
#   make pdf      main.pdf only (no regeneration)
# Every number on a slide is a macro from ../thesis/generated/results_macros.tex.

ROOT := ..
PY := $(abspath $(ROOT)/.venv/bin/python)
TEX := xelatex -interaction=nonstopmode -halt-on-error

.PHONY: deck data pdf handout notes questions numbers check leakcheck boxcheck clean

deck: data pdf handout notes questions check numbers

data:
	cd $(ROOT) && "$(PY)" -m scripts.make_macros
	cd $(ROOT) && PYTHONPATH=. "$(PY)" -m deck.make_slide_figures

pdf:
	@echo "deck built from commit $$(git rev-parse --short HEAD) on $$(date '+%Y-%m-%d %H:%M')" | tee build.log
	$(TEX) main.tex >/dev/null
	-bibtex main >/dev/null
	$(TEX) main.tex >/dev/null
	$(TEX) main.tex >> build.log
	@grep -E "Output written" build.log

handout:
	$(TEX) -jobname=handout "\def\DeckMode{handout}\input{main}" >/dev/null
	cp main.bbl handout.bbl
	$(TEX) -jobname=handout "\def\DeckMode{handout}\input{main}" >/dev/null
	$(TEX) -jobname=handout "\def\DeckMode{handout}\input{main}" >/dev/null

notes:
	$(TEX) -jobname=notes "\def\DeckMode{notes}\input{main}" >/dev/null
	cp main.bbl notes.bbl
	$(TEX) -jobname=notes "\def\DeckMode{notes}\input{main}" >/dev/null
	$(TEX) -jobname=notes "\def\DeckMode{notes}\input{main}" >/dev/null

check: leakcheck boxcheck

questions:
	"$(PY)" render_questions.py

# List numerals typed directly on slides (each must be a constant, date, id or thesis cross-reference).
numbers:
	"$(PY)" check_numbers.py > number_check.txt

# Fail if LaTeX source text, unresolved references or placeholders reach the slides.
leakcheck:
	@if pdftotext main.pdf - | grep -nE 'reftab|reffig|setminus|\?\?|tab:|fig:|eq:|\[FILL'; then \
		echo "leakcheck: leaked text found in main.pdf"; exit 1; else echo "leakcheck: clean"; fi

# Fail on LaTeX warnings that mean something is missing or does not fit.
boxcheck:
	@if grep -nE 'Overfull|Underfull|undefined|Citation .* undefined|There were undefined' main.log; then \
		echo "boxcheck: problems in main.log"; exit 1; else echo "boxcheck: clean"; fi

clean:
	rm -f *.aux *.log *.nav *.out *.snm *.toc *.vrb *.bbl *.blg
