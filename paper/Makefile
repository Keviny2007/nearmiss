# Build the paper. `make` produces main.pdf; `make check` checks the camera-ready (final copy, no placeholders).
MAIN = main
PYTHON ?= $(if $(wildcard ../.venv/bin/python),.venv/bin/python,python3)

$(MAIN).pdf: $(MAIN).tex refs.bib numbers.json appendix_numbers.json $(wildcard tables/appendix_*.tex)
	latexmk -pdf -interaction=nonstopmode $(MAIN).tex

# numbers.json is generated from results/, never typed.
#
# The prerequisites are load-bearing and were missing. With a bare `numbers.json:`
# rule, make considers an existing file up to date forever -- so numbers.json sat
# at a 6-judge, 26-task, 98.5x task-variance decomposition while the paper had
# been corrected to 7 judges, 14 tasks and 2.6x, and the build never noticed. The
# reproducibility statement claims the paper's numbers come from this file; that
# claim was false for as long as the rule could not fire.
NUMBER_DEPS = $(wildcard ../results/*/scores_*.json) \
              $(wildcard ../results/*/selection_regime.json) \
              ../scripts/paper/paper_numbers.py ../scripts/analyze/task_variance.py

numbers.json: $(NUMBER_DEPS)
	cd .. && .venv/bin/python scripts/paper/paper_numbers.py

.PHONY: check clean figures
figures:
	cd .. && $(PYTHON) scripts/paper/paper_figures.py

# Refuse a submission that still contains placeholders or is not anonymous.
# Every \pending{} marks either a running experiment or a missing citation.
check: $(MAIN).pdf
	@fail=0; \
	n=$$(cat $(MAIN).tex revision_appendix.tex | grep -v '^%' | grep -c '\\pending{'); \
	if [ "$$n" -gt 0 ]; then \
		echo "FAIL: $$n \\pending{} markers remain:"; grep -n '\\pending{' $(MAIN).tex revision_appendix.tex | grep -v ':%'; fail=1; \
	fi; \
	if ! grep -q '^\\iclrfinalcopy' $(MAIN).tex; then echo "FAIL: \\iclrfinalcopy is off; the camera-ready must be de-anonymized"; fail=1; fi; \
	if grep -q '^\\author{Anonymous' $(MAIN).tex; then echo "FAIL: author block is still anonymous"; fail=1; fi; \
	if ! grep -q '^\\newcommand{\\rev}\[1\]{#1}' $(MAIN).tex; then echo "FAIL: \\rev still colors revision text"; fail=1; fi; \
	if ! grep -q '^\\definecolor{revblue}{rgb}{0,0,0}' $(MAIN).tex; then echo "FAIL: revblue is not black, so the revision appendix prints in color"; fail=1; fi; \
	if grep -q 'Float too large' $(MAIN).log; then echo "FAIL: a float runs off its page (see $(MAIN).log)"; fail=1; fi; \
	if grep -q 'undefined' $(MAIN).log; then echo "FAIL: undefined references or citations in $(MAIN).log"; fail=1; fi; \
	if [ "$$fail" -ne 0 ]; then exit 1; fi; \
	echo "OK: camera-ready (final copy, no placeholders, plain revision text, all refs resolved)"

clean:
	latexmk -C
	rm -f $(MAIN).bbl
