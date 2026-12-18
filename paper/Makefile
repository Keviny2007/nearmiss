# Build the paper. `make` produces main.pdf; `make check` guards the camera-ready.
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
	@n=$$(grep -v '^%' $(MAIN).tex | grep -c '\\pending{'); \
	if [ "$$n" -gt 0 ]; then \
		echo "FAIL: $$n \\pending{} markers remain:"; grep -v '^%' $(MAIN).tex | grep -n '\\pending{'; exit 1; \
	fi; \
	if grep -q '^\\iclrfinalcopy' $(MAIN).tex; then echo "FAIL: \\iclrfinalcopy is enabled; the submission is double-blind"; exit 1; fi; \
	echo "OK: no placeholders, anonymous"

clean:
	latexmk -C
	rm -f $(MAIN).bbl
