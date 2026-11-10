# Mac/Linux shortcut. The main, cross-platform command is: python scripts/run_quality_checks.py
PYTHON ?= python

.PHONY: check
check:
	$(PYTHON) scripts/run_quality_checks.py
