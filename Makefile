PYTHON ?= python

.PHONY: help install check lint format typecheck test build verify-package smoke release-tests clean

help:
	@grep -E '^[a-z-]+:' $(MAKEFILE_LIST) | cut -d: -f1 | sort

install:
	$(PYTHON) -m pip install -e ".[dev]"

check: lint typecheck test

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

typecheck:
	$(PYTHON) -m mypy

test:
	$(PYTHON) -m pytest

build:
	$(PYTHON) -m build

verify-package:
	$(PYTHON) scripts/verify_package.py

smoke:
	$(PYTHON) benchmarks/smoke.py

release-tests:
	$(PYTHON) -m pytest -m release -rs

clean:
	rm -rf build dist src/*.egg-info examples/outputs benchmarks/outputs
