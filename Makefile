PYTHON ?= python3

.PHONY: install dev test run lint

install:
	$(PYTHON) -m pip install -e ".[dev]"

dev:
	$(PYTHON) -m uvicorn docintel.api.main:app --reload --host 0.0.0.0 --port 8000

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

run:
	$(PYTHON) -m uvicorn docintel.api.main:app --host 0.0.0.0 --port 8000
