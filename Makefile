PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
PY := $(BIN)/python
PIP := $(BIN)/pip
PYTEST := $(BIN)/pytest
RUFF := $(BIN)/ruff
MYPY := $(BIN)/mypy

.PHONY: help venv install test lint typecheck check demo serve clean agent

help:
	@echo "MimicHost targets"
	@echo "  make venv       create $(VENV)"
	@echo "  make install    editable install with ui, analytics and dev extras"
	@echo "  make test       run pytest"
	@echo "  make lint       run ruff"
	@echo "  make typecheck  run mypy on src"
	@echo "  make check      lint + typecheck + test"
	@echo "  make demo       end-to-end persona -> simulation -> score"
	@echo "  make serve      dashboard on http://127.0.0.1:8000"
	@echo "  make agent      build the Windows agent with dotnet (Windows only)"
	@echo "  make clean      remove caches and generated runs"

venv:
	$(PYTHON) -m venv $(VENV)

install: venv
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[ui,analytics,dev]"

test:
	$(PYTEST) -q

lint:
	$(RUFF) check src tests

typecheck:
	$(MYPY) src

check: lint typecheck test

demo:
	$(BIN)/mimichost demo --hours 2

serve:
	$(BIN)/mimichost serve --host 127.0.0.1 --port 8000

agent:
	dotnet build agent/MimicHost.Agent -c Release

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	rm -rf runs/*.json runs/*.jsonl data/*.duckdb
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
