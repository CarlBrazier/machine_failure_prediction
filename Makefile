.PHONY: install test lint format train eval run-all

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests
	mypy src

format:
	black src tests
	ruff check --fix src tests

train:
	python -m machine_failure.cli train --config configs/base.yaml

eval:
	python -m machine_failure.cli evaluate --config configs/base.yaml

run-all:
	python scripts/run_all.py