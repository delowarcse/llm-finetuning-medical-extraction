.PHONY: install test lint data train eval report benchmark

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests && ruff format --check src tests

data:
	medextract prepare

train:
	medextract -v train --config configs/cpu-qwen0.5b.yaml

benchmark:
	bash scripts/run_cpu_benchmark.sh

report:
	medextract report --systems zero-shot few-shot lora --reference lora
