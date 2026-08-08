.PHONY: install prepare baseline test lint train evaluate serve
install:
	python -m pip install -e ".[dev,tracking,serve]"
prepare:
	fintone prepare
baseline:
	fintone baseline
test:
	pytest --cov=fintone --cov-report=term-missing
lint:
	ruff check src tests
train:
	fintone train
evaluate:
	fintone evaluate
serve:
	uvicorn fintone.api:app --host 0.0.0.0 --port 8000

