.PHONY: install dev test demo clean

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest -v

demo:
	python -m rag_pipeline.cli ingest data/sample_docs
	python -m rag_pipeline.cli query "How do I rotate an API key?"

clean:
	rm -rf .rag_index .pytest_cache src/*.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
