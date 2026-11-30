PYTHON ?= python

.PHONY: install eval serve demo test lint clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

eval:
	$(PYTHON) -m support_rag.evaluate --out reports

serve:
	uvicorn support_rag.api:app --host 0.0.0.0 --port 8000

demo:
	streamlit run app/streamlit_app.py

test:
	$(PYTHON) -m pytest

lint:
	ruff check .
	ruff format --check .

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
