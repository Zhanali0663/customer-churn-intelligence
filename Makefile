.PHONY: setup lint typecheck test pipeline serve demo docker-build docker-up clean

setup:            ## install all dependency groups into ./.venv
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test: lint typecheck
	uv run pytest --cov --cov-report=term-missing

pipeline:         ## data -> features -> analytics -> train -> package -> report (~6-8 min on a 2-core laptop)
	uv run churn data
	uv run churn features
	uv run churn analyze
	uv run churn train
	uv run churn package
	uv run churn report

serve:
	uv run uvicorn churn_intel.serving.api:app --reload --port 8000

demo:
	uv run --group demo streamlit run app/streamlit_app.py

docker-build:
	docker build -t churn-intel:latest .

docker-up:
	docker compose up --build

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
