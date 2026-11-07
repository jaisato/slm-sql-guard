.PHONY: help setup lint format typecheck test check audit bench api ui up down clean

help: ## Muestra esta ayuda
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

setup: ## Sincroniza el entorno virtual con uv.lock
	uv sync --locked

lint: ## Ejecuta el linter (ruff check) y verifica formato
	uv run ruff check .
	uv run ruff format --check .

format: ## Formatea el código con ruff
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## Verifica el tipado estático estricto con mypy
	uv run mypy

test: ## Ejecuta los tests unitarios y de seguridad con cobertura
	uv run pytest -m "not integration" --cov --cov-report=term-missing --cov-report=xml

check: lint typecheck test ## Ejecuta todas las puertas de calidad (lint + mypy + pytest)

audit: ## Ejecuta auditoría de vulnerabilidades en dependencias
	uv run pip-audit --skip-editable

bench: ## Ejecuta el benchmark empírico de latencia (p50/p95), memoria y economía FinOps (1x vs 10x)
	uv run python scripts/run_benchmarks.py

api: ## Inicia el servidor FastAPI con Dynamic Request Pooling
	uv run uvicorn slm_sql_guard.serving.app:get_asgi_app --factory --host 0.0.0.0 --port 8000

ui: ## Inicia el workbench interactivo Streamlit de 4 pestañas
	uv run streamlit run ui/app.py --server.port 8501

up: ## Levanta PostgreSQL 17 (50 tablas), FastAPI y Streamlit vía Docker Compose
	docker compose up -d --build

down: ## Detiene los contenedores de Docker Compose
	docker compose down

test-integration: ## Ejecuta los tests de integración contra PostgreSQL 17 real
	uv run pytest -m integration -v

clean: ## Limpia cachés locales de herramientas
	find . -type d -name "__pycache__" -exec rm -d {} + 2>/dev/null || true
