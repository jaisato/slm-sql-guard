# Guía de Contribución

## Estándares de Ingeniería

1. **Entorno y Dependencias:** Se gestiona exclusivamente mediante `uv` (`uv.lock` versionado).
2. **Tipado Estático:** Todo el código bajo `src/slm_sql_guard/` debe superar `uv run mypy` en modo estricto (`strict = true`).
3. **Estilo y Formato:** `ruff check .` y `ruff format --check .` sin advertencias.
4. **Cobertura de Tests:** Cobertura mínima en ramas del **88 %** (`pytest --cov`).
5. **Flujo de Trabajo:** Desarrollo incremental en ramas temáticas (`feat/*`, `fix/*`, `chore/*`, `ci/*`, `docs/*`), Pull Requests con validación CI obligatoria y fusión mediante *squash-merge*.
