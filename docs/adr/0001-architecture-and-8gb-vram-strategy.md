# ADR-0001: Arquitectura General y Estrategia de Inferencia en 8 GB de VRAM

- **Estado:** Aceptado
- **Fecha:** 2026-11-05

## Contexto

Las organizaciones que adoptan IA generativa para dos casos de uso críticos —extracción masiva de JSON estructurado a partir de documentos no estructurados y consultas analíticas Text-to-SQL sobre esquemas corporativos de decenas de tablas— se enfrentan a tres cuellos de botella:

1. **Coste operativo (FinOps) y latencia (`p95`):** Invocar modelos comerciales de frontera (GPT-4o, Claude 3.5 Sonnet) en cada documento o consulta analítica multiplica el coste por 10x al escalar el volumen y añade latencia de red impredecible.
2. **Saturación de contexto y errores de JOIN en bases de datos grandes:** Inyectar el DDL completo de 50 tablas en el prompt agota la ventana de atención de un *Small Language Model* (SLM) y degrada la precisión de los `JOIN`.
3. **Riesgo de seguridad y fuga de PII (GDPR):** Permitir que un LLM genere SQL sin validación sintáctica (AST) expone la base de datos a sentencias destructivas (`DROP`, `UPDATE`, `DELETE`) y a la filtración de datos personales protegidos por el RGPD/GDPR.

Adicionalmente, el sistema debe poder entrenarse (QLoRA) y ejecutarse en producción local sobre hardware accesible (como una GPU **NVIDIA RTX 4070 de 8 GB de VRAM**) y validarse de forma determinista y rápida en entornos de CI sin GPU.

## Decisión

Diseñamos `slm-sql-guard` como una plataforma modular compuesta por tres subsistemas acoplados:

1. **Módulo 1 — Motor de Extracción Estructurada SLM (QLoRA + ONNX FP16 + Pydantic v2):**
   - Afinamiento mediante **QLoRA (NF4 de 4 bits + adaptadores de bajo rango LoRA)** sobre perfiles configurables (`Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct` y perfil `smoke-cpu` para CI).
   - Exportación del grafo a **ONNX Runtime con cuantización FP16**, logrando que el perfil de 3B parámetros ocupe ~6.1 GB de VRAM en FP16 (entrando holgadamente en 8 GB de VRAM) y que el perfil de 7B/8B opere en QLoRA 4-bit / ONNX cuantizado dentro del presupuesto de 8 GB.
   - Validación y autorreparación estructural determinista contra esquemas **Pydantic v2** para garantizar una adherencia $\ge 99\%$.

2. **Módulo 2 — Agente Analítico Text-to-SQL Blindado (50 Tablas PostgreSQL 17):**
   - **Schema Context Pruning:** Recuperación híbrida (similitud semántica + grafo de claves foráneas `FOREIGN KEY`) que selecciona únicamente las $k$ tablas relevantes de las 50 disponibles.
   - **Defensa en profundidad:** Reglas de entrada anti-inyección (estilo NeMo Guardrails) + **Parser AST determinista (`sqlglot` dialecto `postgres`)** que exige `SELECT` puro y bloquea cualquier referencia directa o indirecta a columnas PII (GDPR) + ejecución en transacción PostgreSQL `READ ONLY` con `statement_timeout`.
   - **Self-Healing SQL Loop:** Bucle autónomo que intercepta errores de ejecución de PostgreSQL (`SQLSTATE` + pista diagnóstica) y corrige la consulta en **una única iteración** sin intervención humana.

3. **Módulo 3 — Servicio FastAPI con *Dynamic Request Pooling*, Benchmarking (`p50`/`p95`) y FinOps:**
   - Agrupador asíncrono de micro-lotes (`DynamicBatcher`) en FastAPI.
   - Suite de benchmarking empírico de latencia `p50`/`p95`, consumo de VRAM/RAM y simulador de economía de servicio (proyección 10x frente a APIs comerciales).

## Consecuencias

- **Positivas:** Seguridad determinista verificable mediante AST antes de tocar PostgreSQL; cumplimiento nativo de minimización de datos (GDPR Art. 5 y 25); ejecución reproducible tanto en GPU de 8 GB como en CI sin GPU.
- **Trade-offs:** La prohibición estricta de `SELECT *` sobre tablas que contienen columnas PII exige que el generador SQL (y el reparador AST) enumere explícitamente las columnas no sensibles permitidas.
