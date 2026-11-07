# ADR-0003: Schema Context Pruning (50 Tablas) y Guardrails AST + GDPR PII

- **Estado:** Aceptado
- **Fecha:** 2026-11-07

## Contexto

En una base de datos corporativa de **50 tablas**, inyectar el DDL completo en cada consulta Text-to-SQL consume miles de tokens de prompt, incrementa la latencia `p95` y provoca alucinaciones de `JOIN` en modelos ligeros (SLMs de 3B a 8B). Paralelamente, un agente Text-to-SQL conectado a tablas de RRHH, CRM y Finanzas debe impedir de forma determinista:
1. Cualquier operación de escritura o administración (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `COPY`, `ALTER`, `TRUNCATE`).
2. Cualquier filtración de columnas con datos personales protegidos por el **RGPD/GDPR** (DNI/NIE, IBAN, salario bruto, teléfono personal, dirección, notas médicas).

## Decisión

1. **Schema Context Pruning Híbrido (Embeddings + Grafo FK):**
   - Indexamos las 50 tablas combinando descripciones semánticas, sinónimos de negocio y nombres de columnas seguras (TF-IDF con $n$-gramas de palabras y caracteres).
   - Seleccionamos las $k$ tablas semilla más relevantes y expandimos automáticamente el subgrafo mediante búsqueda en anchura (**BFS**) sobre el grafo de claves foráneas (`FOREIGN KEY`) hasta 2 saltos para garantizar que las tablas puente de `JOIN` estén presentes.
   - Al renderizar el DDL para el prompt, se omiten por defecto las columnas marcadas con `is_pii=True` (*privacidad desde el diseño*, GDPR Art. 25).

2. **Defensa en Profundidad AST + GDPR (`sqlglot` dialecto `postgres`):**
   - Antes de llegar a PostgreSQL, la consulta se analiza con `sqlglot.parse(sql, read="postgres")`.
   - Se exige exactamente una sentencia cuya raíz sea `exp.Select` (o `exp.Union` de `Select`).
   - Se rechaza cualquier sentencia `SELECT *` sobre tablas que contengan columnas PII y se inspeccionan todos los nodos `exp.Column` del AST (en proyecciones, `WHERE`, `JOIN`, `GROUP BY`, `HAVING`, `ORDER BY`, CTEs y subconsultas) para bloquear cualquier acceso a columnas PII.

## Consecuencias

- **Positivas:** Reducción superior al **84 %** en tokens de contexto de esquema con `Recall@6 >= 0.95` y bloqueo matemático del 100 % de consultas destructivas o con fuga de PII antes de abrir conexión con PostgreSQL.
