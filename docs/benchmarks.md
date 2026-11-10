# Metodología y Resultados de Benchmarking y FinOps

Todos los resultados de este documento son reproducibles ejecutando:

```bash
make bench
```

El script [`scripts/run_benchmarks.py`](../scripts/run_benchmarks.py) genera los informes auditables en `artifacts/benchmarks/latest_benchmark.json` y `artifacts/benchmarks/latest_finops.json`.

---

## 1. Convergencia QLoRA y Adherencia Estructural ONNX FP16 (`NVIDIA GeForce RTX 4070 Laptop GPU, 8,188 MiB VRAM`)

![QLoRA Convergence & 8 GB VRAM Footprint](assets/qlora_loss_convergence.svg)

1. **Separación estricta sin fuga de datos (*Zero Data Leakage*):** el vocabulario y las estadísticas de escalado se ajustan exclusivamente sobre `split.train` antes de evaluar `split.val` y `split.test`.
2. **Adaptación de bajo rango (`QLoRA`):** optimización de matrices $B \in \mathbb{R}^{d \times r}$ y $A \in \mathbb{R}^{r \times k}$ ($r=16, \alpha=32$) con descenso monótono verificable en `train_loss` y `val_loss` en los tres perfiles GPU de 8 GB (`qwen2.5-3b-gpu`: `-83.70 %`, `qwen2.5-7b-gpu`: `-85.94 %`, `llama3.1-8b-gpu`: `-80.26 %`).
3. **Exportación FP16 (`onnx_engine.py`):** fusión exacta $W_{\text{merged}} = W_0 + \frac{\alpha}{r}BA$, cuantización a IEEE 754 `TensorProto.FLOAT16` (diferencia absoluta máxima $\le 2.96 \times 10^{-4}$), verificación formal con `onnx.checker.check_model` y validación/reparación determinista contra **Pydantic v2**, alcanzando **100 % de adherencia estructural** (objetivo de diseño $\ge 99\%$) incluso bajo inyección deliberada de deriva aritmética del 15 % en líneas de factura y pedidos.

---

## 2. Rendimiento de *Dynamic Request Pooling* (`p50` / `p95` / `p99`)

![Latency Distribution & Dynamic Request Pooling](assets/pooling_and_sql_latency.svg)

En concurrencia asíncrona (`48` peticiones simultáneas, `batch_max_size = 8`, `batch_max_wait_ms = 10.0`):

- **Ruta asíncrona sin pooling (`Semaphore(1)` + `batch=1`):** `p50 = 9.722 ms`, `p95 = 16.980 ms`, throughput `2,568.05 req/s`.
- **Ruta con `DynamicBatcher` + `extract_batch` vectorizado:** `p50 = 0.069 ms`, `p95 = 0.155 ms`, `p99 = 0.221 ms`, throughput **`7,656.36 req/s`** (**`2.98x` de aceleración**).
- **Huella de memoria:** `108.51 MiB` de RSS en proceso Python y perfiles GPU calibrados dentro del techo estricto de **8.0 GB de VRAM** (`5.4 GB` entrenamiento QLoRA / `6.8 GB` inferencia ONNX FP16 para `qwen2.5-7b-gpu`).

---

## 3. Efectividad del Pipeline Text-to-SQL sobre 50 Tablas

- **Reducción de contexto (`SchemaContextPruner`):** media de **87.11 % menos tokens** enviados al modelo respecto al DDL completo de las 50 tablas, con `p50 = 1.063 ms`.
- **Seguridad AST + GDPR (`SqlGuardrailEngine`):** **100 % de precisión** bloqueando sentencias destructivas, funciones prohibidas, `SELECT *` sobre tablas sensibles y accesos directos o indirectos a columnas PII en `p50 = 0.242 ms`.
- **Autocuración en 1 iteración (`SelfHealingSqlAgent`):** **100 % de tasa de recuperación** en una sola iteración tanto sobre el simulador de catálogo como sobre **PostgreSQL 17 real** para errores `42703`, `42702` y `42803`.

---

## 4. Simulación FinOps (`1x` = 100,000 req/mes vs `10x` = 1,000,000 req/mes)

![FinOps TCO Comparison at 10x Scale](assets/finops_tco_10x.svg)

Asumiendo el perfil de carga corporativo (`4,200` tokens de entrada sin podar vs `680` tokens podados, `240` tokens de salida y `12 %` de tasa de reintento por autocuración):

- **Doble palanca de ahorro:**
  1. Solo aplicar `Schema Context Pruning` reduce el coste en APIs comerciales en un **68.2 %** (de `$14,448/mes` a `$4,592/mes` en GPT-4o a escala `10x`).
  2. Sustituir la API comercial por inferencia propia en `ONNX Runtime FP16` con *Dynamic Request Pooling* reduce el coste mensual a **`$265/mes`** en nodo cloud GPU dedicado (**98.17 % de ahorro total** frente al baseline sin podar y **94.23 %** frente al baseline podado) o **`$95/mes`** en estación de trabajo RTX 4070 de 8 GB amortizada (**99.34 % de ahorro**), eliminando por completo el egreso externo de datos sujetos a GDPR.
