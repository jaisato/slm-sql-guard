# ADR-0002: Pipeline de Afinamiento QLoRA (4-bit NF4) y Cuantización ONNX FP16

- **Estado:** Aceptado
- **Fecha:** 2026-11-05

## Contexto

El entrenamiento completo (*full fine-tuning*) de un *Small Language Model* de 3B a 8B parámetros en FP16/BF16 exige entre 28 GB y 64 GB de VRAM (pesos + gradientes + estados de AdamW), lo que impide ejecutarlo en estaciones de trabajo o nodos de inferencia de un único GPU de 8 GB de VRAM (como una NVIDIA RTX 4070). Asimismo, el servicio de inferencia debe alcanzar una adherencia $\ge 99\%$ a esquemas Pydantic v2 complejos con latencia `p95` acotada.

## Decisión

1. **Adaptación de Bajo Rango Cuantizada (QLoRA):**
   - Congelamos el modelo base cuantizado en **4 bits NormalFloat (`nf4`)** con doble cuantización (*double quantization*), reduciendo la huella de los pesos base a ~2.1 GB (en `Qwen2.5-3B-Instruct`) o ~4.6 GB (en `Qwen2.5-7B-Instruct` / `Llama-3.1-8B-Instruct`).
   - Entrenamos únicamente adaptadores de bajo rango $\Delta W = \frac{\alpha}{r} B A$ con rango $r = 16$, $\alpha = 32$ sobre los módulos lineales de atención y MLP (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
   - Separamos estrictamente los splits `train`, `val` y `test` **antes** de ajustar el vectorizador de características y los pesos de los adaptadores (evitando *data leakage*).

2. **Registro de Curvas de Convergencia de Pérdida:**
   - En cada paso de optimización se registran `train_loss`, `val_loss`, `learning_rate`, `grad_norm` y `vram_allocated_gb`, persistiendo el artefacto `loss_curves.json` para auditoría y visualización.

3. **Exportación a ONNX Runtime en FP16:**
   - Una vez entrenados los adaptadores $B, A$, se fusionan en el grafo lineal ($W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$), se convierten los tensores a precisión **IEEE 754 FP16 (`TensorProto.FLOAT16`)** y se exporta un grafo `.onnx` ejecutable en `onnxruntime` (`CUDAExecutionProvider` / `CPUExecutionProvider`).

## Consecuencias

- **Positivas:** Reducción de >75 % en uso de VRAM durante el entrenamiento, convergencia verificable en curvas de pérdida y artefacto `.onnx` autocontenido en FP16 para producción.
- **Negativas:** Requiere una etapa explícita de fusión de adaptadores antes de exportar el grafo ONNX.
