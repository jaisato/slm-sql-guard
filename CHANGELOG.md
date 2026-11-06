# Changelog

Todos los cambios relevantes de este proyecto se documentan en este archivo siguiendo [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y [Semantic Versioning](https://semver.org/lang/es/).

## [Unreleased]

### Security
- `transformers` 4.57.6 → 5.22.1 en `uv.lock` (extra `gpu`, restricción `>=5.10.0`) para cerrar las alertas de Dependabot GHSA-69w3-r845-3855, GHSA-29pf-2h5f-8g72, GHSA-fgcw-684q-jj6r, GHSA-xrqw-3rrv-vx5w y GHSA-x9r9-c232-4q39; arrastra `tokenizers` 0.23.3 y `huggingface-hub` 1.33.0.

### Removed
- `optimum[onnxruntime]` del extra `gpu`: su único backend publicado (`optimum-onnx` 0.1.0) exige `transformers<4.58` y el código no lo importa; la exportación ONNX FP16 usa `onnx` + `onnxruntime` directamente.

## [0.1.0] - 2026-11-05

### Added
- Inicialización del proyecto `slm-sql-guard`, configuración tipada con `pydantic-settings` para perfiles SLM en GPU de 8 GB VRAM (`qwen2.5-3b-gpu`, `qwen2.5-7b-gpu`, `llama3.1-8b-gpu`) y CPU/CI (`smoke-cpu`), CLI base y `ADR-0001`.
