"""SLM Structured Extraction Engine, Guardrailed Text-to-SQL Agent & Latency/FinOps Benchmarking."""

from slm_sql_guard.config import MODEL_PROFILE_SPECS, ModelProfileSpec, Settings, get_settings

__version__ = "0.1.0"

__all__ = [
    "MODEL_PROFILE_SPECS",
    "ModelProfileSpec",
    "Settings",
    "__version__",
    "get_settings",
]
