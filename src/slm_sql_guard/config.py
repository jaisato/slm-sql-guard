"""Typed application configuration and SLM hardware profile specifications."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EnvironmentType = Literal["dev", "test", "prod"]
ModelProfileName = Literal[
    "smoke-cpu",
    "qwen2.5-3b-gpu",
    "qwen2.5-7b-gpu",
    "llama3.1-8b-gpu",
]
OnnxPrecisionType = Literal["fp16", "int4", "fp32"]


class ModelProfileSpec(BaseModel):
    """Hardware and quantization specification for a supported SLM profile."""

    profile_name: ModelProfileName
    huggingface_model_id: str
    parameter_count_billions: float = Field(gt=0)
    qlora_bits: Literal[4, 8, 16]
    lora_rank: int = Field(ge=4, le=128)
    lora_alpha: int = Field(ge=8, le=256)
    estimated_qlora_vram_gb: float = Field(ge=0.1)
    estimated_onnx_fp16_vram_gb: float = Field(ge=0.1)
    supports_8gb_vram: bool


MODEL_PROFILE_SPECS: dict[ModelProfileName, ModelProfileSpec] = {
    "smoke-cpu": ModelProfileSpec(
        profile_name="smoke-cpu",
        huggingface_model_id="HuggingFaceTB/SmolLM2-135M-Instruct",
        parameter_count_billions=0.135,
        qlora_bits=16,
        lora_rank=8,
        lora_alpha=16,
        estimated_qlora_vram_gb=0.4,
        estimated_onnx_fp16_vram_gb=0.3,
        supports_8gb_vram=True,
    ),
    "qwen2.5-3b-gpu": ModelProfileSpec(
        profile_name="qwen2.5-3b-gpu",
        huggingface_model_id="Qwen/Qwen2.5-3B-Instruct",
        parameter_count_billions=3.09,
        qlora_bits=4,
        lora_rank=16,
        lora_alpha=32,
        estimated_qlora_vram_gb=2.9,
        estimated_onnx_fp16_vram_gb=6.2,
        supports_8gb_vram=True,
    ),
    "qwen2.5-7b-gpu": ModelProfileSpec(
        profile_name="qwen2.5-7b-gpu",
        huggingface_model_id="Qwen/Qwen2.5-7B-Instruct",
        parameter_count_billions=7.61,
        qlora_bits=4,
        lora_rank=16,
        lora_alpha=32,
        estimated_qlora_vram_gb=5.4,
        estimated_onnx_fp16_vram_gb=7.6,
        supports_8gb_vram=True,
    ),
    "llama3.1-8b-gpu": ModelProfileSpec(
        profile_name="llama3.1-8b-gpu",
        huggingface_model_id="meta-llama/Llama-3.1-8B-Instruct",
        parameter_count_billions=8.03,
        qlora_bits=4,
        lora_rank=16,
        lora_alpha=32,
        estimated_qlora_vram_gb=5.8,
        estimated_onnx_fp16_vram_gb=7.9,
        supports_8gb_vram=True,
    ),
}


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables (`SLM_SQL_GUARD_*`)."""

    model_config = SettingsConfigDict(
        env_prefix="SLM_SQL_GUARD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: EnvironmentType = "dev"
    model_profile: ModelProfileName = "qwen2.5-3b-gpu"
    onnx_precision: OnnxPrecisionType = "fp16"
    vram_budget_gb: float = Field(default=8.0, gt=0.0, le=80.0)

    # PostgreSQL 17 50-table corporate schema settings
    use_live_postgres: bool = False
    database_url: str = "postgresql://slm_readonly:slm_readonly@localhost:5432/enterprise_50"
    database_admin_url: str = "postgresql://slm_admin:slm_admin@localhost:5432/enterprise_50"
    sql_statement_timeout_ms: int = Field(default=3000, ge=100, le=60000)
    sql_max_rows: int = Field(default=500, ge=1, le=10000)
    sql_max_heal_iterations: int = Field(default=1, ge=1, le=3)
    schema_pruning_top_k: int = Field(default=6, ge=1, le=20)

    # FastAPI & Dynamic Request Pooling settings
    batch_max_size: int = Field(default=8, ge=1, le=128)
    batch_max_wait_ms: float = Field(default=15.0, ge=1.0, le=1000.0)
    api_key: str = Field(default="dev-slm-sql-guard-key", min_length=8)
    artifacts_dir: Path = Path("artifacts")

    @model_validator(mode="after")
    def validate_vram_budget(self) -> Settings:
        """Ensure the selected model profile fits within the configured VRAM budget."""
        spec = MODEL_PROFILE_SPECS[self.model_profile]
        if self.vram_budget_gb < spec.estimated_qlora_vram_gb:
            msg = (
                f"Model profile '{self.model_profile}' requires at least "
                f"{spec.estimated_qlora_vram_gb:.1f} GB VRAM for QLoRA, "
                f"but vram_budget_gb is {self.vram_budget_gb:.1f} GB."
            )
            raise ValueError(msg)
        return self

    @property
    def active_profile_spec(self) -> ModelProfileSpec:
        """Return the hardware specification for the configured model profile."""
        return MODEL_PROFILE_SPECS[self.model_profile]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached instance of application settings."""
    return Settings()
