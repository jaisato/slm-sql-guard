"""Unit tests for typed configuration, VRAM budget validation, and CLI commands."""

from __future__ import annotations

import json

import pytest

from slm_sql_guard import MODEL_PROFILE_SPECS, Settings, __version__, get_settings
from slm_sql_guard.cli import main


def test_default_settings_and_cached_helper() -> None:
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.environment == "dev"
    assert settings.model_profile == "qwen2.5-3b-gpu"
    assert settings.onnx_precision == "fp16"
    assert settings.vram_budget_gb == 8.0
    assert settings.sql_max_heal_iterations == 1
    assert settings.schema_pruning_top_k == 6
    assert settings.active_profile_spec.huggingface_model_id == "Qwen/Qwen2.5-3B-Instruct"
    assert settings.active_profile_spec.supports_8gb_vram is True


@pytest.mark.parametrize(
    "profile_name",
    ["smoke-cpu", "qwen2.5-3b-gpu", "qwen2.5-7b-gpu", "llama3.1-8b-gpu"],
)
def test_all_profiles_fit_in_8gb_vram(profile_name: str) -> None:
    spec = MODEL_PROFILE_SPECS[profile_name]  # type: ignore[index]
    assert spec.supports_8gb_vram is True
    assert spec.estimated_qlora_vram_gb <= 8.0
    assert spec.estimated_onnx_fp16_vram_gb <= 8.0
    settings = Settings(model_profile=profile_name, vram_budget_gb=8.0)  # type: ignore[arg-type]
    assert settings.active_profile_spec.profile_name == profile_name


def test_vram_budget_validation_rejects_insufficient_vram() -> None:
    with pytest.raises(ValueError, match="requires at least"):
        Settings(model_profile="llama3.1-8b-gpu", vram_budget_gb=2.0)


def test_cli_info_outputs_json(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["info", "--profile", "qwen2.5-7b-gpu"])
    assert exit_code == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["version"] == __version__
    assert data["active_profile"]["profile_name"] == "qwen2.5-7b-gpu"
    assert "llama3.1-8b-gpu" in data["supported_profiles"]


def test_cli_config_check_success_and_failure(capsys: pytest.CaptureFixture[str]) -> None:
    ok_code = main(["config-check", "--vram-gb", "8.0"])
    assert ok_code == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["valid"] is True

    fail_code = main(["config-check", "--vram-gb", "1.0"])
    assert fail_code == 2
    fail_payload = json.loads(capsys.readouterr().out)
    assert fail_payload["valid"] is False
    assert "requires at least" in fail_payload["error"]
