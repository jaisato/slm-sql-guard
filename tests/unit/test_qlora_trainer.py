"""Unit tests for QLoRA low-rank adapter training and loss convergence curves."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from slm_sql_guard.cli import main
from slm_sql_guard.extraction import (
    QLoRAHyperparameters,
    QLoRATrainer,
    SyntheticDatasetGenerator,
)


def test_qlora_hyperparameters_from_yaml() -> None:
    cfg_path = Path("configs/qlora_config.yaml")
    hp = QLoRAHyperparameters.from_yaml(cfg_path)
    assert hp.profile_name == "qwen2.5-3b-gpu"
    assert hp.qlora_bits == 4
    assert hp.lora_rank == 16
    assert hp.lora_alpha == 32
    assert "q_proj" in hp.target_modules


def test_qlora_trainer_rejects_exceeding_vram_budget() -> None:
    hp = QLoRAHyperparameters(profile_name="llama3.1-8b-gpu")
    with pytest.raises(ValueError, match="exceeding budget"):
        QLoRATrainer(hyperparams=hp, vram_budget_gb=2.0)


def test_qlora_trainer_featurize_requires_fitted_vocab() -> None:
    trainer = QLoRATrainer()
    with pytest.raises(RuntimeError, match="Vocabulary not fitted"):
        trainer.featurize_texts(["sample text"])


def test_qlora_trainer_converges_and_saves_adapters_and_curves(tmp_path: Path) -> None:
    dataset = SyntheticDatasetGenerator(seed=42).generate_dataset(samples_per_task=16)
    hp = QLoRAHyperparameters(profile_name="qwen2.5-3b-gpu", lora_rank=16, lora_alpha=32)
    trainer = QLoRATrainer(hyperparams=hp, vram_budget_gb=8.0)

    report = trainer.train(dataset, output_dir=tmp_path, steps=30)
    assert report.converged is True
    assert report.final_train_loss < report.initial_train_loss
    assert report.final_val_loss < report.initial_val_loss
    assert report.loss_reduction_pct > 25.0
    assert report.val_schema_routing_accuracy >= 0.90
    assert report.peak_vram_gb <= 8.0
    assert len(report.loss_curve) == 30
    assert Path(report.adapter_weights_path).exists()
    assert Path(report.loss_curves_path).exists()


def test_cli_train_qlora_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(
        [
            "train-qlora",
            "--config",
            "configs/qlora_config.yaml",
            "--steps",
            "20",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["converged"] is True
    assert payload["profile_name"] == "qwen2.5-3b-gpu"
