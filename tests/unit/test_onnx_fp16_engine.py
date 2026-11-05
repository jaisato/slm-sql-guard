"""Unit tests for ONNX Runtime FP16 export and >=99% Pydantic v2 adherence engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from slm_sql_guard.cli import main
from slm_sql_guard.extraction import (
    OnnxStructuredExtractor,
    QLoRATrainer,
    SyntheticDatasetGenerator,
    export_qlora_to_onnx_fp16,
)


def test_export_qlora_to_onnx_fp16_and_extract_all_tasks(tmp_path: Path) -> None:
    split = SyntheticDatasetGenerator(seed=42).generate_dataset(samples_per_task=15)
    trainer = QLoRATrainer()
    train_report = trainer.train(split, output_dir=tmp_path, steps=25)

    onnx_path = tmp_path / "model_fp16.onnx"
    export_report = export_qlora_to_onnx_fp16(
        Path(train_report.adapter_weights_path),
        onnx_path,
    )
    assert onnx_path.exists()
    assert export_report.precision == "fp16"
    assert export_report.compression_ratio == 2.0
    assert export_report.max_abs_quantization_diff < 0.01

    extractor = OnnxStructuredExtractor(
        onnx_model_path=onnx_path,
        adapter_npz_path=Path(train_report.adapter_weights_path),
    )

    for sample in split.test:
        res = extractor.extract(sample.source_text)
        assert res.pydantic_valid is True
        assert res.task_type == sample.task_type
        assert res.onnx_precision == "fp16"

    benchmark = extractor.evaluate_pydantic_adherence(split.test, inject_drift_ratio=0.25)
    assert benchmark.pydantic_adherence_rate >= 0.99
    assert benchmark.meets_99pct_sla is True
    assert benchmark.valid_after_repair == benchmark.total_samples
    assert benchmark.valid_after_repair > benchmark.valid_first_pass


def test_repair_candidate_payload_covers_contract_and_incident(tmp_path: Path) -> None:
    split = SyntheticDatasetGenerator(seed=11).generate_dataset(samples_per_task=8)
    trainer = QLoRATrainer()
    train_report = trainer.train(split, output_dir=tmp_path, steps=15)
    onnx_path = tmp_path / "model_fp16.onnx"
    export_qlora_to_onnx_fp16(Path(train_report.adapter_weights_path), onnx_path)
    extractor = OnnxStructuredExtractor(onnx_path, Path(train_report.adapter_weights_path))

    contract_sample = next(s for s in split.test if s.task_type == "b2b_contract")
    noisy_contract = json.loads(contract_sample.target_json)
    noisy_contract["unexpected_extra_field"] = "should_be_stripped"
    res_contract = extractor.extract(
        contract_sample.source_text,
        task_type="b2b_contract",
        raw_candidate=noisy_contract,
    )
    assert res_contract.repaired is True
    assert res_contract.pydantic_valid is True

    inc_sample = next(s for s in split.test if s.task_type == "incident_report")
    noisy_inc = json.loads(inc_sample.target_json)
    noisy_inc["unexpected_extra_field"] = "should_be_stripped"
    res_inc = extractor.extract(
        inc_sample.source_text,
        task_type="incident_report",
        raw_candidate=noisy_inc,
    )
    assert res_inc.repaired is True
    assert res_inc.pydantic_valid is True


def test_cli_export_onnx_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["export-onnx", "--output-dir", str(tmp_path)])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["export"]["precision"] == "fp16"
    assert payload["adherence_benchmark"]["meets_99pct_sla"] is True
    assert payload["adherence_benchmark"]["pydantic_adherence_rate"] >= 0.99
