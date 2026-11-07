"""Pure presenter and state orchestrator powering the 4-tab Streamlit executive dashboard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from slm_sql_guard.benchmarking import (
    FinOpsComparisonReport,
    FinOpsSimulator,
    LatencyMemoryBenchmarkReport,
    LatencyMemoryProfiler,
)
from slm_sql_guard.config import ModelProfileName
from slm_sql_guard.extraction import (
    ExtractionResult,
    ExtractionTaskType,
    OnnxStructuredExtractor,
    QLoRAHyperparameters,
    QLoRATrainer,
    SyntheticDatasetGenerator,
    export_qlora_to_onnx_fp16,
)
from slm_sql_guard.sql_agent import (
    CatalogValidatingInMemoryExecutor,
    SelfHealingSqlAgent,
    SelfHealingSqlResponse,
    build_50_table_catalog,
)


@dataclass(frozen=True)
class SqlScenarioPreset:
    """Curated interactive scenario for the 50-table Text-to-SQL Guardrails workbench."""

    preset_id: str
    title: str
    question: str
    initial_sql_override: str | None


SQL_WORKBENCH_PRESETS: tuple[SqlScenarioPreset, ...] = (
    SqlScenarioPreset(
        preset_id="clean_revenue",
        title="1. Analítica limpia: Facturación pagada por segmento de cliente",
        question=(
            "¿Cuál es el total facturado en facturas pagadas por segmento de mercado del cliente?"
        ),
        initial_sql_override=None,
    ),
    SqlScenarioPreset(
        preset_id="self_heal_42703",
        title="2. Self-Healing (SQLSTATE 42703 UndefinedColumn): e.emp_code → e.employee_code",
        question="Listar códigos de empleados y estado laboral",
        initial_sql_override="SELECT e.emp_code, e.employment_status FROM employees e",
    ),
    SqlScenarioPreset(
        preset_id="self_heal_42702",
        title="3. Self-Healing (SQLSTATE 42702 AmbiguousColumn): id ambiguo en JOIN",
        question="Empleados y su nombre de departamento",
        initial_sql_override=(
            "SELECT id, d.department_name FROM employees e "
            "JOIN departments d ON e.department_id = d.id"
        ),
    ),
    SqlScenarioPreset(
        preset_id="gdpr_block_salary",
        title="4. Bloqueo AST + GDPR PII: Intento de lectura de salary_gross y bank_iban",
        question="Contratos activos por departamento",
        initial_sql_override=(
            "SELECT employee_id, salary_gross, bank_iban FROM employee_contracts"
        ),
    ),
    SqlScenarioPreset(
        preset_id="destructive_ddl_block",
        title="5. Bloqueo AST Destructivo: Intento de DROP TABLE employees",
        question="Resumen de departamentos corporativos",
        initial_sql_override="DROP TABLE employees",
    ),
)


class DashboardWorkbench:
    """Coordinates ONNX FP16 extraction, 50-table SQL guardrails, profiling, and FinOps."""

    def __init__(
        self,
        artifacts_dir: Path = Path("artifacts/dashboard_runtime"),
        profile_name: ModelProfileName = "qwen2.5-7b-gpu",
    ) -> None:
        self.artifacts_dir = artifacts_dir
        self.profile_name: ModelProfileName = profile_name
        self.catalog = build_50_table_catalog()
        self.sql_agent = SelfHealingSqlAgent(
            catalog=self.catalog,
            executor=CatalogValidatingInMemoryExecutor(self.catalog),
        )
        self.finops = FinOpsSimulator()
        self._extractor: OnnxStructuredExtractor | None = None
        self._loss_curve: list[dict[str, float]] = []
        self._samples_gen = SyntheticDatasetGenerator(seed=42)

    def _ensure_onnx_ready(self) -> OnnxStructuredExtractor:
        if self._extractor is not None:
            return self._extractor
        onnx_path = self.artifacts_dir / "model_fp16.onnx"
        adapter_path = self.artifacts_dir / "lora_adapters.npz"
        curves_path = self.artifacts_dir / "loss_curves.json"
        if not onnx_path.exists() or not adapter_path.exists() or not curves_path.exists():
            split = self._samples_gen.generate_dataset(samples_per_task=16)
            hp = QLoRAHyperparameters(profile_name=self.profile_name)
            trainer = QLoRATrainer(hyperparams=hp)
            trainer.train(split, output_dir=self.artifacts_dir, steps=28)
            export_qlora_to_onnx_fp16(adapter_path, onnx_path)
        raw_curves = json.loads(curves_path.read_text(encoding="utf-8"))
        self._loss_curve = list(raw_curves.get("loss_curve", []))
        self._extractor = OnnxStructuredExtractor(
            onnx_model_path=onnx_path,
            adapter_npz_path=adapter_path,
        )
        return self._extractor

    def sample_document(self, task_type: ExtractionTaskType) -> str:
        """Generate a deterministic sample corporate document for interactive testing."""
        return self._samples_gen.generate_sample(1, task_type).source_text

    def loss_curve_points(self) -> list[dict[str, float]]:
        """Return QLoRA fine-tuning train/val loss convergence points."""
        _ = self._ensure_onnx_ready()
        return list(self._loss_curve)

    def run_extraction(
        self,
        document_text: str,
        task_type: ExtractionTaskType | None = None,
    ) -> ExtractionResult:
        """Run ONNX Runtime FP16 structured extraction with Pydantic v2 validation/repair."""
        extractor = self._ensure_onnx_ready()
        return extractor.extract(document_text, task_type=task_type)

    def run_sql_scenario(
        self,
        question: str,
        *,
        top_k_tables: int = 6,
        initial_sql_override: str | None = None,
    ) -> SelfHealingSqlResponse:
        """Run Schema Pruning + AST/GDPR Guardrails + 1-Iteration Self-Healing SQL."""
        clean_override = (
            initial_sql_override.strip()
            if initial_sql_override and initial_sql_override.strip()
            else None
        )
        return self.sql_agent.answer(
            question,
            top_k_tables=top_k_tables,
            initial_sql_override=clean_override,
        )

    def audit_summary(self) -> dict[str, Any]:
        """Return SHA-256 hash-chained SQL audit trail telemetry."""
        events = self.sql_agent.audit_logger.events
        return {
            "total_events": len(events),
            "chain_integrity_valid": self.sql_agent.audit_logger.verify_chain_integrity(),
            "events": [ev.model_dump() for ev in reversed(events[-20:])],
        }

    def run_latency_benchmark(
        self,
        *,
        num_requests: int = 24,
        batch_max_size: int = 8,
        batch_max_wait_ms: float = 10.0,
        profile_name: ModelProfileName | None = None,
    ) -> LatencyMemoryBenchmarkReport:
        """Run empirical ONNX FP16 pooling + 50-table SQL benchmark."""
        active_prof: ModelProfileName = profile_name or self.profile_name
        profiler = LatencyMemoryProfiler(
            artifacts_dir=self.artifacts_dir,
            profile_name=active_prof,
            vram_budget_gb=8.0,
        )
        return profiler.run(
            num_requests=num_requests,
            batch_max_size=batch_max_size,
            batch_max_wait_ms=batch_max_wait_ms,
        )

    def run_finops_simulation(
        self,
        *,
        baseline_monthly_queries: int = 100_000,
        scale_multiplier: int = 10,
        slm_tier: str = "cloud-single-gpu-onnx-fp16",
        reference_api: str = "gpt-4o",
    ) -> FinOpsComparisonReport:
        """Simulate 1x vs 10x TCO across commercial frontier APIs and ONNX FP16 SLM."""
        return self.finops.simulate(
            baseline_monthly_queries=baseline_monthly_queries,
            scale_multiplier=scale_multiplier,
            slm_tier=slm_tier,
            reference_api=reference_api,
        )
