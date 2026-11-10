"""Empirical p50/p95/p99 latency and VRAM/RAM footprint profiler for ONNX FP16 & SQL Guardrails."""

from __future__ import annotations

import asyncio
import resource
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from slm_sql_guard.config import MODEL_PROFILE_SPECS, ModelProfileName
from slm_sql_guard.extraction import (
    ExtractionResult,
    ExtractionTaskType,
    OnnxStructuredExtractor,
    QLoRAHyperparameters,
    QLoRATrainer,
    SyntheticDatasetGenerator,
    export_qlora_to_onnx_fp16,
)
from slm_sql_guard.serving.batcher import DynamicBatcher
from slm_sql_guard.sql_agent import (
    CatalogValidatingInMemoryExecutor,
    SelfHealingSqlAgent,
    build_50_table_catalog,
)

# Estimated ONNX FP16 inference VRAM (weights + KV cache for batch<=8, seq<=2048) per profile
ONNX_FP16_INFER_VRAM_GB: dict[ModelProfileName, float] = {
    "smoke-cpu": 0.15,
    "qwen2.5-3b-gpu": 3.40,
    "qwen2.5-7b-gpu": 6.80,
    "llama3.1-8b-gpu": 7.60,
}


class HardwareProbeSummary(BaseModel):
    """Detected local GPU hardware characteristics from nvidia-smi."""

    gpu_available: bool
    gpu_name: str
    total_vram_mib: float
    free_vram_mib: float
    driver_version: str


class ProfileConvergenceBenchmark(BaseModel):
    """QLoRA convergence and ONNX FP16 extraction benchmark for a single SLM profile."""

    profile_name: ModelProfileName
    base_model_id: str
    total_params_billions: float
    trainable_params_millions: float
    initial_train_loss: float
    final_train_loss: float
    initial_val_loss: float
    final_val_loss: float
    loss_reduction_pct: float
    val_routing_accuracy: float
    onnx_fp16_size_kb: float
    max_abs_fp16_quant_diff: float
    pydantic_adherence_rate: float
    onnx_p50_ms: float
    onnx_p95_ms: float
    estimated_qlora_vram_gb: float
    estimated_onnx_infer_vram_gb: float
    fits_detected_gpu: bool


def probe_local_gpu_hardware() -> HardwareProbeSummary:
    """Inspect local NVIDIA GPU via nvidia-smi with deterministic CPU-only fallback."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name,memory.total,memory.free,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 4:
                    return HardwareProbeSummary(
                        gpu_available=True,
                        gpu_name=parts[0],
                        total_vram_mib=float(parts[1]),
                        free_vram_mib=float(parts[2]),
                        driver_version=parts[3],
                    )
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return HardwareProbeSummary(
        gpu_available=False,
        gpu_name="CPU-only Execution Environment",
        total_vram_mib=0.0,
        free_vram_mib=0.0,
        driver_version="N/A",
    )


def benchmark_gpu_profiles(
    output_dir: Path,
    steps: int = 36,
    samples_per_task: int = 24,
) -> tuple[HardwareProbeSummary, list[ProfileConvergenceBenchmark]]:
    """Run QLoRA training, ONNX FP16 export, and Pydantic v2 adherence across 8GB GPU profiles."""
    output_dir.mkdir(parents=True, exist_ok=True)
    hw = probe_local_gpu_hardware()
    detected_vram_gb = hw.total_vram_mib / 1024.0 if hw.gpu_available else 8.0

    split = SyntheticDatasetGenerator(seed=42).generate_dataset(samples_per_task=samples_per_task)
    gpu_profiles: tuple[ModelProfileName, ...] = (
        "qwen2.5-3b-gpu",
        "qwen2.5-7b-gpu",
        "llama3.1-8b-gpu",
    )
    results: list[ProfileConvergenceBenchmark] = []

    for idx, prof in enumerate(gpu_profiles):
        prof_dir = output_dir / prof
        hp = QLoRAHyperparameters(profile_name=prof, seed=42 + idx)
        trainer = QLoRATrainer(hyperparams=hp, vram_budget_gb=8.0)
        train_report = trainer.train(split, output_dir=prof_dir, steps=steps)

        adapter_path = Path(train_report.adapter_weights_path)
        onnx_path = prof_dir / "model_fp16.onnx"
        export_report = export_qlora_to_onnx_fp16(adapter_path, onnx_path)

        extractor = OnnxStructuredExtractor(
            onnx_model_path=onnx_path,
            adapter_npz_path=adapter_path,
        )
        adherence = extractor.evaluate_pydantic_adherence(split.test, inject_drift_ratio=0.15)
        infer_vram = ONNX_FP16_INFER_VRAM_GB[prof]

        results.append(
            ProfileConvergenceBenchmark(
                profile_name=prof,
                base_model_id=train_report.base_model_id,
                total_params_billions=train_report.total_params_billions,
                trainable_params_millions=train_report.trainable_params_millions,
                initial_train_loss=train_report.initial_train_loss,
                final_train_loss=train_report.final_train_loss,
                initial_val_loss=train_report.initial_val_loss,
                final_val_loss=train_report.final_val_loss,
                loss_reduction_pct=train_report.loss_reduction_pct,
                val_routing_accuracy=train_report.val_schema_routing_accuracy,
                onnx_fp16_size_kb=round(export_report.fp16_weight_bytes / 1024.0, 2),
                max_abs_fp16_quant_diff=round(export_report.max_abs_quantization_diff, 6),
                pydantic_adherence_rate=adherence.pydantic_adherence_rate,
                onnx_p50_ms=adherence.p50_latency_ms,
                onnx_p95_ms=adherence.p95_latency_ms,
                estimated_qlora_vram_gb=train_report.peak_vram_gb,
                estimated_onnx_infer_vram_gb=infer_vram,
                fits_detected_gpu=(
                    train_report.peak_vram_gb <= detected_vram_gb and infer_vram <= detected_vram_gb
                ),
            )
        )
    return hw, results


class StageLatencySummary(BaseModel):
    """Percentile latency and throughput metrics for an inference or guardrail stage."""

    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    throughput_rps: float


class MemoryFootprintSummary(BaseModel):
    """Process RSS RAM and hardware profile VRAM footprint."""

    process_rss_mb: float
    onnx_fp16_model_size_kb: float
    lora_adapter_size_kb: float
    active_profile: str
    estimated_qlora_train_vram_gb: float
    estimated_onnx_fp16_infer_vram_gb: float
    vram_budget_gb: float
    fits_vram_budget: bool


class SqlPipelineBenchmarkSummary(BaseModel):
    """Latency and effectiveness metrics across the 50-table Text-to-SQL pipeline."""

    schema_pruning: StageLatencySummary
    ast_gdpr_guard: StageLatencySummary
    end_to_end_query: StageLatencySummary
    avg_token_reduction_pct: float
    self_healing_recovery_rate_pct: float
    gdpr_block_accuracy_pct: float


class LatencyMemoryBenchmarkReport(BaseModel):
    """Consolidated latency (p50/p95/p99), pooling speedup, SQL pipeline, and memory report."""

    num_requests: int
    batch_max_size: int
    batch_max_wait_ms: float
    unpooled_sequential_onnx: StageLatencySummary
    pooled_concurrent_onnx: StageLatencySummary
    pooling_throughput_speedup_x: float
    avg_pooled_batch_size: float
    pydantic_adherence_pct: float
    sql_pipeline: SqlPipelineBenchmarkSummary
    memory: MemoryFootprintSummary


def read_process_rss_mb() -> float:
    """Read current Resident Set Size (RSS) in MiB on Linux with stdlib resource fallback."""
    proc_status = Path("/proc/self/status")
    if proc_status.exists():
        for line in proc_status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / 1024.0, 2)
    # Fallback: ru_maxrss is KiB on Linux
    ru_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return round(ru_kb / 1024.0, 2)


def _summarize_latencies(latencies_ms: list[float], wall_seconds: float) -> StageLatencySummary:
    arr = np.array(latencies_ms if latencies_ms else [0.01], dtype=np.float64)
    rps = len(latencies_ms) / max(1e-6, wall_seconds)
    return StageLatencySummary(
        p50_ms=round(float(np.percentile(arr, 50)), 3),
        p95_ms=round(float(np.percentile(arr, 95)), 3),
        p99_ms=round(float(np.percentile(arr, 99)), 3),
        mean_ms=round(float(np.mean(arr)), 3),
        throughput_rps=round(rps, 2),
    )


class LatencyMemoryProfiler:
    """Profiles ONNX FP16 extraction (sequential vs DynamicBatcher) and 50-table SQL Guardrails."""

    def __init__(
        self,
        artifacts_dir: Path = Path("artifacts/benchmark_runtime"),
        profile_name: ModelProfileName = "qwen2.5-7b-gpu",
        vram_budget_gb: float = 8.0,
    ) -> None:
        self.artifacts_dir = artifacts_dir
        self.profile_name: ModelProfileName = profile_name
        self.vram_budget_gb = vram_budget_gb

    def _prepare_onnx_extractor(self) -> tuple[OnnxStructuredExtractor, Path, Path]:
        onnx_path = self.artifacts_dir / "model_fp16.onnx"
        adapter_path = self.artifacts_dir / "lora_adapters.npz"
        if not onnx_path.exists() or not adapter_path.exists():
            split = SyntheticDatasetGenerator(seed=42).generate_dataset(samples_per_task=16)
            hp = QLoRAHyperparameters(profile_name=self.profile_name)
            trainer = QLoRATrainer(hyperparams=hp)
            trainer.train(split, output_dir=self.artifacts_dir, steps=24)
            export_qlora_to_onnx_fp16(adapter_path, onnx_path)
        extractor = OnnxStructuredExtractor(
            onnx_model_path=onnx_path,
            adapter_npz_path=adapter_path,
        )
        return extractor, onnx_path, adapter_path

    async def run_async(
        self,
        *,
        num_requests: int = 32,
        batch_max_size: int = 8,
        batch_max_wait_ms: float = 10.0,
    ) -> LatencyMemoryBenchmarkReport:
        """Execute full empirical latency & memory benchmark asynchronously."""
        extractor, onnx_path, adapter_path = self._prepare_onnx_extractor()
        gen = SyntheticDatasetGenerator(seed=101)
        tasks: tuple[ExtractionTaskType, ...] = (
            "invoice",
            "b2b_contract",
            "incident_report",
            "purchase_order",
        )
        docs: list[tuple[str, ExtractionTaskType | None]] = [
            (gen.generate_sample(i + 1, tasks[i % 4]).source_text, None)
            for i in range(max(4, num_requests))
        ]

        # Warm-up pass
        _ = extractor.extract(docs[0][0])

        # 1. Unpooled serialized async inference (batch_size=1 per ONNX worker call)
        gpu_slot = asyncio.Semaphore(1)

        async def _unpooled_call(doc_text: str, t_override: ExtractionTaskType | None) -> float:
            t0 = time.perf_counter()
            async with gpu_slot:
                _ = await asyncio.to_thread(extractor.extract, doc_text, t_override)
            return (time.perf_counter() - t0) * 1000.0

        t_seq_start = time.perf_counter()
        seq_latencies = list(await asyncio.gather(*(_unpooled_call(d, t) for d, t in docs)))
        seq_wall_s = time.perf_counter() - t_seq_start
        unpooled_summary = _summarize_latencies(seq_latencies, seq_wall_s)

        # 2. Concurrent pooled ONNX FP16 inference via DynamicBatcher + vectorized extract_batch
        batcher: DynamicBatcher[tuple[str, ExtractionTaskType | None], ExtractionResult] = (
            DynamicBatcher(
                extractor.extract_batch,
                max_batch_size=batch_max_size,
                max_wait_ms=batch_max_wait_ms,
            )
        )
        await batcher.start()
        try:
            t_pool_start = time.perf_counter()
            pooled_pairs = await asyncio.gather(*(batcher.submit(item) for item in docs))
            pool_wall_s = time.perf_counter() - t_pool_start
            b_stats = batcher.stats()
        finally:
            await batcher.stop()

        pooled_item_latencies = [res.latency_ms for res, _ in pooled_pairs]
        valid_count = sum(1 for res, _ in pooled_pairs if res.pydantic_valid)
        pooled_summary = _summarize_latencies(pooled_item_latencies, pool_wall_s)
        speedup_x = round(
            pooled_summary.throughput_rps / max(0.01, unpooled_summary.throughput_rps),
            2,
        )

        # 3. 50-table Text-to-SQL Guardrails & Self-Healing pipeline benchmark
        catalog = build_50_table_catalog()
        sql_agent = SelfHealingSqlAgent(
            catalog=catalog,
            executor=CatalogValidatingInMemoryExecutor(catalog),
        )

        analytical_questions = [
            "Total facturado en facturas pagadas por segmento de mercado",
            "Tickets de soporte abiertos por severidad y cuenta corporativa",
            "Valor neto de pedidos de venta por estado y cliente",
            "Unidades disponibles en stock por almacén y categoría de producto",
            "Presupuesto asignado por departamento y centro de coste",
            "Incidentes de seguridad resueltos por activo cloud",
        ]
        prune_lats: list[float] = []
        reductions: list[float] = []
        for q in analytical_questions:
            t0 = time.perf_counter()
            pr = sql_agent.pruner.prune(q, top_k=6)
            prune_lats.append((time.perf_counter() - t0) * 1000.0)
            reductions.append(pr.token_reduction_pct)
        prune_wall = sum(prune_lats) / 1000.0

        guard_queries = [
            ("SELECT region_code, region_name FROM regions LIMIT 10", True),
            ("SELECT employee_id, salary_gross FROM employee_contracts", False),
            ("SELECT invoice_id, payer_iban FROM payments", False),
            ("DROP TABLE employees", False),
            (
                "SELECT d.department_name, COUNT(*) AS headcount FROM employees e "
                "JOIN departments d ON e.department_id = d.id GROUP BY d.department_name",
                True,
            ),
            ("SELECT employee_code, employment_status FROM employees LIMIT 25", True),
        ]
        guard_lats: list[float] = []
        guard_correct = 0
        for sql_q, expected_allowed in guard_queries:
            t0 = time.perf_counter()
            verdict = sql_agent.guardrails.validate_sql_ast(sql_q)
            guard_lats.append((time.perf_counter() - t0) * 1000.0)
            if verdict.allowed is expected_allowed:
                guard_correct += 1
        guard_wall = sum(guard_lats) / 1000.0

        heal_cases = [
            (
                "Listar códigos de empleados y estado laboral",
                "SELECT e.emp_code, e.employment_status FROM employees e",
            ),
            (
                "Empleados y su nombre de departamento",
                "SELECT id, d.department_name FROM employees e "
                "JOIN departments d ON e.department_id = d.id",
            ),
            (
                "Conteo por departamento",
                "SELECT d.department_name, COUNT(*) AS total FROM departments d",
            ),
        ]
        e2e_lats: list[float] = []
        healed_ok = 0
        for q_text, broken_sql in heal_cases:
            t0 = time.perf_counter()
            ans = sql_agent.answer(q_text, initial_sql_override=broken_sql)
            e2e_lats.append((time.perf_counter() - t0) * 1000.0)
            if ans.status == "HEALED_SUCCESS" and ans.healed_in_one_iteration:
                healed_ok += 1
        for q_text in analytical_questions[:3]:
            t0 = time.perf_counter()
            _ = sql_agent.answer(q_text)
            e2e_lats.append((time.perf_counter() - t0) * 1000.0)
        e2e_wall = sum(e2e_lats) / 1000.0

        spec = MODEL_PROFILE_SPECS[self.profile_name]
        infer_vram = ONNX_FP16_INFER_VRAM_GB[self.profile_name]
        mem_summary = MemoryFootprintSummary(
            process_rss_mb=read_process_rss_mb(),
            onnx_fp16_model_size_kb=round(onnx_path.stat().st_size / 1024.0, 2),
            lora_adapter_size_kb=round(adapter_path.stat().st_size / 1024.0, 2),
            active_profile=self.profile_name,
            estimated_qlora_train_vram_gb=spec.estimated_qlora_vram_gb,
            estimated_onnx_fp16_infer_vram_gb=infer_vram,
            vram_budget_gb=self.vram_budget_gb,
            fits_vram_budget=(
                spec.estimated_qlora_vram_gb <= self.vram_budget_gb
                and infer_vram <= self.vram_budget_gb
            ),
        )

        sql_summary = SqlPipelineBenchmarkSummary(
            schema_pruning=_summarize_latencies(prune_lats, prune_wall),
            ast_gdpr_guard=_summarize_latencies(guard_lats, guard_wall),
            end_to_end_query=_summarize_latencies(e2e_lats, e2e_wall),
            avg_token_reduction_pct=round(float(np.mean(reductions)), 2),
            self_healing_recovery_rate_pct=round((healed_ok / len(heal_cases)) * 100.0, 2),
            gdpr_block_accuracy_pct=round((guard_correct / len(guard_queries)) * 100.0, 2),
        )

        return LatencyMemoryBenchmarkReport(
            num_requests=len(docs),
            batch_max_size=batch_max_size,
            batch_max_wait_ms=batch_max_wait_ms,
            unpooled_sequential_onnx=unpooled_summary,
            pooled_concurrent_onnx=pooled_summary,
            pooling_throughput_speedup_x=speedup_x,
            avg_pooled_batch_size=b_stats.avg_batch_size,
            pydantic_adherence_pct=round((valid_count / len(docs)) * 100.0, 2),
            sql_pipeline=sql_summary,
            memory=mem_summary,
        )

    def run(
        self,
        *,
        num_requests: int = 32,
        batch_max_size: int = 8,
        batch_max_wait_ms: float = 10.0,
    ) -> LatencyMemoryBenchmarkReport:
        """Synchronous convenience wrapper for CLI and standalone benchmark scripts."""
        return asyncio.run(
            self.run_async(
                num_requests=num_requests,
                batch_max_size=batch_max_size,
                batch_max_wait_ms=batch_max_wait_ms,
            )
        )
