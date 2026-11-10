"""Unit tests for Latency/Memory Profiler, FinOps Simulator, CLI, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from slm_sql_guard.benchmarking import (
    FinOpsSimulator,
    LatencyMemoryProfiler,
    benchmark_gpu_profiles,
    probe_local_gpu_hardware,
)
from slm_sql_guard.cli import main as cli_main
from slm_sql_guard.config import Settings
from slm_sql_guard.serving import create_app


def test_latency_memory_profiler_measures_pooling_and_sql_pipeline(tmp_path: Path) -> None:
    profiler = LatencyMemoryProfiler(
        artifacts_dir=tmp_path / "bench_onnx",
        profile_name="qwen2.5-7b-gpu",
        vram_budget_gb=8.0,
    )
    report = profiler.run(num_requests=16, batch_max_size=8, batch_max_wait_ms=10.0)

    assert report.num_requests == 16
    assert report.pydantic_adherence_pct == 100.0
    assert report.pooled_concurrent_onnx.p95_ms >= report.pooled_concurrent_onnx.p50_ms
    assert report.avg_pooled_batch_size >= 1.0
    assert report.sql_pipeline.avg_token_reduction_pct >= 80.0
    assert report.sql_pipeline.self_healing_recovery_rate_pct == 100.0
    assert report.sql_pipeline.gdpr_block_accuracy_pct == 100.0
    assert report.memory.process_rss_mb > 0.0
    assert report.memory.onnx_fp16_model_size_kb > 0.0
    assert report.memory.fits_vram_budget is True


def test_finops_simulator_1x_and_10x_scale_savings() -> None:
    sim = FinOpsSimulator()
    report = sim.simulate(
        baseline_monthly_queries=100_000,
        scale_multiplier=10,
        slm_tier="cloud-single-gpu-onnx-fp16",
        reference_api="gpt-4o",
    )

    assert report.baseline_monthly_queries_1x == 100_000
    assert report.scale_monthly_queries_10x == 1_000_000
    assert report.slm_monthly_10x_usd == 265.0
    assert report.frontier_unpruned_monthly_10x_usd > report.frontier_pruned_monthly_10x_usd
    assert report.savings_vs_unpruned_at_10x_pct >= 95.0
    assert report.savings_vs_pruned_at_10x_pct >= 90.0
    assert report.break_even_queries_per_month < 100_000
    assert report.gdpr_zero_egress_compliant is True
    assert len(report.projections) == 8

    with pytest.raises(ValueError, match="Unknown reference_api"):
        sim.simulate(reference_api="nonexistent-llm")
    with pytest.raises(ValueError, match="Unknown slm_tier"):
        sim.simulate(slm_tier="nonexistent-gpu")


def test_cli_benchmark_and_finops_commands(capsys: pytest.CaptureFixture[str]) -> None:
    rc_finops = cli_main(["finops", "--monthly-queries", "50000", "--reference-api", "gpt-4o"])
    assert rc_finops == 0
    out_finops = capsys.readouterr().out
    assert "savings_vs_unpruned_at_10x_pct" in out_finops

    rc_bench = cli_main(["benchmark", "--num-requests", "8", "--batch-size", "4"])
    assert rc_bench == 0
    out_bench = capsys.readouterr().out
    assert "pooled_concurrent_onnx" in out_bench


async def test_fastapi_benchmark_and_economics_endpoints(tmp_path: Path) -> None:
    settings = Settings(artifacts_dir=tmp_path, api_key="bench-secret-key")
    app = create_app(settings)
    headers = {"X-API-Key": "bench-secret-key"}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            bench_resp = await client.post(
                "/v1/benchmark/run",
                headers=headers,
                json={"num_requests": 8, "batch_max_size": 4, "batch_max_wait_ms": 8.0},
            )
            assert bench_resp.status_code == 200
            assert bench_resp.json()["pydantic_adherence_pct"] == 100.0

            econ_resp = await client.post(
                "/v1/economics/simulate",
                headers=headers,
                json={
                    "baseline_monthly_queries": 100_000,
                    "scale_multiplier": 10,
                    "slm_tier": "workstation-rtx4070-8gb-amortized",
                    "reference_api": "claude-3-5-sonnet",
                },
            )
            assert econ_resp.status_code == 200
            assert econ_resp.json()["savings_vs_unpruned_at_10x_pct"] >= 98.0

            bad_econ = await client.post(
                "/v1/economics/simulate",
                headers=headers,
                json={"reference_api": "unknown-api"},
            )
            assert bad_econ.status_code == 422


def test_gpu_hardware_probe_and_multi_profile_convergence(tmp_path: Path) -> None:
    hw = probe_local_gpu_hardware()
    assert isinstance(hw.gpu_available, bool)
    assert hw.total_vram_mib >= 0.0

    hw_out, profiles = benchmark_gpu_profiles(
        tmp_path / "gpu_profiles",
        steps=12,
        samples_per_task=8,
    )
    assert hw_out.gpu_name == hw.gpu_name
    assert [p.profile_name for p in profiles] == [
        "qwen2.5-3b-gpu",
        "qwen2.5-7b-gpu",
        "llama3.1-8b-gpu",
    ]
    for p in profiles:
        assert p.final_train_loss < p.initial_train_loss
        assert p.pydantic_adherence_rate == 1.0
        assert p.fits_detected_gpu is True
