"""Run end-to-end empirical latency/memory benchmarks and 1x vs 10x FinOps TCO simulations."""

from __future__ import annotations

import json
from pathlib import Path

from slm_sql_guard.benchmarking import FinOpsSimulator, LatencyMemoryProfiler


def main() -> None:
    out_dir = Path("artifacts/benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)

    profiler = LatencyMemoryProfiler(artifacts_dir=out_dir / "onnx_runtime")
    bench_report = profiler.run(num_requests=48, batch_max_size=8, batch_max_wait_ms=10.0)
    bench_path = out_dir / "latest_benchmark.json"
    bench_path.write_text(
        json.dumps(bench_report.model_dump(), indent=2),
        encoding="utf-8",
    )

    sim = FinOpsSimulator()
    finops_report = sim.simulate(
        baseline_monthly_queries=100_000,
        scale_multiplier=10,
        slm_tier="cloud-single-gpu-onnx-fp16",
        reference_api="gpt-4o",
    )
    finops_path = out_dir / "latest_finops.json"
    finops_path.write_text(
        json.dumps(finops_report.model_dump(), indent=2),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "benchmark_report": str(bench_path),
                "finops_report": str(finops_path),
                "pooled_p50_ms": bench_report.pooled_concurrent_onnx.p50_ms,
                "pooled_p95_ms": bench_report.pooled_concurrent_onnx.p95_ms,
                "pooling_speedup_x": bench_report.pooling_throughput_speedup_x,
                "schema_pruning_reduction_pct": bench_report.sql_pipeline.avg_token_reduction_pct,
                "savings_vs_unpruned_10x_pct": finops_report.savings_vs_unpruned_at_10x_pct,
                "savings_vs_pruned_10x_pct": finops_report.savings_vs_pruned_at_10x_pct,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
