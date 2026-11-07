"""Unified command-line interface for slm-sql-guard."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from slm_sql_guard import __version__
from slm_sql_guard.benchmarking import FinOpsSimulator, LatencyMemoryProfiler
from slm_sql_guard.config import MODEL_PROFILE_SPECS, Settings
from slm_sql_guard.extraction.onnx_engine import (
    OnnxStructuredExtractor,
    export_qlora_to_onnx_fp16,
)
from slm_sql_guard.extraction.qlora_trainer import QLoRAHyperparameters, QLoRATrainer
from slm_sql_guard.extraction.synth_dataset import SyntheticDatasetGenerator
from slm_sql_guard.sql_agent import (
    SchemaContextPruner,
    SelfHealingSqlAgent,
    SqlGuardrailEngine,
    build_50_table_catalog,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="slm-sql-guard",
        description=(
            "SLM Structured Extraction (QLoRA + ONNX FP16), "
            "Guardrailed Text-to-SQL (50-Table PostgreSQL) & Latency/FinOps CLI"
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"slm-sql-guard {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    info_parser = subparsers.add_parser(
        "info",
        help="Display active configuration and supported SLM hardware profiles",
    )
    info_parser.add_argument(
        "--profile",
        choices=list(MODEL_PROFILE_SPECS.keys()),
        default=None,
        help="Optional override for the SLM model profile",
    )

    check_parser = subparsers.add_parser(
        "config-check",
        help="Validate runtime settings and VRAM budget constraints",
    )
    check_parser.add_argument(
        "--vram-gb",
        type=float,
        default=None,
        help="Optional override for the VRAM budget in GB",
    )

    ds_parser = subparsers.add_parser(
        "generate-dataset",
        help="Generate synthetic structured extraction train/val/test JSONL dataset",
    )
    ds_parser.add_argument(
        "--samples-per-task",
        type=int,
        default=20,
        help="Number of synthetic samples per extraction task type",
    )
    ds_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed",
    )
    ds_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/datasets/structured_extraction"),
        help="Output directory for JSONL splits and quality report",
    )

    train_parser = subparsers.add_parser(
        "train-qlora",
        help="Run QLoRA low-rank adapter fine-tuning and export loss convergence curves",
    )
    train_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML path for QLoRA hyperparameters",
    )
    train_parser.add_argument(
        "--steps",
        type=int,
        default=36,
        help="Optimization steps",
    )
    train_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/qlora"),
        help="Directory for LoRA adapter weights and loss_curves.json",
    )

    onnx_parser = subparsers.add_parser(
        "export-onnx",
        help="Export QLoRA adapters to ONNX Runtime FP16 and benchmark Pydantic v2 adherence",
    )
    onnx_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/onnx_fp16"),
        help="Directory for ONNX FP16 model and evaluation report",
    )

    ddl_parser = subparsers.add_parser(
        "export-schema-ddl",
        help="Export PostgreSQL 17 50-table DDL, seed SQL, and GDPR PII catalog summary",
    )
    ddl_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/postgres_50_tables"),
        help="Output directory for SQL files",
    )

    prune_parser = subparsers.add_parser(
        "prune-schema",
        help="Prune the 50-table schema for a natural-language analytical question",
    )
    prune_parser.add_argument(
        "--question",
        type=str,
        required=True,
        help="Natural language analytical query",
    )
    prune_parser.add_argument(
        "--top-k",
        type=int,
        default=6,
        help="Maximum seed tables to select",
    )

    val_parser = subparsers.add_parser(
        "validate-sql",
        help="Validate a SQL query against PostgreSQL AST and GDPR PII guardrails",
    )
    val_parser.add_argument(
        "--sql",
        type=str,
        required=True,
        help="Candidate SQL query to inspect",
    )

    q_parser = subparsers.add_parser(
        "query-sql",
        help="Run end-to-end Guardrailed & Self-Healing Text-to-SQL over the 50-table schema",
    )
    q_parser.add_argument(
        "--question",
        type=str,
        required=True,
        help="Natural language analytical question",
    )
    q_parser.add_argument(
        "--initial-sql",
        type=str,
        default=None,
        help="Optional initial SQL candidate (e.g., to test 1-iteration self-healing)",
    )

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Run empirical p50/p95/p99 latency and VRAM/RAM footprint benchmarks",
    )
    bench_parser.add_argument(
        "--num-requests",
        type=int,
        default=32,
        help="Number of extraction requests to benchmark (sequential vs DynamicBatcher)",
    )
    bench_parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Maximum batch size for DynamicBatcher",
    )

    finops_parser = subparsers.add_parser(
        "finops",
        help="Simulate 1x vs 10x Service Economics (SLM ONNX FP16 vs commercial frontier APIs)",
    )
    finops_parser.add_argument(
        "--monthly-queries",
        type=int,
        default=100_000,
        help="Baseline 1x monthly query volume",
    )
    finops_parser.add_argument(
        "--slm-tier",
        type=str,
        default="cloud-single-gpu-onnx-fp16",
        help="Self-hosted SLM ONNX FP16 hardware tier",
    )
    finops_parser.add_argument(
        "--reference-api",
        type=str,
        default="gpt-4o",
        help="Reference commercial frontier API",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the CLI entrypoint and return an exit status code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        settings = Settings(model_profile=args.profile) if args.profile is not None else Settings()
        spec = settings.active_profile_spec
        payload = {
            "version": __version__,
            "environment": settings.environment,
            "active_profile": spec.model_dump(),
            "onnx_precision": settings.onnx_precision,
            "vram_budget_gb": settings.vram_budget_gb,
            "schema_pruning_top_k": settings.schema_pruning_top_k,
            "sql_max_heal_iterations": settings.sql_max_heal_iterations,
            "batch_max_size": settings.batch_max_size,
            "batch_max_wait_ms": settings.batch_max_wait_ms,
            "supported_profiles": list(MODEL_PROFILE_SPECS.keys()),
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "config-check":
        try:
            settings = (
                Settings(vram_budget_gb=args.vram_gb) if args.vram_gb is not None else Settings()
            )
        except ValueError as exc:
            print(json.dumps({"valid": False, "error": str(exc)}))
            return 2

        print(
            json.dumps(
                {
                    "valid": True,
                    "profile": settings.model_profile,
                    "vram_budget_gb": settings.vram_budget_gb,
                    "estimated_qlora_vram_gb": settings.active_profile_spec.estimated_qlora_vram_gb,
                }
            )
        )
        return 0

    if args.command == "generate-dataset":
        generator = SyntheticDatasetGenerator(seed=args.seed)
        split = generator.generate_dataset(samples_per_task=args.samples_per_task)
        paths = generator.save_splits_jsonl(split, args.output_dir)
        print(
            json.dumps(
                {
                    "files": {k: str(v) for k, v in paths.items()},
                    "quality_report": split.quality_report.model_dump(),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "train-qlora":
        hyperparams = (
            QLoRAHyperparameters.from_yaml(args.config)
            if args.config is not None
            else QLoRAHyperparameters()
        )
        generator = SyntheticDatasetGenerator(seed=hyperparams.seed)
        split = generator.generate_dataset(samples_per_task=20)
        trainer = QLoRATrainer(hyperparams=hyperparams)
        report = trainer.train(split, output_dir=args.output_dir, steps=args.steps)
        print(
            json.dumps(
                report.model_dump(exclude={"loss_curve"}),
                indent=2,
            )
        )
        return 0

    if args.command == "export-onnx":
        generator = SyntheticDatasetGenerator(seed=42)
        split = generator.generate_dataset(samples_per_task=20)
        trainer = QLoRATrainer()
        train_report = trainer.train(split, output_dir=args.output_dir, steps=24)
        onnx_path = args.output_dir / "model_fp16.onnx"
        export_report = export_qlora_to_onnx_fp16(
            Path(train_report.adapter_weights_path),
            onnx_path,
        )
        extractor = OnnxStructuredExtractor(
            onnx_model_path=onnx_path,
            adapter_npz_path=Path(train_report.adapter_weights_path),
        )
        adherence = extractor.evaluate_pydantic_adherence(split.test)
        print(
            json.dumps(
                {
                    "export": export_report.model_dump(),
                    "adherence_benchmark": adherence.model_dump(),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "export-schema-ddl":
        catalog = build_50_table_catalog()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        ddl_path = args.output_dir / "01_schema_50_tables.sql"
        seed_path = args.output_dir / "02_seed_50_tables.sql"
        ddl_path.write_text(
            catalog.render_postgres_ddl(include_readonly_role=True),
            encoding="utf-8",
        )
        seed_path.write_text(catalog.render_seed_sql(rows_per_table=3), encoding="utf-8")
        print(
            json.dumps(
                {
                    "table_count": len(catalog.tables),
                    "ddl_path": str(ddl_path),
                    "seed_path": str(seed_path),
                    "total_pii_columns": len(catalog.get_global_pii_column_names()),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "prune-schema":
        pruner = SchemaContextPruner()
        res = pruner.prune(args.question, top_k=args.top_k)
        print(
            json.dumps(
                res.model_dump(exclude={"pruned_ddl"}),
                indent=2,
            )
        )
        return 0

    if args.command == "validate-sql":
        guard = SqlGuardrailEngine()
        ast_res = guard.validate_sql_ast(args.sql)
        print(json.dumps(ast_res.model_dump(), indent=2))
        return 0 if ast_res.allowed else 3

    if args.command == "query-sql":
        agent = SelfHealingSqlAgent()
        resp = agent.answer(
            args.question,
            initial_sql_override=args.initial_sql,
        )
        print(
            json.dumps(
                resp.model_dump(exclude={"pruning"}),
                indent=2,
            )
        )
        return 0 if resp.status in ("SUCCESS", "HEALED_SUCCESS") else 4

    if args.command == "benchmark":
        profiler = LatencyMemoryProfiler()
        bench_report = profiler.run(
            num_requests=args.num_requests,
            batch_max_size=args.batch_size,
        )
        print(json.dumps(bench_report.model_dump(), indent=2))
        return 0

    if args.command == "finops":
        sim = FinOpsSimulator()
        finops_report = sim.simulate(
            baseline_monthly_queries=args.monthly_queries,
            slm_tier=args.slm_tier,
            reference_api=args.reference_api,
        )
        print(json.dumps(finops_report.model_dump(), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
