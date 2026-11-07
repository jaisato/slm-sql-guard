"""Production FastAPI service with Dynamic Request Pooling, Text-to-SQL Guardrails, and Audit."""

from __future__ import annotations

import asyncio
import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from slm_sql_guard import __version__
from slm_sql_guard.benchmarking import (
    FinOpsComparisonReport,
    FinOpsSimulator,
    LatencyMemoryBenchmarkReport,
    LatencyMemoryProfiler,
)
from slm_sql_guard.config import Settings, get_settings
from slm_sql_guard.extraction import (
    ExtractionResult,
    ExtractionTaskType,
    OnnxStructuredExtractor,
    QLoRAHyperparameters,
    QLoRATrainer,
    SyntheticDatasetGenerator,
    export_qlora_to_onnx_fp16,
)
from slm_sql_guard.serving.batcher import DynamicBatcher, PooledBatchStats, PooledItemResult
from slm_sql_guard.sql_agent import (
    AuditTrailEvent,
    CatalogValidatingInMemoryExecutor,
    PostgresReadOnlyExecutor,
    SchemaPruningResult,
    SelfHealingSqlAgent,
    SelfHealingSqlResponse,
    SqlExecutorProtocol,
    build_50_table_catalog,
)


class ExtractRequest(BaseModel):
    """Payload for structured JSON extraction via ONNX FP16 + Dynamic Request Pooling."""

    document_text: str = Field(min_length=5, max_length=32000)
    task_type: ExtractionTaskType | None = None


class PooledExtractResponse(BaseModel):
    """Structured extraction response enriched with Dynamic Request Pooling telemetry."""

    extraction: ExtractionResult
    pooling: PooledItemResult


class SqlQueryRequest(BaseModel):
    """Payload for Guardrailed & Self-Healing Text-to-SQL over the 50-table schema."""

    question: str = Field(min_length=2, max_length=2000)
    top_k_tables: int = Field(default=6, ge=1, le=20)
    initial_sql_override: str | None = None


class PruneSchemaRequest(BaseModel):
    """Payload for 50-table Schema Context Pruning inspection."""

    question: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=20)


class AuditEventsResponse(BaseModel):
    """Paginated compliance audit trail response with SHA-256 chain integrity verification."""

    total_events: int
    chain_integrity_valid: bool
    events: list[AuditTrailEvent]


class HealthResponse(BaseModel):
    """Readiness and hardware telemetry summary."""

    status: str
    version: str
    model_profile: str
    onnx_precision: str
    catalog_tables_count: int
    audit_chain_valid: bool
    pooling_stats: PooledBatchStats


class BenchmarkRunRequest(BaseModel):
    """Payload for empirical latency (p50/p95/p99) and memory footprint benchmark."""

    num_requests: int = Field(default=24, ge=4, le=256)
    batch_max_size: int = Field(default=8, ge=1, le=32)
    batch_max_wait_ms: float = Field(default=10.0, ge=0.5, le=250.0)


class FinOpsSimulateRequest(BaseModel):
    """Payload for 1x vs 10x Service Economics & FinOps TCO simulation."""

    baseline_monthly_queries: int = Field(default=100_000, ge=1_000, le=50_000_000)
    scale_multiplier: int = Field(default=10, ge=2, le=100)
    slm_tier: str = "cloud-single-gpu-onnx-fp16"
    reference_api: str = "gpt-4o"


def _ensure_serving_onnx_extractor(
    artifacts_dir: Path, profile_name: str
) -> OnnxStructuredExtractor:
    """Ensure ONNX FP16 model and QLoRA adapters exist on disk and return an initialized engine."""
    serving_dir = artifacts_dir / "serving_onnx"
    onnx_path = serving_dir / "model_fp16.onnx"
    adapter_path = serving_dir / "lora_adapters.npz"
    if not onnx_path.exists() or not adapter_path.exists():
        split = SyntheticDatasetGenerator(seed=42).generate_dataset(samples_per_task=16)
        hp = QLoRAHyperparameters(profile_name=profile_name)  # type: ignore[arg-type]
        trainer = QLoRATrainer(hyperparams=hp)
        trainer.train(split, output_dir=serving_dir, steps=24)
        export_qlora_to_onnx_fp16(adapter_path, onnx_path)
    return OnnxStructuredExtractor(onnx_model_path=onnx_path, adapter_npz_path=adapter_path)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct the FastAPI application with lifespan-managed ONNX FP16 pooler and SQL agent."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        extractor = _ensure_serving_onnx_extractor(cfg.artifacts_dir, cfg.model_profile)
        catalog = build_50_table_catalog()
        executor: SqlExecutorProtocol = (
            PostgresReadOnlyExecutor(cfg.database_url)
            if cfg.use_live_postgres
            else CatalogValidatingInMemoryExecutor(catalog)
        )
        sql_agent = SelfHealingSqlAgent(
            catalog=catalog,
            executor=executor,
            max_heal_iterations=cfg.sql_max_heal_iterations,
            statement_timeout_ms=cfg.sql_statement_timeout_ms,
            max_rows=cfg.sql_max_rows,
        )

        def _run_batch(items: list[ExtractRequest]) -> list[ExtractionResult]:
            return extractor.extract_batch([(req.document_text, req.task_type) for req in items])

        batcher = DynamicBatcher(
            _run_batch,
            max_batch_size=cfg.batch_max_size,
            max_wait_ms=cfg.batch_max_wait_ms,
        )
        await batcher.start()

        app.state.settings = cfg
        app.state.extractor = extractor
        app.state.catalog = catalog
        app.state.sql_agent = sql_agent
        app.state.sql_lock = asyncio.Lock()
        app.state.batcher = batcher
        yield
        await batcher.stop()

    app = FastAPI(
        title="slm-sql-guard API",
        version=__version__,
        description=(
            "SLM Structured Extraction (QLoRA + ONNX FP16) with Dynamic Request Pooling "
            "& Guardrailed Self-Healing Text-to-SQL over 50-Table PostgreSQL 17"
        ),
        lifespan=lifespan,
    )

    def verify_api_key(
        request: Request,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> None:
        expected: str = request.app.state.settings.api_key
        if not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        agent: SelfHealingSqlAgent = request.app.state.sql_agent
        batcher: DynamicBatcher[ExtractRequest, ExtractionResult] = request.app.state.batcher
        active_cfg: Settings = request.app.state.settings
        return HealthResponse(
            status="ok",
            version=__version__,
            model_profile=active_cfg.model_profile,
            onnx_precision=active_cfg.onnx_precision,
            catalog_tables_count=len(request.app.state.catalog.tables),
            audit_chain_valid=agent.audit_logger.verify_chain_integrity(),
            pooling_stats=batcher.stats(),
        )

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics(request: Request) -> str:
        agent: SelfHealingSqlAgent = request.app.state.sql_agent
        batcher: DynamicBatcher[ExtractRequest, ExtractionResult] = request.app.state.batcher
        st = batcher.stats()
        events = agent.audit_logger.events
        healed_total = sum(1 for ev in events if ev.healed)
        gdpr_blocked_total = sum(1 for ev in events if ev.gdpr_blocked)
        lines = [
            f"slm_sql_guard_pooled_requests_total {st.total_requests}",
            f"slm_sql_guard_pooled_batches_total {st.total_batches}",
            f"slm_sql_guard_pooling_latency_p50_ms {st.p50_total_latency_ms}",
            f"slm_sql_guard_pooling_latency_p95_ms {st.p95_total_latency_ms}",
            f"slm_sql_guard_sql_queries_total {len(events)}",
            f"slm_sql_guard_sql_healed_total {healed_total}",
            f"slm_sql_guard_gdpr_blocked_total {gdpr_blocked_total}",
        ]
        return "\n".join(lines) + "\n"

    @app.post(
        "/v1/extract",
        response_model=PooledExtractResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def extract_endpoint(
        payload: ExtractRequest,
        request: Request,
    ) -> PooledExtractResponse:
        batcher: DynamicBatcher[ExtractRequest, ExtractionResult] = request.app.state.batcher
        ext_res, pool_meta = await batcher.submit(payload)
        return PooledExtractResponse(extraction=ext_res, pooling=pool_meta)

    @app.post(
        "/v1/sql/query",
        response_model=SelfHealingSqlResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def sql_query_endpoint(
        payload: SqlQueryRequest,
        request: Request,
    ) -> SelfHealingSqlResponse:
        agent: SelfHealingSqlAgent = request.app.state.sql_agent
        sql_lock: asyncio.Lock = request.app.state.sql_lock
        async with sql_lock:
            return await asyncio.to_thread(
                agent.answer,
                payload.question,
                top_k_tables=payload.top_k_tables,
                initial_sql_override=payload.initial_sql_override,
            )

    @app.post(
        "/v1/schema/prune",
        response_model=SchemaPruningResult,
        dependencies=[Depends(verify_api_key)],
    )
    async def schema_prune_endpoint(
        payload: PruneSchemaRequest,
        request: Request,
    ) -> SchemaPruningResult:
        agent: SelfHealingSqlAgent = request.app.state.sql_agent
        return await asyncio.to_thread(
            agent.pruner.prune,
            payload.question,
            top_k=payload.top_k,
        )

    @app.get(
        "/v1/audit/events",
        response_model=AuditEventsResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def audit_events_endpoint(
        request: Request,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> AuditEventsResponse:
        agent: SelfHealingSqlAgent = request.app.state.sql_agent
        all_events = agent.audit_logger.events
        recent = list(reversed(all_events[-limit:]))
        return AuditEventsResponse(
            total_events=len(all_events),
            chain_integrity_valid=agent.audit_logger.verify_chain_integrity(),
            events=recent,
        )

    @app.post(
        "/v1/benchmark/run",
        response_model=LatencyMemoryBenchmarkReport,
        dependencies=[Depends(verify_api_key)],
    )
    async def benchmark_run_endpoint(
        payload: BenchmarkRunRequest,
        request: Request,
    ) -> LatencyMemoryBenchmarkReport:
        active_cfg: Settings = request.app.state.settings
        profiler = LatencyMemoryProfiler(
            artifacts_dir=active_cfg.artifacts_dir / "serving_onnx",
            profile_name=active_cfg.model_profile,
            vram_budget_gb=active_cfg.vram_budget_gb,
        )
        return await profiler.run_async(
            num_requests=payload.num_requests,
            batch_max_size=payload.batch_max_size,
            batch_max_wait_ms=payload.batch_max_wait_ms,
        )

    @app.post(
        "/v1/economics/simulate",
        response_model=FinOpsComparisonReport,
        dependencies=[Depends(verify_api_key)],
    )
    async def economics_simulate_endpoint(
        payload: FinOpsSimulateRequest,
    ) -> FinOpsComparisonReport:
        simulator = FinOpsSimulator()
        try:
            return await asyncio.to_thread(
                simulator.simulate,
                baseline_monthly_queries=payload.baseline_monthly_queries,
                scale_multiplier=payload.scale_multiplier,
                slm_tier=payload.slm_tier,
                reference_api=payload.reference_api,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

    return app


def get_asgi_app() -> Any:
    """ASGI factory entrypoint for uvicorn (`slm_sql_guard.serving.app:get_asgi_app`)."""
    return create_app()
