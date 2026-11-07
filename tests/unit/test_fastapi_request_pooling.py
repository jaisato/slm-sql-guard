"""Unit and async concurrency tests for FastAPI service and Dynamic Request Pooling."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx
import pytest

from slm_sql_guard.config import Settings
from slm_sql_guard.extraction import SyntheticDatasetGenerator
from slm_sql_guard.serving import DynamicBatcher, create_app


async def test_dynamic_batcher_pools_concurrent_requests() -> None:
    observed_batch_sizes: list[int] = []

    def batch_fn(items: list[int]) -> list[int]:
        observed_batch_sizes.append(len(items))
        time.sleep(0.005)
        return [x * 10 for x in items]

    batcher = DynamicBatcher(batch_fn, max_batch_size=6, max_wait_ms=30.0)
    await batcher.start()
    try:
        results = await asyncio.gather(*(batcher.submit(i) for i in range(6)))
        values = [val for val, _ in results]
        assert values == [0, 10, 20, 30, 40, 50]
        st = batcher.stats()
        assert st.total_requests == 6
        assert st.max_observed_batch_size >= 2
        assert max(observed_batch_sizes) >= 2
    finally:
        await batcher.stop()


async def test_dynamic_batcher_propagates_batch_exception() -> None:
    def failing_batch(_items: list[str]) -> list[str]:
        msg = "simulated ONNX runtime fault"
        raise RuntimeError(msg)

    batcher = DynamicBatcher(failing_batch, max_batch_size=4, max_wait_ms=5.0)
    await batcher.start()
    try:
        with pytest.raises(RuntimeError, match="simulated ONNX runtime fault"):
            await batcher.submit("doc")
    finally:
        await batcher.stop()


async def test_fastapi_endpoints_auth_pooling_sql_and_audit(tmp_path: Path) -> None:
    settings = Settings(
        artifacts_dir=tmp_path,
        api_key="test-secret-api-key",
        batch_max_size=8,
        batch_max_wait_ms=25.0,
    )
    app = create_app(settings)
    sample = SyntheticDatasetGenerator(seed=7).generate_sample(1, "invoice")
    headers = {"X-API-Key": "test-secret-api-key"}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Health check (public)
            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            assert health_resp.json()["catalog_tables_count"] == 50

            # 2. Missing / invalid API key -> 401
            unauth = await client.post(
                "/v1/extract",
                json={"document_text": sample.source_text},
            )
            assert unauth.status_code == 401

            # 3. Concurrent pooled /v1/extract calls
            ext_responses = await asyncio.gather(
                *(
                    client.post(
                        "/v1/extract",
                        headers=headers,
                        json={"document_text": sample.source_text},
                    )
                    for _ in range(4)
                )
            )
            for resp in ext_responses:
                assert resp.status_code == 200
                body = resp.json()
                assert body["extraction"]["pydantic_valid"] is True
                assert body["extraction"]["task_type"] == "invoice"

            # 4. Schema pruning endpoint
            prune_resp = await client.post(
                "/v1/schema/prune",
                headers=headers,
                json={
                    "question": "Total facturado en facturas pagadas por segmento de mercado",
                    "top_k": 5,
                },
            )
            assert prune_resp.status_code == 200
            assert prune_resp.json()["token_reduction_pct"] >= 80.0

            # 5. Self-healing SQL query (heals 42703 e.emp_code -> e.employee_code)
            heal_resp = await client.post(
                "/v1/sql/query",
                headers=headers,
                json={
                    "question": "Códigos de empleados activos",
                    "initial_sql_override": "SELECT e.emp_code FROM employees e",
                },
            )
            assert heal_resp.status_code == 200
            assert heal_resp.json()["status"] == "HEALED_SUCCESS"
            assert heal_resp.json()["healed_in_one_iteration"] is True

            # 6. GDPR PII SQL query blocked by AST guard
            gdpr_resp = await client.post(
                "/v1/sql/query",
                headers=headers,
                json={
                    "question": "Contratos de empleados",
                    "initial_sql_override": "SELECT employee_id, bank_iban FROM employee_contracts",
                },
            )
            assert gdpr_resp.status_code == 200
            assert gdpr_resp.json()["status"] == "BLOCKED_BY_AST_GUARD"

            # 7. Audit events & Prometheus metrics
            aud_resp = await client.get("/v1/audit/events?limit=10", headers=headers)
            assert aud_resp.status_code == 200
            aud_json = aud_resp.json()
            assert aud_json["total_events"] == 2
            assert aud_json["chain_integrity_valid"] is True

            metrics_resp = await client.get("/metrics")
            assert metrics_resp.status_code == 200
            assert "slm_sql_guard_pooled_requests_total 4" in metrics_resp.text
            assert "slm_sql_guard_sql_healed_total 1" in metrics_resp.text
            assert "slm_sql_guard_gdpr_blocked_total 1" in metrics_resp.text
