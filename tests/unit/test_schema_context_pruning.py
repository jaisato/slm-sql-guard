"""Unit tests for 50-table Schema Context Pruning and FK graph bridge expansion."""

from __future__ import annotations

import json

import pytest

from slm_sql_guard.cli import main
from slm_sql_guard.sql_agent import SchemaContextPruner


def test_schema_pruner_reduces_tokens_and_retrieves_expected_tables() -> None:
    pruner = SchemaContextPruner()
    res = pruner.prune(
        "¿Cuál es el total facturado en facturas pagadas por segmento de mercado del cliente?",
        top_k=5,
    )
    assert res.total_catalog_tables == 50
    assert "invoices" in res.selected_tables
    assert "customers" in res.selected_tables
    assert "market_segments" in res.selected_tables
    assert res.token_reduction_pct >= 80.0
    assert res.pruned_schema_token_estimate < res.full_schema_token_estimate


def test_schema_pruner_adds_fk_bridge_table_when_needed() -> None:
    pruner = SchemaContextPruner()
    # Query mentionsquote_items and sales_opportunities; quotes is the FK bridge between them
    res = pruner.prune("Importe de quote_items por sales_opportunities", top_k=2)
    assert "quote_items" in res.selected_tables
    assert "sales_opportunities" in res.selected_tables
    assert "quotes" in res.selected_tables
    assert "quotes" in res.bridge_tables_added


def test_schema_pruner_benchmark_recall_exceeds_95pct() -> None:
    pruner = SchemaContextPruner()
    report = pruner.evaluate_pruning_recall(top_k=6)
    assert report.total_queries == 6
    assert report.avg_recall_at_k >= 0.95
    assert report.avg_token_reduction_pct >= 80.0


def test_cli_prune_schema_command(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(
        [
            "prune-schema",
            "--question",
            "Empleados activos por departamento y centro de coste",
            "--top-k",
            "5",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_catalog_tables"] == 50
    assert "employees" in payload["selected_tables"]
    assert payload["token_reduction_pct"] >= 80.0
