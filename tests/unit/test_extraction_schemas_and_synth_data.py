"""Unit tests for complex Pydantic v2 extraction schemas and synthetic dataset generator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from slm_sql_guard.cli import main
from slm_sql_guard.extraction import (
    EXTRACTION_SCHEMA_REGISTRY,
    InvoiceExtraction,
    InvoiceLineItem,
    InvoiceParty,
    OrderLine,
    PurchaseOrderExtraction,
    SupplierSummary,
    SyntheticDatasetGenerator,
    TaxBreakdown,
    get_extraction_schema,
    validate_extraction_payload,
)
from slm_sql_guard.extraction.schemas import DeliverySchedule


def test_schema_registry_contains_all_four_enterprise_tasks() -> None:
    assert set(EXTRACTION_SCHEMA_REGISTRY.keys()) == {
        "invoice",
        "b2b_contract",
        "incident_report",
        "purchase_order",
    }
    assert get_extraction_schema("invoice") is InvoiceExtraction


def test_invoice_extraction_rejects_mismatched_line_and_totals() -> None:
    with pytest.raises(ValidationError, match="line_total"):
        InvoiceLineItem(
            sku="SKU-01",
            description="Test item",
            quantity=3,
            unit_price=10.0,
            line_total=99.0,
        )

    valid_line = InvoiceLineItem(
        sku="SKU-01",
        description="Test item",
        quantity=2,
        unit_price=50.0,
        line_total=100.0,
    )
    party = InvoiceParty(legal_name="Test Corp S.L.", tax_id="ESB12345678", country_iso2="ES")

    with pytest.raises(ValidationError, match="subtotal"):
        InvoiceExtraction(
            invoice_id="INV-2026-1001",
            issue_date="2026-03-01",
            due_date="2026-03-31",
            vendor=party,
            customer=party,
            line_items=[valid_line],
            subtotal=250.0,
            tax=TaxBreakdown(tax_rate_pct=21.0, tax_amount=21.0),
            total_amount=271.0,
            payment_terms_days=30,
        )

    with pytest.raises(ValidationError, match="total_amount"):
        InvoiceExtraction(
            invoice_id="INV-2026-1001",
            issue_date="2026-03-01",
            due_date="2026-03-31",
            vendor=party,
            customer=party,
            line_items=[valid_line],
            subtotal=100.0,
            tax=TaxBreakdown(tax_rate_pct=21.0, tax_amount=21.0),
            total_amount=999.0,
            payment_terms_days=30,
        )


def test_purchase_order_rejects_mismatched_total() -> None:
    with pytest.raises(ValidationError, match="total_order_eur"):
        PurchaseOrderExtraction(
            po_number="PO-2026-5001",
            cost_center="CC-201",
            supplier=SupplierSummary(supplier_code="SUP-1001", supplier_name="Vendor S.A."),
            delivery=DeliverySchedule(
                warehouse_code="WH-ES-01",
                requested_delivery_date="2026-05-10",
                incoterm="DDP",
            ),
            lines=[OrderLine(part_number="PN-001", units=2, unit_cost_eur=100.0)],
            total_order_eur=500.0,
            approval_required=False,
        )


def test_synthetic_dataset_generator_produces_100pct_adherent_splits(tmp_path: Path) -> None:
    gen = SyntheticDatasetGenerator(seed=123)
    split = gen.generate_dataset(samples_per_task=10)
    assert split.quality_report.total_samples == 40
    assert split.quality_report.train_count == 28
    assert split.quality_report.val_count == 8
    assert split.quality_report.test_count == 4
    assert split.quality_report.pydantic_adherence_rate == 1.0
    assert split.quality_report.null_or_missing_targets == 0

    sample = split.train[0]
    parsed = validate_extraction_payload(sample.task_type, json.loads(sample.target_json))
    assert parsed.model_dump()["document_type"] == sample.task_type

    saved_paths = gen.save_splits_jsonl(split, tmp_path)
    assert saved_paths["train"].exists()
    assert saved_paths["val"].exists()
    assert saved_paths["test"].exists()
    assert saved_paths["report"].exists()


def test_synthetic_dataset_rejects_too_few_samples() -> None:
    gen = SyntheticDatasetGenerator(seed=1)
    with pytest.raises(ValueError, match="at least 4"):
        gen.generate_dataset(samples_per_task=2)


def test_cli_generate_dataset_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(
        [
            "generate-dataset",
            "--samples-per-task",
            "6",
            "--seed",
            "7",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["quality_report"]["total_samples"] == 24
    assert payload["quality_report"]["pydantic_adherence_rate"] == 1.0
