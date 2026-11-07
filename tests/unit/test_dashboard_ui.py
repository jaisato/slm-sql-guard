"""Unit tests for the interactive DashboardWorkbench presenter and Streamlit UI module."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from slm_sql_guard.dashboard import SQL_WORKBENCH_PRESETS, DashboardWorkbench


def test_dashboard_workbench_end_to_end_tabs(tmp_path: Path) -> None:
    wb = DashboardWorkbench(
        artifacts_dir=tmp_path / "ui_runtime",
        profile_name="qwen2.5-3b-gpu",
    )

    # Tab 1: Structured extraction + QLoRA loss curve
    doc = wb.sample_document("b2b_contract")
    ext = wb.run_extraction(doc)
    assert ext.pydantic_valid is True
    assert ext.task_type == "b2b_contract"
    curve = wb.loss_curve_points()
    assert len(curve) == 28
    assert curve[-1]["train_loss"] < curve[0]["train_loss"]

    # Tab 2: Presets (clean, self-heal 42703, self-heal 42702, GDPR block, DDL block)
    assert len(SQL_WORKBENCH_PRESETS) == 5
    clean_res = wb.run_sql_scenario(SQL_WORKBENCH_PRESETS[0].question)
    assert clean_res.status == "SUCCESS"

    heal_res = wb.run_sql_scenario(
        SQL_WORKBENCH_PRESETS[1].question,
        initial_sql_override=SQL_WORKBENCH_PRESETS[1].initial_sql_override,
    )
    assert heal_res.status == "HEALED_SUCCESS"
    assert heal_res.healed_in_one_iteration is True

    gdpr_res = wb.run_sql_scenario(
        SQL_WORKBENCH_PRESETS[3].question,
        initial_sql_override=SQL_WORKBENCH_PRESETS[3].initial_sql_override,
    )
    assert gdpr_res.status == "BLOCKED_BY_AST_GUARD"

    aud = wb.audit_summary()
    assert aud["total_events"] == 3
    assert aud["chain_integrity_valid"] is True

    # Tab 3: Latency & Memory benchmark
    bench = wb.run_latency_benchmark(num_requests=8, batch_max_size=4, batch_max_wait_ms=5.0)
    assert bench.pydantic_adherence_pct == 100.0
    assert bench.memory.fits_vram_budget is True

    # Tab 4: FinOps 1x vs 10x simulation
    fin = wb.run_finops_simulation(baseline_monthly_queries=100_000, scale_multiplier=10)
    assert fin.savings_vs_unpruned_at_10x_pct >= 95.0


def test_streamlit_ui_module_imports_cleanly() -> None:
    ui_path = Path("ui/app.py")
    assert ui_path.exists()
    spec = importlib.util.spec_from_file_location("slm_ui_app", ui_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "render_app")
    assert hasattr(module, "get_workbench")
