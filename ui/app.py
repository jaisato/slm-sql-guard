"""Interactive 4-Tab Streamlit Workbench for slm-sql-guard."""

from __future__ import annotations

from typing import cast

import streamlit as st

from slm_sql_guard.config import MODEL_PROFILE_SPECS, ModelProfileName
from slm_sql_guard.dashboard import SQL_WORKBENCH_PRESETS, DashboardWorkbench
from slm_sql_guard.extraction.schemas import ExtractionTaskType


@st.cache_resource
def get_workbench() -> DashboardWorkbench:
    """Initialize and cache the singleton DashboardWorkbench instance."""
    return DashboardWorkbench()


def render_app() -> None:
    """Render the 4-tab Streamlit executive engineering workbench."""
    st.set_page_config(
        page_title="slm-sql-guard · SLM Extraction & Guardrailed Text-to-SQL",
        layout="wide",
    )
    wb = get_workbench()

    st.title("slm-sql-guard · Motor SLM (QLoRA + ONNX FP16) & Text-to-SQL Blindado (50 Tablas)")
    st.caption(
        "Extracción Estructurada Pydantic v2 (>=99%) · Schema Context Pruning · "
        "SQLGlot AST + GDPR PII Blocker · 1-Iter Self-Healing · Dynamic Pooling & FinOps 10x"
    )

    tab_extract, tab_sql, tab_bench, tab_finops = st.tabs(
        [
            "1. Extracción SLM (QLoRA + ONNX FP16)",
            "2. Agente Text-to-SQL Blindado (50 Tablas)",
            "3. Latencia (p50/p95) y Memoria (VRAM/RAM)",
            "4. Economía de Servicio (FinOps 1x vs 10x)",
        ]
    )

    with tab_extract:
        st.subheader("Extracción JSON Estructurada con ONNX Runtime FP16 y Pydantic v2")
        col_cfg, col_out = st.columns([1, 1])
        with col_cfg:
            task_choice = cast(
                ExtractionTaskType,
                st.selectbox(
                    "Tipo de documento corporativo",
                    options=["invoice", "b2b_contract", "incident_report", "purchase_order"],
                    index=0,
                ),
            )
            default_doc = wb.sample_document(task_choice)
            doc_input = st.text_area(
                "Documento de entrada (editable)",
                value=default_doc,
                height=220,
            )
            run_ext = st.button("Ejecutar Extracción ONNX FP16", type="primary")

        with col_out:
            if run_ext or doc_input:
                ext_res = wb.run_extraction(doc_input)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Tarea Detectada", ext_res.task_type)
                m2.metric("Confianza Router", f"{ext_res.routing_confidence:.2%}")
                m3.metric("Latencia ONNX FP16", f"{ext_res.latency_ms:.3f} ms")
                m4.metric("Pydantic v2", "VALID" if ext_res.pydantic_valid else "INVALID")
                st.json(ext_res.validated_payload)

        st.divider()
        st.markdown(
            "#### Curva de Convergencia de Pérdida Fine-Tuning QLoRA (`train_loss` vs `val_loss`)"
        )
        points = wb.loss_curve_points()
        if points:
            st.line_chart(
                data=points,
                x="step",
                y=["train_loss", "val_loss"],
            )

    with tab_sql:
        st.subheader(
            "Text-to-SQL sobre 50 Tablas PostgreSQL 17 · Pruning + AST/GDPR + Self-Healing"
        )
        preset_titles = [p.title for p in SQL_WORKBENCH_PRESETS]
        selected_idx = st.selectbox(
            "Escenario interactivo preconfigurado",
            options=list(range(len(preset_titles))),
            format_func=lambda idx: preset_titles[idx],
        )
        preset = SQL_WORKBENCH_PRESETS[selected_idx]

        c_q1, c_q2 = st.columns([2, 1])
        with c_q1:
            q_val = st.text_input("Pregunta analítica en lenguaje natural", value=preset.question)
            sql_override_val = st.text_input(
                "SQL candidato inicial opcional (dejar vacío para síntesis automática)",
                value=preset.initial_sql_override or "",
            )
        with c_q2:
            top_k = st.slider(
                "Tablas semilla Schema Pruning (top-k)", min_value=3, max_value=12, value=6
            )
            exec_sql = st.button("Ejecutar Consulta Blindada", type="primary")

        if exec_sql or q_val:
            sql_resp = wb.run_sql_scenario(
                q_val,
                top_k_tables=top_k,
                initial_sql_override=sql_override_val,
            )
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Estado Final", sql_resp.status)
            if sql_resp.pruning is not None:
                k2.metric(
                    "Reducción Tokens Prompt",
                    f"{sql_resp.pruning.token_reduction_pct:.1f}%",
                )
                sel_cnt = len(sql_resp.pruning.selected_tables)
                tot_cnt = sql_resp.pruning.total_catalog_tables
                k3.metric("Tablas Podadas", f"{sel_cnt} / {tot_cnt}")
            k4.metric(
                "Self-Healing (1 Iter)",
                "SÍ" if sql_resp.healed_in_one_iteration else "NO",
            )

            if sql_resp.final_sql:
                st.code(sql_resp.final_sql, language="sql")
            if sql_resp.rows:
                st.dataframe(sql_resp.rows, use_container_width=True)

            with st.expander(
                "Inspeccionar Traza de Intentos, Guardrails AST/GDPR y Cadena SHA-256"
            ):
                st.json([att.model_dump() for att in sql_resp.attempts])
                aud = wb.audit_summary()
                st.caption(
                    f"Eventos auditados: {aud['total_events']} · "
                    f"Integridad SHA-256 verificada: {aud['chain_integrity_valid']}"
                )
                st.dataframe(aud["events"], use_container_width=True)

    with tab_bench:
        st.subheader(
            "Benchmarking Empírico: Dynamic Request Pooling vs Secuencial & Huella de Memoria"
        )
        b1, b2, b3, b4 = st.columns(4)
        n_reqs = b1.slider("Peticiones concurrentes", min_value=8, max_value=96, value=32, step=8)
        b_size = b2.slider("Max Batch Size", min_value=2, max_value=16, value=8, step=2)
        b_wait = b3.slider("Ventana Micro-Batch (ms)", min_value=2.0, max_value=30.0, value=10.0)
        prof_sel = cast(
            ModelProfileName,
            b4.selectbox("Perfil Hardware SLM", options=list(MODEL_PROFILE_SPECS.keys()), index=2),
        )

        if st.button("Ejecutar Benchmark Empírico", type="primary"):
            rep = wb.run_latency_benchmark(
                num_requests=n_reqs,
                batch_max_size=b_size,
                batch_max_wait_ms=b_wait,
                profile_name=prof_sel,
            )
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Pooled ONNX p50", f"{rep.pooled_concurrent_onnx.p50_ms:.3f} ms")
            p2.metric("Pooled ONNX p95", f"{rep.pooled_concurrent_onnx.p95_ms:.3f} ms")
            p3.metric("Speedup Throughput", f"{rep.pooling_throughput_speedup_x:.2f}x")
            est_vram = rep.memory.estimated_onnx_fp16_infer_vram_gb
            bud_vram = rep.memory.vram_budget_gb
            p4.metric("VRAM Inferencia Estimada", f"{est_vram:.2f} / {bud_vram:.1f} GB")
            st.json(rep.model_dump())

    with tab_finops:
        st.subheader("Simulador FinOps: Coste Operativo Mensual 1x vs Escala 10x")
        f1, f2, f3 = st.columns(3)
        q_vol = f1.number_input(
            "Volumen Mensual Base (1x consultas/mes)",
            min_value=10_000,
            max_value=5_000_000,
            value=100_000,
            step=25_000,
        )
        tier_sel = f2.selectbox(
            "Infraestructura SLM Propia (ONNX FP16)",
            options=["cloud-single-gpu-onnx-fp16", "workstation-rtx4070-8gb-amortized"],
        )
        api_sel = f3.selectbox(
            "API Comercial de Referencia",
            options=["gpt-4o", "claude-3-5-sonnet", "gemini-1-5-pro"],
        )

        fin_rep = wb.run_finops_simulation(
            baseline_monthly_queries=int(q_vol),
            scale_multiplier=10,
            slm_tier=tier_sel,
            reference_api=api_sel,
        )
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Coste SLM Propio (10x)", f"${fin_rep.slm_monthly_10x_usd:,.2f}/mes")
        e2.metric("API Sin Pruning (10x)", f"${fin_rep.frontier_unpruned_monthly_10x_usd:,.2f}/mes")
        e3.metric(
            "Ahorro en 10x (vs Sin Pruning)",
            f"{fin_rep.savings_vs_unpruned_at_10x_pct:.2f}%",
        )
        e4.metric(
            "Punto de Equilibrio",
            f"{fin_rep.break_even_queries_per_month:,} req/mes",
        )
        st.dataframe(
            [proj.model_dump() for proj in fin_rep.projections],
            use_container_width=True,
        )


if __name__ == "__main__":
    render_app()
