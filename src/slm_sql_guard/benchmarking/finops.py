"""FinOps & Service Economics Simulator (1x Baseline vs 10x Scale: Local SLM ONNX FP16 vs APIs)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

DeploymentMode = Literal[
    "commercial_api_unpruned",
    "commercial_api_pruned",
    "self_hosted_slm_onnx_fp16",
]

DEFAULT_FINOPS_CONFIG: dict[str, Any] = {
    "currency": "USD",
    "default_baseline_monthly_queries": 100_000,
    "scale_multiplier": 10,
    "workload_tokens": {
        "unpruned_input_tokens": 4200,
        "pruned_input_tokens": 680,
        "avg_output_tokens": 240,
        "self_healing_retry_rate": 0.12,
    },
    "commercial_apis": {
        "gpt-4o": {
            "display_name": "OpenAI GPT-4o",
            "input_usd_per_1m_tokens": 2.50,
            "output_usd_per_1m_tokens": 10.00,
            "external_data_egress": True,
        },
        "claude-3-5-sonnet": {
            "display_name": "Anthropic Claude 3.5 Sonnet",
            "input_usd_per_1m_tokens": 3.00,
            "output_usd_per_1m_tokens": 15.00,
            "external_data_egress": True,
        },
        "gemini-1-5-pro": {
            "display_name": "Google Gemini 1.5 Pro",
            "input_usd_per_1m_tokens": 1.25,
            "output_usd_per_1m_tokens": 5.00,
            "external_data_egress": True,
        },
    },
    "self_hosted_slm_tiers": {
        "workstation-rtx4070-8gb-amortized": {
            "display_name": "On-Prem Workstation GPU (8 GB VRAM, ONNX FP16 Amortized)",
            "fixed_monthly_node_usd": 95.00,
            "sustained_rps_per_node": 42.0,
            "utilization_headroom_factor": 0.60,
            "vram_gb": 8.0,
            "external_data_egress": False,
        },
        "cloud-single-gpu-onnx-fp16": {
            "display_name": "Cloud Single-GPU Node (g4dn.xlarge / L4 Spot ONNX FP16)",
            "fixed_monthly_node_usd": 265.00,
            "sustained_rps_per_node": 55.0,
            "utilization_headroom_factor": 0.65,
            "vram_gb": 16.0,
            "external_data_egress": False,
        },
    },
}


class ProviderCostProjection(BaseModel):
    """TCO projection for a commercial LLM API or self-hosted ONNX FP16 SLM tier."""

    provider_id: str
    display_name: str
    deployment_mode: DeploymentMode
    external_data_egress: bool
    usd_per_1k_queries: float
    monthly_cost_1x_usd: float
    monthly_cost_10x_usd: float
    annual_cost_10x_usd: float
    nodes_required_at_10x: int | None = None


class FinOpsComparisonReport(BaseModel):
    """Executive FinOps comparison between local SLM ONNX FP16 and commercial frontier APIs."""

    baseline_monthly_queries_1x: int
    scale_monthly_queries_10x: int
    selected_slm_tier: str
    reference_frontier_api: str
    slm_monthly_1x_usd: float
    slm_monthly_10x_usd: float
    frontier_unpruned_monthly_1x_usd: float
    frontier_unpruned_monthly_10x_usd: float
    frontier_pruned_monthly_1x_usd: float
    frontier_pruned_monthly_10x_usd: float
    savings_vs_unpruned_at_10x_usd: float
    savings_vs_unpruned_at_10x_pct: float
    savings_vs_pruned_at_10x_usd: float
    savings_vs_pruned_at_10x_pct: float
    break_even_queries_per_month: int
    gdpr_zero_egress_compliant: bool
    projections: list[ProviderCostProjection]


class FinOpsSimulator:
    """Computes service economics and 10x scale TCO for SLM ONNX FP16 vs commercial APIs."""

    def __init__(self, pricing_yaml_path: Path | None = None) -> None:
        default_path = Path("configs/pricing_finops.yaml")
        target_path = pricing_yaml_path or default_path
        if target_path.exists():
            loaded = yaml.safe_load(target_path.read_text(encoding="utf-8"))
            self.config: dict[str, Any] = (
                loaded if isinstance(loaded, dict) else DEFAULT_FINOPS_CONFIG
            )
        else:
            self.config = DEFAULT_FINOPS_CONFIG

    @staticmethod
    def _api_cost_per_query(
        input_tokens: int,
        output_tokens: int,
        retry_rate: float,
        in_usd_per_1m: float,
        out_usd_per_1m: float,
    ) -> float:
        calls_per_query = 1.0 + max(0.0, retry_rate)
        single_call_usd = (
            input_tokens * in_usd_per_1m + output_tokens * out_usd_per_1m
        ) / 1_000_000.0
        return single_call_usd * calls_per_query

    @staticmethod
    def _slm_monthly_cost_and_nodes(
        monthly_queries: int,
        fixed_node_usd: float,
        sustained_rps: float,
        headroom_factor: float,
        peak_to_average_ratio: float = 4.0,
    ) -> tuple[float, int]:
        # Effective monthly query capacity per node accounting for peak business-hour bursts
        seconds_per_month = 30.0 * 86_400.0
        effective_rps = max(0.5, sustained_rps * headroom_factor / peak_to_average_ratio)
        monthly_capacity_per_node = effective_rps * seconds_per_month
        nodes = max(1, math.ceil(monthly_queries / monthly_capacity_per_node))
        return round(nodes * fixed_node_usd, 2), nodes

    def simulate(
        self,
        *,
        baseline_monthly_queries: int | None = None,
        scale_multiplier: int = 10,
        slm_tier: str = "cloud-single-gpu-onnx-fp16",
        reference_api: str = "gpt-4o",
        unpruned_input_tokens: int | None = None,
        pruned_input_tokens: int | None = None,
        avg_output_tokens: int | None = None,
    ) -> FinOpsComparisonReport:
        """Simulate 1x and 10x TCO across commercial APIs (unpruned & pruned) and SLM tiers."""
        q_1x = max(
            1_000,
            baseline_monthly_queries
            if baseline_monthly_queries is not None
            else int(self.config.get("default_baseline_monthly_queries", 100_000)),
        )
        mult = max(2, scale_multiplier)
        q_10x = q_1x * mult

        wt = self.config["workload_tokens"]
        in_unpruned = (
            unpruned_input_tokens
            if unpruned_input_tokens is not None
            else int(wt["unpruned_input_tokens"])
        )
        in_pruned = (
            pruned_input_tokens
            if pruned_input_tokens is not None
            else int(wt["pruned_input_tokens"])
        )
        out_toks = (
            avg_output_tokens if avg_output_tokens is not None else int(wt["avg_output_tokens"])
        )
        retry_rate = float(wt.get("self_healing_retry_rate", 0.12))

        apis: dict[str, dict[str, Any]] = self.config["commercial_apis"]
        tiers: dict[str, dict[str, Any]] = self.config["self_hosted_slm_tiers"]
        if reference_api not in apis:
            msg = f"Unknown reference_api '{reference_api}'. Available: {list(apis.keys())}"
            raise ValueError(msg)
        if slm_tier not in tiers:
            msg = f"Unknown slm_tier '{slm_tier}'. Available: {list(tiers.keys())}"
            raise ValueError(msg)

        projections: list[ProviderCostProjection] = []

        # 1. Commercial API projections (both Unpruned 50-table DDL and Schema-Pruned DDL)
        for api_id, spec in apis.items():
            in_price = float(spec["input_usd_per_1m_tokens"])
            out_price = float(spec["output_usd_per_1m_tokens"])

            cpq_unpruned = self._api_cost_per_query(
                in_unpruned, out_toks, retry_rate, in_price, out_price
            )
            projections.append(
                ProviderCostProjection(
                    provider_id=f"{api_id}-unpruned",
                    display_name=f"{spec['display_name']} (50-Table Unpruned Prompt)",
                    deployment_mode="commercial_api_unpruned",
                    external_data_egress=True,
                    usd_per_1k_queries=round(cpq_unpruned * 1_000.0, 4),
                    monthly_cost_1x_usd=round(cpq_unpruned * q_1x, 2),
                    monthly_cost_10x_usd=round(cpq_unpruned * q_10x, 2),
                    annual_cost_10x_usd=round(cpq_unpruned * q_10x * 12.0, 2),
                )
            )

            cpq_pruned = self._api_cost_per_query(
                in_pruned, out_toks, retry_rate, in_price, out_price
            )
            projections.append(
                ProviderCostProjection(
                    provider_id=f"{api_id}-pruned",
                    display_name=f"{spec['display_name']} (Schema-Pruned Prompt)",
                    deployment_mode="commercial_api_pruned",
                    external_data_egress=True,
                    usd_per_1k_queries=round(cpq_pruned * 1_000.0, 4),
                    monthly_cost_1x_usd=round(cpq_pruned * q_1x, 2),
                    monthly_cost_10x_usd=round(cpq_pruned * q_10x, 2),
                    annual_cost_10x_usd=round(cpq_pruned * q_10x * 12.0, 2),
                )
            )

        # 2. Self-hosted SLM ONNX FP16 projections
        for tier_id, t_spec in tiers.items():
            node_usd = float(t_spec["fixed_monthly_node_usd"])
            rps = float(t_spec["sustained_rps_per_node"])
            headroom = float(t_spec["utilization_headroom_factor"])
            cost_1x, _ = self._slm_monthly_cost_and_nodes(q_1x, node_usd, rps, headroom)
            cost_10x, nodes_10x = self._slm_monthly_cost_and_nodes(q_10x, node_usd, rps, headroom)
            usd_per_1k_at_10x = round((cost_10x / float(q_10x)) * 1_000.0, 4)
            projections.append(
                ProviderCostProjection(
                    provider_id=tier_id,
                    display_name=str(t_spec["display_name"]),
                    deployment_mode="self_hosted_slm_onnx_fp16",
                    external_data_egress=bool(t_spec.get("external_data_egress", False)),
                    usd_per_1k_queries=usd_per_1k_at_10x,
                    monthly_cost_1x_usd=cost_1x,
                    monthly_cost_10x_usd=cost_10x,
                    annual_cost_10x_usd=round(cost_10x * 12.0, 2),
                    nodes_required_at_10x=nodes_10x,
                )
            )

        by_id = {p.provider_id: p for p in projections}
        slm_proj = by_id[slm_tier]
        ref_unpruned = by_id[f"{reference_api}-unpruned"]
        ref_pruned = by_id[f"{reference_api}-pruned"]

        sav_unpruned_usd = round(
            ref_unpruned.monthly_cost_10x_usd - slm_proj.monthly_cost_10x_usd, 2
        )
        sav_unpruned_pct = round(
            (sav_unpruned_usd / max(0.01, ref_unpruned.monthly_cost_10x_usd)) * 100.0, 2
        )

        sav_pruned_usd = round(ref_pruned.monthly_cost_10x_usd - slm_proj.monthly_cost_10x_usd, 2)
        sav_pruned_pct = round(
            (sav_pruned_usd / max(0.01, ref_pruned.monthly_cost_10x_usd)) * 100.0, 2
        )

        # Break-even single-node volume vs pruned reference API
        ref_cpq_pruned = self._api_cost_per_query(
            in_pruned,
            out_toks,
            retry_rate,
            float(apis[reference_api]["input_usd_per_1m_tokens"]),
            float(apis[reference_api]["output_usd_per_1m_tokens"]),
        )
        single_node_usd = float(tiers[slm_tier]["fixed_monthly_node_usd"])
        break_even = math.ceil(single_node_usd / max(1e-9, ref_cpq_pruned))

        return FinOpsComparisonReport(
            baseline_monthly_queries_1x=q_1x,
            scale_monthly_queries_10x=q_10x,
            selected_slm_tier=slm_tier,
            reference_frontier_api=reference_api,
            slm_monthly_1x_usd=slm_proj.monthly_cost_1x_usd,
            slm_monthly_10x_usd=slm_proj.monthly_cost_10x_usd,
            frontier_unpruned_monthly_1x_usd=ref_unpruned.monthly_cost_1x_usd,
            frontier_unpruned_monthly_10x_usd=ref_unpruned.monthly_cost_10x_usd,
            frontier_pruned_monthly_1x_usd=ref_pruned.monthly_cost_1x_usd,
            frontier_pruned_monthly_10x_usd=ref_pruned.monthly_cost_10x_usd,
            savings_vs_unpruned_at_10x_usd=sav_unpruned_usd,
            savings_vs_unpruned_at_10x_pct=sav_unpruned_pct,
            savings_vs_pruned_at_10x_usd=sav_pruned_usd,
            savings_vs_pruned_at_10x_pct=sav_pruned_pct,
            break_even_queries_per_month=break_even,
            gdpr_zero_egress_compliant=not slm_proj.external_data_egress,
            projections=projections,
        )
