"""Synthetic training dataset generator for SLM structured JSON extraction."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from slm_sql_guard.extraction.schemas import (
    EXTRACTION_SCHEMA_REGISTRY,
    AffectedService,
    B2BContractClauseExtraction,
    ContractObligation,
    DeliverySchedule,
    ExtractionTaskType,
    GdprDataProcessingTerms,
    IncidentReportExtraction,
    InvoiceExtraction,
    InvoiceLineItem,
    InvoiceParty,
    OrderLine,
    PurchaseOrderExtraction,
    RemediationAction,
    SlaPenaltyTier,
    SupplierSummary,
    TaxBreakdown,
    validate_extraction_payload,
)

SYSTEM_EXTRACTION_PROMPT = (
    "You are a deterministic enterprise JSON extraction SLM. "
    "Extract the structured record from the unstructured document strictly adhering "
    "to the target Pydantic v2 JSON schema. Output valid JSON only."
)


class SyntheticSample(BaseModel):
    """Single instruction-tuning and evaluation sample for structured extraction."""

    sample_id: str
    task_type: ExtractionTaskType
    source_text: str
    target_json: str
    messages: list[dict[str, str]]
    token_estimate: int = Field(ge=1)


class DatasetQualityReport(BaseModel):
    """Quality and schema adherence summary for a generated dataset split."""

    total_samples: int
    train_count: int
    val_count: int
    test_count: int
    counts_by_task: dict[str, int]
    pydantic_adherence_rate: float
    null_or_missing_targets: int
    avg_token_estimate: float


class DatasetSplit(BaseModel):
    """Stratified train / validation / test split created prior to any model fitting."""

    train: list[SyntheticSample]
    val: list[SyntheticSample]
    test: list[SyntheticSample]
    quality_report: DatasetQualityReport


class SyntheticDatasetGenerator:
    """Deterministic generator producing corporate documents and validated JSON targets."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._rng = random.Random(seed)

    def generate_sample(self, index: int, task_type: ExtractionTaskType) -> SyntheticSample:
        """Create one synthetic document + Pydantic v2 validated JSON target."""
        model_obj: BaseModel
        if task_type == "invoice":
            model_obj, text = self._build_invoice(index)
        elif task_type == "b2b_contract":
            model_obj, text = self._build_contract(index)
        elif task_type == "incident_report":
            model_obj, text = self._build_incident(index)
        else:
            model_obj, text = self._build_purchase_order(index)

        # Explicitly re-validate through the registry to guarantee 100% Pydantic v2 adherence
        json_str = model_obj.model_dump_json()
        validate_extraction_payload(task_type, json_str)

        schema_name = EXTRACTION_SCHEMA_REGISTRY[task_type].__name__
        user_prompt = f"Task: Extract `{task_type}` ({schema_name}) as JSON.\nDocument:\n{text}"
        messages = [
            {"role": "system", "content": SYSTEM_EXTRACTION_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json_str},
        ]
        token_estimate = max(1, (len(user_prompt) + len(json_str)) // 4)
        return SyntheticSample(
            sample_id=f"{task_type}-{index:05d}",
            task_type=task_type,
            source_text=text,
            target_json=json_str,
            messages=messages,
            token_estimate=token_estimate,
        )

    def generate_dataset(
        self,
        samples_per_task: int = 60,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
    ) -> DatasetSplit:
        """Generate a stratified dataset split across all 4 extraction task types."""
        if samples_per_task < 4:
            msg = "samples_per_task must be at least 4 to populate train/val/test splits"
            raise ValueError(msg)

        train: list[SyntheticSample] = []
        val: list[SyntheticSample] = []
        test: list[SyntheticSample] = []
        counts_by_task: dict[str, int] = {}

        task_types: list[ExtractionTaskType] = [
            "invoice",
            "b2b_contract",
            "incident_report",
            "purchase_order",
        ]
        global_idx = 1
        for task in task_types:
            task_samples: list[SyntheticSample] = []
            for _ in range(samples_per_task):
                task_samples.append(self.generate_sample(global_idx, task))
                global_idx += 1

            counts_by_task[task] = len(task_samples)
            n_train = max(1, round(len(task_samples) * train_ratio))
            n_val = max(1, round(len(task_samples) * val_ratio))
            if n_train + n_val >= len(task_samples):
                n_train = max(1, len(task_samples) - 2)
                n_val = 1

            train.extend(task_samples[:n_train])
            val.extend(task_samples[n_train : n_train + n_val])
            test.extend(task_samples[n_train + n_val :])

        all_samples = train + val + test
        valid_count = 0
        null_targets = 0
        for sample in all_samples:
            if not sample.target_json or not sample.source_text:
                null_targets += 1
            else:
                validate_extraction_payload(sample.task_type, sample.target_json)
                valid_count += 1

        total = len(all_samples)
        avg_tokens = round(sum(s.token_estimate for s in all_samples) / max(1, total), 2)
        report = DatasetQualityReport(
            total_samples=total,
            train_count=len(train),
            val_count=len(val),
            test_count=len(test),
            counts_by_task=counts_by_task,
            pydantic_adherence_rate=round(valid_count / max(1, total), 4),
            null_or_missing_targets=null_targets,
            avg_token_estimate=avg_tokens,
        )
        return DatasetSplit(
            train=train,
            val=val,
            test=test,
            quality_report=report,
        )

    @staticmethod
    def save_splits_jsonl(split: DatasetSplit, output_dir: Path) -> dict[str, Path]:
        """Persist train, val, test JSONL files and quality report JSON."""
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        for name, records in (
            ("train", split.train),
            ("val", split.val),
            ("test", split.test),
        ):
            file_path = output_dir / f"{name}.jsonl"
            with file_path.open("w", encoding="utf-8") as handle:
                for item in records:
                    handle.write(item.model_dump_json() + "\n")
            paths[name] = file_path

        report_path = output_dir / "dataset_quality_report.json"
        report_path.write_text(
            json.dumps(split.quality_report.model_dump(), indent=2),
            encoding="utf-8",
        )
        paths["report"] = report_path
        return paths

    def _build_invoice(self, index: int) -> tuple[InvoiceExtraction, str]:
        vendors = [
            ("Iberia Cloud Systems S.L.", "ESB87654321", "ES"),
            ("Nordic DataCore GmbH", "DE298374651", "DE"),
            ("Atlas Compute Services Ltd", "GB918273645", "GB"),
        ]
        customers = [
            ("Grupo Financiero Cantábrico S.A.", "ESA12345678", "ES"),
            ("Logística Mediterránea S.L.", "ESB44556677", "ES"),
            ("EuroRetail Holding B.V.", "NL812345679", "NL"),
        ]
        v_name, v_tax, v_country = self._rng.choice(vendors)
        c_name, c_tax, c_country = self._rng.choice(customers)
        qty1 = self._rng.randint(2, 25)
        price1 = round(self._rng.uniform(45.0, 420.0), 2)
        total1 = round(qty1 * price1, 2)

        qty2 = self._rng.randint(1, 15)
        price2 = round(self._rng.uniform(120.0, 850.0), 2)
        total2 = round(qty2 * price2, 2)

        subtotal = round(total1 + total2, 2)
        rate = 21.0
        tax_amount = round(subtotal * (rate / 100.0), 2)
        total_amount = round(subtotal + tax_amount, 2)
        day = self._rng.randint(1, 20)
        issue_date = f"2026-03-{day:02d}"
        due_date = f"2026-04-{day:02d}"
        invoice_id = f"INV-2026-{1000 + index:04d}"

        inv = InvoiceExtraction(
            invoice_id=invoice_id,
            issue_date=issue_date,
            due_date=due_date,
            currency="EUR",
            vendor=InvoiceParty(legal_name=v_name, tax_id=v_tax, country_iso2=v_country),
            customer=InvoiceParty(legal_name=c_name, tax_id=c_tax, country_iso2=c_country),
            line_items=[
                InvoiceLineItem(
                    sku=f"SKU-GPU-{index % 90 + 10}",
                    description="Dedicated ONNX FP16 Inference Node Reservation",
                    quantity=qty1,
                    unit_price=price1,
                    line_total=total1,
                ),
                InvoiceLineItem(
                    sku=f"SKU-SUP-{index % 50 + 10}",
                    description="24x7 Enterprise Guardrail Support Plan",
                    quantity=qty2,
                    unit_price=price2,
                    line_total=total2,
                ),
            ],
            subtotal=subtotal,
            tax=TaxBreakdown(tax_type="IVA", tax_rate_pct=rate, tax_amount=tax_amount),
            total_amount=total_amount,
            payment_terms_days=30,
        )
        doc_text = (
            f"FACTURA COMERCIAL: {inv.invoice_id} | Fecha emisión: {inv.issue_date} | "
            f"Vencimiento: {inv.due_date} (Plazo: 30 días) | Moneda: EUR\n"
            f"Emisor: {v_name} (NIF/VAT: {v_tax}, País: {v_country})\n"
            f"Cliente: {c_name} (NIF/VAT: {c_tax}, País: {c_country})\n"
            f"Conceptos:\n"
            f"  1) [{inv.line_items[0].sku}] {inv.line_items[0].description} "
            f"- Cant: {qty1} x {price1:.2f} EUR = {total1:.2f} EUR\n"
            f"  2) [{inv.line_items[1].sku}] {inv.line_items[1].description} "
            f"- Cant: {qty2} x {price2:.2f} EUR = {total2:.2f} EUR\n"
            f"Base Imponible: {subtotal:.2f} EUR | IVA ({rate:.1f}%): {tax_amount:.2f} EUR | "
            f"TOTAL FACTURA: {total_amount:.2f} EUR"
        )
        return inv, doc_text

    def _build_contract(self, index: int) -> tuple[B2BContractClauseExtraction, str]:
        jurisdictions: list[Any] = ["ES-MD", "ES-CT", "EU-DE", "EU-FR", "EU-IE"]
        jurisdiction = self._rng.choice(jurisdictions)
        acv = round(self._rng.uniform(24000.0, 280000.0), 2)
        term = self._rng.choice([12, 24, 36])
        breach_hours = self._rng.choice([24, 48, 72])
        contract_id = f"CTR-2026-{2000 + index:04d}"
        ctr = B2BContractClauseExtraction(
            contract_id=contract_id,
            effective_date="2026-02-01",
            term_months=term,
            auto_renewal=True,
            annual_contract_value_eur=acv,
            liability_cap_multiplier=2.0,
            governing_jurisdiction=jurisdiction,
            gdpr_terms=GdprDataProcessingTerms(
                dpa_included=True,
                eu_data_residency_required=True,
                breach_notification_hours=breach_hours,
                subprocessor_prior_consent=True,
            ),
            sla_tiers=[
                SlaPenaltyTier(min_uptime_pct=99.9, service_credit_pct=10.0),
                SlaPenaltyTier(min_uptime_pct=99.0, service_credit_pct=25.0),
            ],
            obligations=[
                ContractObligation(
                    clause_ref="CL-4.1",
                    obligated_party="provider",
                    summary="Maintain ISO 27001 certification and GDPR Art. 28 encryption controls",
                    mandatory=True,
                ),
                ContractObligation(
                    clause_ref="CL-7.2",
                    obligated_party="client",
                    summary="Provide quarterly volume forecast for SLM inference capacity",
                    mandatory=False,
                ),
            ],
        )
        doc_text = (
            f"CONTRATO MARCO B2B: {contract_id} | Entrada en vigor: 2026-02-01 | "
            f"Duración: {term} meses (Renovación automática: Sí)\n"
            f"Valor Anual (ACV): {acv:.2f} EUR | Límite responsabilidad: 2.0x ACV | "
            f"Jurisdicción: {jurisdiction}\n"
            f"RGPD / GDPR: DPA incluido=Sí, Residencia UE=Sí, Notificación brecha={breach_hours}h, "
            f"Consentimiento previo subencargados=Sí.\n"
            f"Penalizaciones SLA: >=99.9% uptime -> 10.0% crédito; "
            f">=99.0% uptime -> 25.0% crédito.\n"
            f"Obligaciones: [CL-4.1] (provider, obligatoria): Maintain ISO 27001 certification "
            f"and GDPR Art. 28 encryption controls. [CL-7.2] (client, opcional): "
            f"Provide quarterly volume forecast for SLM inference capacity."
        )
        return ctr, doc_text

    def _build_incident(self, index: int) -> tuple[IncidentReportExtraction, str]:
        severities: list[Any] = ["SEV-1", "SEV-2", "SEV-3"]
        causes: list[Any] = [
            "database_lock",
            "network_partition",
            "bad_deployment",
            "memory_oom",
        ]
        sev = self._rng.choice(severities)
        cause = self._rng.choice(causes)
        duration = self._rng.randint(8, 95)
        err_rate = round(self._rng.uniform(4.5, 42.0), 1)
        inc_id = f"INC-2026-{3000 + index:04d}"

        inc = IncidentReportExtraction(
            incident_id=inc_id,
            severity=sev,
            detected_at_utc="2026-03-15T14:22:00Z",
            duration_minutes=duration,
            customer_data_exposed=False,
            root_cause_category=cause,
            affected_services=[
                AffectedService(
                    service_name="sql-guard-gateway",
                    region="eu-west-1",
                    error_rate_pct=err_rate,
                )
            ],
            remediation_actions=[
                RemediationAction(
                    action_id=f"ACT-{400 + (index % 500):03d}",
                    owner_team="Platform-SRE",
                    description=(
                        "Enforce PostgreSQL statement_timeout and connection pool circuit breaker"
                    ),
                    completed=True,
                )
            ],
        )
        rem = inc.remediation_actions[0]
        doc_text = (
            f"INFORME POST-MORTEM: {inc_id} | Severidad: {sev} | Detectado: 2026-03-15T14:22:00Z\n"
            f"Duración: {duration} minutos | Exposición datos clientes (PII): No\n"
            f"Causa raíz: {cause} | Servicio afectado: sql-guard-gateway (eu-west-1, "
            f"error rate {err_rate:.1f}%)\n"
            f"Acción correctiva [{rem.action_id}] ({rem.owner_team}, "
            f"completada=Sí): {rem.description}"
        )
        return inc, doc_text

    def _build_purchase_order(self, index: int) -> tuple[PurchaseOrderExtraction, str]:
        units1 = self._rng.randint(5, 40)
        cost1 = round(self._rng.uniform(80.0, 600.0), 2)
        units2 = self._rng.randint(2, 20)
        cost2 = round(self._rng.uniform(150.0, 900.0), 2)
        total = round(units1 * cost1 + units2 * cost2, 2)
        po_num = f"PO-2026-{5000 + index:04d}"
        sup_code = f"SUP-{1000 + (index % 200):04d}"

        po = PurchaseOrderExtraction(
            po_number=po_num,
            cost_center=f"CC-{200 + (index % 50):03d}",
            supplier=SupplierSummary(
                supplier_code=sup_code,
                supplier_name="Componentes Industriales Ibéricos S.A.",
            ),
            delivery=DeliverySchedule(
                warehouse_code="WH-ES-01",
                requested_delivery_date="2026-05-10",
                incoterm="DDP",
            ),
            lines=[
                OrderLine(part_number="PN-NVME-4TB", units=units1, unit_cost_eur=cost1),
                OrderLine(part_number="PN-RACK-PSU", units=units2, unit_cost_eur=cost2),
            ],
            total_order_eur=total,
            approval_required=total >= 10000.0,
        )
        doc_text = (
            f"PEDIDO DE COMPRA ERP: {po_num} | Centro de coste: {po.cost_center}\n"
            f"Proveedor: {po.supplier.supplier_name} ({sup_code})\n"
            f"Entrega: Almacén {po.delivery.warehouse_code}, Fecha solicitada: "
            f"{po.delivery.requested_delivery_date}, Incoterm: {po.delivery.incoterm}\n"
            f"Líneas: 1) PN-NVME-4TB: {units1} uds x {cost1:.2f} EUR | "
            f"2) PN-RACK-PSU: {units2} uds x {cost2:.2f} EUR\n"
            f"Importe Total: {total:.2f} EUR | Requiere firma dirección: "
            f"{'Sí' if po.approval_required else 'No'}"
        )
        return po, doc_text
