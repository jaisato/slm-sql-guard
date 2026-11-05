"""Complex nested Pydantic v2 schemas for enterprise structured extraction."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ExtractionTaskType = Literal[
    "invoice",
    "b2b_contract",
    "incident_report",
    "purchase_order",
]
CurrencyCode = Literal["EUR", "USD", "GBP"]
SeverityLevel = Literal["SEV-1", "SEV-2", "SEV-3", "SEV-4"]
JurisdictionCode = Literal["ES-MD", "ES-CT", "EU-DE", "EU-FR", "EU-IE", "UK-LON"]


class InvoiceParty(BaseModel):
    """Legal entity issuing or receiving a commercial invoice."""

    model_config = ConfigDict(extra="forbid")

    legal_name: str = Field(min_length=2, max_length=120)
    tax_id: str = Field(pattern=r"^[A-Z0-9\-]{8,15}$")
    country_iso2: str = Field(pattern=r"^[A-Z]{2}$")


class InvoiceLineItem(BaseModel):
    """Single billed line item on a corporate invoice."""

    model_config = ConfigDict(extra="forbid")

    sku: str = Field(min_length=3, max_length=32)
    description: str = Field(min_length=3, max_length=200)
    quantity: int = Field(ge=1, le=100000)
    unit_price: float = Field(gt=0.0)
    line_total: float = Field(gt=0.0)

    @model_validator(mode="after")
    def verify_line_total(self) -> InvoiceLineItem:
        expected = round(self.quantity * self.unit_price, 2)
        if abs(self.line_total - expected) > 0.05:
            msg = (
                f"line_total ({self.line_total}) does not match quantity * unit_price ({expected})"
            )
            raise ValueError(msg)
        return self


class TaxBreakdown(BaseModel):
    """VAT / withholding tax breakdown."""

    model_config = ConfigDict(extra="forbid")

    tax_type: Literal["IVA", "VAT", "IGIC"] = "IVA"
    tax_rate_pct: float = Field(ge=0.0, le=30.0)
    tax_amount: float = Field(ge=0.0)


class InvoiceExtraction(BaseModel):
    """Structured extraction target for corporate invoices."""

    model_config = ConfigDict(extra="forbid")

    document_type: Literal["invoice"] = "invoice"
    invoice_id: str = Field(pattern=r"^INV-\d{4}-\d{4,6}$")
    issue_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    due_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    currency: CurrencyCode = "EUR"
    vendor: InvoiceParty
    customer: InvoiceParty
    line_items: list[InvoiceLineItem] = Field(min_length=1)
    subtotal: float = Field(gt=0.0)
    tax: TaxBreakdown
    total_amount: float = Field(gt=0.0)
    payment_terms_days: int = Field(ge=0, le=180)

    @model_validator(mode="after")
    def verify_invoice_totals(self) -> InvoiceExtraction:
        lines_sum = round(sum(item.line_total for item in self.line_items), 2)
        if abs(self.subtotal - lines_sum) > 0.05:
            msg = f"subtotal ({self.subtotal}) != sum of line_items ({lines_sum})"
            raise ValueError(msg)
        expected_total = round(self.subtotal + self.tax.tax_amount, 2)
        if abs(self.total_amount - expected_total) > 0.05:
            msg = f"total_amount ({self.total_amount}) != subtotal + tax ({expected_total})"
            raise ValueError(msg)
        return self


class ContractObligation(BaseModel):
    """Deliverable or contractual obligation bound to a party."""

    model_config = ConfigDict(extra="forbid")

    clause_ref: str = Field(pattern=r"^CL-\d{1,3}(\.\d{1,2})?$")
    obligated_party: Literal["provider", "client", "mutual"]
    summary: str = Field(min_length=5, max_length=240)
    mandatory: bool = True


class SlaPenaltyTier(BaseModel):
    """Service level availability tier and associated credit percentage."""

    model_config = ConfigDict(extra="forbid")

    min_uptime_pct: float = Field(ge=90.0, le=99.99)
    service_credit_pct: float = Field(ge=1.0, le=100.0)


class GdprDataProcessingTerms(BaseModel):
    """GDPR Article 28 Data Processing Agreement parameters."""

    model_config = ConfigDict(extra="forbid")

    dpa_included: bool
    eu_data_residency_required: bool
    breach_notification_hours: int = Field(ge=1, le=72)
    subprocessor_prior_consent: bool


class B2BContractClauseExtraction(BaseModel):
    """Structured extraction target for B2B SaaS / enterprise contracts."""

    model_config = ConfigDict(extra="forbid")

    document_type: Literal["b2b_contract"] = "b2b_contract"
    contract_id: str = Field(pattern=r"^CTR-\d{4}-\d{4,6}$")
    effective_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    term_months: int = Field(ge=1, le=120)
    auto_renewal: bool
    annual_contract_value_eur: float = Field(gt=0.0)
    liability_cap_multiplier: float = Field(ge=0.5, le=10.0)
    governing_jurisdiction: JurisdictionCode
    gdpr_terms: GdprDataProcessingTerms
    sla_tiers: list[SlaPenaltyTier] = Field(min_length=1)
    obligations: list[ContractObligation] = Field(min_length=1)


class AffectedService(BaseModel):
    """Microservice or platform component impacted by an operational incident."""

    model_config = ConfigDict(extra="forbid")

    service_name: str = Field(min_length=2, max_length=80)
    region: Literal["eu-west-1", "eu-central-1", "us-east-1", "global"]
    error_rate_pct: float = Field(ge=0.0, le=100.0)


class RemediationAction(BaseModel):
    """Corrective or preventive engineering action item."""

    model_config = ConfigDict(extra="forbid")

    action_id: str = Field(pattern=r"^ACT-\d{3,5}$")
    owner_team: str = Field(min_length=2, max_length=60)
    description: str = Field(min_length=5, max_length=200)
    completed: bool


class IncidentReportExtraction(BaseModel):
    """Structured extraction target for SRE / production incident reports."""

    model_config = ConfigDict(extra="forbid")

    document_type: Literal["incident_report"] = "incident_report"
    incident_id: str = Field(pattern=r"^INC-\d{4}-\d{4,6}$")
    severity: SeverityLevel
    detected_at_utc: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    duration_minutes: int = Field(ge=1, le=43200)
    customer_data_exposed: bool
    root_cause_category: Literal[
        "database_lock",
        "network_partition",
        "bad_deployment",
        "memory_oom",
        "certificate_expiry",
    ]
    affected_services: list[AffectedService] = Field(min_length=1)
    remediation_actions: list[RemediationAction] = Field(min_length=1)


class SupplierSummary(BaseModel):
    """Approved vendor record on an ERP purchase order."""

    model_config = ConfigDict(extra="forbid")

    supplier_code: str = Field(pattern=r"^SUP-\d{4,6}$")
    supplier_name: str = Field(min_length=2, max_length=120)


class OrderLine(BaseModel):
    """Itemized line in a corporate purchase order."""

    model_config = ConfigDict(extra="forbid")

    part_number: str = Field(min_length=3, max_length=40)
    units: int = Field(ge=1, le=50000)
    unit_cost_eur: float = Field(gt=0.0)


class DeliverySchedule(BaseModel):
    """Warehouse destination and target delivery window."""

    model_config = ConfigDict(extra="forbid")

    warehouse_code: str = Field(pattern=r"^WH-[A-Z]{2}-\d{2}$")
    requested_delivery_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    incoterm: Literal["DAP", "DDP", "FCA", "EXW"]


class PurchaseOrderExtraction(BaseModel):
    """Structured extraction target for ERP purchase orders."""

    model_config = ConfigDict(extra="forbid")

    document_type: Literal["purchase_order"] = "purchase_order"
    po_number: str = Field(pattern=r"^PO-\d{4}-\d{4,6}$")
    cost_center: str = Field(pattern=r"^CC-\d{3,5}$")
    supplier: SupplierSummary
    delivery: DeliverySchedule
    lines: list[OrderLine] = Field(min_length=1)
    total_order_eur: float = Field(gt=0.0)
    approval_required: bool

    @field_validator("total_order_eur")
    @classmethod
    def round_total(cls, value: float) -> float:
        return round(value, 2)

    @model_validator(mode="after")
    def verify_po_total(self) -> PurchaseOrderExtraction:
        expected = round(sum(line.units * line.unit_cost_eur for line in self.lines), 2)
        if abs(self.total_order_eur - expected) > 0.05:
            msg = f"total_order_eur ({self.total_order_eur}) != sum of lines ({expected})"
            raise ValueError(msg)
        return self


EXTRACTION_SCHEMA_REGISTRY: dict[ExtractionTaskType, type[BaseModel]] = {
    "invoice": InvoiceExtraction,
    "b2b_contract": B2BContractClauseExtraction,
    "incident_report": IncidentReportExtraction,
    "purchase_order": PurchaseOrderExtraction,
}


def get_extraction_schema(task_type: ExtractionTaskType) -> type[BaseModel]:
    """Return the Pydantic v2 model class for the requested extraction task."""
    return EXTRACTION_SCHEMA_REGISTRY[task_type]


def validate_extraction_payload(
    task_type: ExtractionTaskType,
    payload: dict[str, Any] | str,
) -> BaseModel:
    """Validate a raw dictionary or JSON string against the target Pydantic v2 schema."""
    schema_cls = get_extraction_schema(task_type)
    if isinstance(payload, str):
        return schema_cls.model_validate_json(payload)
    return schema_cls.model_validate(payload)
