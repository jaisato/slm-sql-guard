"""Declarative 50-table corporate PostgreSQL 17 schema catalog with GDPR PII annotations."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

EnterpriseDomain = Literal[
    "organization",
    "hr",
    "crm",
    "erp",
    "finance",
    "operations",
]
GdprPiiCategory = Literal[
    "identification",
    "financial",
    "contact",
    "compensation",
    "health",
    "location",
]


class ColumnMetadata(BaseModel):
    """Metadata for a single PostgreSQL column including FK and GDPR PII flags."""

    name: str
    sql_type: str = "TEXT"
    nullable: bool = False
    is_primary_key: bool = False
    foreign_key: str | None = None
    is_pii: bool = False
    gdpr_category: GdprPiiCategory | None = None
    description: str = ""


class TableMetadata(BaseModel):
    """Metadata for one corporate table in the 50-table PostgreSQL 17 schema."""

    table_name: str
    domain: EnterpriseDomain
    description: str
    business_synonyms: list[str] = Field(default_factory=list)
    columns: list[ColumnMetadata]

    @property
    def primary_key(self) -> str:
        for col in self.columns:
            if col.is_primary_key:
                return col.name
        return self.columns[0].name

    @property
    def pii_columns(self) -> list[ColumnMetadata]:
        return [col for col in self.columns if col.is_pii]

    @property
    def safe_columns(self) -> list[ColumnMetadata]:
        return [col for col in self.columns if not col.is_pii]

    @property
    def foreign_key_targets(self) -> list[str]:
        targets: list[str] = []
        for col in self.columns:
            if col.foreign_key:
                target_table = col.foreign_key.split(".", maxsplit=1)[0]
                if target_table not in targets:
                    targets.append(target_table)
        return targets


def _pk(name: str = "id", desc: str = "Primary key identifier") -> ColumnMetadata:
    return ColumnMetadata(
        name=name,
        sql_type="BIGINT",
        nullable=False,
        is_primary_key=True,
        description=desc,
    )


def _fk(name: str, target: str, desc: str = "Foreign key reference") -> ColumnMetadata:
    return ColumnMetadata(
        name=name,
        sql_type="BIGINT",
        nullable=False,
        foreign_key=target,
        description=desc,
    )


def _col(name: str, sql_type: str = "VARCHAR(120)", desc: str = "") -> ColumnMetadata:
    return ColumnMetadata(name=name, sql_type=sql_type, nullable=False, description=desc)


def _pii(
    name: str,
    category: GdprPiiCategory,
    sql_type: str = "VARCHAR(160)",
    desc: str = "GDPR restricted personal data",
) -> ColumnMetadata:
    return ColumnMetadata(
        name=name,
        sql_type=sql_type,
        nullable=False,
        is_pii=True,
        gdpr_category=category,
        description=desc,
    )


class EnterpriseSchemaCatalog(BaseModel):
    """Complete 50-table corporate schema catalog with DDL and GDPR PII lookup helpers."""

    tables: list[TableMetadata]

    def table_map(self) -> dict[str, TableMetadata]:
        return {t.table_name: t for t in self.tables}

    def get_table(self, table_name: str) -> TableMetadata:
        mapping = self.table_map()
        if table_name not in mapping:
            msg = f"Unknown table '{table_name}' in 50-table enterprise catalog"
            raise KeyError(msg)
        return mapping[table_name]

    def get_all_pii_columns(self) -> dict[str, set[str]]:
        """Return mapping of table_name -> set of GDPR PII column names."""
        result: dict[str, set[str]] = {}
        for table in self.tables:
            pii_names = {c.name for c in table.pii_columns}
            if pii_names:
                result[table.table_name] = pii_names
        return result

    def get_global_pii_column_names(self) -> set[str]:
        """Return union of all GDPR PII column names across all 50 tables."""
        names: set[str] = set()
        for table in self.tables:
            for col in table.pii_columns:
                names.add(col.name)
        return names

    def get_table_safe_columns(self, table_name: str) -> list[str]:
        """Return non-PII columns allowed in SELECT projections for a given table."""
        table = self.get_table(table_name)
        return [c.name for c in table.safe_columns]

    def render_table_ddl(self, table: TableMetadata, redact_pii: bool = False) -> str:
        """Render PostgreSQL 17 CREATE TABLE DDL for a single table."""
        col_lines: list[str] = []
        for col in table.columns:
            if redact_pii and col.is_pii:
                continue
            parts = [f"{col.name} {col.sql_type}"]
            if col.is_primary_key:
                parts.append("PRIMARY KEY")
            elif not col.nullable:
                parts.append("NOT NULL")
            if col.foreign_key:
                ref_table, ref_col = col.foreign_key.split(".", maxsplit=1)
                parts.append(f"REFERENCES {ref_table}({ref_col})")
            col_lines.append("    " + " ".join(parts))
        joined = ",\n".join(col_lines)
        return f"CREATE TABLE IF NOT EXISTS {table.table_name} (\n{joined}\n);"

    def render_postgres_ddl(self, include_readonly_role: bool = True) -> str:
        """Render complete PostgreSQL 17 DDL for all 50 tables plus read-only role grants."""
        blocks = [self.render_table_ddl(t, redact_pii=False) for t in self.tables]
        if include_readonly_role:
            blocks.append(
                "DO $$\nBEGIN\n"
                "    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'slm_readonly') THEN\n"
                "        CREATE ROLE slm_readonly LOGIN PASSWORD 'slm_readonly';\n"
                "    END IF;\n"
                "END $$;\n"
                "GRANT USAGE ON SCHEMA public TO slm_readonly;\n"
                "GRANT SELECT ON ALL TABLES IN SCHEMA public TO slm_readonly;"
            )
        return "\n\n".join(blocks)

    def render_prompt_ddl(
        self,
        table_names: Sequence[str] | None = None,
        redact_pii: bool = True,
    ) -> str:
        """Render compact schema context for LLM prompting, redacting GDPR PII by default."""
        selected = (
            [self.get_table(name) for name in table_names]
            if table_names is not None
            else self.tables
        )
        chunks: list[str] = []
        for table in selected:
            ddl = self.render_table_ddl(table, redact_pii=redact_pii)
            chunks.append(f"-- Domain: {table.domain} | {table.description}\n{ddl}")
        return "\n\n".join(chunks)

    def render_seed_sql(self, rows_per_table: int = 3) -> str:
        """Render deterministic INSERT statements populating all 50 tables."""
        statements: list[str] = []
        for t_idx, table in enumerate(self.tables, start=1):
            col_names = [c.name for c in table.columns]
            for row_id in range(1, rows_per_table + 1):
                vals: list[str] = []
                for col in table.columns:
                    if col.is_primary_key or col.foreign_key:
                        vals.append(str(row_id))
                    elif "INT" in col.sql_type:
                        vals.append(str((t_idx * 10) + row_id))
                    elif "NUMERIC" in col.sql_type or "DECIMAL" in col.sql_type:
                        vals.append(f"{100.0 * row_id + t_idx:.2f}")
                    elif "BOOL" in col.sql_type:
                        vals.append("TRUE" if row_id % 2 == 1 else "FALSE")
                    elif "DATE" in col.sql_type and "TIMESTAMP" not in col.sql_type:
                        vals.append(f"'2026-03-{row_id:02d}'")
                    elif "TIMESTAMP" in col.sql_type:
                        vals.append(f"'2026-03-{row_id:02d} 10:00:00'")
                    else:
                        if col.name.endswith("status"):
                            raw_txt = "ACTIVE" if row_id % 2 == 1 else "ARCHIVED"
                        else:
                            raw_txt = f"{table.table_name}_{col.name}_{row_id}"
                        len_match = re.search(r"(?:VAR)?CHAR\((\d+)\)", col.sql_type.upper())
                        if len_match:
                            max_len = int(len_match.group(1))
                            if len(raw_txt) > max_len:
                                suffix = str(row_id)
                                prefix_budget = max(0, max_len - len(suffix))
                                raw_txt = (
                                    col.name.replace("_", "").upper()[:prefix_budget] + suffix
                                )[:max_len]
                        vals.append(f"'{raw_txt}'")
                cols_str = ", ".join(col_names)
                vals_str = ", ".join(vals)
                statements.append(
                    f"INSERT INTO {table.table_name} ({cols_str}) "
                    f"VALUES ({vals_str}) ON CONFLICT DO NOTHING;"
                )
        return "\n".join(statements)


def build_50_table_catalog() -> EnterpriseSchemaCatalog:
    """Construct the canonical 50-table corporate PostgreSQL 17 catalog."""
    tables: list[TableMetadata] = [
        # --- Domain 1: Organization & Governance (8 tables) ---
        TableMetadata(
            table_name="regions",
            domain="organization",
            description="Geographic macro-regions for corporate operations",
            business_synonyms=["region", "geografia", "zona"],
            columns=[_pk(), _col("region_code", "VARCHAR(16)"), _col("region_name")],
        ),
        TableMetadata(
            table_name="countries",
            domain="organization",
            description="Countries operating within each geographic region",
            business_synonyms=["pais", "country", "jurisdiccion"],
            columns=[
                _pk(),
                _fk("region_id", "regions.id"),
                _col("iso2_code", "VARCHAR(2)"),
                _col("country_name"),
            ],
        ),
        TableMetadata(
            table_name="legal_entities",
            domain="organization",
            description="Subsidiaries and registered corporate legal entities",
            business_synonyms=["sociedad", "filial", "entidad legal"],
            columns=[
                _pk(),
                _fk("country_id", "countries.id"),
                _col("entity_name"),
                _col("corporate_tax_id", "VARCHAR(24)"),
            ],
        ),
        TableMetadata(
            table_name="business_units",
            domain="organization",
            description="Operating divisions and product business units",
            business_synonyms=["division", "unidad de negocio", "linea"],
            columns=[
                _pk(),
                _fk("legal_entity_id", "legal_entities.id"),
                _col("unit_code", "VARCHAR(24)"),
                _col("unit_name"),
            ],
        ),
        TableMetadata(
            table_name="cost_centers",
            domain="organization",
            description="Budgetary cost centers allocated to business units",
            business_synonyms=["centro de coste", "presupuesto", "cost center"],
            columns=[
                _pk(),
                _fk("business_unit_id", "business_units.id"),
                _col("cost_center_code", "VARCHAR(24)"),
                _col("annual_budget_eur", "NUMERIC(14,2)"),
            ],
        ),
        TableMetadata(
            table_name="offices",
            domain="organization",
            description="Physical corporate headquarters and regional offices",
            business_synonyms=["oficina", "sede", "branch"],
            columns=[
                _pk(),
                _fk("country_id", "countries.id"),
                _col("office_city"),
                _col("capacity_seats", "INTEGER"),
            ],
        ),
        TableMetadata(
            table_name="compliance_policies",
            domain="organization",
            description="Corporate GDPR, ISO 27001, and EU AI Act governance policies",
            business_synonyms=["normativa", "politica", "compliance"],
            columns=[
                _pk(),
                _col("policy_code", "VARCHAR(32)"),
                _col("framework_name"),
                _col("mandatory", "BOOLEAN"),
            ],
        ),
        TableMetadata(
            table_name="audit_trails",
            domain="organization",
            description="System-wide security and compliance audit logs",
            business_synonyms=["auditoria", "log", "traza"],
            columns=[
                _pk(),
                _fk("policy_id", "compliance_policies.id"),
                _col("event_action"),
                _col("recorded_at", "TIMESTAMP"),
            ],
        ),
        # --- Domain 2: HR & Payroll (9 tables with explicit GDPR PII) ---
        TableMetadata(
            table_name="departments",
            domain="hr",
            description="Corporate departments linked to cost centers",
            business_synonyms=["departamento", "area", "equipo"],
            columns=[
                _pk(),
                _fk("cost_center_id", "cost_centers.id"),
                _col("department_name"),
                _col("headcount_target", "INTEGER"),
            ],
        ),
        TableMetadata(
            table_name="job_roles",
            domain="hr",
            description="Standardized job families, levels, and compensation bands",
            business_synonyms=["puesto", "cargo", "rol", "banda salarial"],
            columns=[
                _pk(),
                _col("role_title"),
                _col("career_level", "VARCHAR(16)"),
                _col("band_midpoint_eur", "NUMERIC(12,2)"),
            ],
        ),
        TableMetadata(
            table_name="employees",
            domain="hr",
            description="Employee master directory containing protected GDPR PII attributes",
            business_synonyms=["empleado", "plantilla", "trabajador", "rrhh", "personal"],
            columns=[
                _pk(),
                _fk("department_id", "departments.id"),
                _fk("job_role_id", "job_roles.id"),
                _fk("office_id", "offices.id"),
                _col("employee_code", "VARCHAR(24)"),
                _col("hire_date", "DATE"),
                _col("employment_status", "VARCHAR(24)"),
                _pii("national_id", "identification", "VARCHAR(32)", "Spanish DNI/NIE or passport"),
                _pii("personal_email", "contact", "VARCHAR(160)", "Private personal email"),
                _pii("phone_number", "contact", "VARCHAR(32)", "Personal mobile phone"),
                _pii("home_address", "location", "VARCHAR(240)", "Private residential address"),
            ],
        ),
        TableMetadata(
            table_name="employee_contracts",
            domain="hr",
            description="Individual employment contracts and confidential compensation PII",
            business_synonyms=["contrato laboral", "sueldo", "salario", "iban empleado"],
            columns=[
                _pk(),
                _fk("employee_id", "employees.id"),
                _col("contract_type", "VARCHAR(32)"),
                _col("weekly_hours", "INTEGER"),
                _pii("salary_gross", "compensation", "NUMERIC(12,2)", "Individual gross salary"),
                _pii("bank_iban", "financial", "VARCHAR(34)", "Personal bank IBAN"),
                _pii("tax_ssn", "identification", "VARCHAR(32)", "Social Security number"),
            ],
        ),
        TableMetadata(
            table_name="payroll_runs",
            domain="hr",
            description="Monthly aggregate payroll execution batches",
            business_synonyms=["nomina mensual", "ciclo de nomina", "payroll"],
            columns=[
                _pk(),
                _fk("legal_entity_id", "legal_entities.id"),
                _col("payroll_period", "VARCHAR(16)"),
                _col("total_disbursed_eur", "NUMERIC(14,2)"),
            ],
        ),
        TableMetadata(
            table_name="payslips",
            domain="hr",
            description="Individual employee payslip disbursements",
            business_synonyms=["recibo de nomina", "payslip", "pago empleado"],
            columns=[
                _pk(),
                _fk("payroll_run_id", "payroll_runs.id"),
                _fk("employee_id", "employees.id"),
                _col("employer_social_cost_eur", "NUMERIC(12,2)"),
                _pii("net_payout_iban", "financial", "VARCHAR(34)", "Target payout IBAN"),
                _pii("net_salary_eur", "compensation", "NUMERIC(12,2)", "Individual net pay"),
            ],
        ),
        TableMetadata(
            table_name="leave_requests",
            domain="hr",
            description="Employee vacation, parental, and medical absence records",
            business_synonyms=["baja medica", "ausencia", "vacaciones", "permiso"],
            columns=[
                _pk(),
                _fk("employee_id", "employees.id"),
                _col("leave_type", "VARCHAR(32)"),
                _col("days_count", "INTEGER"),
                _pii("medical_leave_notes", "health", "VARCHAR(240)", "Clinical diagnosis notes"),
            ],
        ),
        TableMetadata(
            table_name="performance_reviews",
            domain="hr",
            description="Annual employee performance evaluations",
            business_synonyms=["evaluacion", "desempeno", "performance"],
            columns=[
                _pk(),
                _fk("employee_id", "employees.id"),
                _col("review_year", "INTEGER"),
                _col("rating_score", "INTEGER"),
                _pii("confidential_hr_notes", "compensation", "VARCHAR(240)", "HR private remarks"),
            ],
        ),
        TableMetadata(
            table_name="training_enrollments",
            domain="hr",
            description="Corporate compliance and technical training completions",
            business_synonyms=["formacion", "curso", "certificacion"],
            columns=[
                _pk(),
                _fk("employee_id", "employees.id"),
                _col("course_code", "VARCHAR(32)"),
                _col("completed", "BOOLEAN"),
            ],
        ),
    ]
    tables.extend(_build_crm_erp_finance_ops_tables())
    if len(tables) != 50:
        msg = f"Expected exactly 50 tables, got {len(tables)}"
        raise RuntimeError(msg)
    return EnterpriseSchemaCatalog(tables=tables)


def _build_crm_erp_finance_ops_tables() -> list[TableMetadata]:
    """Build the remaining 33 tables across CRM, ERP, Finance, and Operations domains."""
    return [
        # --- Domain 3: CRM & Sales (9 tables: #18 to #26) ---
        TableMetadata(
            table_name="market_segments",
            domain="crm",
            description="Customer segmentation tiers (Enterprise, Mid-Market, SMB)",
            business_synonyms=["segmento", "sector", "mercado"],
            columns=[_pk(), _col("segment_code", "VARCHAR(24)"), _col("segment_name")],
        ),
        TableMetadata(
            table_name="customers",
            domain="crm",
            description="B2B customer accounts with contact and representative PII",
            business_synonyms=["cliente", "cuenta", "comprador", "customer"],
            columns=[
                _pk(),
                _fk("segment_id", "market_segments.id"),
                _fk("country_id", "countries.id"),
                _col("company_name"),
                _col("account_tier", "VARCHAR(24)"),
                _col("annual_revenue_eur", "NUMERIC(14,2)"),
                _pii("primary_contact_email", "contact", "VARCHAR(160)", "Customer contact email"),
                _pii("primary_contact_phone", "contact", "VARCHAR(32)", "Customer contact phone"),
                _pii("tax_representative_dni", "identification", "VARCHAR(32)", "Legal rep DNI"),
            ],
        ),
        TableMetadata(
            table_name="customer_addresses",
            domain="crm",
            description="Customer billing and shipping locations",
            business_synonyms=["direccion cliente", "domicilio fiscal"],
            columns=[
                _pk(),
                _fk("customer_id", "customers.id"),
                _col("city"),
                _col("postal_code", "VARCHAR(16)"),
                _pii("street_address", "location", "VARCHAR(240)", "Full street address"),
            ],
        ),
        TableMetadata(
            table_name="customer_contacts",
            domain="crm",
            description="Individual stakeholders at customer organizations",
            business_synonyms=["contacto comercial", "interlocutor"],
            columns=[
                _pk(),
                _fk("customer_id", "customers.id"),
                _col("job_title"),
                _pii("contact_email", "contact", "VARCHAR(160)", "Direct stakeholder email"),
                _pii("mobile_phone", "contact", "VARCHAR(32)", "Direct mobile number"),
            ],
        ),
        TableMetadata(
            table_name="sales_territories",
            domain="crm",
            description="Commercial sales territories assigned to account executives",
            business_synonyms=["territorio comercial", "zona ventas"],
            columns=[
                _pk(),
                _fk("region_id", "regions.id"),
                _col("territory_name"),
                _col("quota_eur", "NUMERIC(14,2)"),
            ],
        ),
        TableMetadata(
            table_name="sales_opportunities",
            domain="crm",
            description="Sales pipeline opportunities and expected deal values",
            business_synonyms=["oportunidad", "pipeline", "deal", "venta potencial"],
            columns=[
                _pk(),
                _fk("customer_id", "customers.id"),
                _fk("territory_id", "sales_territories.id"),
                _col("stage_name", "VARCHAR(32)"),
                _col("expected_amount_eur", "NUMERIC(14,2)"),
                _col("close_probability_pct", "INTEGER"),
            ],
        ),
        TableMetadata(
            table_name="quotes",
            domain="crm",
            description="Commercial price quotes issued for sales opportunities",
            business_synonyms=["presupuesto comercial", "cotizacion", "quote"],
            columns=[
                _pk(),
                _fk("opportunity_id", "sales_opportunities.id"),
                _col("quote_number", "VARCHAR(32)"),
                _col("quoted_total_eur", "NUMERIC(14,2)"),
            ],
        ),
        TableMetadata(
            table_name="quote_items",
            domain="crm",
            description="Line items included in commercial quotes",
            business_synonyms=["linea presupuesto", "item cotizacion"],
            columns=[
                _pk(),
                _fk("quote_id", "quotes.id"),
                _col("item_sku", "VARCHAR(32)"),
                _col("quantity", "INTEGER"),
                _col("net_amount_eur", "NUMERIC(12,2)"),
            ],
        ),
        TableMetadata(
            table_name="subscriptions",
            domain="crm",
            description="Active recurring SaaS and platform subscriptions (ARR/MRR)",
            business_synonyms=["suscripcion", "arr", "mrr", "renovacion"],
            columns=[
                _pk(),
                _fk("customer_id", "customers.id"),
                _col("plan_name", "VARCHAR(40)"),
                _col("mrr_eur", "NUMERIC(12,2)"),
                _col("active", "BOOLEAN"),
            ],
        ),
        # --- Domain 4: ERP, Inventory & Procurement (9 tables: #27 to #35) ---
        TableMetadata(
            table_name="product_categories",
            domain="erp",
            description="Master catalog product categories",
            business_synonyms=["categoria producto", "familia catalogo"],
            columns=[_pk(), _col("category_code", "VARCHAR(24)"), _col("category_name")],
        ),
        TableMetadata(
            table_name="products",
            domain="erp",
            description="Enterprise hardware and software SKU catalog",
            business_synonyms=["producto", "sku", "articulo", "referencia"],
            columns=[
                _pk(),
                _fk("category_id", "product_categories.id"),
                _col("sku_code", "VARCHAR(32)"),
                _col("product_name"),
                _col("unit_list_price_eur", "NUMERIC(12,2)"),
            ],
        ),
        TableMetadata(
            table_name="warehouses",
            domain="erp",
            description="Logistics distribution centers and warehouses",
            business_synonyms=["almacen", "centro logistico", "warehouse"],
            columns=[
                _pk(),
                _fk("country_id", "countries.id"),
                _col("warehouse_code", "VARCHAR(24)"),
                _col("max_pallets", "INTEGER"),
            ],
        ),
        TableMetadata(
            table_name="inventory_levels",
            domain="erp",
            description="Current stock on hand per warehouse and product",
            business_synonyms=["inventario", "stock", "existencias"],
            columns=[
                _pk(),
                _fk("warehouse_id", "warehouses.id"),
                _fk("product_id", "products.id"),
                _col("quantity_on_hand", "INTEGER"),
                _col("reorder_point", "INTEGER"),
            ],
        ),
        TableMetadata(
            table_name="inventory_movements",
            domain="erp",
            description="Inbound and outbound warehouse stock ledger movements",
            business_synonyms=["movimiento stock", "entrada almacen", "salida almacen"],
            columns=[
                _pk(),
                _fk("warehouse_id", "warehouses.id"),
                _fk("product_id", "products.id"),
                _col("movement_type", "VARCHAR(24)"),
                _col("moved_units", "INTEGER"),
            ],
        ),
        TableMetadata(
            table_name="suppliers",
            domain="erp",
            description="Approved procurement vendors and banking PII",
            business_synonyms=["proveedor", "vendor", "suministrador"],
            columns=[
                _pk(),
                _fk("country_id", "countries.id"),
                _col("supplier_code", "VARCHAR(24)"),
                _col("supplier_name"),
                _pii("contact_personal_phone", "contact", "VARCHAR(32)", "Vendor rep mobile"),
                _pii("bank_account_iban", "financial", "VARCHAR(34)", "Supplier settlement IBAN"),
            ],
        ),
        TableMetadata(
            table_name="purchase_orders",
            domain="erp",
            description="Procurement purchase orders issued to suppliers",
            business_synonyms=["pedido de compra", "orden de compra", "procurement"],
            columns=[
                _pk(),
                _fk("supplier_id", "suppliers.id"),
                _fk("cost_center_id", "cost_centers.id"),
                _col("po_number", "VARCHAR(32)"),
                _col("status", "VARCHAR(24)"),
                _col("total_order_eur", "NUMERIC(14,2)"),
            ],
        ),
        TableMetadata(
            table_name="purchase_order_lines",
            domain="erp",
            description="Itemized product lines inside purchase orders",
            business_synonyms=["linea pedido compra", "detalle compra"],
            columns=[
                _pk(),
                _fk("purchase_order_id", "purchase_orders.id"),
                _fk("product_id", "products.id"),
                _col("ordered_units", "INTEGER"),
                _col("unit_cost_eur", "NUMERIC(12,2)"),
            ],
        ),
        TableMetadata(
            table_name="shipments",
            domain="erp",
            description="Freight shipments and delivery tracking records",
            business_synonyms=["envio", "expedicion", "transporte", "entrega"],
            columns=[
                _pk(),
                _fk("warehouse_id", "warehouses.id"),
                _col("tracking_code", "VARCHAR(40)"),
                _col("delivered", "BOOLEAN"),
            ],
        ),
        # --- Domain 5: Finance, Billing & Accounting (8 tables: #36 to #43) ---
        TableMetadata(
            table_name="chart_of_accounts",
            domain="finance",
            description="General ledger accounting accounts",
            business_synonyms=["cuenta contable", "plan general contable"],
            columns=[_pk(), _col("account_code", "VARCHAR(24)"), _col("account_name")],
        ),
        TableMetadata(
            table_name="fiscal_periods",
            domain="finance",
            description="Fiscal quarters and accounting periods",
            business_synonyms=["periodo fiscal", "trimestre", "ejercicio"],
            columns=[
                _pk(),
                _col("fiscal_year", "INTEGER"),
                _col("fiscal_quarter", "VARCHAR(8)"),
                _col("closed", "BOOLEAN"),
            ],
        ),
        TableMetadata(
            table_name="sales_orders",
            domain="finance",
            description="Confirmed customer sales orders ready for fulfillment and billing",
            business_synonyms=["pedido de venta", "sales order", "orden cliente"],
            columns=[
                _pk(),
                _fk("customer_id", "customers.id"),
                _col("order_number", "VARCHAR(32)"),
                _col("order_date", "DATE"),
                _col("order_total_eur", "NUMERIC(14,2)"),
            ],
        ),
        TableMetadata(
            table_name="sales_order_lines",
            domain="finance",
            description="Product line items belonging to customer sales orders",
            business_synonyms=["linea pedido venta", "detalle venta"],
            columns=[
                _pk(),
                _fk("sales_order_id", "sales_orders.id"),
                _fk("product_id", "products.id"),
                _col("quantity", "INTEGER"),
                _col("line_amount_eur", "NUMERIC(12,2)"),
            ],
        ),
        TableMetadata(
            table_name="invoices",
            domain="finance",
            description="Customer billing invoices and tax totals",
            business_synonyms=["factura", "facturacion", "invoice", "cobro"],
            columns=[
                _pk(),
                _fk("customer_id", "customers.id"),
                _fk("sales_order_id", "sales_orders.id"),
                _col("invoice_number", "VARCHAR(32)"),
                _col("issue_date", "DATE"),
                _col("subtotal_eur", "NUMERIC(14,2)"),
                _col("tax_eur", "NUMERIC(14,2)"),
                _col("total_eur", "NUMERIC(14,2)"),
                _col("paid", "BOOLEAN"),
            ],
        ),
        TableMetadata(
            table_name="invoice_lines",
            domain="finance",
            description="Detailed billed items on customer invoices",
            business_synonyms=["linea factura", "concepto facturado"],
            columns=[
                _pk(),
                _fk("invoice_id", "invoices.id"),
                _fk("product_id", "products.id"),
                _col("billed_qty", "INTEGER"),
                _col("billed_amount_eur", "NUMERIC(12,2)"),
            ],
        ),
        TableMetadata(
            table_name="payments",
            domain="finance",
            description="Incoming invoice settlements with restricted payer banking PII",
            business_synonyms=["pago", "cobro factura", "transferencia"],
            columns=[
                _pk(),
                _fk("invoice_id", "invoices.id"),
                _col("payment_method", "VARCHAR(24)"),
                _col("amount_paid_eur", "NUMERIC(14,2)"),
                _pii("payer_iban", "financial", "VARCHAR(34)", "Customer origin bank IBAN"),
                _pii("card_holder_name", "identification", "VARCHAR(120)", "Cardholder full name"),
            ],
        ),
        TableMetadata(
            table_name="general_ledger_entries",
            domain="finance",
            description="Double-entry accounting journal postings",
            business_synonyms=["asiento contable", "libro mayor", "ledger"],
            columns=[
                _pk(),
                _fk("account_id", "chart_of_accounts.id"),
                _fk("fiscal_period_id", "fiscal_periods.id"),
                _col("debit_eur", "NUMERIC(14,2)"),
                _col("credit_eur", "NUMERIC(14,2)"),
            ],
        ),
        # --- Domain 6: Operations, SLA & Support (7 tables: #44 to #50) ---
        TableMetadata(
            table_name="cloud_clusters",
            domain="operations",
            description="Production Kubernetes and GPU inference clusters",
            business_synonyms=["cluster", "infraestructura", "nodo gpu"],
            columns=[
                _pk(),
                _fk("region_id", "regions.id"),
                _col("cluster_name", "VARCHAR(40)"),
                _col("gpu_nodes_count", "INTEGER"),
            ],
        ),
        TableMetadata(
            table_name="service_deployments",
            domain="operations",
            description="Microservices and SLM inference endpoints deployed on clusters",
            business_synonyms=["despliegue", "microservicio", "servicio"],
            columns=[
                _pk(),
                _fk("cluster_id", "cloud_clusters.id"),
                _col("service_name", "VARCHAR(60)"),
                _col("version_tag", "VARCHAR(24)"),
            ],
        ),
        TableMetadata(
            table_name="sla_agreements",
            domain="operations",
            description="Contractual uptime and latency SLA targets per customer",
            business_synonyms=["sla", "acuerdo nivel servicio", "uptime"],
            columns=[
                _pk(),
                _fk("customer_id", "customers.id"),
                _col("target_uptime_pct", "NUMERIC(6,2)"),
                _col("target_p95_ms", "INTEGER"),
            ],
        ),
        TableMetadata(
            table_name="support_tickets",
            domain="operations",
            description="Customer technical support tickets containing reporter PII",
            business_synonyms=["ticket soporte", "incidencia cliente", "helpdesk"],
            columns=[
                _pk(),
                _fk("customer_id", "customers.id"),
                _fk("sla_id", "sla_agreements.id"),
                _col("priority", "VARCHAR(16)"),
                _col("status", "VARCHAR(24)"),
                _pii("reporter_email", "contact", "VARCHAR(160)", "Ticket reporter personal email"),
                _pii("reporter_phone", "contact", "VARCHAR(32)", "Ticket reporter direct phone"),
            ],
        ),
        TableMetadata(
            table_name="ticket_comments",
            domain="operations",
            description="Support agent interaction logs on customer tickets",
            business_synonyms=["comentario ticket", "respuesta soporte"],
            columns=[
                _pk(),
                _fk("ticket_id", "support_tickets.id"),
                _col("author_role", "VARCHAR(24)"),
                _col("resolution_note"),
            ],
        ),
        TableMetadata(
            table_name="incidents",
            domain="operations",
            description="Production platform outages and SRE incidents",
            business_synonyms=["incidente produccion", "caida", "outage", "sre"],
            columns=[
                _pk(),
                _fk("deployment_id", "service_deployments.id"),
                _col("severity", "VARCHAR(16)"),
                _col("duration_minutes", "INTEGER"),
            ],
        ),
        TableMetadata(
            table_name="incident_remediations",
            domain="operations",
            description="Post-mortem engineering remediation actions for incidents",
            business_synonyms=["remediacion", "postmortem", "accion correctiva"],
            columns=[
                _pk(),
                _fk("incident_id", "incidents.id"),
                _col("action_code", "VARCHAR(24)"),
                _col("completed", "BOOLEAN"),
            ],
        ),
    ]
