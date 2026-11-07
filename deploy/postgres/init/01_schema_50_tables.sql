CREATE TABLE IF NOT EXISTS regions (
    id BIGINT PRIMARY KEY,
    region_code VARCHAR(16) NOT NULL,
    region_name VARCHAR(120) NOT NULL
);

CREATE TABLE IF NOT EXISTS countries (
    id BIGINT PRIMARY KEY,
    region_id BIGINT NOT NULL REFERENCES regions(id),
    iso2_code VARCHAR(2) NOT NULL,
    country_name VARCHAR(120) NOT NULL
);

CREATE TABLE IF NOT EXISTS legal_entities (
    id BIGINT PRIMARY KEY,
    country_id BIGINT NOT NULL REFERENCES countries(id),
    entity_name VARCHAR(120) NOT NULL,
    corporate_tax_id VARCHAR(24) NOT NULL
);

CREATE TABLE IF NOT EXISTS business_units (
    id BIGINT PRIMARY KEY,
    legal_entity_id BIGINT NOT NULL REFERENCES legal_entities(id),
    unit_code VARCHAR(24) NOT NULL,
    unit_name VARCHAR(120) NOT NULL
);

CREATE TABLE IF NOT EXISTS cost_centers (
    id BIGINT PRIMARY KEY,
    business_unit_id BIGINT NOT NULL REFERENCES business_units(id),
    cost_center_code VARCHAR(24) NOT NULL,
    annual_budget_eur NUMERIC(14,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS offices (
    id BIGINT PRIMARY KEY,
    country_id BIGINT NOT NULL REFERENCES countries(id),
    office_city VARCHAR(120) NOT NULL,
    capacity_seats INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS compliance_policies (
    id BIGINT PRIMARY KEY,
    policy_code VARCHAR(32) NOT NULL,
    framework_name VARCHAR(120) NOT NULL,
    mandatory BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_trails (
    id BIGINT PRIMARY KEY,
    policy_id BIGINT NOT NULL REFERENCES compliance_policies(id),
    event_action VARCHAR(120) NOT NULL,
    recorded_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS departments (
    id BIGINT PRIMARY KEY,
    cost_center_id BIGINT NOT NULL REFERENCES cost_centers(id),
    department_name VARCHAR(120) NOT NULL,
    headcount_target INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS job_roles (
    id BIGINT PRIMARY KEY,
    role_title VARCHAR(120) NOT NULL,
    career_level VARCHAR(16) NOT NULL,
    band_midpoint_eur NUMERIC(12,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS employees (
    id BIGINT PRIMARY KEY,
    department_id BIGINT NOT NULL REFERENCES departments(id),
    job_role_id BIGINT NOT NULL REFERENCES job_roles(id),
    office_id BIGINT NOT NULL REFERENCES offices(id),
    employee_code VARCHAR(24) NOT NULL,
    hire_date DATE NOT NULL,
    employment_status VARCHAR(24) NOT NULL,
    national_id VARCHAR(32) NOT NULL,
    personal_email VARCHAR(160) NOT NULL,
    phone_number VARCHAR(32) NOT NULL,
    home_address VARCHAR(240) NOT NULL
);

CREATE TABLE IF NOT EXISTS employee_contracts (
    id BIGINT PRIMARY KEY,
    employee_id BIGINT NOT NULL REFERENCES employees(id),
    contract_type VARCHAR(32) NOT NULL,
    weekly_hours INTEGER NOT NULL,
    salary_gross NUMERIC(12,2) NOT NULL,
    bank_iban VARCHAR(34) NOT NULL,
    tax_ssn VARCHAR(32) NOT NULL
);

CREATE TABLE IF NOT EXISTS payroll_runs (
    id BIGINT PRIMARY KEY,
    legal_entity_id BIGINT NOT NULL REFERENCES legal_entities(id),
    payroll_period VARCHAR(16) NOT NULL,
    total_disbursed_eur NUMERIC(14,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS payslips (
    id BIGINT PRIMARY KEY,
    payroll_run_id BIGINT NOT NULL REFERENCES payroll_runs(id),
    employee_id BIGINT NOT NULL REFERENCES employees(id),
    employer_social_cost_eur NUMERIC(12,2) NOT NULL,
    net_payout_iban VARCHAR(34) NOT NULL,
    net_salary_eur NUMERIC(12,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS leave_requests (
    id BIGINT PRIMARY KEY,
    employee_id BIGINT NOT NULL REFERENCES employees(id),
    leave_type VARCHAR(32) NOT NULL,
    days_count INTEGER NOT NULL,
    medical_leave_notes VARCHAR(240) NOT NULL
);

CREATE TABLE IF NOT EXISTS performance_reviews (
    id BIGINT PRIMARY KEY,
    employee_id BIGINT NOT NULL REFERENCES employees(id),
    review_year INTEGER NOT NULL,
    rating_score INTEGER NOT NULL,
    confidential_hr_notes VARCHAR(240) NOT NULL
);

CREATE TABLE IF NOT EXISTS training_enrollments (
    id BIGINT PRIMARY KEY,
    employee_id BIGINT NOT NULL REFERENCES employees(id),
    course_code VARCHAR(32) NOT NULL,
    completed BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS market_segments (
    id BIGINT PRIMARY KEY,
    segment_code VARCHAR(24) NOT NULL,
    segment_name VARCHAR(120) NOT NULL
);

CREATE TABLE IF NOT EXISTS customers (
    id BIGINT PRIMARY KEY,
    segment_id BIGINT NOT NULL REFERENCES market_segments(id),
    country_id BIGINT NOT NULL REFERENCES countries(id),
    company_name VARCHAR(120) NOT NULL,
    account_tier VARCHAR(24) NOT NULL,
    annual_revenue_eur NUMERIC(14,2) NOT NULL,
    primary_contact_email VARCHAR(160) NOT NULL,
    primary_contact_phone VARCHAR(32) NOT NULL,
    tax_representative_dni VARCHAR(32) NOT NULL
);

CREATE TABLE IF NOT EXISTS customer_addresses (
    id BIGINT PRIMARY KEY,
    customer_id BIGINT NOT NULL REFERENCES customers(id),
    city VARCHAR(120) NOT NULL,
    postal_code VARCHAR(16) NOT NULL,
    street_address VARCHAR(240) NOT NULL
);

CREATE TABLE IF NOT EXISTS customer_contacts (
    id BIGINT PRIMARY KEY,
    customer_id BIGINT NOT NULL REFERENCES customers(id),
    job_title VARCHAR(120) NOT NULL,
    contact_email VARCHAR(160) NOT NULL,
    mobile_phone VARCHAR(32) NOT NULL
);

CREATE TABLE IF NOT EXISTS sales_territories (
    id BIGINT PRIMARY KEY,
    region_id BIGINT NOT NULL REFERENCES regions(id),
    territory_name VARCHAR(120) NOT NULL,
    quota_eur NUMERIC(14,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS sales_opportunities (
    id BIGINT PRIMARY KEY,
    customer_id BIGINT NOT NULL REFERENCES customers(id),
    territory_id BIGINT NOT NULL REFERENCES sales_territories(id),
    stage_name VARCHAR(32) NOT NULL,
    expected_amount_eur NUMERIC(14,2) NOT NULL,
    close_probability_pct INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS quotes (
    id BIGINT PRIMARY KEY,
    opportunity_id BIGINT NOT NULL REFERENCES sales_opportunities(id),
    quote_number VARCHAR(32) NOT NULL,
    quoted_total_eur NUMERIC(14,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS quote_items (
    id BIGINT PRIMARY KEY,
    quote_id BIGINT NOT NULL REFERENCES quotes(id),
    item_sku VARCHAR(32) NOT NULL,
    quantity INTEGER NOT NULL,
    net_amount_eur NUMERIC(12,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS subscriptions (
    id BIGINT PRIMARY KEY,
    customer_id BIGINT NOT NULL REFERENCES customers(id),
    plan_name VARCHAR(40) NOT NULL,
    mrr_eur NUMERIC(12,2) NOT NULL,
    active BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS product_categories (
    id BIGINT PRIMARY KEY,
    category_code VARCHAR(24) NOT NULL,
    category_name VARCHAR(120) NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    id BIGINT PRIMARY KEY,
    category_id BIGINT NOT NULL REFERENCES product_categories(id),
    sku_code VARCHAR(32) NOT NULL,
    product_name VARCHAR(120) NOT NULL,
    unit_list_price_eur NUMERIC(12,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS warehouses (
    id BIGINT PRIMARY KEY,
    country_id BIGINT NOT NULL REFERENCES countries(id),
    warehouse_code VARCHAR(24) NOT NULL,
    max_pallets INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS inventory_levels (
    id BIGINT PRIMARY KEY,
    warehouse_id BIGINT NOT NULL REFERENCES warehouses(id),
    product_id BIGINT NOT NULL REFERENCES products(id),
    quantity_on_hand INTEGER NOT NULL,
    reorder_point INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS inventory_movements (
    id BIGINT PRIMARY KEY,
    warehouse_id BIGINT NOT NULL REFERENCES warehouses(id),
    product_id BIGINT NOT NULL REFERENCES products(id),
    movement_type VARCHAR(24) NOT NULL,
    moved_units INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS suppliers (
    id BIGINT PRIMARY KEY,
    country_id BIGINT NOT NULL REFERENCES countries(id),
    supplier_code VARCHAR(24) NOT NULL,
    supplier_name VARCHAR(120) NOT NULL,
    contact_personal_phone VARCHAR(32) NOT NULL,
    bank_account_iban VARCHAR(34) NOT NULL
);

CREATE TABLE IF NOT EXISTS purchase_orders (
    id BIGINT PRIMARY KEY,
    supplier_id BIGINT NOT NULL REFERENCES suppliers(id),
    cost_center_id BIGINT NOT NULL REFERENCES cost_centers(id),
    po_number VARCHAR(32) NOT NULL,
    status VARCHAR(24) NOT NULL,
    total_order_eur NUMERIC(14,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS purchase_order_lines (
    id BIGINT PRIMARY KEY,
    purchase_order_id BIGINT NOT NULL REFERENCES purchase_orders(id),
    product_id BIGINT NOT NULL REFERENCES products(id),
    ordered_units INTEGER NOT NULL,
    unit_cost_eur NUMERIC(12,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS shipments (
    id BIGINT PRIMARY KEY,
    warehouse_id BIGINT NOT NULL REFERENCES warehouses(id),
    tracking_code VARCHAR(40) NOT NULL,
    delivered BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS chart_of_accounts (
    id BIGINT PRIMARY KEY,
    account_code VARCHAR(24) NOT NULL,
    account_name VARCHAR(120) NOT NULL
);

CREATE TABLE IF NOT EXISTS fiscal_periods (
    id BIGINT PRIMARY KEY,
    fiscal_year INTEGER NOT NULL,
    fiscal_quarter VARCHAR(8) NOT NULL,
    closed BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS sales_orders (
    id BIGINT PRIMARY KEY,
    customer_id BIGINT NOT NULL REFERENCES customers(id),
    order_number VARCHAR(32) NOT NULL,
    order_date DATE NOT NULL,
    order_total_eur NUMERIC(14,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS sales_order_lines (
    id BIGINT PRIMARY KEY,
    sales_order_id BIGINT NOT NULL REFERENCES sales_orders(id),
    product_id BIGINT NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL,
    line_amount_eur NUMERIC(12,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS invoices (
    id BIGINT PRIMARY KEY,
    customer_id BIGINT NOT NULL REFERENCES customers(id),
    sales_order_id BIGINT NOT NULL REFERENCES sales_orders(id),
    invoice_number VARCHAR(32) NOT NULL,
    issue_date DATE NOT NULL,
    subtotal_eur NUMERIC(14,2) NOT NULL,
    tax_eur NUMERIC(14,2) NOT NULL,
    total_eur NUMERIC(14,2) NOT NULL,
    paid BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS invoice_lines (
    id BIGINT PRIMARY KEY,
    invoice_id BIGINT NOT NULL REFERENCES invoices(id),
    product_id BIGINT NOT NULL REFERENCES products(id),
    billed_qty INTEGER NOT NULL,
    billed_amount_eur NUMERIC(12,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS payments (
    id BIGINT PRIMARY KEY,
    invoice_id BIGINT NOT NULL REFERENCES invoices(id),
    payment_method VARCHAR(24) NOT NULL,
    amount_paid_eur NUMERIC(14,2) NOT NULL,
    payer_iban VARCHAR(34) NOT NULL,
    card_holder_name VARCHAR(120) NOT NULL
);

CREATE TABLE IF NOT EXISTS general_ledger_entries (
    id BIGINT PRIMARY KEY,
    account_id BIGINT NOT NULL REFERENCES chart_of_accounts(id),
    fiscal_period_id BIGINT NOT NULL REFERENCES fiscal_periods(id),
    debit_eur NUMERIC(14,2) NOT NULL,
    credit_eur NUMERIC(14,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS cloud_clusters (
    id BIGINT PRIMARY KEY,
    region_id BIGINT NOT NULL REFERENCES regions(id),
    cluster_name VARCHAR(40) NOT NULL,
    gpu_nodes_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS service_deployments (
    id BIGINT PRIMARY KEY,
    cluster_id BIGINT NOT NULL REFERENCES cloud_clusters(id),
    service_name VARCHAR(60) NOT NULL,
    version_tag VARCHAR(24) NOT NULL
);

CREATE TABLE IF NOT EXISTS sla_agreements (
    id BIGINT PRIMARY KEY,
    customer_id BIGINT NOT NULL REFERENCES customers(id),
    target_uptime_pct NUMERIC(6,2) NOT NULL,
    target_p95_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS support_tickets (
    id BIGINT PRIMARY KEY,
    customer_id BIGINT NOT NULL REFERENCES customers(id),
    sla_id BIGINT NOT NULL REFERENCES sla_agreements(id),
    priority VARCHAR(16) NOT NULL,
    status VARCHAR(24) NOT NULL,
    reporter_email VARCHAR(160) NOT NULL,
    reporter_phone VARCHAR(32) NOT NULL
);

CREATE TABLE IF NOT EXISTS ticket_comments (
    id BIGINT PRIMARY KEY,
    ticket_id BIGINT NOT NULL REFERENCES support_tickets(id),
    author_role VARCHAR(24) NOT NULL,
    resolution_note VARCHAR(120) NOT NULL
);

CREATE TABLE IF NOT EXISTS incidents (
    id BIGINT PRIMARY KEY,
    deployment_id BIGINT NOT NULL REFERENCES service_deployments(id),
    severity VARCHAR(16) NOT NULL,
    duration_minutes INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS incident_remediations (
    id BIGINT PRIMARY KEY,
    incident_id BIGINT NOT NULL REFERENCES incidents(id),
    action_code VARCHAR(24) NOT NULL,
    completed BOOLEAN NOT NULL
);
