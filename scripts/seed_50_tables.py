"""Script to export PostgreSQL 17 DDL and deterministic seed SQL for the 50 corporate tables."""

from __future__ import annotations

import json
from pathlib import Path

from slm_sql_guard.sql_agent import build_50_table_catalog


def main() -> None:
    catalog = build_50_table_catalog()
    out_dir = Path("artifacts/postgres_50_tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    ddl_path = out_dir / "01_schema_50_tables.sql"
    seed_path = out_dir / "02_seed_50_tables.sql"
    ddl_path.write_text(catalog.render_postgres_ddl(include_readonly_role=True), encoding="utf-8")
    seed_path.write_text(catalog.render_seed_sql(rows_per_table=3), encoding="utf-8")

    pii_map = {k: sorted(v) for k, v in catalog.get_all_pii_columns().items()}
    print(
        json.dumps(
            {
                "table_count": len(catalog.tables),
                "ddl_path": str(ddl_path),
                "seed_path": str(seed_path),
                "tables_with_pii": len(pii_map),
                "total_pii_columns": len(catalog.get_global_pii_column_names()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
