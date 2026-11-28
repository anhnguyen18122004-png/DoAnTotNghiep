"""Read database metadata and flag columns whose names suggest sensitive data."""
from __future__ import annotations

import re

from sqlalchemy import create_engine, inspect

from cleaning import snake

SENSITIVE_HINTS = {
    "PERSON": r"(^|_)(ho_ten|ho_va_ten|hoten|full_?name|name|patient_name|customer_name|doctor|bac_si|ten_kh|ten_bn)($|_)",
    "PHONE": r"(^|_)(phone|mobile|telephone|tel|sdt|so_dien_thoai|dien_thoai)($|_)",
    "EMAIL": r"(^|_)(email|e_mail|mail)($|_)",
    "CCCD": r"(^|_)(cccd|can_cuoc|national_id|identity_number)($|_)",
    "CMND": r"(^|_)(cmnd|so_cmnd)($|_)",
    "ADDRESS": r"(^|_)(dia_chi|address|addr|noi_o|que_quan|thuong_tru)($|_)",
    "DOB": r"(^|_)(ngay_sinh|dob|date_of_birth|birth_date)($|_)",
    "SALARY": r"(^|_)(luong|salary|income|thu_nhap)($|_)",
    "ID": r"(^|_)(customer_?id|patient_?id|employee_?id|user_?id|ma_kh|ma_bn|ma_nv)($|_)",
}


def scan_sql_schema(url: str, schema: str | None = None) -> dict:
    """Enumerate tables and flag likely sensitive columns without reading rows."""
    engine = create_engine(url)
    try:
        inspector = inspect(engine)
        tables = []
        for table_name in sorted(inspector.get_table_names(schema=schema)):
            columns = []
            for column in inspector.get_columns(table_name, schema=schema):
                normalized = snake(column["name"])
                matches = [kind for kind, pattern in SENSITIVE_HINTS.items()
                           if re.search(pattern, normalized)]
                columns.append({
                    "name": column["name"],
                    "normalized_name": normalized,
                    "data_type": str(column["type"]),
                    "nullable": bool(column.get("nullable", True)),
                    "suspected_pii": bool(matches),
                    "suspected_types": matches,
                    "reason": "column_name" if matches else None,
                })
            tables.append({"name": table_name, "schema": schema, "columns": columns})
        return {
            "database_dialect": engine.url.get_backend_name(),
            "schema": schema,
            "table_count": len(tables),
            "suspected_column_count": sum(
                c["suspected_pii"] for t in tables for c in t["columns"]
            ),
            "tables": tables,
            "scan_mode": "metadata_only",
        }
    finally:
        engine.dispose()
