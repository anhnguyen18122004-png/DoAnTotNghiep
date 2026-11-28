import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import BRONZE


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _store(df: pd.DataFrame, source: str, kind: str, raw: Path | None = None):
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    batch_dir = BRONZE / batch_id
    batch_dir.mkdir(parents=True)
    manifest = {
        "batch_id": batch_id,
        "kind": kind,
        "source": source,
        "ingested_at": datetime.now().isoformat(timespec="seconds"),
        "rows": len(df),
        "columns": list(df.columns),
    }
    if raw is not None:
        shutil.copy2(raw, batch_dir / raw.name)
        manifest["sha256"] = _sha256(raw)
    df.to_parquet(batch_dir / "data.parquet", index=False)
    (batch_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return df, batch_dir


def ingest_file(path: str):
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".csv", ".tsv"):
        df = pd.read_csv(
            path,
            sep="\t" if ext == ".tsv" else ",",
            dtype="string",
            keep_default_na=False,
            encoding="utf-8-sig",
        )
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, dtype="string", keep_default_na=False)
    else:
        raise ValueError(f"Định dạng không hỗ trợ: {ext}")
    return _store(df, str(path), "file", raw=path)


def ingest_sql(url: str, table: str | None = None, query: str | None = None):
    from sqlalchemy import MetaData, Table, create_engine, select, text

    if (table is None) == (query is None):
        raise ValueError("Chỉ truyền một trong hai: table hoặc query")
    if table is not None:
        if not re.fullmatch(r"\w+(?:\.\w+)?", table):
            raise ValueError("Tên bảng không hợp lệ")
    engine = create_engine(url)
    try:
        if table is not None:
            parts = table.split(".", 1)
            schema, table_name = (parts[0], parts[1]) if len(parts) == 2 else (None, parts[0])
            metadata = MetaData()
            reflected = Table(table_name, metadata, schema=schema, autoload_with=engine)
            statement = select(reflected)
            kind, source_detail = "sql_table", f"table={table}"
        else:
            statement_text = query.strip()
            if statement_text.endswith(";"):
                statement_text = statement_text[:-1].rstrip()
            if not re.match(r"(?is)^select\b", statement_text) or ";" in statement_text:
                raise ValueError("Chỉ cho phép một câu lệnh SELECT")
            statement = text(statement_text)
            kind, source_detail = "sql_query", "query=SELECT"
        with engine.connect() as conn:
            df = pd.read_sql(statement, conn)
        df = df.astype("string")
        # Never persist credentials, connection parameters or arbitrary SQL text/literals.
        return _store(df, f"sqlalchemy:{engine.url.get_backend_name()} :: {source_detail}", kind)
    finally:
        engine.dispose()
