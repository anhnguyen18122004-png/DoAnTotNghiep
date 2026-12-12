import csv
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


def read_tabular_file(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".csv", ".tsv"):
        read_options = {
            "dtype": "string",
            "keep_default_na": False,
            "nrows": nrows,
        }
        # Excel commonly exports Vietnamese CSV files using Windows-1258.
        # Try UTF-8 first, then Vietnamese Windows encoding, then Western Windows.
        for encoding in ("utf-8-sig", "cp1258", "cp1252"):
            try:
                with path.open("r", encoding=encoding, newline="") as source:
                    sample = source.read(65536)
                try:
                    delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
                except csv.Error:
                    delimiter = "\t" if ext == ".tsv" else ","
                df = pd.read_csv(path, sep=delimiter, encoding=encoding, **read_options)
                break
            except UnicodeDecodeError:
                if encoding == "cp1252":
                    raise ValueError(
                        "Khong doc duoc ma hoa CSV. Hay luu tep thanh CSV UTF-8 trong Excel va tai len lai."
                    )
            except pd.errors.ParserError as exc:
                raise ValueError(
                    "CSV có số cột không đồng nhất. Kiểm tra dấu phân cách; "
                    "nếu nội dung một ô có dấu phẩy, hãy đặt nội dung đó trong dấu ngoặc kép."
                ) from exc
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, dtype="string", keep_default_na=False, nrows=nrows)
    else:
        raise ValueError(f"Định dạng không hỗ trợ: {ext}")
    return df


def ingest_file(path: str):
    path = Path(path)
    df = read_tabular_file(path)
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
