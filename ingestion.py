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
            "engine": "c" if nrows == 0 else "python",
            "nrows": nrows,
        }
        # UTF-8 is preferred; Windows-1258 is common for Vietnamese CSV exports.
        for encoding in ("utf-8-sig", "cp1258", "cp1252"):
            try:
                if ext == ".tsv":
                    sep = "\t"
                else:
                    with path.open("r", encoding=encoding, newline="") as source:
                        sample = source.read(8192)
                    try:
                        sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
                    except csv.Error:
                        sep = ","
                df = pd.read_csv(path, sep=sep, encoding=encoding, **read_options)
                break
            except UnicodeDecodeError:
                continue
            except pd.errors.ParserError as exc:
                raise ValueError(
                    "CSV có số cột không đồng nhất. Kiểm tra dấu phân cách; "
                    "nếu nội dung một ô có dấu phẩy, hãy đặt nội dung đó trong dấu ngoặc kép."
                ) from exc
        else:
            raise ValueError(
                "Không đọc được mã hóa CSV. Hãy lưu tệp dưới dạng UTF-8 hoặc Windows-1258."
            )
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
    from sqlalchemy import create_engine, text

    if (table is None) == (query is None):
        raise ValueError("Chỉ truyền một trong hai: table hoặc query")
    if table is not None:
        if not re.fullmatch(r"[\w.]+", table):
            raise ValueError("Tên bảng không hợp lệ")
        query = f"SELECT * FROM {table}"
    if not query.lstrip().lower().startswith("select"):
        raise ValueError("Chỉ cho phép câu lệnh SELECT")
    engine = create_engine(url)
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)
    df = df.astype("string")
    safe_url = engine.url.render_as_string(hide_password=True)
    return _store(df, f"{safe_url} :: {query}", "sql")
