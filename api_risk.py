import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from gold import k_anonymity
from risk import dataset_risk, prepare, score_records, validate

router = APIRouter()
ALLOWED = {".csv", ".tsv", ".xlsx", ".xls"}
MAX_BYTES = 50 * 1024 * 1024


def _split(text: str) -> list[str]:
    return [c.strip() for c in text.split(",") if c.strip()]


def _summary(df, qi, sa, unmasked, seed):
    scored = score_records(df, qi, sa)
    k = k_anonymity(df, qi)
    d = dataset_risk(scored, unmasked)
    v = validate(df, qi, sa, scored, seed)
    return {
        "level": d["level"],
        "avg_risk": d["avg_risk"],
        "distribution": d["distribution"],
        "pii_unmasked": d["n_pii_unmasked"],
        "k_min": k["k_min"],
        "pct_unique": k["pct_unique"],
        "pct_k_ge_5": k["pct_k_ge_5"],
        "attack_success": v["attack_success"],
        "attack_method_note": d["attack_method_note"],
        "monotonic": v["monotonic"],
    }


@router.post("/api/risk")
def assess_risk(
    file: UploadFile = File(...),
    qi: str = Form(..., description="cac cot dinh danh gian tiep, cach nhau bang dau phay"),
    sa: str = Form(..., description="cac cot nhay cam, cach nhau bang dau phay"),
    age_band: int = Form(5),
    no_ner: bool = Form(False),
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, f"Chỉ hỗ trợ {sorted(ALLOWED)}")
    data = file.file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Tệp vượt quá 50 MB")
    qi_cols, sa_cols = _split(qi), _split(sa)
    if not qi_cols or not sa_cols:
        raise HTTPException(422, "Cần ít nhất một cột trong qi và một cột trong sa")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)
        try:
            silver, anon, findings, masked = prepare(str(path), age_band or None, no_ner, 0)
        except ValueError as e:
            raise HTTPException(400, str(e))

    missing = [c for c in qi_cols + sa_cols if c not in silver.columns]
    if missing:
        raise HTTPException(422, {"message": "Không có cột", "missing": missing, "available": list(silver.columns)})

    pii = {f["column"] for f in findings}
    return {
        "rows": int(len(silver)),
        "pii_columns": [{"column": f["column"], "type": f["type"], "method": f["method"]} for f in findings],
        "qi": qi_cols,
        "sa": sa_cols,
        "age_band": age_band,
        "before": _summary(silver, qi_cols, sa_cols, len(pii), 0),
        "after": _summary(anon, qi_cols, sa_cols, len(pii - masked), 0),
    }
