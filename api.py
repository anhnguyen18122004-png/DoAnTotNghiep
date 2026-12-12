"""FastAPI upload interface for the PII processing pipeline."""
import json
import os
import re
import secrets
import tempfile
from pathlib import Path

import pandas as pd

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from starlette.concurrency import run_in_threadpool

from anonymization import anonymize, tokenize
from cleaning import clean_and_standardize, save_silver, snake
from config import GOLD, OUTPUT
from detection import detect, load_ner
from evaluation import evaluate, save_gold
from ingestion import ingest_file, ingest_sql, read_tabular_file
from ml_experiment import run_privacy_utility_experiment
from schema_scan import scan_sql_schema

app = FastAPI(title="PII Anonymization Pipeline", version="1.1.0")
from api_risk import router as risk_router
app.include_router(risk_router)
ALLOWED_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xls"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

PAGE = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PII Pipeline</title><style>
*{box-sizing:border-box}
body{font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;max-width:980px;margin:56px auto;padding:0 24px;color:#18283f;background:radial-gradient(ellipse at top,#e6f0ff 0,transparent 48%),#f4f7fb}
main{background:#fff;padding:clamp(24px,5vw,42px);border:1px solid #e7edf5;border-radius:22px;box-shadow:0 18px 55px #23395b12}
h1{margin:0 0 26px;color:#173b69;font-size:clamp(27px,4vw,36px);line-height:1.2;letter-spacing:-.03em}
form{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;padding:24px;background:#f7f9fc;border:1px solid #e8eef6;border-radius:16px}
form label:has(input[type=text]),form label:has(.column-picker),form label:has(select){display:flex;flex-direction:column;gap:8px;color:#33445b;font-size:14px;font-weight:600}
form>label:has(input[type=checkbox]){display:flex;align-items:center;gap:9px;color:#33445b;font-weight:600}
input[type=text]{width:100%;min-height:46px;margin-top:auto;padding:11px 13px;border:1px solid #cbd6e4;border-radius:9px;background:#fff;color:#18283f;font:inherit;font-size:15px}
input[type=file]{width:100%;padding:13px;border:1px dashed #b8c7d9;border-radius:10px;background:#fff;color:#52647c}
input[type=file]::file-selector-button{margin-right:12px;padding:8px 13px;border:0;border-radius:7px;background:#e9f2ff;color:#195b99;font:inherit;font-weight:600;cursor:pointer}
input[type=checkbox]{width:17px;height:17px;margin:0;accent-color:#1769aa}
.column-picker{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:8px;max-height:180px;min-height:48px;overflow:auto;padding:10px;border:1px solid #d8e1ec;border-radius:10px;background:#fff}
.column-option{display:flex;align-items:center;gap:8px;min-width:0;padding:7px 9px;border:1px solid #edf1f6;border-radius:7px;background:#fbfcfe;color:#33445b;font-size:13px;font-weight:500;cursor:pointer}
.column-option:hover{border-color:#b9d2ed;background:#f3f8ff}.column-option span{overflow-wrap:anywhere}.column-empty{grid-column:1/-1;align-self:center;color:#8998aa;font-size:13px;font-weight:400}
select{width:100%;min-height:46px;padding:10px 12px;border:1px solid #cbd6e4;border-radius:9px;background:#fff;color:#18283f;font:inherit;font-size:15px}
button{min-height:48px;border:0;border-radius:10px;background:linear-gradient(135deg,#2078bd,#155d9c);color:#fff;font:inherit;font-weight:700;cursor:pointer;box-shadow:0 5px 12px #1769aa2b;transition:transform .15s,box-shadow .15s,filter .15s}
button:hover:not(:disabled){transform:translateY(-1px);filter:brightness(1.04);box-shadow:0 8px 18px #1769aa35}button:disabled{opacity:.6;cursor:wait;box-shadow:none}
.muted{color:#596579}.error{margin-top:20px;padding:14px 16px;border:1px solid #f2c8c5;border-radius:10px;background:#fff5f4;color:#a62a21}.success{color:#137333}.full{grid-column:1/-1}
#result>div{margin-top:30px;padding-top:24px;border-top:1px solid #e5ebf2}#result h2{margin:0 0 16px;color:#145b3b;font-size:26px;line-height:1.25}#result h3{margin:24px 0 10px;color:#24496f;font-size:19px}
#result>div>p{margin:10px 0;padding:12px 14px;border:1px solid #e6edf5;border-radius:10px;background:#fbfcfe;color:#40546d;font-size:14px;line-height:1.55;overflow-wrap:anywhere}
.settings-summary{margin:18px 0;padding:18px;border:1px solid #dce8f5;border-radius:14px;background:#f5f9ff}.settings-summary h3{margin:0 0 12px;color:#24496f;font-size:18px}
.config-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.config-item{min-width:0;padding:12px 14px;border:1px solid #e5edf6;border-radius:9px;background:#fff;overflow-wrap:anywhere}.config-label{margin-bottom:4px;color:#718198;font-size:12px;font-weight:600}.config-value{color:#334a63;font-size:14px;font-weight:600;line-height:1.5}.config-note{margin-top:6px;padding-top:6px;border-top:1px solid #edf1f6;color:#647992;font-size:12px;line-height:1.5}
li{margin:8px 0}a{color:#1769aa}table{border-collapse:collapse;width:100%;margin:16px 0;overflow:hidden;border-radius:10px}td,th{border:1px solid #e1e8f0;padding:10px 12px;text-align:left}th{background:#f3f7fc;color:#344a63}
@media(max-width:640px){body{margin:24px auto;padding:0 14px}main{padding:22px 16px;border-radius:16px}form{grid-template-columns:1fr;gap:16px}.full{grid-column:auto}h1{margin-bottom:20px}.settings-summary{padding:14px}.config-grid{grid-template-columns:1fr}}
</style></head><body><main><h1>Phát hiện và ẩn danh hóa PII</h1>
<form id="upload-form"><input class="full" type="file" name="file" accept=".csv,.tsv,.xlsx,.xls" required>
<label><input type="checkbox" name="use_ner" value="true"> Sử dụng NER</label><span></span>
<label>Quasi-identifiers (optional)<div id="quasi-picker" class="column-picker"><span class="column-empty">Upload a file to see columns</span></div></label>
<label>Sensitive attributes (optional)<div id="sensitive-picker" class="column-picker"><span class="column-empty">Upload a file to see columns</span></div></label>
<label class="full">Patient ID source column (optional)<select name="patient_id_column" id="patient-id-column" disabled><option value="">Choose a column (optional)</option></select></label>
<label class="full">Privacy-utility target (optional)<select name="utility_target" id="utility-target" disabled><option value="">Choose a column (optional)</option></select></label>
<button id="submit" class="full">Xử lý tệp</button></form>
<section id="result" aria-live="polite"></section>
</main><script>
const form=document.querySelector('#upload-form'), result=document.querySelector('#result'), button=document.querySelector('#submit');
function el(tag,text,cls){const x=document.createElement(tag);if(text!==undefined)x.textContent=text;if(cls)x.className=cls;return x;}
const fileInput=form.querySelector('input[type=file]'), utilityTarget=form.querySelector('#utility-target'), patientIdColumn=form.querySelector('#patient-id-column');
function renderColumns(container,columns,inputName){container.replaceChildren();if(!columns.length){container.append(el('span','No columns found','column-empty'));return;}
columns.forEach(column=>{const label=el('label',undefined,'column-option'),input=document.createElement('input');input.type='checkbox';input.name=inputName;input.value=column.value;label.append(input,el('span',column.label));container.append(label);});}
function fillSelect(select,columns,placeholder){const option=el('option',placeholder);option.value='';select.replaceChildren(option);columns.forEach(column=>{const item=el('option',column.label);item.value=column.value;select.append(item);});select.disabled=!columns.length;}
fileInput.addEventListener('change',async()=>{const file=fileInput.files[0],qi=form.querySelector('#quasi-picker'),sensitive=form.querySelector('#sensitive-picker');result.replaceChildren();
renderColumns(qi,[],'qi_option');renderColumns(sensitive,[],'sensitive_option');fillSelect(utilityTarget,[],'Reading columns...');fillSelect(patientIdColumn,[],'Reading columns...');if(!file)return;
try{const upload=new FormData();upload.append('file',file);const response=await fetch('/api/columns',{method:'POST',body:upload}),data=await response.json();if(!response.ok)throw new Error(data.detail||'Could not read file columns');const columns=data.columns||[];
renderColumns(qi,columns,'qi_option');renderColumns(sensitive,columns,'sensitive_option');fillSelect(utilityTarget,columns,'Choose a column (optional)');fillSelect(patientIdColumn,columns,'Choose a column (optional)');
}catch(err){fillSelect(utilityTarget,[],'Could not load columns');fillSelect(patientIdColumn,[],'Could not load columns');result.replaceChildren(el('p',err.message,'error'));}});
form.addEventListener('submit',async e=>{e.preventDefault();result.replaceChildren(el('p','Đang xử lý...'));button.disabled=true;
try{const fd=new FormData(form);fd.set('quasi_identifiers',JSON.stringify([...form.querySelectorAll('#quasi-picker input:checked')].map(x=>x.value)));fd.set('sensitive_attributes',JSON.stringify([...form.querySelectorAll('#sensitive-picker input:checked')].map(x=>x.value)));const r=await fetch('/api/process',{method:'POST',body:fd});const d=await r.json();if(!r.ok)throw new Error(d.detail||'Không xử lý được tệp');
const box=el('div');box.append(el('h2','Kết quả xử lý','success'));box.append(el('p',`Batch ${d.batch_id}: ${d.rows_in} dòng đầu vào, ${d.rows_out} dòng sau làm sạch; đã loại ${d.duplicates_removed} dòng trùng.`));
const before=d.evaluation.privacy_before, after=d.evaluation.privacy_after;
const settings=el('div',undefined,'settings-summary'),config=d.configuration||{};settings.append(el('h3','Thiết lập đã chọn'));
const configGrid=el('div',undefined,'config-grid');
function configItem(title,value,note){const item=el('div',undefined,'config-item');item.append(el('div',title,'config-label'),el('div',value,'config-value'));if(note)item.append(el('div',note,'config-note'));return item;}
configGrid.append(configItem('Sử dụng NER',config.use_ner?'Có':'Không'));
configGrid.append(configItem('Patient ID source',config.patient_id_column||'Không chọn'));
configGrid.append(configItem('Quasi-identifiers đã tick',config.quasi_identifiers?.join(', ')||'Không tick',!config.quasi_identifiers?.length&&before.quasi_identifier_columns.length?`Tự suy luận: ${before.quasi_identifier_columns.join(', ')}`:''));
configGrid.append(configItem('Sensitive attributes đã tick',config.sensitive_attributes?.join(', ')||'Không tick',!config.sensitive_attributes?.length&&before.sensitive_attribute_columns.length?`Tự suy luận: ${before.sensitive_attribute_columns.join(', ')}`:''));
configGrid.append(configItem('Utility target',config.utility_target||'Không chọn'));
settings.append(configGrid);box.append(settings);
box.append(el('p',`Privacy risk heuristic: ${before.risk_score ?? 'N/A'} (${before.risk_label}) → ${after.risk_score ?? 'N/A'} (${after.risk_label}); k-anonymity: ${before.k_anonymity ?? 'N/A'} → ${after.k_anonymity ?? 'N/A'}.`));
box.append(el('p',`Quasi-identifiers dùng để tính: ${before.quasi_identifier_columns.join(', ') || 'chưa xác định'}.`,'muted'));
if(d.patient_token_note){box.append(el('p',d.patient_token_note,'muted'));}
if(d.ml_privacy_utility){box.append(el('h3',`Privacy–utility: ${d.ml_privacy_utility.target_column}`));const mt=el('table'),mh=el('tr');['Mô hình','F1 trước','F1 sau','ROC-AUC trước','ROC-AUC sau'].forEach(v=>mh.append(el('th',v)));mt.append(mh);Object.entries(d.ml_privacy_utility.models).forEach(([name,v])=>{const tr=el('tr');const a=v.before||{},b=v.after||{};[name,a.f1_weighted??v.reason??'—',b.f1_weighted??'—',a.roc_auc??'—',b.roc_auc??'—'].forEach(x=>tr.append(el('td',String(x))));mt.append(tr)});box.append(mt)}
box.append(el('h3','Các trường được phát hiện'));const table=el('table'),thead=el('tr');['Cột','Loại PII','Phương pháp','Điểm'].forEach(v=>thead.append(el('th',v)));table.append(thead);
d.findings.forEach(f=>{const tr=el('tr');[f.column,f.type,f.method,String(f.score)].forEach(v=>tr.append(el('td',v)));table.append(tr)});if(!d.findings.length)box.append(el('p','Không phát hiện trường PII theo cấu hình hiện tại.'));else box.append(table);
box.append(el('h3','Tải kết quả'));const ul=el('ul');Object.entries(d.downloads).forEach(([label,url])=>{const li=el('li'),a=el('a',label);a.href=url;li.append(a);ul.append(li)});box.append(ul);
result.replaceChildren(box)
}catch(err){result.replaceChildren(el('p',err.message,'error'))}finally{button.disabled=false}});
</script></body></html>"""


def _split_columns(value: str) -> list[str] | None:
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        parsed = None
    if isinstance(parsed, list):
        return [str(column) for column in parsed if str(column)] or None
    return [c.strip() for c in value.split(",") if c.strip()] or None


def _run_pipeline(path: Path, use_ner: bool, quasi_identifiers: str = "",
                  sensitive_attributes: str = "", utility_target: str = "",
                  patient_id_column: str = "") -> dict:
    raw, batch_dir = ingest_file(str(path))
    return _process_ingested(raw, batch_dir, use_ner, quasi_identifiers,
                             sensitive_attributes, utility_target,
                             patient_id_column=patient_id_column)


def _run_sql_pipeline(db_url: str, table: str, query: str, use_ner: bool,
                      quasi_identifiers: str = "", sensitive_attributes: str = "",
                      utility_target: str = "", patient_id_column: str = "") -> dict:
    if bool(table.strip()) == bool(query.strip()):
        raise ValueError("Cần truyền đúng một trong table hoặc query")
    schema_report = scan_sql_schema(db_url)
    raw, batch_dir = ingest_sql(db_url, table=table.strip() or None,
                                query=query.strip() or None)
    return _process_ingested(raw, batch_dir, use_ner, quasi_identifiers,
                             sensitive_attributes, utility_target, schema_report,
                             patient_id_column=patient_id_column)


def _process_ingested(raw, batch_dir, use_ner: bool, quasi_identifiers: str = "",
                      sensitive_attributes: str = "", utility_target: str = "",
                      schema_report: dict | None = None,
                      patient_id_column: str = "") -> dict:
    silver, cleaning_report = clean_and_standardize(raw)
    save_silver(silver, cleaning_report, batch_dir)
    findings = detect(silver, load_ner() if use_ner else None)
    key = os.environ.get("PII_TOKEN_KEY", "").encode() or secrets.token_bytes(32)
    patient_id_column = patient_id_column.strip()
    if patient_id_column and patient_id_column not in silver.columns:
        raise ValueError(f"Patient ID column not found: {patient_id_column}")
    if patient_id_column and "patient_token" in silver.columns:
        raise ValueError("Input already contains patient_token; rename it or select another source column")
    if patient_id_column and not any(f["column"] == patient_id_column for f in findings):
        findings.append({"column": patient_id_column, "type": "ID", "scope": "column", "score": 1.0, "method": "selected_patient_id"})
    anonymized, applied = anonymize(silver, findings, key)
    if patient_id_column:
        source_ids = silver[patient_id_column]
        anonymized["patient_token"] = source_ids.map(
            lambda value: tokenize(str(value).strip(), key, prefix="BN") if pd.notna(value) and str(value).strip() else pd.NA
        )
        applied.append({"column": patient_id_column, "type": "PATIENT_ID", "method": "HMAC tokenization", "output_column": "patient_token"})
    transformed = {x["column"] for x in applied}
    remaining_findings = [f for f in detect(anonymized, None) if f["column"] not in transformed]
    evaluation = evaluate(silver, anonymized, findings, remaining_findings,
                          _split_columns(quasi_identifiers), _split_columns(sensitive_attributes))
    ml_excluded = {f["column"] for f in findings}
    if patient_id_column:
        ml_excluded.add(patient_id_column)
    if utility_target.strip() in ml_excluded:
        raise ValueError("Cannot use a PII or identifier column as the ML target; select a non-identifying outcome")
    ml_report = run_privacy_utility_experiment(
        silver, anonymized, utility_target, excluded_columns=ml_excluded | {"patient_token"}
    ) if utility_target.strip() else None
    if ml_report is not None:
        evaluation["ml_privacy_utility"] = ml_report
    save_gold(anonymized, batch_dir.name, evaluation)

    output_dir = OUTPUT / batch_dir.name
    output_dir.mkdir(parents=True, exist_ok=False)
    anonymized.to_csv(output_dir / "anonymized.csv", index=False, encoding="utf-8-sig")
    artifacts = {"batch_id": batch_dir.name, "detection": findings,
                 "anonymization": applied, "cleaning": cleaning_report, "evaluation": evaluation}
    if schema_report is not None:
        artifacts["database_schema"] = schema_report
        (output_dir / "schema_scan.json").write_text(
            json.dumps(schema_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (output_dir / "report.json").write_text(json.dumps(artifacts, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (output_dir / "detection.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "anonymization.json").write_text(json.dumps(applied, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "evaluation.json").write_text(json.dumps(evaluation, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if ml_report is not None:
        (output_dir / "ml_experiment.json").write_text(json.dumps(ml_report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "batch_id": batch_dir.name, "rows_in": len(raw), "rows_out": len(anonymized),
        "duplicates_removed": cleaning_report["duplicates_removed"], "findings": findings,
        "evaluation": evaluation, "ml_privacy_utility": ml_report,
        "database_schema": schema_report,
        "configuration": {
            "use_ner": use_ner,
            "quasi_identifiers": _split_columns(quasi_identifiers) or [],
            "sensitive_attributes": _split_columns(sensitive_attributes) or [],
            "utility_target": utility_target or None,
            "patient_id_column": patient_id_column or None,
        },
        "patient_token": {"column": "patient_token", "source_column": patient_id_column} if patient_id_column else None,
        "token_stable_across_runs": bool(patient_id_column and os.environ.get("PII_TOKEN_KEY")),
        "patient_token_note": (
            "Token is stable across runs when the same PII_TOKEN_KEY is configured."
            if patient_id_column and os.environ.get("PII_TOKEN_KEY")
            else "PII_TOKEN_KEY is unset: tokens are stable only for this run. Configure the same secret key to link tokens across runs."
        ) if patient_id_column else None,
        "downloads": {
            "CSV đã ẩn danh": f"/download/{batch_dir.name}/anonymized.csv",
            "Báo cáo tổng hợp JSON": f"/download/{batch_dir.name}/report.json",
            "Kết quả phát hiện JSON": f"/download/{batch_dir.name}/detection.json",
            "Kết quả ẩn danh hóa JSON": f"/download/{batch_dir.name}/anonymization.json",
            "Báo cáo Evaluation JSON": f"/download/{batch_dir.name}/evaluation.json",
            **({"Quét schema SQL JSON": f"/download/{batch_dir.name}/schema_scan.json"} if schema_report is not None else {}),
            **({"Báo cáo ML privacy–utility JSON": f"/download/{batch_dir.name}/ml_experiment.json"} if ml_report is not None else {}),
            "Gold Layer Parquet": f"/download/{batch_dir.name}/gold.parquet",
        },
    }


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


@app.post("/api/columns")
async def upload_columns(file: UploadFile = File(...)):
    filename = (file.filename or "upload").replace("\\", "/").split("/")[-1]
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        await file.close()
        raise HTTPException(415, "Unsupported file type.")
    try:
        with tempfile.TemporaryDirectory(prefix="pii_columns_") as temp_dir:
            source = Path(temp_dir) / ("upload" + suffix)
            size = 0
            with source.open("wb") as dst:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, "File exceeds the 50 MB limit.")
                    dst.write(chunk)
            if size == 0:
                raise HTTPException(400, "The uploaded file is empty.")
            frame = await run_in_threadpool(read_tabular_file, source, 0)
            columns = []
            seen = set()
            for column in frame.columns:
                value = snake(column)
                if value and value not in seen:
                    columns.append({"label": str(column), "value": value})
                    seen.add(value)
            return {"columns": columns}
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, f"Could not read file columns: {type(exc).__name__}: {exc}") from exc
    finally:
        await file.close()


@app.post("/api/process")
async def process_upload(file: UploadFile = File(...), use_ner: bool = Form(False),
                        quasi_identifiers: str = Form(""), sensitive_attributes: str = Form(""),
                        utility_target: str = Form(""), patient_id_column: str = Form("")):
    filename = (file.filename or "upload").replace("\\", "/").split("/")[-1]
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        await file.close()
        raise HTTPException(415, "Chỉ nhận CSV, TSV, XLSX hoặc XLS.")
    try:
        with tempfile.TemporaryDirectory(prefix="pii_upload_") as temp_dir:
            source = Path(temp_dir) / ("upload" + suffix)
            size = 0
            with source.open("wb") as dst:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, "Tệp vượt quá giới hạn 50 MB.")
                    dst.write(chunk)
            if size == 0:
                raise HTTPException(400, "Tệp tải lên đang trống.")
            return await run_in_threadpool(_run_pipeline, source, use_ner, quasi_identifiers, sensitive_attributes, utility_target, patient_id_column)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"Pipeline gặp lỗi: {type(exc).__name__}: {exc}") from exc
    finally:
        await file.close()


@app.post("/api/sql/scan")
async def scan_database(db_url: str = Form(...), schema: str = Form("")):
    """Inspect table/column metadata only; no table rows are read or persisted."""
    try:
        return await run_in_threadpool(scan_sql_schema, db_url, schema.strip() or None)
    except Exception as exc:
        raise HTTPException(400, f"Không quét được schema: {type(exc).__name__}: {exc}") from exc


@app.post("/api/sql/process")
async def process_database(db_url: str = Form(...), table: str = Form(""),
                           query: str = Form(""), use_ner: bool = Form(False),
                           quasi_identifiers: str = Form(""),
                           sensitive_attributes: str = Form(""),
                           utility_target: str = Form(""), patient_id_column: str = Form("")):
    """Read one SQL table/query and run the same Bronze-to-ML backend as file input."""
    try:
        return await run_in_threadpool(
            _run_sql_pipeline, db_url, table, query, use_ner,
            quasi_identifiers, sensitive_attributes, utility_target, patient_id_column,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"Pipeline SQL gặp lỗi: {type(exc).__name__}: {exc}") from exc


@app.get("/download/{batch_id}/{name}")
def download(batch_id: str, name: str):
    if not re.fullmatch(r"\d{8}_\d{6}(?:_\d{6})?", batch_id):
        raise HTTPException(404, "Không tìm thấy kết quả.")
    allowed = {"anonymized.csv", "report.json", "detection.json", "anonymization.json", "evaluation.json", "ml_experiment.json", "schema_scan.json", "gold.parquet"}
    if name not in allowed:
        raise HTTPException(404, "Không tìm thấy kết quả.")
    root = GOLD if name == "gold.parquet" else OUTPUT
    path = root / batch_id / ("data.parquet" if name == "gold.parquet" else name)
    if not path.is_file():
        raise HTTPException(404, "Không tìm thấy kết quả.")
    return FileResponse(path, filename=name)
