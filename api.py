"""FastAPI upload interface for the PII processing pipeline."""
import json
import os
import re
import secrets
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from starlette.concurrency import run_in_threadpool

from anonymization import anonymize, tokenize
from cleaning import clean_and_standardize, save_silver, snake
from config import GOLD, OUTPUT, SILVER
from detection import detect, load_ner
from detection_eval import evaluate as evaluate_detection
from evaluation import evaluate, save_gold
from ingestion import ingest_file, ingest_sql, read_tabular_file
from ml_experiment import run_privacy_utility_experiment
from thesis_charts import FIGURES, make_selected as make_thesis_charts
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
#thesis-chart-panel{margin-top:28px;padding-top:24px;border-top:1px solid #e5ebf2}#thesis-chart-panel h2{color:#173b69}.chart-choice{display:flex;align-items:center;gap:10px;padding:9px 12px;border:1px solid #e1e8f0;border-radius:8px;background:#fff;color:#33445b;font-size:14px;font-weight:500}#thesis-chart-form{grid-template-columns:1fr 1fr}li{margin:8px 0}a{color:#1769aa}table{border-collapse:collapse;width:100%;margin:16px 0;overflow:hidden;border-radius:10px}td,th{border:1px solid #e1e8f0;padding:10px 12px;text-align:left}th{background:#f3f7fc;color:#344a63}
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
<section id="thesis-chart-panel" hidden><h2>Ch&#7885;n h&#236;nh v&#7869; cho b&#225;o c&#225;o</h2>
<p>C&#225;c bi&#7875;u &#273;&#7891; d&#249;ng d&#7919; li&#7879;u t&#7915; file b&#7841;n v&#7915;a x&#7917; l&#253;.</p>
<p>Mu&#7889;n v&#7869; ML utility, ch&#7885;n c&#7897;t Utility target &#7903; ph&#7847;n thi&#7871;t l&#7853;p ph&#237;a tr&#234;n r&#7891;i ch&#7885;n bi&#7875;u &#273;&#7891;.</p>
<form id="thesis-chart-form"><input type="hidden" name="batch_id" id="chart-batch-id">
<label class="chart-choice full">Nh&#227;n chu&#7849;n (t&#249;y ch&#7885;n cho bi&#7875;u &#273;&#7891; ph&#225;t hi&#7879;n): <input type="text" id="chart-truth" placeholder="name:PERSON, phone:PHONE"></label>
<label class="chart-choice"><input type="checkbox" name="figure" value="detection"> Hi&#7879;u qu&#7843; ph&#225;t hi&#7879;n PII (Precision / Recall / F1)</label>
<label class="chart-choice"><input type="checkbox" name="figure" value="privacy_utility"> Privacy&#8211;utility khi &#7849;n danh</label>
<label class="chart-choice"><input type="checkbox" name="figure" value="risk_distribution"> Ph&#226;n b&#7889; r&#7911;i ro tr&#432;&#7899;c / sau &#7849;n danh</label>
<label class="chart-choice"><input type="checkbox" name="figure" value="ml_utility"> Utility c&#7911;a ML tr&#432;&#7899;c / sau &#7849;n danh</label>
<label class="chart-choice"><input type="checkbox" name="figure" value="confusion"> Confusion matrix</label>
<button type="submit" class="full">V&#7869; h&#236;nh &#273;&#227; ch&#7885;n</button></form>
<div id="thesis-chart-output" aria-live="polite"></div></section>
</main><script>
const form=document.querySelector('#upload-form'), result=document.querySelector('#result'), button=document.querySelector('#submit');let activeBatchId=null;
function el(tag,text,cls){const x=document.createElement(tag);if(text!==undefined)x.textContent=text;if(cls)x.className=cls;return x;}
const fileInput=form.querySelector('input[type=file]'), utilityTarget=form.querySelector('#utility-target'), patientIdColumn=form.querySelector('#patient-id-column');
function renderColumns(container,columns,inputName){container.replaceChildren();if(!columns.length){container.append(el('span','No columns found','column-empty'));return;}
columns.forEach(column=>{const label=el('label',undefined,'column-option'),input=document.createElement('input');input.type='checkbox';input.name=inputName;input.value=column.value;label.append(input,el('span',column.label));container.append(label);});}
function fillSelect(select,columns,placeholder){const option=el('option',placeholder);option.value='';select.replaceChildren(option);columns.forEach(column=>{const item=el('option',column.label);item.value=column.value;select.append(item);});select.disabled=!columns.length;}
fileInput.addEventListener('change',async()=>{const file=fileInput.files[0],qi=form.querySelector('#quasi-picker'),sensitive=form.querySelector('#sensitive-picker');activeBatchId=null;document.querySelector('#chart-batch-id').value='';document.querySelector('#thesis-chart-panel').hidden=true;document.querySelector('#thesis-chart-output').replaceChildren();result.replaceChildren();
renderColumns(qi,[],'qi_option');renderColumns(sensitive,[],'sensitive_option');fillSelect(utilityTarget,[],'Reading columns...');fillSelect(patientIdColumn,[],'Reading columns...');if(!file)return;
try{const upload=new FormData();upload.append('file',file);const response=await fetch('/api/columns',{method:'POST',body:upload}),data=await response.json();if(!response.ok)throw new Error(data.detail||'Could not read file columns');const columns=data.columns||[];
renderColumns(qi,columns,'qi_option');renderColumns(sensitive,columns,'sensitive_option');fillSelect(utilityTarget,columns,'Choose a column (optional)');fillSelect(patientIdColumn,columns,'Choose a column (optional)');
}catch(err){fillSelect(utilityTarget,[],'Could not load columns');fillSelect(patientIdColumn,[],'Could not load columns');result.replaceChildren(el('p',err.message,'error'));}});
form.addEventListener('submit',async e=>{e.preventDefault();activeBatchId=null;document.querySelector('#thesis-chart-panel').hidden=true;result.replaceChildren(el('p','Đang xử lý...'));button.disabled=true;
try{const fd=new FormData(form);fd.set('quasi_identifiers',JSON.stringify([...form.querySelectorAll('#quasi-picker input:checked')].map(x=>x.value)));fd.set('sensitive_attributes',JSON.stringify([...form.querySelectorAll('#sensitive-picker input:checked')].map(x=>x.value)));const r=await fetch('/api/process',{method:'POST',body:fd});const d=await r.json();if(!r.ok)throw new Error(d.detail||'Không xử lý được tệp');activeBatchId=d.batch_id;document.querySelector('#chart-batch-id').value=d.batch_id;document.querySelector('#thesis-chart-panel').hidden=false;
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

const chartForm=document.querySelector('#thesis-chart-form'),chartOutput=document.querySelector('#thesis-chart-output');
chartForm.addEventListener('submit',async e=>{e.preventDefault();const selected=[...chartForm.querySelectorAll('input[name="figure"]:checked')].map(x=>x.value);
if(!selected.length){chartOutput.replaceChildren(el('p','Select at least one figure.','error'));return;}if(!activeBatchId){chartOutput.replaceChildren(el('p','Upload and process a file first.','error'));return;}
const submit=chartForm.querySelector('button');submit.disabled=true;chartOutput.replaceChildren(el('p','Generating figures...'));
try{const fd=new FormData();selected.forEach(name=>fd.append('selected',name));fd.append('batch_id',activeBatchId);fd.append('truth',document.querySelector('#chart-truth').value);fd.append('utility_target',utilityTarget.value);const response=await fetch('/api/charts',{method:'POST',body:fd}),data=await response.json();if(!response.ok)throw new Error(data.detail||'Could not generate figures.');
const content=document.createElement('div');content.style.cssText='display:grid;grid-template-columns:minmax(0,1fr);gap:18px';
for(const chart of data.charts){const figure=document.createElement('figure'),img=document.createElement('img'),caption=el('figcaption',chart.title);img.src=`${chart.url}?v=${Date.now()}`;img.alt=chart.title;img.style.cssText='display:block;width:100%;height:auto;border:1px solid #e1e8f0;border-radius:8px;background:#fff';img.onerror=()=>figure.replaceChildren(el('p',`Could not load chart image: ${chart.title}`,'error'));figure.append(img,caption);content.append(figure)}
const messages=(data.unavailable||[]).map(item=>el('p',`${item.title}: ${item.reason}`,'muted'));if(!data.charts?.length&&!messages.length)messages.push(el('p','No chart was generated. Check the selected chart requirements and try again.','muted'));chartOutput.replaceChildren(...messages,...(data.charts.length?[content]:[]));
}catch(err){chartOutput.replaceChildren(el('p',err.message,'error'))}finally{submit.disabled=false}});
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


def _chart_data_for_upload(batch_id: str, truth: str, selected: list[str], utility_target: str = ""):
    if not re.fullmatch(r"\d{8}_\d{6}(?:_\d{6})?", batch_id):
        raise HTTPException(400, "Invalid upload batch.")
    report_path = OUTPUT / batch_id / "report.json"
    silver_path = SILVER / batch_id / "data.parquet"
    anonymized_path = GOLD / batch_id / "data.parquet"
    if not report_path.is_file() or not silver_path.is_file() or not anonymized_path.is_file():
        raise HTTPException(404, "Could not find results for the uploaded file. Upload and process it first.")
    artifacts = json.loads(report_path.read_text(encoding="utf-8"))
    evaluation = artifacts["evaluation"]
    result = {}
    unavailable = []

    if "detection" in selected:
        labels = []
        for item in truth.split(","):
            if ":" not in item:
                continue
            column, kind = item.split(":", 1)
            if column.strip() and kind.strip():
                labels.append((column.strip(), kind.strip().upper()))
        if not labels:
            unavailable.append({"name": "detection", "reason": "Enter ground-truth labels such as name:PERSON, phone:PHONE to calculate Precision, Recall and F1."})
        else:
            source = pd.read_parquet(silver_path)
            detector_sets = {"Regex": detect(source, None)}
            ner = load_ner()
            if ner is not None:
                detector_sets["Regex + NER"] = detect(source, ner)
            result["detection"] = {}
            for detector_name, findings in detector_sets.items():
                measured = evaluate_detection(findings, labels)
                scores = measured["micro"]
                result["detection"][detector_name] = {
                    "precision": scores["precision"], "recall": scores["recall"], "f1": scores["f1"],
                    "fp": len(measured["false_positives"]), "fn": len(measured["false_negatives"]),
                }

    if "privacy_utility" in selected:
        per_column = evaluation.get("utility_comparison", {}).get("per_column", {})
        changes = [abs(row["relative_mean_change"]) * 100 for row in per_column.values()
                   if row.get("kind") == "numeric" and row.get("relative_mean_change") is not None]
        before = evaluation.get("privacy_before", {}).get("risk_score")
        after = evaluation.get("privacy_after", {}).get("risk_score")
        if before is None or after is None or not changes:
            unavailable.append({"name": "privacy_utility", "reason": "This file needs numeric columns and privacy risk scores to plot privacy–utility."})
        else:
            distortion = float(np.mean(changes))
            result["upload_privacy_utility"] = {
                "before": {"risk_score": float(before), "utility_distortion_pct": 0.0},
                "after": {"risk_score": float(after), "utility_distortion_pct": distortion},
            }

    if "risk_distribution" in selected or "confusion" in selected:
        from risk import score_records

        qi = evaluation.get("privacy_before", {}).get("quasi_identifier_columns", [])
        sa = evaluation.get("privacy_before", {}).get("sensitive_attribute_columns", [])
        if not qi:
            unavailable.extend({"name": name, "reason": "Choose quasi-identifiers when uploading the file to calculate record-level risk."}
                               for name in ("risk_distribution", "confusion") if name in selected)
        else:
            silver = pd.read_parquet(silver_path)
            anonymized = pd.read_parquet(anonymized_path)
            scored = {}
            level_names = ["Low", "Medium", "High"]
            result.setdefault("risk", {})
            for tag, frame in (("before", silver), ("after", anonymized)):
                scored[tag] = score_records(frame, qi, sa)
                distribution = {level_names[i]: float((scored[tag]["level"] == i).mean())
                                for i in range(3)}
                result["risk"][tag] = {"dataset": {"distribution": distribution}}

            if "confusion" in selected and qi:
                try:
                    from risk_classifier import run_experiment

                    matrices = {}
                    classes = None
                    for tag in ("before", "after"):
                        experiment = run_experiment(scored[tag], qi, sa, seed=0,
                                                    split="group", models=["rf"])
                        classes = experiment["classes"]
                        matrices[tag] = {"rf": {"confusion": experiment["results"][0]["confusion"]}}
                    result["risk_classes"] = classes
                    result["config"] = {"models": ["rf"]}
                    result["ml"] = matrices
                except Exception as exc:
                    unavailable.append({"name": "confusion", "reason": f"Could not fit risk classifier on this file: {type(exc).__name__}: {exc}"})

    if "ml_utility" in selected:
        ml_result = evaluation.get("ml_privacy_utility")
        if not ml_result and utility_target.strip():
            try:
                before = pd.read_parquet(silver_path)
                after = pd.read_parquet(anonymized_path)
                excluded_columns = {item["column"] for item in artifacts.get("detection", [])}
                ml_result = run_privacy_utility_experiment(
                    before, after, utility_target.strip(),
                    excluded_columns=excluded_columns | {"patient_token"},
                )
            except ValueError as exc:
                unavailable.append({"name": "ml_utility", "reason": str(exc)})
        if ml_result:
            result["ml_privacy_utility"] = ml_result
        elif not any(item["name"] == "ml_utility" for item in unavailable):
            unavailable.append({"name": "ml_utility", "reason": "Choose a valid Utility target in the upload settings to calculate ML utility."})

    return result, unavailable


@app.post("/api/charts")
async def generate_selected_charts(batch_id: str = Form(...), selected: list[str] = Form(...),
                                   truth: str = Form(""), utility_target: str = Form("")):
    unknown = sorted(set(selected) - set(FIGURES))
    if unknown:
        raise HTTPException(400, f"Unknown chart selection: {', '.join(unknown)}")
    try:
        report, unavailable = await run_in_threadpool(
            _chart_data_for_upload, batch_id, truth, selected, utility_target
        )
        chart_dir = OUTPUT / "thesis_charts" / batch_id
        unavailable_names = {item["name"] for item in unavailable}
        renderable = [name for name in selected if name not in unavailable_names]
        paths, chart_unavailable = await run_in_threadpool(make_thesis_charts, report, chart_dir, renderable)
        unavailable.extend(chart_unavailable)
        chart_names = {
            "detection_performance": "detection",
            "privacy_utility": "privacy_utility",
            "risk_distribution": "risk_distribution",
            "ml_utility": "ml_utility",
            "confusion_matrix": "confusion",
        }
        return {
            "charts": [
                {"filename": path.name, "title": FIGURES[chart_names[path.stem]],
                 "url": f"/thesis-charts/{batch_id}/{path.name}"}
                for path in paths if path.stem in chart_names
            ],
            "unavailable": [
                {"name": item["name"], "title": FIGURES[item["name"]], "reason": item["reason"]}
                for item in unavailable
            ],
            "batch_id": batch_id,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f"Could not generate selected figures: {type(exc).__name__}: {exc}") from exc


@app.get("/thesis-charts/{folder}/{filename}")
def thesis_chart_image(folder: str, filename: str):
    if not re.fullmatch(r"\d{8}_\d{6}(?:_\d{6})?", folder):
        raise HTTPException(404, "Chart not found.")
    allowed = {"detection_performance.png", "privacy_utility.png",
               "risk_distribution.png", "ml_utility.png", "confusion_matrix.png"}
    if filename not in allowed:
        raise HTTPException(404, "Chart not found.")
    path = OUTPUT / "thesis_charts" / folder / filename
    if not path.is_file():
        raise HTTPException(404, "Chart not found.")
    return FileResponse(path, media_type="image/png", filename=filename)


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
