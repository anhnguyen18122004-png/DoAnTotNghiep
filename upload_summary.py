"""Build a complete, human-readable Markdown report for one FastAPI upload."""
from __future__ import annotations

import math
from datetime import datetime

import pandas as pd


def _value(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "—"
        return f"{value:.{digits}f}"
    return str(value)


def _cell(value):
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(_cell(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def build_upload_summary(artifacts: dict) -> str:
    evaluation = artifacts["evaluation"]
    cleaning = artifacts["cleaning"]
    findings = artifacts.get("detection", [])
    applied = artifacts.get("anonymization", [])
    profile = evaluation["profile_before"]
    before = evaluation["privacy_before"]
    after = evaluation["privacy_after"]
    utility = evaluation.get("utility_comparison", {})
    parts = [
        "# Báo cáo xử lý dữ liệu tải lên",
        "",
        f"- Tệp: `{_cell(artifacts.get('source_file') or 'Không rõ')}`",
        f"- Batch: `{artifacts['batch_id']}`",
        f"- Source SHA-256: `{artifacts.get('source_sha256') or 'unavailable'}`",
        f"- Thời điểm tạo báo cáo: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "## 1. Tổng quan pipeline",
        "",
        _table(["Chỉ tiêu", "Giá trị"], [
            ["Dòng nạp vào (Bronze)", cleaning.get("rows_in", "—")],
            ["Dòng sau Silver", cleaning.get("rows_out", "—")],
            ["Dòng trùng bị loại", cleaning.get("duplicates_removed", "—")],
            ["Dòng rỗng bị loại", cleaning.get("validation", {}).get("empty_rows_removed", "—")],
            ["Số cột", profile.get("columns_count", "—")],
            ["Ô dữ liệu thiếu", profile.get("missing_cells", "—")],
            ["Tỷ lệ dữ liệu thiếu", _value(profile.get("missing_rate"))],
            ["PII columns detected", len(findings)],
            ["Quasi-identifiers used", ", ".join(before.get("quasi_identifier_columns", [])) or "Chưa chọn / chưa suy luận được"],
            ["Sensitive attributes used", ", ".join(before.get("sensitive_attribute_columns", [])) or "Chưa chọn / chưa suy luận được"],
        ]),
        "",
        "## 2. Chất lượng và lược đồ dữ liệu sau làm sạch",
        "",
        _table(["Cột", "Kiểu dữ liệu", "Giá trị thiếu", "Tỷ lệ thiếu", "Giá trị phân biệt"], [
            [name, details.get("dtype", "—"), details.get("missing_count", "—"),
             _value(details.get("missing_rate")), details.get("distinct_count", "—")]
            for name, details in profile.get("columns", {}).items()
        ] or [["—", "Không có cột", "—", "—", "—"]]),
        "",
        "## 3. Phát hiện PII",
        "",
    ]
    if findings:
        parts.append(_table(["Cột", "Loại", "Phương pháp", "Điểm"], [
            [item.get("column", "—"), item.get("type", "—"), item.get("method", "—"), _value(item.get("score"))]
            for item in findings
        ]))
    else:
        parts.append("Không phát hiện cột PII theo cấu hình hiện tại.")
    parts.extend([
        "",
        "Precision, Recall và F1 không được tính nếu chưa cung cấp nhãn chuẩn theo cột; danh sách phát hiện ở trên là kết quả detector, không phải phép đo độ chính xác.",
        "",
        "## 4. Ẩn danh hóa",
        "",
    ])
    detection_metrics = evaluation.get("pii_detection_metrics")
    if detection_metrics:
        parts = [part for part in parts if not (isinstance(part, str) and part.startswith("Precision, Recall"))]
        detection_section = [
            "### PII detection against supplied column labels",
            "",
            f"Micro Precision={_value(detection_metrics['micro']['precision'])}, Recall={_value(detection_metrics['micro']['recall'])}, F1={_value(detection_metrics['micro']['f1'])}. Labels are column-level, not entity-span annotations.",
            "",
            _table(["PII type", "Precision", "Recall", "F1", "False positives", "Missed"], [
                [kind, metrics["precision"], metrics["recall"], metrics["f1"], metrics["fp"], metrics["fn"]]
                for kind, metrics in detection_metrics["per_type"].items()
            ]),
            "",
        ]
        section_index = next((i for i, part in enumerate(parts)
                              if isinstance(part, str) and part.startswith("## 4.")), len(parts))
        parts[section_index:section_index] = detection_section
    if applied:
        parts.append(_table(["Cột", "Loại", "Phép biến đổi"], [
            [item.get("column", "—"), item.get("type", "—"), item.get("method", "—")]
            for item in applied
        ]))
    else:
        parts.append("Không áp dụng phép biến đổi nào theo chính sách hiện tại.")

    risk_rows = []
    for title, measure in (("K-anonymity k tối thiểu", "k_anonymity"),
                           ("Tỷ lệ bản ghi QI duy nhất", "unique_quasi_identifier_record_rate"),
                           ("Điểm rủi ro dataset (0–100)", "risk_score"),
                           ("Mức rủi ro heuristic", "risk_label"),
                           ("Đồng nhất thuộc tính nhạy cảm", "sensitive_attribute_homogeneity_rate")):
        risk_rows.append([title, _value(before.get(measure)), _value(after.get(measure))])
    parts.extend([
        "",
        "## 5. Đánh giá quyền riêng tư trước và sau ẩn danh",
        "",
        _table(["Chỉ tiêu", "Trước", "Sau"], risk_rows),
        "",
        f"Phương pháp điểm rủi ro: {before.get('risk_method', 'Không có mô tả phương pháp.')}",
        "",
        "### Phân bố rủi ro theo bản ghi",
        "",
    ])
    distributions = evaluation.get("record_risk_distribution")
    if distributions:
        parts.append(_table(["Mức rủi ro", "Trước: số bản ghi", "Trước: tỷ lệ", "Sau: số bản ghi", "Sau: tỷ lệ"], [
            [level,
             distributions["before"][level]["count"], _value(distributions["before"][level]["rate"] * 100) + "%",
             distributions["after"][level]["count"], _value(distributions["after"][level]["rate"] * 100) + "%"]
            for level in ("Thấp", "Trung bình", "Cao")
        ]))
    else:
        parts.append("Chưa tính được phân bố rủi ro bản ghi vì chưa chọn quasi-identifiers.")
    parts.extend(["", "## 6. So sánh tiện ích dữ liệu", ""])
    risk_analysis = evaluation.get("risk_k_l_analysis")
    if risk_analysis:
        k_rows = []
        for tag, title in (("before", "Before anonymization"), ("after", "After anonymization")):
            k = risk_analysis[tag]["k_anonymity"]
            k_rows.extend([
                [title, "Minimum k-anonymity", k["k_min"]],
                [title, "Records in classes k >= 5", _value(k["pct_k_ge_5"] * 100) + "%"],
                [title, "Average record risk", _value(k["avg_risk"])],
                [title, "Unique QI records", _value(k["pct_unique"] * 100) + "%"],
            ])
            for item in risk_analysis[tag]["l_diversity"]:
                k_rows.extend([
                    [title, f"Minimum l-diversity ({item['sa']})", item["l_min"]],
                    [title, f"Mean l-diversity ({item['sa']})", item["mean_l"]],
                    [title, f"Homogeneous SA classes ({item['sa']})", _value(item["pct_homogeneous"] * 100) + "%"],
                ])
        risk_detail_section = ["", "### k-anonymity and l-diversity for this upload", "",
                               _table(["Dataset version", "Measure", "Value"], k_rows)]
        section_index = next((i for i, part in enumerate(parts)
                              if isinstance(part, str) and part.startswith("## 6.")), len(parts))
        parts[section_index:section_index] = risk_detail_section

    utility_rows = []
    for column, measure in utility.get("per_column", {}).items():
        if measure.get("kind") == "numeric":
            utility_rows.append([
                column, "Số", _value(measure.get("mean_before")), _value(measure.get("mean_after")),
                _value(measure.get("relative_mean_change")), "—",
            ])
        else:
            utility_rows.append([
                column, "Phân loại", "—", "—", "—",
                _value(measure.get("total_variation_distance")),
            ])
    parts.append(_table(["Cột", "Loại", "Trung bình trước", "Trung bình sau", "Thay đổi trung bình tương đối", "TVD phân phối"],
                        utility_rows or [["—", "Không có cột so sánh", "—", "—", "—", "—"]]))
    generalization = evaluation.get("privacy_utility_generalization")
    if generalization:
        age_col = generalization["numeric_column"]
        rows = [row for row in generalization["rows"]
                if row["config"] == "default" or row["config"].startswith("age_band_")]
        rows.sort(key=lambda row: -1 if row["config"] == "default" else int(row["config"].rsplit("_", 1)[1]))
        parts.extend([
            "",
            f"### Privacy-utility across generalization levels ({age_col})",
            "",
            _table(["Configuration", "Average record risk", f"Normalized {age_col} record error (%)"], [
                ["Default (no age band)" if row["config"] == "default" else row["config"],
                 _value(row["privacy"]["avg_risk"]),
                 _value(row["columns"][age_col]["record_mae_norm"] * 100, 2)]
                for row in rows
            ]),
            "",
            f"The curve is calculated from uploaded batch {artifacts['batch_id']}; QI: {', '.join(generalization.get('qi_columns', []))}; SA: {', '.join(generalization.get('sensitive_columns', []))}.",
        ])
    parts.extend([
        "",
        utility.get("note", "Các chỉ số này là so sánh mô tả trên batch hiện tại."),
        "",
        "## 7. Privacy–Utility bằng học máy",
        "",
    ])
    ml = evaluation.get("ml_privacy_utility")
    if ml:
        parts.append(f"Target: `{_cell(ml.get('target_column', '—'))}`. Dùng {ml.get('rows_used', '—')} dòng; train={ml.get('train_rows', '—')}, test={ml.get('test_rows', '—')}, seed={ml.get('seed', '—')}.")
        ml_rows = []
        for model, result in ml.get("models", {}).items():
            row = [model]
            for version in ("before", "after"):
                metrics = result.get(version, {})
                row.extend([_value(metrics.get("accuracy")), _value(metrics.get("f1_weighted")), _value(metrics.get("roc_auc"))])
            delta = result.get("delta_after_minus_before", {})
            row.extend([_value(delta.get("f1_weighted")), _value(delta.get("roc_auc"))])
            if result.get("reason"):
                row.append(result["reason"])
            elif result.get("before", {}).get("error") or result.get("after", {}).get("error"):
                row.append(result.get("before", {}).get("error") or result.get("after", {}).get("error"))
            else:
                row.append(result.get("status", "—"))
            ml_rows.append(row)
        parts.append(_table(["Mô hình", "Accuracy trước", "F1 trước", "AUC trước", "Accuracy sau", "F1 sau", "AUC sau", "ΔF1", "ΔAUC", "Ghi chú"], ml_rows))
        parts.extend(["", ml.get("method", "")])
    else:
        parts.append("Chưa chạy: hãy chọn một cột Utility target khi tải tệp lên để đánh giá mô hình trước/sau ẩn danh.")
    parts.extend([
        "",
        "## 8. Phạm vi và diễn giải",
        "",
        "Mọi số liệu trong báo cáo được tính từ batch nêu ở đầu file. Điểm privacy risk là heuristic sàng lọc ở cấp dataset, không phải xác suất tái định danh đã hiệu chuẩn. So sánh tiện ích mô tả không thay thế đánh giá ML; kết quả ML chỉ có khi đã chọn target hợp lệ.",
        "",
    ])
    return "\n".join(parts)
