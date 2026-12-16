# Kết quả thực nghiệm

## 1. Tổng quan pipeline

| Chỉ tiêu | Giá trị |
|---|---|
| Dòng nạp vào (Bronze) | 55500 |
| Dòng sau Silver | 55500 |
| Dòng trùng bị loại | 0 |
| Cột PII phát hiện | name (PERSON, column_name), patient_id (PERSON, column_name), age (AGE, column_name), phone (PHONE, regex), email (EMAIL, regex), cccd (CCCD, regex), address (ADDRESS, column_name), doctor (PERSON, column_name) |


## 3. Cấu hình ẩn danh: quyền riêng tư và tiện ích

| Cấu hình | Rủi ro TB | Bản ghi duy nhất | k ≥ 5 | KS age | KS billing_amount | Sai số bản ghi age | Sai số bản ghi billing_amount |
|---|---|---|---|---|---|---|---|
| original | 0.0028 | 0.00% | 99.99% | 0.0 | 0.0 | 0.0 | 0.0 |
| default | 0.0028 | 0.00% | 99.99% | 0.0 | 0.0 | 0.0 | 0.0 |
| age_band_5 | 0.0006 | 0.00% | 100.00% | 0.0305 | 0.0 | 0.016 | 0.0 |
| age_band_10 | 0.0003 | 0.00% | 100.00% | 0.076 | 0.0 | 0.0329 | 0.0 |
| age_band_20 | 0.0002 | 0.00% | 100.00% | 0.1505 | 0.0 | 0.0697 | 0.0 |
| dp_100.0 | 0.0028 | 0.00% | 99.99% | 0.0 | 0.0 | 0.0 | 0.0 |
| dp_10.0 | 0.0028 | 0.00% | 99.99% | 0.0 | 0.0 | 0.0 | 0.0 |
| dp_1.0 | 0.0028 | 0.00% | 99.99% | 0.0 | 0.0 | 0.0 | 0.0 |

## 4. Đánh giá rủi ro (gộp tuổi 1 năm khi sau ẩn danh)

| Chỉ tiêu | Trước | Sau |
|---|---|---|
| Mức bộ dữ liệu | Cao | Thấp |
| k-anonymity tối thiểu | 4 | 4 |
| Bản ghi thuộc lớp k ≥ 5 | 99.99% | 99.99% |
| Rủi ro trung bình | 0.0028 | 0.0028 |
| Bản ghi duy nhất theo QI | 0.00% | 0.00% |
| Bản ghi mức Thấp / Trung bình / Cao | 99.94% / 0.05% / 0.01% | 99.94% / 0.05% / 0.01% |
| l-diversity tối thiểu (medical_condition) | 4 | 4 |
| l-diversity trung bình (medical_condition) | 5.998 | 5.998 |
| Lớp đồng nhất về SA (medical_condition) | 0.00% | 0.00% |
| Tấn công mô phỏng tăng dần theo nhãn | True | True |
| Nhãn giữ nguyên khi đổi ngưỡng | {'k4-8': 0.9997, 'k6-12': 0.9998} | {'k4-8': 0.9997, 'k6-12': 0.9998} |

## 5. Học máy dự đoán nhãn rủi ro (chia theo nhóm, 3 lần chia)

| Mô hình | macro-F1 trước | AUC trước | macro-F1 sau | AUC sau |
|---|---|---|---|---|
| lr | 0.284 ± 0.025 | - | 0.523 ± 0.096 | - |
| rf | 0.422 ± 0.068 | - | 0.311 ± 0.018 | - |
| baseline | 0.167 ± 0.236 | - | 0.167 ± 0.236 | - |

## 6. Thời gian chạy (giây)

| Bước | Giây |
|---|---|
| bronze_silver | 2.1 |
| detection | 0.2 |
| anonymization_utility | 4.2 |
| risk | 0.7 |
| privacy_utility | 17.6 |
| ml | 7.3 |

## 7. Privacy–Utility (target: medical_condition)

Same stratified split: train=16000, test=4000; sampled rows=20000; seed=0. Identifier columns are excluded from model features.

| Model | F1 before | F1 after | ΔF1 | ROC-AUC before | ROC-AUC after | ΔROC-AUC |
|---|---|---|---|---|---|---|
| LogisticRegression | 0.1701513735940025 | 0.1701513735940025 | 0.0 | 0.5060899469760396 | 0.5060899469760396 | 0.0 |
| RandomForest | 0.1852755114123944 | 0.1852755114123944 | 0.0 | 0.5150837416648467 | 0.5150837416648467 | 0.0 |
| XGBoost | 0.17554405405904722 | 0.17554405405904722 | 0.0 | 0.5083228766643578 | 0.5083228766643578 | 0.0 |
| LightGBM | 0.18527236220737608 | 0.18527236220737608 | 0.0 | 0.5183603044819516 | 0.5183603044819516 | 0.0 |

## 8. Evaluation protocol

Dataset: healthcare_vn_pii.csv.
PII ground truth: Column-level labels supplied from the known test-dataset schema; not manually annotated entity spans.
Privacy–Utility: Same stratified train/test split before and after anonymization; identifier columns excluded from model features.

Interpretation: Baseline predictive scores are close to chance for this multi-class target. Unchanged before/after scores show no measured utility loss in this run, but provide weak evidence about utility preservation on more predictive datasets.
