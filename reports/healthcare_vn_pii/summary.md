# Kết quả thực nghiệm

## 1. Tổng quan pipeline

| Chỉ tiêu | Giá trị |
|---|---|
| Dòng nạp vào (Bronze) | 55500 |
| Dòng sau Silver | 55500 |
| Dòng trùng bị loại | 0 |
| Cột PII phát hiện | name (PERSON, column_name), patient_id (PERSON, column_name), age (AGE, column_name), phone (PHONE, regex), email (EMAIL, regex), cccd (CCCD, regex), address (ADDRESS, column_name), doctor (PERSON, column_name) |


## 2. Phát hiện PII

| Cấu hình | Precision | Recall | F1 | Phát hiện thừa | Bỏ sót | Rò rỉ tối đa |
|---|---|---|---|---|---|---|
| NER=tắt, ẩn tên cột=không | 0.75 | 0.8571 | 0.8 | 2 | 1 | 0% |
| NER=tắt, ẩn tên cột=có | 0.875 | 1.0 | 0.9333 | 1 | 0 | 0% |
| NER=bật, ẩn tên cột=không | 0.75 | 0.8571 | 0.8 | 2 | 1 | 0% |
| NER=bật, ẩn tên cột=có | 0.7778 | 1.0 | 0.875 | 2 | 0 | 0% |

## 3. Cấu hình ẩn danh: quyền riêng tư và tiện ích

| Cấu hình | Rủi ro TB | Bản ghi duy nhất | k ≥ 5 | KS age | KS billing_amount | Sai số bản ghi age | Sai số bản ghi billing_amount |
|---|---|---|---|---|---|---|---|
| original | 0.0215 | 0.08% | 99.64% | 0.0 | 0.0 | 0.0 | 0.0 |
| default | 0.0215 | 0.08% | 99.64% | 0.0 | 0.0 | 0.0 | 0.0 |
| age_band_5 | 0.0046 | 0.01% | 99.94% | 0.0461 | 0.0 | 0.0172 | 0.0 |
| age_band_10 | 0.0023 | 0.00% | 100.00% | 0.0745 | 0.0 | 0.033 | 0.0 |
| age_band_20 | 0.0014 | 0.00% | 100.00% | 0.1473 | 0.0 | 0.0701 | 0.0 |
| bins | 0.0215 | 0.08% | 99.64% | 0.0 | 0.0526 | 0.0 | 0.0228 |
| dp_100.0 | 0.0215 | 0.08% | 99.64% | 0.0 | 0.0025 | 0.0 | 0.01 |
| dp_10.0 | 0.0215 | 0.08% | 99.64% | 0.0 | 0.0498 | 0.0 | 0.0933 |
| dp_1.0 | 0.0215 | 0.08% | 99.64% | 0.0 | 0.3235 | 0.0 | 0.3745 |

## 4. Đánh giá rủi ro (gộp tuổi 5 năm khi sau ẩn danh)

| Chỉ tiêu | Trước | Sau |
|---|---|---|
| Mức bộ dữ liệu | Cao | Thấp |
| Rủi ro trung bình | 0.0215 | 0.0046 |
| Bản ghi duy nhất | 0.08% | 0.01% |
| Bản ghi mức Thấp / Trung bình / Cao | 99.60% / 0.04% / 0.36% | 99.94% / 0.00% / 0.06% |
| Tấn công mô phỏng tăng dần theo nhãn | True | True |
| Nhãn giữ nguyên khi đổi ngưỡng | {'k4-8': 0.9994, 'k6-12': 0.9997} | {'k4-8': 0.9999, 'k6-12': 1.0} |

## 5. Học máy dự đoán nhãn rủi ro (chia theo nhóm, 3 lần chia)

| Mô hình | macro-F1 trước | AUC trước | macro-F1 sau | AUC sau |
|---|---|---|---|---|
| lr | 0.635 ± 0.021 | 0.996 ± 0.003 | 1.000 ± 0.000 | - |
| rf | 0.754 ± 0.174 | 0.929 ± 0.013 | 1.000 ± 0.000 | - |
| baseline | 0.222 ± 0.157 | 0.500 ± 0.000 | 0.333 ± 0.235 | - |

## 6. Thời gian chạy (giây)

| Bước | Giây |
|---|---|
| bronze_silver | 2.0 |
| detection | 0.1 |
| detection_eval | 2.2 |
| anonymization_utility | 5.9 |
| risk | 0.5 |
| privacy_utility | 9.1 |
| ml | 11.6 |

## 7. Privacy–Utility (target: medical_condition)

Same stratified split: train=16000, test=4000; sampled rows=20000; seed=42. Identifier columns are excluded from model features.

| Model | F1 before | F1 after | ΔF1 | ROC-AUC before | ROC-AUC after | ΔROC-AUC |
|---|---|---|---|---|---|---|
| LogisticRegression | 0.15997110348298738 | 0.15997110348298738 | 0.0 | 0.500515630223074 | 0.500515630223074 | 0.0 |
| RandomForest | 0.18077023798343872 | 0.18077023798343872 | 0.0 | 0.5140180645027939 | 0.5140180645027939 | 0.0 |
| XGBoost | 0.17435989696358414 | 0.17435989696358414 | 0.0 | 0.5133554429468455 | 0.5133554429468455 | 0.0 |
| LightGBM | 0.1794302424404793 | 0.1794302424404793 | 0.0 | 0.5163864762579495 | 0.5163864762579495 | 0.0 |

Interpretation: Baseline predictive scores are close to chance for this six-class target. Unchanged before/after scores show no measured utility loss in this run, but provide weak evidence about utility preservation on more predictive datasets.

## 8. Evaluation protocol

Dataset: healthcare_vn_pii.csv.
PII ground truth: Column-level labels supplied from the known test-dataset schema; not manually annotated entity spans.
Privacy–Utility: Same stratified train/test split before and after anonymization; identifier columns excluded from model features.

## 9. Per-column PII leakage after anonymization

| Detection configuration | Column:type | Residual leakage rate |
|---|---|---|
| NER=tắt, ẩn tên cột=không | address:ADDRESS | 0.0 |
| NER=tắt, ẩn tên cột=không | cccd:CCCD | 0.0 |
| NER=tắt, ẩn tên cột=không | doctor:PERSON | 0.0 |
| NER=tắt, ẩn tên cột=không | email:EMAIL | 0.0 |
| NER=tắt, ẩn tên cột=không | name:PERSON | 0.0 |
| NER=tắt, ẩn tên cột=không | patient_id:ID | 0.0 |
| NER=tắt, ẩn tên cột=không | phone:PHONE | 0.0 |
| NER=tắt, ẩn tên cột=có | c1:PERSON | 0.0 |
| NER=tắt, ẩn tên cột=có | c12:PERSON | 0.0 |
| NER=tắt, ẩn tên cột=có | c2:ID | 0.0 |
| NER=tắt, ẩn tên cột=có | c5:PHONE | 0.0 |
| NER=tắt, ẩn tên cột=có | c6:EMAIL | 0.0 |
| NER=tắt, ẩn tên cột=có | c7:CCCD | 0.0 |
| NER=tắt, ẩn tên cột=có | c8:ADDRESS | 0.0 |
| NER=bật, ẩn tên cột=không | address:ADDRESS | 0.0 |
| NER=bật, ẩn tên cột=không | cccd:CCCD | 0.0 |
| NER=bật, ẩn tên cột=không | doctor:PERSON | 0.0 |
| NER=bật, ẩn tên cột=không | email:EMAIL | 0.0 |
| NER=bật, ẩn tên cột=không | name:PERSON | 0.0 |
| NER=bật, ẩn tên cột=không | patient_id:ID | 0.0 |
| NER=bật, ẩn tên cột=không | phone:PHONE | 0.0 |
| NER=bật, ẩn tên cột=có | c1:PERSON | 0.0 |
| NER=bật, ẩn tên cột=có | c12:PERSON | 0.0 |
| NER=bật, ẩn tên cột=có | c2:ID | 0.0 |
| NER=bật, ẩn tên cột=có | c5:PHONE | 0.0 |
| NER=bật, ẩn tên cột=có | c6:EMAIL | 0.0 |
| NER=bật, ẩn tên cột=có | c7:CCCD | 0.0 |
| NER=bật, ẩn tên cột=có | c8:ADDRESS | 0.0 |
