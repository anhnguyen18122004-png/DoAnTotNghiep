# Data Platform đánh giá rủi ro quyền riêng tư (Medallion)

Pipeline Bronze – Silver – Gold: nạp dữ liệu, làm sạch và chuẩn hóa, phát hiện PII, ẩn danh hóa, đánh giá rủi ro.

Backend dùng chung cho nguồn file và SQL: `Bronze → Silver → Detection/Anonymization → Gold → Privacy Assessment → ML utility (tùy chọn)`.

## Cài đặt

    py -3.12 -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m spacy download xx_ent_wiki_sm

## Các module (gọi từ API hoặc dòng lệnh)

- ingestion.py: ingest_file(path), ingest_sql(url, table hoặc query)
- cleaning.py: `clean_and_standardize(df)` chuẩn hóa tên cột, null, khoảng trắng, email, SĐT, CCCD/CMND, ngày và số; báo số dòng rỗng/trùng, null, giá trị không hợp lệ và thống kê từng cột. Silver được lưu thành `data.parquet`, `report.json` và `schema.json` theo batch.
- detection.py: `detect(df, ner)` dùng Regex cho email, SĐT, CCCD/CMND; gợi ý tên cột và hình dạng dữ liệu để tìm tên/địa chỉ; tùy chọn dùng Presidio + spaCy cho thực thể PERSON/LOCATION.
- anonymization.py: `anonymize(df, findings, key, policy, seed)` hỗ trợ masking, HMAC tokenization, generalization theo khoảng/ngày/địa chỉ và Laplace noise cho số liệu.
- gold.py: assess(df, qi, sa, findings, cleaning, masked) trả về hồ sơ dữ liệu, k-anonymity, l-diversity
- risk.py: prepare(path, age_band, no_ner, seed), score_records(df, qi, sa), dataset_risk(scored, n_pii_unmasked), validate(...)

Ví dụ gọi từ API:

    from risk import prepare, score_records, dataset_risk
    silver, anon, findings, masked = prepare(duong_dan_tep, age_band=5)
    scored = score_records(anon, qi, sa)
    ket_qua = dataset_risk(scored, len({f["column"] for f in findings} - masked))

Dữ liệu trung gian ghi vào thư mục data (bronze, silver, gold), tự tạo khi chạy.

### Quét và xử lý SQL

SQLAlchemy URL được dùng để kết nối; tài khoản DB nên chỉ có quyền đọc. Có thể liệt kê schema và khoanh vùng cột dựa trên tên cột mà không đọc dữ liệu:

    python run_pipeline.py --sql "sqlite:///example.db" --scan-schema
    python run_pipeline.py --sql "sqlite:///example.db" --scan-schema --schema main

Chạy một bảng hoặc một câu `SELECT` qua toàn pipeline (chỉ truyền một trong hai):

    python run_pipeline.py --sql "sqlite:///example.db" --table patients --utility-target outcome
    python run_pipeline.py --sql "sqlite:///example.db" --query "SELECT * FROM patients" --no-ner

API backend có `POST /api/sql/scan` (form fields `db_url`, `schema`) và `POST /api/sql/process` (`db_url`, cùng `table` hoặc `query`, tùy chọn quasi-identifiers, sensitive attributes, NER và ML target). Quét schema chỉ dùng metadata; pipeline SQL lưu batch vào Bronze, Silver, Gold và trả về cùng bộ báo cáo như pipeline file. SQL query chỉ chấp nhận một câu `SELECT`; dùng quyền DB chỉ đọc để giới hạn quyền của kết nối.

Thử nghiệm Differential Privacy cơ bản trên dữ liệu tổng hợp, so sánh sai số khi thay đổi epsilon:

    python dp_experiment.py --rows 500 --seed 42

Kết quả lưu ở `data/output/dp_experiment.json`. Đây là minh họa primitive Laplace, chưa phải bảo đảm DP cho toàn pipeline; khi phát hành nhiều cơ chế hoặc nhiều dòng trên mỗi cá nhân, cần cộng gộp ngân sách privacy loss, và bounds/epsilon cần được xác định trước khi phát hành dữ liệu thật.

## Dòng lệnh

    python gold.py --file <tệp>.csv --qi age gender blood_type --sa medical_condition --age-band 5
    python risk.py --file <tệp>.csv --qi age gender blood_type --sa medical_condition --age-band 5

Biến môi trường PII_TOKEN_KEY đặt khóa cho tokenization.

## Kiểm thử

    pytest -q


## Thực nghiệm và biểu đồ

Chạy toàn bộ luồng thực nghiệm trên một bộ dữ liệu và xuất bảng kết quả:

    python run_all.py --file <tệp>.csv --qi age gender --sa <cột nhạy cảm> --numeric age billing_amount

Kết quả: data/gold/<tên tệp>/summary/summary.md (6 bảng Markdown) và summary.json.

Vẽ 6 biểu đồ từ kết quả trên:

    python make_charts.py --name <tên tệp>

Ảnh nằm trong data/gold/<tên tệp>/summary/charts/.

## Đánh giá rủi ro qua API

POST /api/risk nhận tệp CSV hoặc Excel kèm các trường qi (cột định danh gián tiếp, cách nhau bằng dấu phẩy), sa (cột nhạy cảm), age_band, no_ner; trả về mức rủi ro, k-anonymity và kết quả tấn công mô phỏng trước và sau ẩn danh.

## Kiểm thử

    pytest -q