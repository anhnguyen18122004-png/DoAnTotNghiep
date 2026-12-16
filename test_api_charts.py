import base64
import hashlib
import io

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import api
import cleaning
import config
import evaluation
import ingestion


def test_each_upload_gets_its_own_calculation_and_charts(tmp_path, monkeypatch):
    bronze, silver, gold, output = (tmp_path / name for name in ("bronze", "silver", "gold", "output"))
    for path in (bronze, silver, gold, output):
        path.mkdir()
    monkeypatch.setattr(ingestion, "BRONZE", bronze)
    monkeypatch.setattr(cleaning, "SILVER", silver)
    monkeypatch.setattr(evaluation, "GOLD", gold)
    monkeypatch.setattr(api, "SILVER", silver)
    monkeypatch.setattr(api, "GOLD", gold)
    monkeypatch.setattr(api, "OUTPUT", output)
    monkeypatch.setattr(config, "BRONZE", bronze)
    monkeypatch.setattr(config, "SILVER", silver)
    monkeypatch.setattr(config, "GOLD", gold)
    monkeypatch.setattr(config, "OUTPUT", output)

    rng = np.random.default_rng(7)
    n = 180
    frames = [
        pd.DataFrame({
            "age": np.tile(np.arange(20, 80), 3),
            "gender": np.tile(["F", "M"], 90),
            "condition": rng.choice(["A", "B", "C"], n),
            "phone": [f"091234{value:04d}" for value in range(n)],
            "amount": np.arange(n),
        }),
        pd.DataFrame({
            "age": np.repeat([25, 35, 45], 60),
            "gender": np.repeat(["F", "M"], 90),
            "condition": rng.choice(["A", "B", "C"], n),
            "phone": [f"098765{value:04d}" for value in range(n)],
            "amount": np.arange(n) * 8,
        }),
    ]

    batches, risks, chart_hashes = [], [], []
    with TestClient(api.app) as client:
        for index, frame in enumerate(frames):
            response = client.post(
                "/api/process",
                files={"file": (f"dataset_{index}.csv", io.BytesIO(frame.to_csv(index=False).encode()), "text/csv")},
                data={
                    "use_ner": "false",
                    "quasi_identifiers": '["age","gender"]',
                    "sensitive_attributes": '["condition"]',
                },
            )
            assert response.status_code == 200, response.text
            result = response.json()
            batches.append(result["batch_id"])
            risks.append(result["evaluation"]["privacy_before"]["k_anonymity"])
            summary_url = result["downloads"]["Báo cáo đầy đủ Markdown"]
            summary_response = client.get(summary_url)
            assert summary_response.status_code == 200
            assert "Báo cáo xử lý dữ liệu tải lên" in summary_response.text
            assert result["batch_id"] in summary_response.text
            assert f"dataset_{index}.csv" in summary_response.text

            chart_response = client.post(
                "/api/charts",
                data={"batch_id": result["batch_id"], "selected": [
                    "risk_distribution", "privacy_utility", "privacy_utility_generalization",
                ]},
            )
            assert chart_response.status_code == 200, chart_response.text
            charts = chart_response.json()["charts"]
            assert len(charts) == 3
            image_bytes = [base64.b64decode(chart["data_url"].split(",", 1)[1]) for chart in charts]
            assert all(image.startswith(b"\x89PNG") for image in image_bytes)
            assert all("url" not in chart for chart in charts)
            assert any(chart["filename"] == "privacy_utility_generalization.png" for chart in charts)
            chart_hashes.append([hashlib.sha256(image).hexdigest() for image in image_bytes])

    assert batches[0] != batches[1]
    assert risks[0] != risks[1]
    assert chart_hashes[0] != chart_hashes[1]
