import io

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api_risk import router

app = FastAPI()
app.include_router(router)
client = TestClient(app)


def _csv(n=400):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "age": rng.integers(20, 70, n),
        "gender": rng.choice(["M", "F"], n),
        "blood": rng.choice(list("ABCD"), n),
        "phone": ["09" + "".join(rng.choice(list("0123456789"), 8)) for _ in range(n)],
        "cond": rng.choice(["x", "y", "z"], n),
    })
    return df.to_csv(index=False).encode("utf-8")


def _post(content, name="data.csv", **form):
    data = {"qi": "age,gender,blood", "sa": "cond", "age_band": "5", "no_ner": "true", **form}
    return client.post("/api/risk", files={"file": (name, io.BytesIO(content), "text/csv")}, data=data)


def test_risk_endpoint_ok():
    r = _post(_csv())
    assert r.status_code == 200
    body = r.json()
    assert body["rows"] == 400
    assert body["after"]["avg_risk"] <= body["before"]["avg_risk"]
    assert any(c["type"] == "PHONE" for c in body["pii_columns"])
    assert body["after"]["pii_unmasked"] == 0


def test_missing_column_is_422():
    r = _post(_csv(), qi="age,khong_co")
    assert r.status_code == 422 and "khong_co" in r.json()["detail"]["missing"]


def test_bad_extension_is_400():
    assert _post(b"x", name="data.txt").status_code == 400