from make_charts import make_all


def _res():
    def row(cfg, risk, uniq, age_mae, bill_mae):
        return {"config": cfg, "privacy": {"avg_risk": risk, "pct_unique": uniq, "pct_k_ge_5": 0.5, "level": "Cao"},
                "columns": {"age": {"ks": 0.0, "record_mae_norm": age_mae}, "billing": {"ks": 0.1, "record_mae_norm": bill_mae}},
                "group_mean_err": {}}

    ml = {m: {"macro_f1_mean": 0.5, "macro_f1_std": 0.05, "auc_mean": 0.6, "auc_std": 0.02} for m in ("lr", "rf")}
    dist = {"Thấp": 0.2, "Trung bình": 0.3, "Cao": 0.5}
    return {
        "config": {"models": ["lr", "rf"], "risk_age_band": 5},
        "anonymization": [row("original", 0.3, 0.04, 0.0, 0.0), row("age_band_5", 0.07, 0.001, 0.02, 0.0),
                          row("dp_10.0", 0.3, 0.04, 0.0, 0.09), row("dp_1.0", 0.3, 0.04, 0.0, 0.37)],
        "risk": {t: {"dataset": {"distribution": dist, "level": "Cao", "avg_risk": 0.3}} for t in ("before", "after")},
        "ml": {"before": ml, "after": ml},
        "detection": {"NER=tắt": {"f1": 1.0, "fp": 0, "fn": 0}},
        "times": {"ml": 3.2, "risk": 0.4},
    }


def test_make_all_writes_charts(tmp_path):
    paths = make_all(_res(), tmp_path)
    assert len(paths) == 6
    assert all(p.exists() and p.stat().st_size > 5000 for p in paths)


def test_make_all_without_detection(tmp_path):
    res = _res()
    del res["detection"]
    assert len(make_all(res, tmp_path)) == 5