import numpy as np
import pandas as pd

from run_all import aggregate, run_all, to_markdown


def _df(n=800):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "age": rng.integers(20, 70, n),
        "gender": rng.choice(["M", "F"], n),
        "blood": rng.choice(list("ABCD"), n),
        "billing": rng.uniform(1000, 9000, n).round(2),
        "cond": rng.choice(["x", "y", "z"], n),
    })


def test_aggregate_mean_and_std():
    runs = [{"results": [{"model": "lr", "macro_f1": 0.4, "roc_auc": 0.6}]},
            {"results": [{"model": "lr", "macro_f1": 0.6, "roc_auc": None}]}]
    a = aggregate(runs, ["lr"])
    assert a["lr"]["macro_f1_mean"] == 0.5 and a["lr"]["macro_f1_std"] == 0.1
    assert a["lr"]["auc_mean"] == 0.6


def test_run_all_end_to_end_small():
    res = run_all(_df(), {"rows_in": 800, "duplicates_removed": 0}, [], ["age", "gender", "blood"], ["cond"],
                  ["age", "billing"], groups=[("billing", "cond")], models=("lr", "baseline"), seeds=(0, 1),
                  age_bands=(5,), epsilons=(10.0,), dp_cols=["billing"])
    assert set(res) >= {"anonymization", "risk", "ml", "times", "config"}
    assert res["risk"]["after"]["dataset"]["avg_risk"] <= res["risk"]["before"]["dataset"]["avg_risk"]
    md = to_markdown(res, [["x", 1]])
    assert "Học máy" in md and "| lr |" in md