import argparse
import json
import time
from pathlib import Path

import numpy as np

from cleaning import clean_and_standardize, save_silver
from detection import detect, load_ner
from detection_eval import run as detection_run
from gold import GOLD, assess
from ingestion import ingest_file
from risk import LEVELS, dataset_risk, score_records, validate
from risk_classifier import run_experiment
from utility import apply_config
from utility_stats import run as stats_run
from ml_experiment import run_privacy_utility_experiment


def detection_section(silver, truth, ner, seed):
    out = {}
    for ner_on in ([False, True] if ner is not None else [False]):
        for blind in (False, True):
            r = detection_run(silver, truth, ner if ner_on else None, blind, seed)
            m = r["micro"]
            out[f"NER={'bật' if ner_on else 'tắt'}, ẩn tên cột={'có' if blind else 'không'}"] = {
                "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                "fp": len(r["false_positives"]), "fn": len(r["false_negatives"]),
                "max_leak": max(r["leakage"].values(), default=0.0),
                "leakage_by_column": r["leakage"],
            }
    return out


def aggregate(runs, models):
    out = {}
    for m in models:
        vals = [next(x for x in r["results"] if x["model"] == m) for r in runs]
        valid_f1 = [v["macro_f1"] for v in vals if v.get("macro_f1") is not None]
        auc = [v["roc_auc"] for v in vals if v["roc_auc"] is not None]
        out[m] = {
            "macro_f1_mean": round(float(np.mean(valid_f1)), 4) if valid_f1 else None,
            "macro_f1_std": round(float(np.std(valid_f1)), 4) if valid_f1 else None,
            "auc_mean": round(float(np.mean(auc)), 4) if auc else None,
            "auc_std": round(float(np.std(auc)), 4) if auc else None,
            "runs_succeeded": len(valid_f1), "runs_failed": len(vals) - len(valid_f1),
            "errors": [v["error"] for v in vals if v.get("error")],
        }
    return out


def run_all(silver, cleaning, findings, qi, sa, numeric, groups=(), truth=None, ner=None, risk_band=5,
            age_bands=(5, 10, 20), epsilons=(100.0, 10.0, 1.0), bins=None, dp_cols=(),
            models=("lr", "rf", "xgb", "lgbm", "baseline"), seeds=(0, 1, 2), utility_target=None):
    seed = seeds[0]
    times, res = {}, {}
    pii = {f["column"] for f in findings}

    if truth:
        t0 = time.perf_counter()
        res["detection"] = detection_section(silver, truth, ner, seed)
        times["detection_eval"] = round(time.perf_counter() - t0, 1)

    t0 = time.perf_counter()
    res["anonymization"] = stats_run(silver, findings, numeric, list(groups), qi, sa, age_bands, epsilons, bins, dp_cols, seed)["rows"]
    times["anonymization_utility"] = round(time.perf_counter() - t0, 1)

    t0 = time.perf_counter()
    after, masked = apply_config(silver, findings, {"AGE": ("generalize_numeric", {"width": risk_band})}, {}, seed)
    scored, res["risk"] = {}, {}
    for tag, df, unmasked, mk in (("before", silver, len(pii), set()), ("after", after, len(pii - masked), masked)):
        scored[tag] = score_records(df, qi, sa)
        res["risk"][tag] = {
            "assessment": assess(df, qi, sa, findings, cleaning, mk),
            "dataset": dataset_risk(scored[tag], unmasked),
            "validation": validate(df, qi, sa, scored[tag], seed),
        }
        res["risk"][tag]["dataset"]["record_counts"] = {
            level: int((scored[tag]["level"] == index).sum())
            for index, level in enumerate(LEVELS)
        }
        res["risk"][tag]["dataset"]["record_count"] = int(len(scored[tag]))
    times["risk"] = round(time.perf_counter() - t0, 1)

    if utility_target:
        t0 = time.perf_counter()
        res["privacy_utility"] = run_privacy_utility_experiment(
            silver, after, utility_target, seed=seed, max_rows=20000,
            excluded_columns={f["column"] for f in findings},
        )
        times["privacy_utility"] = round(time.perf_counter() - t0, 1)

    t0 = time.perf_counter()
    res["ml"] = {}
    for tag, sc in scored.items():
        runs = [run_experiment(sc, qi, sa, seed=s, split="group", models=list(models)) for s in seeds]
        res["ml"][tag] = aggregate(runs, list(models))
        res["ml"][tag]["_distribution"] = runs[0]["test_distribution"]
    times["ml"] = round(time.perf_counter() - t0, 1)

    res["config"] = {"qi": list(qi), "sa": list(sa), "risk_age_band": risk_band, "seeds": list(seeds), "models": list(models)}
    res["times"] = times
    return res


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def to_markdown(res, overview):
    parts = ["# Kết quả thực nghiệm\n", "## 1. Tổng quan pipeline\n", _table(["Chỉ tiêu", "Giá trị"], overview), ""]
    if "detection" in res:
        parts += ["\n## 2. Phát hiện PII\n", _table(
            ["Cấu hình", "Precision", "Recall", "F1", "Phát hiện thừa", "Bỏ sót", "Rò rỉ tối đa"],
            [[k, v["precision"], v["recall"], v["f1"], v["fp"], v["fn"], f"{v['max_leak']:.0%}"] for k, v in res["detection"].items()])]
    num_cols = list(res["anonymization"][0]["columns"])
    parts += ["\n## 3. Cấu hình ẩn danh: quyền riêng tư và tiện ích\n", _table(
        ["Cấu hình", "Rủi ro TB", "Bản ghi duy nhất", "k ≥ 5"] + [f"KS {c}" for c in num_cols] + [f"Sai số bản ghi {c}" for c in num_cols],
        [[r["config"], r["privacy"]["avg_risk"], f"{r['privacy']['pct_unique']:.2%}", f"{r['privacy']['pct_k_ge_5']:.2%}"]
         + [r["columns"][c]["ks"] for c in num_cols] + [r["columns"][c]["record_mae_norm"] for c in num_cols]
         for r in res["anonymization"]])]
    rk = res["risk"]
    risk_rows = [
        ["Mức bộ dữ liệu", rk["before"]["dataset"]["level"], rk["after"]["dataset"]["level"]],
        ["k-anonymity tối thiểu", rk["before"]["assessment"]["k_anonymity"]["k_min"],
         rk["after"]["assessment"]["k_anonymity"]["k_min"]],
        ["Bản ghi thuộc lớp k ≥ 5",
         f"{rk['before']['assessment']['k_anonymity']['pct_k_ge_5']:.2%}",
         f"{rk['after']['assessment']['k_anonymity']['pct_k_ge_5']:.2%}"],
        ["Rủi ro trung bình", rk["before"]["dataset"]["avg_risk"], rk["after"]["dataset"]["avg_risk"]],
        ["Bản ghi duy nhất theo QI",
         f"{rk['before']['assessment']['k_anonymity']['pct_unique']:.2%}",
         f"{rk['after']['assessment']['k_anonymity']['pct_unique']:.2%}"],
        ["Bản ghi mức Thấp / Trung bình / Cao",
         " / ".join(f"{v:.2%}" for v in rk["before"]["dataset"]["distribution"].values()),
         " / ".join(f"{v:.2%}" for v in rk["after"]["dataset"]["distribution"].values())],
    ]
    before_l = {item["sa"]: item for item in rk["before"]["assessment"]["l_diversity"]}
    after_l = {item["sa"]: item for item in rk["after"]["assessment"]["l_diversity"]}
    for sa_col in before_l:
        if sa_col not in after_l:
            continue
        risk_rows.extend([
            [f"l-diversity tối thiểu ({sa_col})", before_l[sa_col]["l_min"], after_l[sa_col]["l_min"]],
            [f"l-diversity trung bình ({sa_col})", before_l[sa_col]["mean_l"], after_l[sa_col]["mean_l"]],
            [f"Lớp đồng nhất về SA ({sa_col})",
             f"{before_l[sa_col]['pct_homogeneous']:.2%}", f"{after_l[sa_col]['pct_homogeneous']:.2%}"],
        ])
    risk_rows.extend([
        ["Tấn công mô phỏng tăng dần theo nhãn", rk["before"]["validation"]["monotonic"], rk["after"]["validation"]["monotonic"]],
        ["Nhãn giữ nguyên khi đổi ngưỡng", rk["before"]["validation"]["stability"], rk["after"]["validation"]["stability"]],
    ])
    parts += [f"\n## 4. Đánh giá rủi ro (gộp tuổi {res['config']['risk_age_band']} năm khi sau ẩn danh)\n",
              _table(["Chỉ tiêu", "Trước", "Sau"], risk_rows)]
    ml = res["ml"]
    f = lambda d, k: "-" if d[k + "_mean"] is None else f"{d[k + '_mean']:.3f} ± {d[k + '_std']:.3f}"
    parts += [f"\n## 5. Học máy dự đoán nhãn rủi ro (chia theo nhóm, {len(res['config']['seeds'])} lần chia)\n", _table(
        ["Mô hình", "macro-F1 trước", "AUC trước", "macro-F1 sau", "AUC sau"],
        [[m, f(ml["before"][m], "macro_f1"), f(ml["before"][m], "auc"), f(ml["after"][m], "macro_f1"), f(ml["after"][m], "auc")]
         for m in res["config"]["models"]])]
    parts += ["\n## 6. Thời gian chạy (giây)\n", _table(["Bước", "Giây"], [[k, v] for k, v in res["times"].items()])]
    if "privacy_utility" in res:
        pu = res["privacy_utility"]
        rows = []
        for model, values in pu["models"].items():
            before, after = values.get("before", {}), values.get("after", {})
            delta = values.get("delta_after_minus_before", {})
            rows.append([
                model,
                before.get("error", before.get("f1_weighted", before.get("reason", "-"))),
                after.get("error", after.get("f1_weighted", after.get("reason", "-"))),
                delta.get("f1_weighted", "-"),
                before.get("error", before.get("roc_auc", "-")),
                after.get("error", after.get("roc_auc", "-")),
                delta.get("roc_auc", "-"),
            ])
        parts += [
            f"\n## 7. Privacy–Utility (target: {pu['target_column']})\n",
            f"Same stratified split: train={pu['train_rows']}, test={pu['test_rows']}; sampled rows={pu['rows_used']}; seed={pu['seed']}. Identifier columns are excluded from model features.",
            "",
            _table(["Model", "F1 before", "F1 after", "ΔF1", "ROC-AUC before", "ROC-AUC after", "ΔROC-AUC"], rows),
        ]
    protocol = res.get("evaluation_protocol")
    if protocol:
        parts += [
            "\n## 8. Evaluation protocol\n",
            f"Dataset: {protocol['dataset']}.",
            f"PII ground truth: {protocol['detection_ground_truth']}",
            f"Privacy–Utility: {protocol['privacy_utility']}",
        ]
    if "detection" in res:
        leak_rows = [[config, column, rate]
                     for config, values in res["detection"].items()
                     for column, rate in values.get("leakage_by_column", {}).items()]
        if leak_rows:
            parts += [
                "\n## 9. Per-column PII leakage after anonymization\n",
                _table(["Detection configuration", "Column:type", "Residual leakage rate"], leak_rows),
            ]
    if "privacy_utility" in res:
        pu = res["privacy_utility"]
        aucs = [v.get("before", {}).get("roc_auc") for v in pu["models"].values()
                if isinstance(v.get("before", {}).get("roc_auc"), (int, float))]
        if len(pu.get("target_classes", [])) > 2 and aucs and max(aucs) < 0.55:
            parts += [
                "\nInterpretation: Baseline predictive scores are close to chance for this multi-class target. Unchanged before/after scores show no measured utility loss in this run, but provide weak evidence about utility preservation on more predictive datasets."
            ]
    return "\n".join(parts) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--qi", nargs="+", required=True)
    ap.add_argument("--sa", nargs="+", required=True)
    ap.add_argument("--numeric", nargs="+", required=True)
    ap.add_argument("--groups", nargs="*", default=[], help="gia_tri:nhom")
    ap.add_argument("--truth", nargs="*", default=[], help="cot:LOAI")
    ap.add_argument("--risk-age-band", type=int, default=5)
    ap.add_argument("--age-bands", nargs="*", type=int, default=[5, 10, 20])
    ap.add_argument("--epsilons", nargs="*", type=float, default=[100.0, 10.0, 1.0])
    ap.add_argument("--bins", nargs="*", default=[])
    ap.add_argument("--dp-cols", nargs="*", default=[])
    ap.add_argument("--models", nargs="+", default=["lr", "rf", "xgb", "lgbm", "baseline"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--utility-target", help="Categorical target column for predictive privacy–utility evaluation")
    ap.add_argument("--output-dir", help="Directory for summary.md and summary.json")
    ap.add_argument("--no-ner", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    raw, batch_dir = ingest_file(args.file)
    silver, cleaning = clean_and_standardize(raw)
    save_silver(silver, cleaning, batch_dir)
    t_bs = round(time.perf_counter() - t0, 1)

    ner = None if args.no_ner else load_ner()
    t0 = time.perf_counter()
    findings = detect(silver, ner)
    t_det = round(time.perf_counter() - t0, 1)

    groups = [tuple(g.split(":")) for g in args.groups]
    truth = [tuple(x.split(":", 1)) for x in args.truth]
    needed = args.qi + args.sa + args.numeric + [x for g in groups for x in g] + [c for c, _ in truth]
    missing = [c for c in needed if c not in silver.columns]
    if missing:
        raise SystemExit(f"Không có cột: {missing}. Cột hiện có: {list(silver.columns)}")

    bins = {b.split(":")[0]: int(b.split(":")[1]) for b in args.bins}
    res = run_all(silver, cleaning, findings, args.qi, args.sa, args.numeric, groups, truth, ner, args.risk_age_band,
                  args.age_bands, args.epsilons, bins, args.dp_cols, tuple(args.models), tuple(args.seeds), args.utility_target)
    res["evaluation_protocol"] = {
        "detection_ground_truth": "Column-level labels supplied from the known test-dataset schema; not manually annotated entity spans.",
        "privacy_utility": "Same stratified train/test split before and after anonymization; identifier columns excluded from model features.",
        "dataset": Path(args.file).name,
    }
    res["times"] = {"bronze_silver": t_bs, "detection": t_det, **res["times"]}

    overview = [
        ["Dòng nạp vào (Bronze)", cleaning["rows_in"]],
        ["Dòng sau Silver", cleaning["rows_out"]],
        ["Dòng trùng bị loại", cleaning["duplicates_removed"]],
        ["Cột PII phát hiện", ", ".join(f"{f['column']} ({f['type']}, {f['method']})" for f in findings)],
    ]
    out = Path(args.output_dir) if args.output_dir else GOLD / Path(args.file).stem / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    md = to_markdown(res, overview)
    (out / "summary.md").write_text(md, encoding="utf-8")
    try:
        print(md)
    except UnicodeEncodeError:
        print("[run_all] Summary contains non-ASCII text; saved as UTF-8.")
    print(f"[run_all] -> {out}")


if __name__ == "__main__":
    main()
