"""Selectable figures for the thesis report, based on run_all summaries."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from risk_chart import plot_rare_risk_counts, plot_risk_distribution


FIGURES = {
    "detection": "PII detection performance (Precision / Recall / F1)",
    "privacy_utility": "Privacy and utility after anonymization",
    "privacy_utility_generalization": "Privacy–utility across generalization levels",
    "privacy_utility_generalization_before": "Privacy–utility before and after age anonymization",
    "privacy_utility_admission_date": "Privacy–utility before and after admission-date generalization",
    "risk_distribution": "Risk distribution before and after anonymization (with rare-class zoom)",
    "risk_distribution_detail": "Medium and high risk records (count zoom)",
    "ml_utility": "ML utility before and after anonymization",
    "confusion": "Confusion matrix",
}

COLORS = {"before": "#C0504D", "after": "#4F81BD"}


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def _detection(report, out):
    data = report.get("detection")
    if not data:
        raise ValueError("Chưa có detection metrics. Chạy run_all.py với --truth cot:LOAI để tạo biểu đồ này.")
    names = list(data)
    fig, ax = plt.subplots(figsize=(10, max(3.8, len(names) * 0.7)))
    y = np.arange(len(names))
    h = 0.23
    for off, metric, color in ((-h, "precision", "#4F81BD"), (0, "recall", "#70AD47"), (h, "f1", "#ED7D31")):
        vals = [data[name][metric] for name in names]
        ax.barh(y + off, vals, h, color=color, label=metric.capitalize())
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Score")
    ax.set_title("PII detection performance")
    ax.invert_yaxis()
    ax.legend(ncol=3, loc="lower right")
    for i, name in enumerate(names):
        row = data[name]
        ax.text(1.01, i, f"FP={row['fp']}  FN={row['fn']}", va="center", fontsize=8)
    return _save(fig, out, "detection_performance.png")


def _privacy_utility(report, out):
    upload = report.get("upload_privacy_utility")
    if upload:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for tag, label, color in (("before", "Before anonymization", COLORS["before"]),
                                  ("after", "After anonymization", COLORS["after"])):
            row = upload[tag]
            x = row["risk_score"]
            y = row["utility_distortion_pct"]
            ax.scatter(x, y, s=90, color=color, label=label)
            ax.annotate(label, (x, y), xytext=(7, 6), textcoords="offset points", fontsize=9)
        ax.set_xlabel("Dataset privacy risk score (0–100; lower is better)")
        ax.set_ylabel("Mean numeric utility distortion (%)")
        ax.set_title("Privacy–utility for the uploaded file")
        ax.legend()
        return _save(fig, out, "privacy_utility.png")
    rows = report.get("anonymization", [])
    age_rows = [r for r in rows if r["config"] == "original" or r["config"].startswith("age_band_")]
    dp_rows = [r for r in rows if r["config"].startswith("dp_")]
    if not age_rows and not dp_rows:
        raise ValueError("Báo cáo không có dữ liệu privacy–utility.")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    col = next((c for c in age_rows[0]["columns"] if c == "age"), None) if age_rows else None
    if age_rows and col:
        for row in age_rows:
            x = row["privacy"]["avg_risk"]
            y = row["columns"][col]["record_mae_norm"] * 100
            axes[0].scatter(x, y, s=55, color=COLORS["before"] if row["config"] == "original" else COLORS["after"])
            label = "Original" if row["config"] == "original" else row["config"].replace("age_band_", "") + " year"
            axes[0].annotate(label, (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8)
        axes[0].set_xlabel("Average re-identification risk (lower is better)")
        axes[0].set_ylabel("Normalized age error (%)")
        axes[0].set_title("Age generalization")
    else:
        axes[0].text(.5, .5, "Age generalization data unavailable", ha="center", va="center")
        axes[0].axis("off")
    if dp_rows:
        dp_rows.sort(key=lambda r: float(r["config"].split("_")[1]))
        dp_col = next(iter(dp_rows[0]["columns"]))
        eps = [float(r["config"].split("_")[1]) for r in dp_rows]
        axes[1].plot(eps, [r["columns"][dp_col]["record_mae_norm"] * 100 for r in dp_rows], "o-", label="Record error (%)")
        axes[1].plot(eps, [r["columns"][dp_col]["ks"] * 100 for r in dp_rows], "s--", label="KS distance × 100")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("Epsilon (smaller means stronger noise)")
        axes[1].set_title(f"Differential privacy on {dp_col}")
        axes[1].legend(fontsize=8)
    else:
        axes[1].text(.5, .5, "No DP configurations in this summary.\nPass --dp-cols when running run_all.py.",
                     ha="center", va="center")
        axes[1].axis("off")
    return _save(fig, out, "privacy_utility.png")


def _privacy_utility_generalization(report, out):
    experiment = report.get("generalization", {})
    rows = experiment.get("rows") or report.get("anonymization", [])
    rows = [r for r in rows if r.get("config") == "default" or r.get("config", "").startswith("age_band_")]
    if not rows:
        raise ValueError("Summary này không có mức generalization để vẽ privacy–utility.")
    columns = rows[0].get("columns", {})
    col = experiment.get("numeric_column") or next((name for name in columns if name.lower() in {"age", "age_years", "tuoi"}), None)
    col = col or next(iter(columns), None)
    if not col or any(col not in row.get("columns", {}) for row in rows):
        raise ValueError("Không có cột số được đo xuyên suốt các mức generalization.")

    rows.sort(key=lambda r: -1 if r["config"] == "default" else int(r["config"].rsplit("_", 1)[1]))
    x = [r["privacy"]["avg_risk"] for r in rows]
    y = [r["columns"][col]["record_mae_norm"] * 100 for r in rows]
    labels = ["Default (no age band)" if r["config"] == "default" else f"{r['config'].rsplit('_', 1)[1]}-year band" for r in rows]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(x, y, "o-", color="#4F81BD", linewidth=2, markersize=7)
    for label, xi, yi in zip(labels, x, y):
        ax.annotate(label, (xi, yi), xytext=(7, 7), textcoords="offset points", fontsize=9)
    if all(value > 0 for value in x):
        ax.set_xscale("log")
        ticks = sorted(set(x))
        ax.set_xticks(ticks, [f"{value:.3g}" for value in ticks])
    ax.set_xlabel("Average re-identification risk (lower is better)")
    ax.set_ylabel(f"Normalized {col} record error (%)")
    qi_columns = experiment.get("qi_columns", [])
    title = "Privacy-utility across age generalization levels"
    if qi_columns:
        title += "\nQI: " + ", ".join(qi_columns)
    ax.set_title(title)
    ax.grid(axis="both", alpha=0.2)
    return _save(fig, out, "privacy_utility_generalization.png")


def _privacy_utility_generalization_before(report, out):
    """Compare the original age values with the actual five-year anonymized values."""
    experiment = report.get("generalization_before", {})
    rows = experiment.get("rows") or report.get("anonymization", [])
    rows = [r for r in rows if r.get("config") in {"default", "age_band_5"}]
    if not rows:
        rows = [dict(row, config="default") if row.get("config") == "original" else row
                for row in report.get("anonymization", [])
                if row.get("config") in {"original", "age_band_5"}]
    if not rows:
        raise ValueError("Summary này không có dữ liệu generalization trước ẩn danh.")
    columns = rows[0].get("columns", {})
    col = experiment.get("numeric_column") or next((name for name in columns if name.lower() in {"age", "age_years", "tuoi"}), None)
    col = col or next(iter(columns), None)
    if not col or any(col not in row.get("columns", {}) for row in rows):
        raise ValueError("Không có cột số được đo xuyên suốt các mức generalization trước ẩn danh.")

    before_row = next((r for r in rows if r["config"] == "default"), None)
    after_row = next((r for r in rows if r["config"] == "age_band_5"), None)
    if before_row is None or after_row is None:
        raise ValueError("Cần có dữ liệu trước ẩn danh và sau khi gộp tuổi 5 năm để so sánh.")
    points = [
        (before_row, "Before anonymization", COLORS["before"]),
        (after_row, "After anonymization (5-year band)", COLORS["after"]),
    ]
    x = [row["privacy"]["avg_risk"] for row, _, _ in points]
    y = [row["columns"][col]["record_mae_norm"] * 100 for row, _, _ in points]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    same_result = np.isclose(x[0], x[1]) and np.isclose(y[0], y[1])
    if same_result:
        ax.scatter(x[0], y[0], s=115, color="#8064A2",
                   label="Before and after (overlap)", zorder=2)
        ax.annotate(f"Before = after\nRisk: {x[0]:.4g} | Error: {y[0]:.2f}%",
                    (x[0], y[0]), xytext=(10, 12), textcoords="offset points",
                    ha="left", va="bottom", fontsize=10)
    else:
        order = sorted(range(len(points)), key=lambda i: x[i])
        ax.plot([x[i] for i in order], [y[i] for i in order], color="#9AA6B2", linewidth=1.8,
                linestyle="--", zorder=1)
        offsets = [(-8, 12), (8, 12)]
        for index, (_, label, color) in enumerate(points):
            ax.scatter(x[index], y[index], s=95, color=color, label=label, zorder=2)
            ax.annotate(f"{label}\nRisk: {x[index]:.4g} | Error: {y[index]:.2f}%",
                        (x[index], y[index]), xytext=offsets[index], textcoords="offset points",
                        ha="right" if index == 0 else "left", va="bottom", fontsize=9)
    x_min, x_max = min(x), max(x)
    x_pad = max((x_max - x_min) * 0.35, x_max * 0.08, 1e-6)
    ax.set_xlim(max(0, x_min - x_pad), x_max + x_pad)
    y_max = max(y)
    if same_result:
        y_pad = max(y_max * 0.2, 0.02)
        ax.set_ylim(y_max - y_pad, y_max + y_pad)
    else:
        ax.set_ylim(min(0, min(y) - max(y_max * 0.15, 0.1)), y_max + max(y_max * 0.35, 0.3))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.4g}"))
    ax.set_xlabel("Average re-identification risk (lower is better)")
    ax.set_ylabel(f"Normalized {col} record error (%)")
    ax.set_title("Privacy-utility before and after age anonymization")
    ax.legend(loc="best", frameon=False)
    ax.grid(axis="both", alpha=0.2)
    return _save(fig, out, "privacy_utility_generalization_before.png")


def _privacy_utility_admission_date(report, out):
    experiment = report.get("admission_date_utility", {})
    rows = experiment.get("rows", [])
    expected = {"exact", "month_generalization", "quarter_generalization", "year_generalization"}
    by_config = {row.get("config"): row for row in rows}
    if not expected.issubset(by_config):
        raise ValueError("Cần dữ liệu ngày nhập viện ở mức gốc, tháng, quý và năm.")

    col = experiment.get("date_column", "date_of_admission")
    points = [(by_config["exact"], "Exact date (before anonymization)", COLORS["before"])]
    points.extend(
        (by_config[f"{level}_generalization"],
         by_config[f"{level}_generalization"].get("label", f"{level.capitalize()}-level"),
         color)
        for level, color in (("month", "#4F81BD"), ("quarter", "#70AD47"), ("year", "#8064A2"))
    )
    x = [row["privacy"]["avg_risk"] for row, _, _ in points]
    y = [row["columns"][col]["record_mae_norm"] * 100 for row, _, _ in points]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(x, y, color="#9AA6B2", linewidth=1.8, linestyle="--", zorder=1)
    offsets = [(8, 8), (8, 8), (8, 8), (8, 8)]
    for index, (_, label, color) in enumerate(points):
        ax.scatter(x[index], y[index], s=85, color=color, label=label, zorder=2)
        ax.annotate(f"{label}\nRisk: {x[index]:.4g} | Error: {y[index]:.2f}%",
                    (x[index], y[index]), xytext=offsets[index], textcoords="offset points",
                    ha="left", va="bottom", fontsize=8.5)

    if all(value > 0 for value in x):
        ax.set_xscale("log")
        ticks = sorted(set(x))
        ax.set_xticks(ticks, [f"{value:.3g}" for value in ticks])
    y_max = max(y)
    ax.set_ylim(0, y_max + max(y_max * 0.25, 0.3))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.4g}"))
    ax.set_xlabel("Average re-identification risk (lower is better)")
    ax.set_ylabel("Normalized admission-date error (%)")
    ax.set_title("Privacy-utility across admission-date generalization levels")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.grid(axis="both", alpha=0.2)
    return _save(fig, out, "privacy_utility_admission_date.png")


def _risk_distribution(report, out):
    risk = report.get("risk")
    if not risk:
        raise ValueError("Báo cáo không có phân bố mức rủi ro.")
    return plot_risk_distribution(risk, out, "risk_distribution.png")


def _risk_distribution_detail(report, out):
    risk = report.get("risk")
    if not risk:
        raise ValueError("Risk distribution is unavailable for this upload.")
    return plot_rare_risk_counts(risk, out, "risk_distribution_detail.png")


def _ml_utility(report, out):
    upload = report.get("ml_privacy_utility")
    if upload:
        models = [name for name, row in upload.get("models", {}).items()
                  if row.get("before", {}).get("f1_weighted") is not None
                  and row.get("after", {}).get("f1_weighted") is not None]
        if not models:
            raise ValueError("The uploaded file has no successful before/after ML result. Select a valid utility target during upload.")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, metric, title in ((axes[0], "f1_weighted", "Weighted F1"),
                                  (axes[1], "roc_auc", "ROC-AUC")):
            width = .36
            for k, (version, color, label) in enumerate((("before", COLORS["before"], "Before"),
                                                          ("after", COLORS["after"], "After"))):
                values = [upload["models"][model][version].get(metric) for model in models]
                xs = np.arange(len(models)) + (k - .5) * width
                valid = [(x, value) for x, value in zip(xs, values) if value is not None]
                if valid:
                    ax.bar([x for x, _ in valid], [value for _, value in valid], width,
                           color=color, label=label)
                for x, value in zip(xs, values):
                    if value is None:
                        ax.text(x, .03, "N/A", rotation=90, ha="center", va="bottom", fontsize=8)
            ax.set_xticks(np.arange(len(models)), models, rotation=20)
            ax.set_ylim(0, 1)
            ax.set_title(title)
        axes[0].legend()
        fig.suptitle(f"ML utility on uploaded file (target: {upload['target_column']})")
        return _save(fig, out, "ml_utility.png")
    ml = report.get("ml")
    models = report.get("config", {}).get("models", [])
    if not ml or not models:
        raise ValueError("Báo cáo không có kết quả ML.")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in ((axes[0], "macro_f1", "Macro-F1"), (axes[1], "auc", "ROC-AUC")):
        width = .36
        for k, (tag, color, label) in enumerate((("before", COLORS["before"], "Before"), ("after", COLORS["after"], "After"))):
            vals = [ml[tag][model].get(metric + "_mean") for model in models]
            xs = np.arange(len(models)) + (k - .5) * width
            valid = [(x, v) for x, v in zip(xs, vals) if v is not None]
            if valid:
                ax.bar([x for x, _ in valid], [v for _, v in valid], width, color=color, label=label)
            for x, value in zip(xs, vals):
                if value is None:
                    ax.text(x, .03, "N/A", rotation=90, ha="center", va="bottom", fontsize=8)
        ax.set_xticks(np.arange(len(models)), models)
        ax.set_ylim(0, 1)
        ax.set_title(title)
    axes[0].legend()
    fig.suptitle("Predictive utility before and after anonymization")
    return _save(fig, out, "ml_utility.png")


def _confusion(report, out):
    classes = report.get("risk_classes")
    models = report.get("config", {}).get("models", [])
    if not classes or not models:
        raise ValueError("Báo cáo không có nhãn lớp để dựng confusion matrix.")
    model = models[0]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, tag, title in zip(axes, ("before", "after"), ("Before", "After")):
        matrix = report.get("ml", {}).get(tag, {}).get(model, {}).get("confusion")
        if matrix is None:
            raise ValueError("Summary này không lưu confusion matrix. Hãy chạy lại run_all.py sau khi cập nhật mã.")
        matrix = np.asarray(matrix)
        image = ax.imshow(matrix, cmap="Blues", aspect="equal")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Records")
        ax.set_title(f"{title} anonymization — {model}")
        ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted risk level")
        ax.set_ylabel("Actual risk level")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center")
    fig.suptitle("Risk classification confusion matrix")
    fig.text(.5, .01, "Risk classes are generated by the system heuristic, not independent expert labels.",
             ha="center", fontsize=8)
    return _save(fig, out, "confusion_matrix.png")


RENDERERS = {
    "detection": _detection,
    "privacy_utility": _privacy_utility,
    "privacy_utility_generalization": _privacy_utility_generalization,
    "privacy_utility_generalization_before": _privacy_utility_generalization_before,
    "privacy_utility_admission_date": _privacy_utility_admission_date,
    "risk_distribution": _risk_distribution,
    "risk_distribution_detail": _risk_distribution_detail,
    "ml_utility": _ml_utility,
    "confusion": _confusion,
}


def make_selected(report, out, selected):
    out = Path(out)
    paths, unavailable = [], []
    for name in selected:
        renderer = RENDERERS.get(name)
        if renderer is None:
            continue
        try:
            paths.append(renderer(report or {}, out))
        except ValueError as exc:
            unavailable.append({"name": name, "reason": str(exc)})
    return paths, unavailable
