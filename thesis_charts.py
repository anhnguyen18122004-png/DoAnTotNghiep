"""Selectable figures for the thesis report, based on run_all summaries."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIGURES = {
    "detection": "PII detection performance (Precision / Recall / F1)",
    "privacy_utility": "Privacy and utility after anonymization",
    "privacy_utility_generalization": "Privacy–utility across generalization levels",
    "risk_distribution": "Risk distribution before and after anonymization",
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


def _risk_distribution(report, out):
    risk = report.get("risk")
    if not risk:
        raise ValueError("Báo cáo không có phân bố mức rủi ro.")
    tags = [("before", "Before anonymization"), ("after", "After anonymization")]
    levels = list(risk["before"]["dataset"]["distribution"])
    colors = ["#70AD47", "#FFC000", "#C0504D"]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for i, (tag, label) in enumerate(tags):
        dist = risk[tag]["dataset"]["distribution"]
        left = 0
        for j, level in enumerate(levels):
            value = dist.get(level, 0) * 100
            ax.barh(i, value, left=left, color=colors[j % len(colors)], label=level if i == 0 else None)
            if value >= 4:
                ax.text(left + value / 2, i, f"{value:.1f}%", ha="center", va="center", fontsize=9)
            left += value
        summary = "   |   ".join(f"{level}: {dist.get(level, 0) * 100:.1f}%" for level in levels)
        ax.text(102, i, summary, ha="left", va="center", fontsize=8.5, color="#344a63")
    ax.set_yticks([0, 1], [label for _, label in tags])
    ax.set_xlim(0, 154)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xlabel("Records (%)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.28), frameon=False)
    ax.set_title("Record risk distribution")
    return _save(fig, out, "risk_distribution.png")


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
    "risk_distribution": _risk_distribution,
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
