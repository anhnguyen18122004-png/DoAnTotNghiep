import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DATA

GOLD = DATA / "gold"
C_BEFORE, C_AFTER = "#C0504D", "#4F81BD"
C_LEVEL = {"Thấp": "#6AA84F", "Trung bình": "#F1C232", "Cao": "#CC4125"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def chart_risk_by_config(res, out):
    rows = [r for r in res["anonymization"] if r["config"] == "original" or r["config"].startswith("age_band")]
    names = ["Gốc" if r["config"] == "original" else "Gộp tuổi\n" + r["config"].replace("age_band_", "") + " năm" for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, key, title, pct in ((ax[0], "avg_risk", "Rủi ro tái định danh trung bình", False),
                               (ax[1], "pct_unique", "Tỷ lệ bản ghi duy nhất", True)):
        vals = [r["privacy"][key] * (100 if pct else 1) for r in rows]
        bars = a.bar(names, vals, color=[C_BEFORE] + [C_AFTER] * (len(rows) - 1))
        a.bar_label(bars, labels=[f"{v:.2f}%" if pct else f"{v:.4f}" for v in vals], padding=2, fontsize=9)
        a.set_title(title)
        a.set_ylabel("%" if pct else "rủi ro")
        a.margins(y=0.15)
    return _save(fig, out / "fig1_risk_by_config.png")


def chart_tradeoff(res, out):
    rows = res["anonymization"]
    age = [r for r in rows if r["config"] == "default" or r["config"].startswith("age_band")]
    dp = [r for r in rows if r["config"].startswith("dp_")]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    if age and "age" in age[0]["columns"]:
        x = [r["privacy"]["avg_risk"] for r in age]
        y = [r["columns"]["age"]["record_mae_norm"] * 100 for r in age]
        ax[0].plot(x, y, "o-", color=C_AFTER)
        for r, xi, yi in zip(age, x, y):
            ax[0].annotate("Mặc định (chưa gộp tuổi)" if r["config"] == "default" else r["config"].replace("age_band_", "") + " năm", (xi, yi),
                           textcoords="offset points", xytext=(6, 6), fontsize=9)
        if all(value > 0 for value in x):
            ax[0].set_xscale("log")
            ticks = sorted(set(x))
            ax[0].set_xticks(ticks, [f"{value:.3g}" for value in ticks])
        ax[0].set_xlabel("Rủi ro tái định danh trung bình (thấp hơn là tốt hơn)")
        ax[0].set_ylabel("Sai số trung bình mỗi bản ghi của tuổi (%)")
        ax[0].set_title("Gộp tuổi: rủi ro và sai số")
    else:
        ax[0].axis("off")
    if dp:
        col = max(dp[0]["columns"], key=lambda c: max(r["columns"][c]["record_mae_norm"] for r in dp))
        dp = sorted(dp, key=lambda r: float(r["config"].split("_")[1]))
        eps = [float(r["config"].split("_")[1]) for r in dp]
        ax[1].plot(eps, [r["columns"][col]["record_mae_norm"] * 100 for r in dp], "o-", color=C_BEFORE, label="Sai số mỗi bản ghi (%)")
        ax[1].plot(eps, [r["columns"][col]["ks"] * 100 for r in dp], "s--", color=C_AFTER, label="Khoảng cách phân phối KS (×100)")
        ax[1].set_xscale("log")
        ax[1].set_xlabel("ε (nhỏ hơn là bảo vệ mạnh hơn)")
        ax[1].set_title(f"Nhiễu Laplace trên {col}")
        ax[1].legend(fontsize=8)
    else:
        ax[1].axis("off")
    return _save(fig, out / "fig2_privacy_utility.png")


def chart_risk_distribution(res, out):
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for i, (tag, label) in enumerate((("after", "Sau ẩn danh"), ("before", "Trước ẩn danh"))):
        dist = res["risk"][tag]["dataset"]["distribution"]
        left = 0.0
        for lvl, v in dist.items():
            ax.barh(i, v * 100, left=left, color=C_LEVEL[lvl], label=lvl if i == 0 else None)
            if v >= 0.04:
                ax.text(left + v * 50, i, f"{v:.1%}", ha="center", va="center", fontsize=9)
            left += v * 100
    ax.set_yticks([0, 1], ["Sau ẩn danh", "Trước ẩn danh"])
    ax.set_xlabel("% bản ghi")
    ax.set_xlim(0, 100)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.28), frameon=False)
    return _save(fig, out / "fig3_risk_distribution.png")


def chart_ml(res, out):
    models = res["config"]["models"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    w = 0.38
    for a, key, title in ((ax[0], "macro_f1", "macro-F1"), (ax[1], "auc", "AUC")):
        for k, (tag, color, label) in enumerate((("before", C_BEFORE, "Trước ẩn danh"), ("after", C_AFTER, "Sau ẩn danh"))):
            vals = [res["ml"][tag][m].get(key + "_mean") for m in models]
            errs = [res["ml"][tag][m].get(key + "_std") for m in models]
            valid = [(i + (k - 0.5) * w, value, error) for i, (value, error) in enumerate(zip(vals, errs)) if value is not None]
            if valid:
                a.bar([x for x, _, _ in valid], [v for _, v, _ in valid], w,
                      yerr=[e or 0 for _, _, e in valid], color=color, label=label, capsize=3)
            for i, value in enumerate(vals):
                if value is None:
                    a.text(i + (k - 0.5) * w, .03, "N/A", rotation=90, ha="center", va="bottom", fontsize=8)
        a.set_xticks(range(len(models)), models)
        a.set_title(f"{title} (trung bình ± độ lệch chuẩn)")
        a.set_ylim(0, 1)
    ax[1].axhline(0.5, color="gray", ls=":", lw=1)
    ax[0].legend(fontsize=8)
    return _save(fig, out / "fig4_ml_before_after.png")


def chart_detection(res, out):
    if "detection" not in res:
        return None
    names = list(res["detection"])
    vals = [res["detection"][n]["f1"] for n in names]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    bars = ax.barh(names, vals, color=C_AFTER)
    for b, n in zip(bars, names):
        d = res["detection"][n]
        ax.text(b.get_width() - 0.01, b.get_y() + b.get_height() / 2, f"F1 {d['f1']:.2f} (thừa {d['fp']}, sót {d['fn']})",
                va="center", ha="right", color="white", fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()
    ax.set_xlabel("F1 phát hiện PII")
    return _save(fig, out / "fig5_detection.png")


def chart_times(res, out):
    names, vals = list(res["times"]), list(res["times"].values())
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bars = ax.barh(names, vals, color="#7F7F7F")
    ax.bar_label(bars, labels=[f"{v:.1f}s" for v in vals], padding=3, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Giây")
    ax.margins(x=0.12)
    return _save(fig, out / "fig6_times.png")


def make_all(res, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [chart_risk_by_config(res, out), chart_tradeoff(res, out), chart_risk_distribution(res, out),
             chart_ml(res, out), chart_detection(res, out), chart_times(res, out)]
    return [p for p in paths if p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="ten thu muc trong data/gold, vi du upload")
    args = ap.parse_args()
    summary = GOLD / args.name / "summary" / "summary.json"
    if not summary.exists():
        raise SystemExit(f"Chưa có {summary}. Chạy run_all.py trước.")
    res = json.loads(summary.read_text(encoding="utf-8"))
    for p in make_all(res, summary.parent / "charts"):
        print("[chart]", p)


if __name__ == "__main__":
    main()
