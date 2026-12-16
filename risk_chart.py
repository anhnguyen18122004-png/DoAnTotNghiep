"""Shared risk distribution chart with a readable count zoom for rare classes."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


LEVEL_LABELS = ("Low", "Medium", "High")
LEVEL_COLORS = ("#70AD47", "#FFC000", "#C0504D")
VERSIONS = (("before", "Before anonymization"), ("after", "After anonymization"))


def _version_data(risk, tag):
    version = risk[tag]
    dataset = version["dataset"]
    distribution = dataset.get("distribution", {})
    items = list(distribution.items())
    if len(items) != 3:
        raise ValueError("Risk distribution must contain Low/Medium/High classes.")

    counts_by_key = dataset.get("record_counts", {})
    exact_counts = bool(counts_by_key)
    assessment = version.get("assessment", {})
    total = dataset.get("record_count") or assessment.get("profile", {}).get("n_rows")
    if not total:
        total = sum(counts_by_key.values()) or round(sum(value for _, value in items))

    counts = []
    rates = []
    for key, rate in items:
        count = counts_by_key.get(key)
        if count is None:
            count = round(float(rate) * total)
        counts.append(int(count))
        rates.append(float(rate))
    return total, counts, rates, exact_counts


def plot_risk_distribution(risk, output: Path, filename: str) -> Path:
    """Save overview and rare-class count panels for a before/after report."""
    before_total, before_counts, before_rates, before_exact = _version_data(risk, "before")
    after_total, after_counts, after_rates, after_exact = _version_data(risk, "after")

    fig, (overview, detail) = plt.subplots(
        1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.45, 1]}
    )
    for row, (tag, label) in enumerate(VERSIONS):
        rates = before_rates if tag == "before" else after_rates
        left = 0.0
        for index, level in enumerate(LEVEL_LABELS):
            value = rates[index] * 100
            overview.barh(
                row, value, left=left, height=0.48, color=LEVEL_COLORS[index],
                edgecolor="white", linewidth=0.5, label=level if row == 0 else None,
            )
            left += value
        overview.text(
            50, row, f"Low {rates[0] * 100:.3f}%", ha="center", va="center",
            color="white", fontweight="bold",
        )

    overview.set_yticks([0, 1], [label for _, label in VERSIONS])
    overview.invert_yaxis()
    overview.set_xlim(0, 100)
    overview.set_xticks(np.arange(0, 101, 20))
    overview.set_xlabel("Records (%)")
    overview.set_title("Overall distribution")
    overview.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False)
    overview.grid(axis="x", alpha=0.2)

    x = np.arange(2)
    width = 0.34
    before_bars, after_bars = [], []
    for index, offset, counts, hatch, saved in (
        (0, -width / 2, before_counts, "//", before_bars),
        (1, width / 2, after_counts, None, after_bars),
    ):
        for category in range(2):
            bar = detail.bar(
                x[category] + offset, counts[category + 1], width,
                color=LEVEL_COLORS[category + 1], hatch=hatch,
                edgecolor="#555555", linewidth=0.5,
            )
            saved.append(bar[0])
    for category in range(2):
        before_count, after_count = before_counts[category + 1], after_counts[category + 1]
        before_rate, after_rate = before_rates[category + 1], after_rates[category + 1]
        before_display = f"{before_count}" if before_exact else f"~{before_count}"
        after_display = f"{after_count}" if after_exact else f"~{after_count}"
        if before_count == after_count and abs(before_rate - after_rate) < 1e-12:
            detail.annotate(
                f"{before_display} ({before_rate * 100:.4f}%)",
                (x[category], before_count), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
            )
        else:
            for bar, count, rate in (
                (before_bars[category], before_count, before_rate),
                (after_bars[category], after_count, after_rate),
            ):
                detail.annotate(
                    f"{before_display if bar is before_bars[category] else after_display} ({rate * 100:.4f}%)",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8,
                )
    largest_rare_count = max(before_counts[1:] + after_counts[1:] + [1])
    detail.set_ylim(0, largest_rare_count * 1.5 + 1)
    detail.set_xticks(x, LEVEL_LABELS[1:])
    detail.set_ylabel("Record count")
    detail.set_title("Zoom: medium and high risk")
    detail.legend(handles=[
        Patch(facecolor="white", edgecolor="#555555", hatch="//", label="Before anonymization"),
        Patch(facecolor="white", edgecolor="#555555", label="After anonymization"),
    ], frameon=False, fontsize=8)
    detail.grid(axis="y", alpha=0.2)

    subtitle = (f"n = {before_total:,} records in each version" if before_total == after_total
                else f"Before n = {before_total:,}; after n = {after_total:,}")
    fig.suptitle(f"Record risk distribution ({subtitle})", fontweight="bold", y=1.02)
    fig.tight_layout()

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / filename
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_rare_risk_counts(risk, output: Path, filename: str) -> Path:
    """Save a separate, count-based view of the medium and high risk classes."""
    before_total, before_counts, before_rates, before_exact = _version_data(risk, "before")
    after_total, after_counts, after_rates, after_exact = _version_data(risk, "after")
    labels = ("Trung bình", "Cao")
    colors = (LEVEL_COLORS[1], LEVEL_COLORS[2])
    same = (before_counts[1:] == after_counts[1:]
            and all(abs(a - b) < 1e-12 for a, b in zip(before_rates[1:], after_rates[1:])))

    with plt.rc_context({"font.family": "DejaVu Serif", "font.size": 10}):
        fig, ax = plt.subplots(figsize=(6.7, 3.5))
        x = np.arange(2)
        if same:
            bars = ax.bar(x, before_counts[1:], color=colors, width=0.62)
            for index, bar in enumerate(bars):
                count = before_counts[index + 1]
                rate = before_rates[index + 1] * 100
                prefix = "" if before_exact and after_exact else "~"
                ax.annotate(
                    f"{prefix}{count} bản ghi\n{rate:.4f}%",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                    fontsize=9,
                )
            note = "Trước và sau ẩn danh có cùng số lượng ở mỗi mức."
        else:
            width = 0.34
            before_bars = ax.bar(x - width / 2, before_counts[1:], width, color=colors,
                                 edgecolor="#555555", hatch="//", label="Trước ẩn danh")
            after_bars = ax.bar(x + width / 2, after_counts[1:], width, color=colors,
                                edgecolor="#555555", label="Sau ẩn danh")
            for bars, counts, rates, exact in (
                (before_bars, before_counts, before_rates, before_exact),
                (after_bars, after_counts, after_rates, after_exact),
            ):
                for index, bar in enumerate(bars):
                    count = counts[index + 1]
                    prefix = "" if exact else "~"
                    ax.annotate(
                        f"{prefix}{count} bản ghi\n{rates[index + 1] * 100:.4f}%",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8,
                    )
            ax.legend(frameon=False, fontsize=8)
            note = (f"Mỗi phiên bản có n={before_total:,} / n={after_total:,} bản ghi.")

        largest = max(before_counts[1:] + after_counts[1:] + [1])
        upper = max(30, int(np.ceil(largest * 1.16 / 5) * 5))
        ax.set_ylim(0, upper)
        ax.set_yticks(np.arange(0, upper + 1, 5))
        ax.set_xticks(x, labels)
        ax.set_ylabel("Số bản ghi (trong mỗi phiên bản)")
        ax.set_title("Các mức ít gặp")
        ax.grid(axis="y", alpha=0.25)
        fig.text(0.5, 0.015, note, ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.05, 1, 1))

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / filename
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path
