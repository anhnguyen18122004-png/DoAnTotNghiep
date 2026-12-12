"""Run a small, reproducible experiment with basic Laplace mechanisms."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from anonymization import dp_histogram, laplace_perturb
from cleaning import clean_and_standardize
from sample_data import make_sample

SALARY_BOUNDS = (8_000_000, 60_000_000)
EPSILONS = (10.0, 1.0, 0.1)


def run_experiment(rows: int = 500, seed: int = 42,
                   epsilons: tuple[float, ...] = EPSILONS) -> dict:
    """Compare utility at several epsilon values using generated sample records."""
    if rows < 15:
        raise ValueError("rows must be at least 15 for the sample generator")
    # Keep the generator's CSV artifact in an automatically removed temp folder.
    with TemporaryDirectory(prefix="dp_sample_") as temp_dir:
        sample_path = make_sample(n=rows, path=str(Path(temp_dir) / "sample.csv"), seed=seed)
        frame = pd.read_csv(sample_path, encoding="utf-8-sig")
        silver, _ = clean_and_standardize(frame)
        source = pd.to_numeric(silver["luong"])
        edges = [0, 20_000_000, 40_000_000, 60_000_000]
        labels = ["low", "medium", "high"]
        bands = pd.cut(source, bins=edges, labels=labels, include_lowest=True)
        baseline = bands.value_counts().reindex(labels, fill_value=0)
        results = []
        for i, epsilon in enumerate(epsilons):
            perturbed = laplace_perturb(
                source, epsilon=epsilon, lower=SALARY_BOUNDS[0],
                upper=SALARY_BOUNDS[1], seed=seed + i,
            )
            noisy_counts = dp_histogram(bands.astype("string"), epsilon=epsilon,
                                        seed=seed + 100 + i).reindex(labels, fill_value=0)
            results.append({
                "epsilon": epsilon,
                "salary_mae": round(float((perturbed.astype(float) - source).abs().mean()), 2),
                "salary_mae_fraction_of_range": round(
                    float((perturbed.astype(float) - source).abs().mean()) /
                    (SALARY_BOUNDS[1] - SALARY_BOUNDS[0]), 6
                ),
                "salary_mean_before": round(float(source.mean()), 2),
                "salary_mean_after": round(float(perturbed.astype(float).mean()), 2),
                "histogram_before": {k: int(v) for k, v in baseline.items()},
                "histogram_after_noise": {k: int(v) for k, v in noisy_counts.items()},
                "histogram_mae": round(float((noisy_counts - baseline).abs().mean()), 4),
            })
        return {
            "experiment": "Laplace mechanisms on generated Vietnamese sample data",
            "rows": len(source),
            "seed": seed,
            "salary_bounds": list(SALARY_BOUNDS),
            "results": results,
            "limitations": [
                "This is an educational demonstration, not a formal end-to-end privacy guarantee.",
                "Salary perturbation and histogram are separate releases; publishing both composes their epsilon budgets.",
                "If one person contributes multiple rows, those contributions also need a privacy accounting rule.",
                "Bounds and epsilon allocation must be fixed and justified before a real release.",
                "Utility metrics are measured on synthetic data and do not establish real-world protection.",
            ],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/output/dp_experiment.json")
    args = parser.parse_args()
    result = run_experiment(args.rows, args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved DP experiment ({result['rows']} rows) to {output}")
    for row in result["results"]:
        print(f"epsilon={row['epsilon']:g}: salary MAE={row['salary_mae']:,.0f}; "
              f"histogram MAE={row['histogram_mae']}")


if __name__ == "__main__":
    main()
