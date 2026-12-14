import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from taxi_ml.paths import CLEAN_PATH, REPORTS


def create_eda_report(frame: pd.DataFrame) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    numeric = frame.select_dtypes(include="number")
    class_share = frame["long_trip"].value_counts(normalize=True).sort_index()
    summary = numeric.describe(percentiles=[0.01, 0.5, 0.99]).round(3)
    outliers = {}
    for column in numeric.columns:
        q1, q3 = numeric[column].quantile([0.25, 0.75])
        lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        outliers[column] = int(((numeric[column] < lower) | (numeric[column] > upper)).sum())
    correlation = numeric.corr()
    pairs = [
        (a, b, float(correlation.loc[a, b]))
        for i, a in enumerate(correlation.columns)
        for b in correlation.columns[i + 1 :]
    ]
    pairs.sort(key=lambda item: abs(item[2]), reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    frame["duration_minutes"].clip(upper=120).hist(bins=40, ax=axes[0])
    axes[0].set(title="Trip duration (minutes, capped at 120)", xlabel="Minutes")
    class_share.rename(index={0: "regular", 1: "long"}).plot.bar(ax=axes[1])
    axes[1].set(title="Target class share", ylabel="Share")
    fig.tight_layout()
    fig.savefig(REPORTS / "distributions.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation)), correlation.columns, rotation=90)
    ax.set_yticks(range(len(correlation)), correlation.columns)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(REPORTS / "correlation.png", dpi=130)
    plt.close(fig)

    report = [
        "# NYC Taxi EDA",
        "",
        f"- Rows / columns: {len(frame):,} / {frame.shape[1]}",
        "- Long-trip definition: duration > 30 minutes; class shares: "
        f"`{class_share.round(4).to_dict()}`",
        "- Potential univariate outliers (IQR rule):",
        "",
        *[f"  - `{column}`: {count:,} rows" for column, count in outliers.items()],
        "",
        "- Strongest absolute Pearson correlations:",
        "",
        *[f"  - `{a}` ↔ `{b}`: {value:.3f}" for a, b, value in pairs[:8]],
        "",
        "## Numeric profile",
        "",
        "```text",
        summary.to_string(),
        "```",
        "",
        "The raw-source quality report records source anomalies; the cleaned-data contract "
        "blocks invalid rows. The target is naturally imbalanced, so the baseline uses "
        "class weights and reports both ROC-AUC and F1.",
        "",
        "![Duration and class distributions](distributions.png)",
        "",
        "![Feature correlation matrix](correlation.png)",
    ]
    (REPORTS / "eda.md").write_text("\n".join(report) + "\n")
    (REPORTS / "eda-summary.json").write_text(
        json.dumps(
            {
                "rows": len(frame),
                "class_share": class_share.to_dict(),
                "iqr_outliers": outliers,
                "strongest_correlations": pairs[:8],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    create_eda_report(pd.read_parquet(CLEAN_PATH))
