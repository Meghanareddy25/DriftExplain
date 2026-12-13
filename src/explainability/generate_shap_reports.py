
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports"

INPUT_FILE = REPORT_DIR / "shap_feature_importance.csv"

OUTPUT_COMPARISON = (
    REPORT_DIR / "shap_reference_vs_sudden_drift.png"
)

OUTPUT_TOP10 = (
    REPORT_DIR / "shap_top_10_features.png"
)

OUTPUT_SUMMARY = (
    REPORT_DIR / "shap_comparison_summary.csv"
)


# ============================================================
# LOAD EXISTING SHAP RESULTS
# ============================================================

def load_results():

    print("\nLOADING EXISTING SHAP RESULTS")
    print("=" * 60)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"SHAP results not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "scenario",
        "batch",
        "feature",
        "mean_absolute_shap"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing CSV columns: {missing}"
        )

    print(f"Records loaded: {len(df)}")
    print(f"Features: {df['feature'].nunique()}")

    return df


# ============================================================
# AGGREGATE REFERENCE AND DRIFT RESULTS
# ============================================================

def create_comparison(df):

    reference = (
        df[df["scenario"] == "reference"]
        .groupby("feature")["mean_absolute_shap"]
        .mean()
        .rename("reference_shap")
    )

    drift = (
        df[df["scenario"] == "sudden_drift"]
        .groupby("feature")["mean_absolute_shap"]
        .mean()
        .rename("sudden_drift_shap")
    )

    comparison = pd.concat(
        [reference, drift],
        axis=1
    ).fillna(0)

    comparison["absolute_change"] = (
        comparison["sudden_drift_shap"]
        - comparison["reference_shap"]
    )

    comparison["percentage_change"] = (
        comparison["absolute_change"]
        / comparison["reference_shap"].replace(0, float("nan"))
    ) * 100

    comparison = comparison.reset_index()

    comparison = comparison.sort_values(
        "reference_shap",
        ascending=False
    )

    comparison.to_csv(
        OUTPUT_SUMMARY,
        index=False
    )

    print(f"Saved comparison summary: {OUTPUT_SUMMARY}")

    return comparison


# ============================================================
# REFERENCE VS DRIFT PLOT
# ============================================================

def generate_comparison_plot(comparison):

    plot_data = comparison.set_index("feature")[
        ["reference_shap", "sudden_drift_shap"]
    ]

    plot_data = plot_data.sort_values(
        "reference_shap",
        ascending=True
    )

    ax = plot_data.plot(
        kind="barh",
        figsize=(11, 7),
        width=0.8
    )

    ax.set_title(
        "SHAP Importance: Reference vs Sudden Drift"
    )

    ax.set_xlabel("Mean Absolute SHAP Value")
    ax.set_ylabel("Original Feature")

    ax.legend([
        "Reference",
        "Sudden Drift (Average of Batches 06-10)"
    ])

    plt.tight_layout()

    plt.savefig(
        OUTPUT_COMPARISON,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved comparison plot: {OUTPUT_COMPARISON}")


# ============================================================
# TOP 10 FEATURES
# ============================================================

def generate_top10_plot(comparison):

    top10 = (
        comparison
        .assign(
            average_shap=lambda x: (
                x["reference_shap"] +
                x["sudden_drift_shap"]
            ) / 2
        )
        .nlargest(10, "average_shap")
        .sort_values("average_shap")
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        top10["feature"],
        top10["average_shap"]
    )

    plt.title(
        "Top 10 Features by Average SHAP Importance"
    )

    plt.xlabel("Average Mean Absolute SHAP Value")
    plt.ylabel("Feature")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_TOP10,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved top 10 plot: {OUTPUT_TOP10}")


# ============================================================
# MAIN
# ============================================================

def main():

    df = load_results()

    comparison = create_comparison(df)

    generate_comparison_plot(comparison)

    generate_top10_plot(comparison)

    print("\nSHAP FEATURE COMPARISON")
    print("=" * 60)

    print(
        comparison[
            [
                "feature",
                "reference_shap",
                "sudden_drift_shap",
                "absolute_change"
            ]
        ].to_string(index=False)
    )

    print("\nALL REPORTS GENERATED SUCCESSFULLY.")
    print("=" * 60)


if __name__ == "__main__":
    main()
