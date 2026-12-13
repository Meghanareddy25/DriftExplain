
from pathlib import Path

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports"

PERFORMANCE_FILE = REPORT_DIR / "model_performance_results.csv"
DRIFT_FILE = REPORT_DIR / "drift_detection_results.csv"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

PERFORMANCE_METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc"
]

PRE_DRIFT_BATCHES = [1, 2, 3, 4, 5]
POST_DRIFT_BATCHES = [6, 7, 8, 9, 10]


# ============================================================
# LOAD DATA
# ============================================================

def load_results():

    print("\nLOADING EXPERIMENTAL RESULTS")
    print("=" * 65)

    performance = pd.read_csv(PERFORMANCE_FILE)
    drift = pd.read_csv(DRIFT_FILE)

    # Convert numeric columns
    performance["batch"] = pd.to_numeric(
        performance["batch"], errors="coerce"
    )

    for metric in PERFORMANCE_METRICS:
        performance[metric] = pd.to_numeric(
            performance[metric], errors="coerce"
        )

    drift["batch"] = pd.to_numeric(
        drift["batch"], errors="coerce"
    )

    drift["drift_detected"] = (
        drift["drift_detected"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("true")
    )

    # Exclude baseline holdout from batch experiments
    performance = performance[
        performance["scenario"].isin(
            ["no_drift", "sudden_drift"]
        )
    ].copy()

    print(f"Performance records: {len(performance)}")
    print(f"Drift detection records: {len(drift)}")

    return performance, drift


# ============================================================
# PRE-DRIFT VS POST-DRIFT ANALYSIS
# ============================================================

def analyze_pre_post_performance(performance):

    print("\nPRE-DRIFT VS POST-DRIFT ANALYSIS")
    print("=" * 65)

    results = []

    for scenario in ["no_drift", "sudden_drift"]:

        scenario_data = performance[
            performance["scenario"] == scenario
        ]

        pre_data = scenario_data[
            scenario_data["batch"].isin(PRE_DRIFT_BATCHES)
        ]

        post_data = scenario_data[
            scenario_data["batch"].isin(POST_DRIFT_BATCHES)
        ]

        for metric in PERFORMANCE_METRICS:

            pre_mean = pre_data[metric].mean()
            post_mean = post_data[metric].mean()

            results.append({
                "scenario": scenario,
                "metric": metric,
                "pre_drift_mean": pre_mean,
                "post_drift_mean": post_mean,
                "change": post_mean - pre_mean,
                "change_percentage_points":
                    (post_mean - pre_mean) * 100
            })

    result_df = pd.DataFrame(results)

    output_file = REPORT_DIR / "drift_impact_summary.csv"

    result_df.to_csv(output_file, index=False)

    print(result_df.to_string(index=False))

    print(f"\nSaved: {output_file}")

    return result_df


# ============================================================
# MATCHED BATCH COMPARISON
# ============================================================

def compare_matched_batches(performance):

    print("\nMATCHED BATCH COMPARISON")
    print("=" * 65)

    no_drift = performance[
        performance["scenario"] == "no_drift"
    ].copy()

    sudden_drift = performance[
        performance["scenario"] == "sudden_drift"
    ].copy()

    merged = pd.merge(
        no_drift,
        sudden_drift,
        on="batch",
        suffixes=("_no_drift", "_sudden_drift")
    )

    results = []

    for _, row in merged.iterrows():

        result = {
            "batch": int(row["batch"])
        }

        for metric in PERFORMANCE_METRICS:

            no_value = row[f"{metric}_no_drift"]
            sudden_value = row[f"{metric}_sudden_drift"]

            result[f"{metric}_no_drift"] = no_value
            result[f"{metric}_sudden_drift"] = sudden_value

            result[f"{metric}_difference"] = (
                sudden_value - no_value
            )

            result[f"{metric}_difference_pp"] = (
                (sudden_value - no_value) * 100
            )

        results.append(result)

    result_df = pd.DataFrame(results)

    output_file = (
        REPORT_DIR / "batch_performance_comparison.csv"
    )

    result_df.to_csv(output_file, index=False)

    print(result_df.to_string(index=False))

    print(f"\nSaved: {output_file}")

    return result_df


# ============================================================
# DRIFT-PERFORMANCE RELATIONSHIP
# ============================================================

def analyze_drift_relationship(
    performance,
    drift,
    matched_results
):

    print("\nDRIFT-PERFORMANCE RELATIONSHIP")
    print("=" * 65)

    # Aggregate feature-level drift results by batch
    drift_summary = (
        drift.groupby(["scenario", "batch"])
        .agg(
            total_features=("feature", "count"),
            detected_features=("drift_detected", "sum"),
            detected_feature_names=(
                "feature",
                lambda x: ", ".join(
                    x[drift.loc[x.index, "drift_detected"]].tolist()
                )
            ),
            average_psi=("psi", "mean")
        )
        .reset_index()
    )

    # Merge with performance results
    relationship = pd.merge(
        performance,
        drift_summary,
        on=["scenario", "batch"],
        how="left"
    )

    # Add matched performance differences
    relationship = pd.merge(
        relationship,
        matched_results[
            ["batch"] + [
                f"{metric}_difference_pp"
                for metric in PERFORMANCE_METRICS
            ]
        ],
        on="batch",
        how="left"
    )

    output_file = (
        REPORT_DIR / "drift_performance_relationship.csv"
    )

    relationship.to_csv(output_file, index=False)

    print(
        relationship[
            [
                "scenario",
                "batch",
                "detected_features",
                "detected_feature_names",
                "accuracy",
                "f1_score"
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved: {output_file}")

    return relationship


# ============================================================
# GENERATE TEXT REPORT
# ============================================================

def generate_text_report(
    pre_post,
    matched,
    relationship
):

    report_file = REPORT_DIR / "drift_impact_analysis.txt"

    lines = []

    lines.append("DRIFT IMPACT ANALYSIS REPORT")
    lines.append("=" * 70)

    lines.append("\n1. PRE-DRIFT VS POST-DRIFT PERFORMANCE")

    for scenario in ["no_drift", "sudden_drift"]:

        lines.append(f"\nScenario: {scenario}")

        scenario_results = pre_post[
            pre_post["scenario"] == scenario
        ]

        for _, row in scenario_results.iterrows():

            lines.append(
                f"{row['metric']}: "
                f"Pre = {row['pre_drift_mean']:.4f}, "
                f"Post = {row['post_drift_mean']:.4f}, "
                f"Change = "
                f"{row['change_percentage_points']:+.2f} "
                f"percentage points"
            )

    lines.append("\n\n2. MATCHED BATCH COMPARISON")

    post_matched = matched[
        matched["batch"].isin(POST_DRIFT_BATCHES)
    ]

    for metric in PERFORMANCE_METRICS:

        average_change = (
            post_matched[f"{metric}_difference_pp"].mean()
        )

        lines.append(
            f"Average post-injection {metric} difference: "
            f"{average_change:+.3f} percentage points"
        )

    lines.append("\n\n3. FEATURE-LEVEL DRIFT DETECTION")

    for scenario in ["no_drift", "sudden_drift"]:

        lines.append(f"\nScenario: {scenario}")

        scenario_data = relationship[
            relationship["scenario"] == scenario
        ]

        for _, row in scenario_data.iterrows():

            lines.append(
                f"Batch {int(row['batch']):02d}: "
                f"{int(row['detected_features'])}/"
                f"{int(row['total_features'])} features detected"
            )

            lines.append(
                f"Detected features: "
                f"{row['detected_feature_names'] or 'None'}"
            )

    lines.append("\n\n4. INTERPRETATION")
    lines.append(
        "This analysis compares observed performance changes "
        "with statistically detected feature distribution changes."
    )
    lines.append(
        "The matched batch comparison uses corresponding "
        "original test batches across the two scenarios."
    )
    lines.append(
        "Observed associations do not establish that a particular "
        "feature caused a performance change."
    )
    lines.append(
        "Synthetic feature modifications retain the original "
        "income labels. Therefore, results represent a controlled "
        "covariate-shift stress test and do not establish that "
        "the modified labels remain valid."
    )

    with open(report_file, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print(f"\nText report saved: {report_file}")


# ============================================================
# MAIN
# ============================================================

def main():

    performance, drift = load_results()

    pre_post = analyze_pre_post_performance(performance)

    matched = compare_matched_batches(performance)

    relationship = analyze_drift_relationship(
        performance,
        drift,
        matched
    )

    generate_text_report(
        pre_post,
        matched,
        relationship
    )

    print("\n" + "=" * 65)
    print("DRIFT IMPACT ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
