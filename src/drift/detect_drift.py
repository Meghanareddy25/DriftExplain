
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp


# --------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REFERENCE_FILE = (
    PROJECT_ROOT / "data" / "processed" / "adult_train.csv"
)

EXPERIMENT_DIR = PROJECT_ROOT / "data" / "experiments"

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SCENARIOS = ["no_drift", "sudden_drift"]

TARGET_COLUMN = "income"

SIGNIFICANCE_LEVEL = 0.05
PSI_EPSILON = 1e-6

# PSI thresholds are conventional heuristics, not universal rules.
PSI_LOW = 0.10
PSI_HIGH = 0.20


# --------------------------------------------------
# MULTIPLE TESTING CORRECTION
# --------------------------------------------------

def benjamini_hochberg(p_values):
    """
    Apply Benjamini-Hochberg false discovery rate correction.
    Returns adjusted p-values in their original order.
    """

    p_values = np.asarray(p_values, dtype=float)

    if len(p_values) == 0:
        return np.array([])

    n = len(p_values)

    sorted_indices = np.argsort(p_values)
    sorted_p_values = p_values[sorted_indices]

    adjusted_sorted = (
        sorted_p_values * n
        / np.arange(1, n + 1)
    )

    # Enforce monotonicity from right to left
    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(
        adjusted_sorted,
        0,
        1
    )

    adjusted = np.empty(n)
    adjusted[sorted_indices] = adjusted_sorted

    return adjusted


# --------------------------------------------------
# POPULATION STABILITY INDEX
# --------------------------------------------------

def calculate_psi(reference, current, bins=None):
    """
    Calculate PSI using fixed reference-derived bins
    for numerical data, or shared categories for
    categorical data.
    """

    reference = pd.Series(reference)
    current = pd.Series(current)

    if bins is not None:

        reference_values = pd.to_numeric(
            reference,
            errors="coerce"
        ).dropna().to_numpy()

        current_values = pd.to_numeric(
            current,
            errors="coerce"
        ).dropna().to_numpy()

        reference_bins = np.digitize(
            reference_values,
            bins[1:-1]
        )

        current_bins = np.digitize(
            current_values,
            bins[1:-1]
        )

        number_of_bins = len(bins) - 1

        reference_counts = np.bincount(
            reference_bins,
            minlength=number_of_bins
        )

        current_counts = np.bincount(
            current_bins,
            minlength=number_of_bins
        )

    else:

        reference = (
            reference.astype("string")
            .fillna("Unknown")
        )

        current = (
            current.astype("string")
            .fillna("Unknown")
        )

        categories = sorted(
            set(reference.unique())
            | set(current.unique())
        )

        reference_counts = (
            reference.value_counts()
            .reindex(categories, fill_value=0)
            .to_numpy()
        )

        current_counts = (
            current.value_counts()
            .reindex(categories, fill_value=0)
            .to_numpy()
        )

    reference_proportions = (
        reference_counts + PSI_EPSILON
    ) / (
        reference_counts.sum()
        + PSI_EPSILON * len(reference_counts)
    )

    current_proportions = (
        current_counts + PSI_EPSILON
    ) / (
        current_counts.sum()
        + PSI_EPSILON * len(current_counts)
    )

    psi = np.sum(
        (current_proportions - reference_proportions)
        * np.log(
            current_proportions / reference_proportions
        )
    )

    return float(psi)


# --------------------------------------------------
# NUMERICAL FEATURE ANALYSIS
# --------------------------------------------------

def analyze_numeric_feature(reference, current):

    reference = pd.to_numeric(
        reference,
        errors="coerce"
    ).dropna()

    current = pd.to_numeric(
        current,
        errors="coerce"
    ).dropna()

    ks_result = ks_2samp(
        reference,
        current
    )

    # Derive fixed PSI bins from the reference dataset.
    quantiles = np.linspace(0, 1, 11)

    internal_edges = np.unique(
        np.quantile(reference, quantiles)
    )

    bins = np.concatenate([
        [-np.inf],
        internal_edges[1:-1],
        [np.inf]
    ])

    psi = calculate_psi(
        reference,
        current,
        bins=bins
    )

    return {
        "test_name": "KS",
        "test_statistic": float(ks_result.statistic),
        "p_value": float(ks_result.pvalue),
        "psi": psi,
        "reference_mean": float(reference.mean()),
        "current_mean": float(current.mean())
    }


# --------------------------------------------------
# CATEGORICAL FEATURE ANALYSIS
# --------------------------------------------------


def analyze_categorical_feature(reference, current):

    reference = (
        reference.astype("string")
        .fillna("Unknown")
    )

    current = (
        current.astype("string")
        .fillna("Unknown")
    )

    # Group categories occurring in less than 1%
    # of the reference data into a common category.
    reference_frequencies = reference.value_counts(
        normalize=True
    )

    common_categories = set(
        reference_frequencies[
            reference_frequencies >= 0.01
        ].index
    )

    reference = reference.where(
        reference.isin(common_categories),
        "Other"
    )

    current = current.where(
        current.isin(common_categories),
        "Other"
    )

    categories = sorted(
        set(reference.unique())
        | set(current.unique())
    )

    reference_counts = (
        reference.value_counts()
        .reindex(categories, fill_value=0)
    )

    current_counts = (
        current.value_counts()
        .reindex(categories, fill_value=0)
    )

    contingency_table = np.vstack([
        reference_counts.to_numpy(),
        current_counts.to_numpy()
    ])

    contingency_table = contingency_table[
        :, contingency_table.sum(axis=0) > 0
    ]

    if contingency_table.shape[1] < 2:
        chi2_statistic = 0.0
        p_value = 1.0

    else:
        chi2_result = chi2_contingency(
            contingency_table,
            correction=False
        )

        chi2_statistic = float(chi2_result.statistic)
        p_value = float(chi2_result.pvalue)

    # Calculate PSI using the same grouped categories.
    psi = calculate_psi(
        reference,
        current
    )

    return {
        "test_name": "Chi-square",
        "test_statistic": chi2_statistic,
        "p_value": p_value,
        "psi": psi,
        "reference_mean": None,
        "current_mean": None
    }



# --------------------------------------------------
# FEATURE DETECTION
# --------------------------------------------------

def detect_batch_drift(
    reference_df,
    current_df,
    scenario,
    batch_number,
    numeric_features,
    categorical_features
):

    batch_results = []

    for feature in numeric_features:

        result = analyze_numeric_feature(
            reference_df[feature],
            current_df[feature]
        )

        batch_results.append({
            "scenario": scenario,
            "batch": batch_number,
            "feature": feature,
            **result
        })

    for feature in categorical_features:

        result = analyze_categorical_feature(
            reference_df[feature],
            current_df[feature]
        )

        batch_results.append({
            "scenario": scenario,
            "batch": batch_number,
            "feature": feature,
            **result
        })

    # Correct p-values across all feature tests in this batch.
    p_values = [
        result["p_value"]
        for result in batch_results
    ]

    adjusted_p_values = benjamini_hochberg(
        p_values
    )

    for result, adjusted_p in zip(
        batch_results,
        adjusted_p_values
    ):

        result["adjusted_p_value"] = float(adjusted_p)

        result["statistical_drift"] = (
            adjusted_p < SIGNIFICANCE_LEVEL
        )

        psi = result["psi"]

        if psi < PSI_LOW:
            severity = "Low"
        elif psi < PSI_HIGH:
            severity = "Moderate"
        else:
            severity = "High"

        result["psi_severity"] = severity

        result["psi_drift"] = (
            psi >= PSI_HIGH
        )

        result["drift_detected"] = (
            result["statistical_drift"]
            or result["psi_drift"]
        )

    return batch_results


# --------------------------------------------------
# MAIN DETECTION PIPELINE
# --------------------------------------------------

def run_drift_detection():

    print("\nLOADING REFERENCE DATA")
    print("=" * 65)

    reference_df = pd.read_csv(
        REFERENCE_FILE
    )

    feature_columns = [
        column
        for column in reference_df.columns
        if column != TARGET_COLUMN
    ]

    numeric_features = (
        reference_df[feature_columns]
        .select_dtypes(include=["number"])
        .columns.tolist()
    )

    categorical_features = [
        column
        for column in feature_columns
        if column not in numeric_features
    ]

    print(f"Reference records: {len(reference_df)}")
    print(f"Numeric features: {len(numeric_features)}")
    print(f"Categorical features: {len(categorical_features)}")

    all_results = []

    for scenario in SCENARIOS:

        print(f"\nPROCESSING SCENARIO: {scenario}")
        print("=" * 65)

        scenario_dir = EXPERIMENT_DIR / scenario

        for batch_number in range(1, 11):

            batch_file = (
                scenario_dir
                / f"batch_{batch_number:02d}.csv"
            )

            current_df = pd.read_csv(
                batch_file
            )

            results = detect_batch_drift(
                reference_df=reference_df,
                current_df=current_df,
                scenario=scenario,
                batch_number=batch_number,
                numeric_features=numeric_features,
                categorical_features=categorical_features
            )

            all_results.extend(results)

            detected_features = sum(
                result["drift_detected"]
                for result in results
            )

            print(
                f"Batch {batch_number:02d}: "
                f"{detected_features}/{len(results)} "
                f"features flagged"
            )

    # --------------------------------------------------
    # SAVE DETAILED RESULTS
    # --------------------------------------------------

    results_df = pd.DataFrame(all_results)

    detailed_file = (
        REPORT_DIR / "drift_detection_results.csv"
    )

    results_df.to_csv(
        detailed_file,
        index=False
    )

    # --------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------

    summary_df = (
        results_df
        .groupby(["scenario", "batch"])
        .agg(
            features_tested=("feature", "count"),
            features_detected=("drift_detected", "sum"),
            statistical_detections=("statistical_drift", "sum"),
            high_psi_features=(
                "psi_drift",
                "sum"
            ),
            average_psi=("psi", "mean")
        )
        .reset_index()
    )

    summary_file = (
        REPORT_DIR / "drift_detection_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False
    )

    print("\nDRIFT DETECTION SUMMARY")
    print("=" * 90)
    print(summary_df.to_string(index=False))

    print("\nFILES SAVED")
    print("=" * 65)
    print(detailed_file)
    print(summary_file)

    print("\nDRIFT DETECTION COMPLETED")


if __name__ == "__main__":
    run_drift_detection()
