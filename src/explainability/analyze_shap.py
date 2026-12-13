
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "src" / "models" / "random_forest_baseline.joblib"

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "adult_train.csv"

DRIFT_DIR = PROJECT_ROOT / "data" / "experiments" / "sudden_drift"

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SAMPLE_SIZE = 50

TARGET_COLUMN = "income"
POSITIVE_CLASS = ">50K"


# ============================================================
# DATA LOADING
# ============================================================

def load_data():
    print("\nLOADING MODEL AND DATA")
    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training data not found: {TRAIN_PATH}")

    model = joblib.load(MODEL_PATH)

    reference_df = pd.read_csv(TRAIN_PATH)

    print(f"Reference records: {len(reference_df)}")
    print(f"Model classes: {model.named_steps['classifier'].classes_}")

    return model, reference_df


def prepare_features(df):
    X = df.drop(columns=[TARGET_COLUMN], errors="ignore").copy()

    # Match the preprocessing convention used during training.
    for column in X.select_dtypes(include=["object", "str"]).columns:
        X[column] = X[column].astype(str)

    return X


def sample_data(df, sample_size=SAMPLE_SIZE):
    sample_size = min(sample_size, len(df))

    return df.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)


# ============================================================
# SHAP VALUE EXTRACTION
# ============================================================

def extract_positive_class_shap(shap_values, positive_class_index):
    """
    Normalize SHAP outputs across different SHAP versions.

    Expected binary classification output:
    - list of arrays, one per class
    - 2D array
    - 3D array
    """

    if isinstance(shap_values, list):
        values = shap_values[positive_class_index]

    elif hasattr(shap_values, "values"):
        values = shap_values.values

    else:
        values = np.asarray(shap_values)

        if values.ndim == 3:
            # Common format: samples x features x classes
            if values.shape[-1] > positive_class_index:
                values = values[:, :, positive_class_index]

            # Alternative format: classes x samples x features
            elif values.shape[0] > positive_class_index:
                values = values[positive_class_index]

    values = np.asarray(values)

    if values.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output shape: {values.shape}"
        )

    return values


def aggregate_feature_importance(shap_values, transformed_feature_names):
    """
    Aggregate one-hot encoded SHAP values into their
    original input features.

    Uses mean absolute SHAP contribution.
    """

    importance = np.mean(np.abs(shap_values), axis=0)

    aggregated = {}

    for feature_name, value in zip(
        transformed_feature_names,
        importance
    ):
        # Remove ColumnTransformer prefixes.
        original_name = feature_name.split("__", 1)[-1]

        # One-hot features usually appear as:
        # workclass_Private
        # native-country_United-States
        #
        # Recover the original feature name using known
        # source columns rather than splitting category names.

        aggregated.setdefault(original_name, 0.0)
        aggregated[original_name] += float(value)

    return aggregated


def map_to_original_features(importance, original_features):
    """
    Map transformed feature names to their original columns.
    """

    result = {feature: 0.0 for feature in original_features}

    # Sort longest names first to avoid ambiguous prefix matches.
    sorted_features = sorted(
        original_features,
        key=len,
        reverse=True
    )

    for transformed_name, value in importance.items():

        matched = None

        for original_name in sorted_features:

            if transformed_name == original_name:
                matched = original_name
                break

            if transformed_name.startswith(original_name + "_"):
                matched = original_name
                break

        if matched is None:
            print(
                f"WARNING: Could not map transformed feature: "
                f"{transformed_name}"
            )
            continue

        result[matched] += value

    return result


# ============================================================
# EXPLAINABILITY ANALYSIS
# ============================================================

def calculate_shap_importance(model, df, original_features, explainer):
    X = prepare_features(df)

    # Apply the already-fitted preprocessing pipeline.
    preprocessor = model.named_steps["preprocessor"]

    from scipy import sparse

    transformed_X = preprocessor.transform(X)

    # Convert sparse matrices to dense arrays when necessary.
    if sparse.issparse(transformed_X):
        transformed_X = transformed_X.toarray()

    # Ensure SHAP receives a numeric matrix.
    transformed_X = np.asarray(
        transformed_X,
        dtype=np.float64
    )

    # Random Forest SHAP calculation.
    raw_shap_values = explainer.shap_values(transformed_X)

    classifier = model.named_steps["classifier"]

    classes = list(classifier.classes_)

    if POSITIVE_CLASS not in classes:
        raise ValueError(
            f"Positive class {POSITIVE_CLASS} not found in {classes}"
        )

    positive_index = classes.index(POSITIVE_CLASS)

    positive_shap = extract_positive_class_shap(
        raw_shap_values,
        positive_index
    )

    transformed_feature_names = preprocessor.get_feature_names_out()

    if positive_shap.shape[1] != len(transformed_feature_names):
        raise ValueError(
            "Mismatch between SHAP feature count and "
            "transformed feature names."
        )

    transformed_importance = aggregate_feature_importance(
        positive_shap,
        transformed_feature_names
    )

    original_importance = map_to_original_features(
        transformed_importance,
        original_features
    )

    return original_importance, positive_shap


# ============================================================
# VISUALIZATION
# ============================================================


def save_comparison_plot(results_df):

    # Average SHAP importance across sudden drift batches.
    comparison_df = (
        results_df
        .groupby(["scenario", "feature"], as_index=False)
        ["mean_absolute_shap"]
        .mean()
    )

    pivot = comparison_df.pivot(
        index="feature",
        columns="scenario",
        values="mean_absolute_shap"
    ).fillna(0)

    pivot = pivot.sort_values(
        by="reference",
        ascending=True
    )

    ax = pivot.plot(
        kind="barh",
        figsize=(11, 7),
        width=0.8
    )

    ax.set_title(
        "SHAP Feature Importance: Reference vs Sudden Drift"
    )

    ax.set_xlabel("Mean Absolute SHAP Value")
    ax.set_ylabel("Original Feature")

    plt.tight_layout()

    output_path = REPORT_DIR / "shap_reference_vs_sudden_drift.png"

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved comparison plot: {output_path}")

def save_top_features_plot(results_df):

    average_importance = (
        results_df.groupby("feature")["mean_absolute_shap"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
    )

    plt.figure(figsize=(10, 6))

    average_importance.plot(kind="barh")

    plt.title("Top 10 Features by Mean Absolute SHAP Value")
    plt.xlabel("Mean Absolute SHAP Value")
    plt.ylabel("Feature")

    plt.tight_layout()

    output_path = REPORT_DIR / "shap_top_10_features.png"

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved top features plot: {output_path}")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    model, reference_df = load_data()

    original_features = [
        column for column in reference_df.columns
        if column != TARGET_COLUMN
    ]

    print("\nINITIALIZING SHAP EXPLAINER")
    print("=" * 65)

    classifier = model.named_steps["classifier"]

    # Tree-path-dependent explanation uses the fitted tree
    # structure and avoids a large interventional background set.
    explainer = shap.TreeExplainer(classifier)

    print("SHAP explainer initialized.")

    # --------------------------------------------------------
    # REFERENCE DATA
    # --------------------------------------------------------

    print("\nANALYZING REFERENCE DATA")
    print("=" * 65)

    reference_sample = sample_data(reference_df)

    reference_importance, _ = calculate_shap_importance(
        model,
        reference_sample,
        original_features,
        explainer
    )

    all_results = []

    for feature, value in reference_importance.items():

        all_results.append({
            "scenario": "reference",
            "batch": 0,
            "feature": feature,
            "mean_absolute_shap": value
        })

    print("Reference SHAP analysis completed.")

    # --------------------------------------------------------
    # SUDDEN DRIFT BATCHES 6-10
    # --------------------------------------------------------

    print("\nANALYZING SUDDEN DRIFT BATCHES")
    print("=" * 65)

    for batch_number in range(6, 11):

        batch_path = (
            DRIFT_DIR / f"batch_{batch_number:02d}.csv"
        )

        if not batch_path.exists():
            raise FileNotFoundError(
                f"Missing drift batch: {batch_path}"
            )

        batch_df = pd.read_csv(batch_path)

        batch_sample = sample_data(batch_df)

        batch_importance, _ = calculate_shap_importance(
            model,
            batch_sample,
            original_features,
            explainer
        )

        for feature, value in batch_importance.items():

            all_results.append({
                "scenario": "sudden_drift",
                "batch": batch_number,
                "feature": feature,
                "mean_absolute_shap": value
            })

        print(
            f"Batch {batch_number:02d}: "
            f"SHAP analysis completed "
            f"({len(batch_sample)} samples)."
        )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_results)

    csv_path = REPORT_DIR / "shap_feature_importance.csv"

    results_df.to_csv(csv_path, index=False)

    print(f"\nSaved SHAP results: {csv_path}")

    # --------------------------------------------------------
    # FEATURE IMPORTANCE COMPARISON
    # --------------------------------------------------------

    save_comparison_plot(results_df)

    save_top_features_plot(results_df)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\nTOP FEATURES IN REFERENCE DATA")
    print("=" * 65)

    reference_top = (
        results_df[
            results_df["scenario"] == "reference"
        ]
        .sort_values(
            by="mean_absolute_shap",
            ascending=False
        )
        .head(10)
    )

    print(
        reference_top[
            ["feature", "mean_absolute_shap"]
        ].to_string(index=False)
    )

    print("\nTOP FEATURES IN SUDDEN DRIFT DATA")
    print("=" * 65)

    drift_top = (
        results_df[
            results_df["scenario"] == "sudden_drift"
        ]
        .groupby("feature")["mean_absolute_shap"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    print(drift_top.to_string())

    print("\nSHAP ANALYSIS COMPLETED SUCCESSFULLY.")
    print("=" * 65)


if __name__ == "__main__":
    main()
