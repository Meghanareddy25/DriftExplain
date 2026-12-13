
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = (
    PROJECT_ROOT
    / "src"
    / "models"
    / "random_forest_baseline.joblib"
)

TEST_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "adult_test.csv"
)

EXPERIMENT_DIR = (
    PROJECT_ROOT / "data" / "experiments"
)

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SCENARIOS = [
    "no_drift",
    "sudden_drift"
]

TARGET_COLUMN = "income"
POSITIVE_CLASS = ">50K"


# --------------------------------------------------
# TARGET NORMALIZATION
# --------------------------------------------------

def normalize_target(values):

    return (
        values.astype("string")
        .str.strip()
        .str.replace(r"\.$", "", regex=True)
    )


# --------------------------------------------------
# MODEL PERFORMANCE EVALUATION
# --------------------------------------------------

def evaluate_model(model, df, scenario, batch_number):

    X = df.drop(columns=[TARGET_COLUMN])

    y_true = normalize_target(
        df[TARGET_COLUMN]
    ).astype(str)

    # Fixed baseline model predictions
    y_pred = model.predict(X)

    # Probability for the positive class
    probabilities = model.predict_proba(X)

    model_classes = [
        str(label) for label in model.classes_
    ]

    if POSITIVE_CLASS not in model_classes:
        raise ValueError(
            f"Positive class {POSITIVE_CLASS} "
            f"not found in model classes: {model_classes}"
        )

    positive_index = model_classes.index(
        POSITIVE_CLASS
    )

    positive_probabilities = probabilities[
        :, positive_index
    ]

    # Classification metrics
    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        pos_label=POSITIVE_CLASS,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label=POSITIVE_CLASS,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label=POSITIVE_CLASS,
        zero_division=0
    )

    # ROC-AUC requires both classes in the batch
    if y_true.nunique() == 2:

        roc_auc = roc_auc_score(
            (y_true == POSITIVE_CLASS).astype(int),
            positive_probabilities
        )

    else:
        roc_auc = np.nan

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=["<=50K", ">50K"]
    ).ravel()

    actual_positive_rate = (
        (y_true == POSITIVE_CLASS).mean() * 100
    )

    predicted_positive_rate = (
        (y_pred == POSITIVE_CLASS).mean() * 100
    )

    return {
        "scenario": scenario,
        "batch": batch_number,
        "records": len(df),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "actual_positive_rate": actual_positive_rate,
        "predicted_positive_rate": predicted_positive_rate,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }


# --------------------------------------------------
# MAIN MONITORING PIPELINE
# --------------------------------------------------

def run_performance_monitoring():

    print("\nLOADING FIXED BASELINE MODEL")
    print("=" * 65)

    model = joblib.load(MODEL_FILE)

    print(f"Model loaded from: {MODEL_FILE}")
    print(f"Model classes: {model.classes_}")

    all_results = []

    # --------------------------------------------------
    # FULL HOLDOUT BASELINE
    # --------------------------------------------------

    print("\nEVALUATING ORIGINAL TEST HOLDOUT")
    print("=" * 65)

    original_test_df = pd.read_csv(TEST_FILE)

    baseline_result = evaluate_model(
        model=model,
        df=original_test_df,
        scenario="baseline_holdout",
        batch_number=0
    )

    all_results.append(baseline_result)

    print(
        f"Original holdout accuracy: "
        f"{baseline_result['accuracy']:.4f}"
    )

    print(
        f"Original holdout F1: "
        f"{baseline_result['f1_score']:.4f}"
    )

    print(
        f"Original holdout ROC-AUC: "
        f"{baseline_result['roc_auc']:.4f}"
    )

    # --------------------------------------------------
    # BATCH-LEVEL EVALUATION
    # --------------------------------------------------

    for scenario in SCENARIOS:

        print(f"\nPROCESSING SCENARIO: {scenario}")
        print("=" * 65)

        scenario_dir = EXPERIMENT_DIR / scenario

        for batch_number in range(1, 11):

            batch_file = (
                scenario_dir
                / f"batch_{batch_number:02d}.csv"
            )

            batch_df = pd.read_csv(batch_file)

            result = evaluate_model(
                model=model,
                df=batch_df,
                scenario=scenario,
                batch_number=batch_number
            )

            all_results.append(result)

            print(
                f"Batch {batch_number:02d} | "
                f"Accuracy: {result['accuracy']:.4f} | "
                f"Precision: {result['precision']:.4f} | "
                f"Recall: {result['recall']:.4f} | "
                f"F1: {result['f1_score']:.4f} | "
                f"ROC-AUC: {result['roc_auc']:.4f}"
            )

    # --------------------------------------------------
    # SAVE DETAILED RESULTS
    # --------------------------------------------------

    results_df = pd.DataFrame(all_results)

    detailed_file = (
        REPORT_DIR / "model_performance_results.csv"
    )

    results_df.to_csv(
        detailed_file,
        index=False
    )

    # --------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------

    summary_df = (
        results_df[
            results_df["scenario"] != "baseline_holdout"
        ]
        .groupby("scenario")
        .agg(
            batches=("batch", "count"),
            average_accuracy=("accuracy", "mean"),
            average_precision=("precision", "mean"),
            average_recall=("recall", "mean"),
            average_f1=("f1_score", "mean"),
            average_roc_auc=("roc_auc", "mean")
        )
        .reset_index()
    )

    summary_file = (
        REPORT_DIR / "model_performance_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False
    )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\nMODEL PERFORMANCE SUMMARY")
    print("=" * 100)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nFILES SAVED")
    print("=" * 65)
    print(detailed_file)
    print(summary_file)

    print("\nMODEL PERFORMANCE MONITORING COMPLETED")


if __name__ == "__main__":
    run_performance_monitoring()
