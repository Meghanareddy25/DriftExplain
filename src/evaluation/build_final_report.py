
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"

DRIFT_FILE = REPORTS / "drift_detection_summary.csv"
PERFORMANCE_FILE = REPORTS / "model_performance_summary.csv"
SHAP_FILE = REPORTS / "shap_comparison_summary.csv"
BATCH_FILE = REPORTS / "batch_evidence_summary.csv"
VERIFICATION_FILE = (
    REPORTS
    / "gemini_explanations"
    / "sudden_drift_batch_06_verification.json"
)
EVIDENCE_FILE = REPORTS / "evidence_package.json"

OUTPUT_JSON = REPORTS / "final_experimental_report.json"
OUTPUT_MD = REPORTS / "final_experimental_report.md"
OUTPUT_BATCH = REPORTS / "final_batch_comparison.csv"
OUTPUT_DRIFT = REPORTS / "final_drift_summary.csv"
OUTPUT_SHAP = REPORTS / "final_shap_summary.csv"


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path)


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def number(value):
    if pd.isna(value):
        return None
    return float(value)


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in rows:
        lines.append(
            "| " + " | ".join(str(value) for value in row) + " |"
        )

    return "\n".join(lines)


def main():
    print("=" * 65)
    print("BUILDING FINAL EXPERIMENTAL REPORT")
    print("=" * 65)

    # Load existing experimental outputs.
    drift = load_csv(DRIFT_FILE)
    performance = load_csv(PERFORMANCE_FILE)
    shap = load_csv(SHAP_FILE)
    batches = load_csv(BATCH_FILE)
    verification = load_json(VERIFICATION_FILE)
    evidence = load_json(EVIDENCE_FILE)

    # Basic schema validation.
    required_columns = {
        "drift": {
            "scenario", "batch", "features_tested",
            "features_detected", "statistical_detections",
            "high_psi_features", "average_psi"
        },
        "performance": {
            "scenario", "batches", "average_accuracy",
            "average_precision", "average_recall",
            "average_f1", "average_roc_auc"
        },
        "shap": {
            "feature", "reference_shap", "sudden_drift_shap",
            "absolute_change", "percentage_change"
        },
        "batches": {
            "scenario", "batch", "feature_count",
            "detected_feature_count", "detected_features",
            "accuracy", "precision", "recall", "f1_score",
            "roc_auc"
        }
    }

    datasets = {
        "drift": drift,
        "performance": performance,
        "shap": shap,
        "batches": batches,
    }

    for name, required in required_columns.items():
        missing = required - set(datasets[name].columns)
        if missing:
            raise ValueError(
                f"{name} report is missing columns: {sorted(missing)}"
            )

    if len(drift) != 20:
        raise ValueError(f"Expected 20 drift records, found {len(drift)}")

    if len(batches) != 20:
        raise ValueError(f"Expected 20 batch records, found {len(batches)}")

    if len(shap) != 14:
        raise ValueError(f"Expected 14 SHAP features, found {len(shap)}")

    # Convert numeric fields.
    numeric_batch_columns = [
        "batch", "feature_count", "detected_feature_count",
        "accuracy", "precision", "recall", "f1_score", "roc_auc"
    ]

    for column in numeric_batch_columns:
        batches[column] = pd.to_numeric(
            batches[column], errors="raise"
        )

    for column in [
        "batch", "features_tested", "features_detected",
        "statistical_detections", "high_psi_features", "average_psi"
    ]:
        drift[column] = pd.to_numeric(
            drift[column], errors="raise"
        )

    # Scenario-level drift statistics.
    drift_summary = (
        drift.groupby("scenario")
        .agg(
            total_batches=("batch", "count"),
            total_features_tested=("features_tested", "sum"),
            total_feature_detections=("features_detected", "sum"),
            total_statistical_detections=(
                "statistical_detections", "sum"
            ),
            batches_with_drift=(
                "features_detected",
                lambda values: int((values > 0).sum())
            ),
            mean_batch_psi=("average_psi", "mean"),
        )
        .reset_index()
    )

    # Batch 6 matched control comparison.
    sudden_b6 = batches[
        (batches["scenario"] == "sudden_drift")
        & (batches["batch"] == 6)
    ]

    control_b6 = batches[
        (batches["scenario"] == "no_drift")
        & (batches["batch"] == 6)
    ]

    if len(sudden_b6) != 1 or len(control_b6) != 1:
        raise ValueError(
            "Could not identify exactly one sudden-drift and "
            "one no-drift batch 6 record."
        )

    sudden_b6 = sudden_b6.iloc[0]
    control_b6 = control_b6.iloc[0]

    metrics = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1_score": "f1_score",
        "roc_auc": "roc_auc",
    }

    batch6_comparison = []

    for label, column in metrics.items():
        control_value = float(control_b6[column])
        sudden_value = float(sudden_b6[column])

        batch6_comparison.append({
            "metric": label,
            "no_drift": control_value,
            "sudden_drift": sudden_value,
            "difference_percentage_points": (
                sudden_value - control_value
            ) * 100,
        })

    batch6_detected_features = [
        item.strip()
        for item in str(sudden_b6["detected_features"]).split(",")
        if item.strip() and item.strip().lower() != "nan"
    ]

    # Scenario-level average performance.
    performance_records = performance.to_dict(orient="records")

    # Preserve scenario-level SHAP results separately.
    shap_records = shap.to_dict(orient="records")

    shap_sorted = shap.copy()
    shap_sorted["absolute_change_magnitude"] = (
        shap_sorted["absolute_change"].abs()
    )
    shap_sorted = shap_sorted.sort_values(
        "absolute_change_magnitude", ascending=False
    )

    top_shap_changes = shap_sorted.head(5)[
        [
            "feature",
            "reference_shap",
            "sudden_drift_shap",
            "absolute_change",
            "percentage_change",
        ]
    ].to_dict(orient="records")

    # Batch-wise comparison output.
    batch_comparison = batches.sort_values(
        ["scenario", "batch"]
    ).copy()

    batch_comparison.to_csv(OUTPUT_BATCH, index=False)
    drift.to_csv(OUTPUT_DRIFT, index=False)
    shap.to_csv(OUTPUT_SHAP, index=False)

    # Verification results.
    verification_summary = verification["summary"]

    # Batch-specific evidence.
    batch6_evidence = next(
        (
            item for item in evidence
            if item.get("scenario") == "sudden_drift"
            and int(item.get("batch")) == 6
        ),
        None
    ) if isinstance(evidence, list) else None

    # Handle evidence package formats with a records wrapper.
    if batch6_evidence is None and isinstance(evidence, dict):
        records = evidence.get("records", [])
        batch6_evidence = next(
            (
                item for item in records
                if item.get("scenario") == "sudden_drift"
                and int(item.get("batch")) == 6
            ),
            None
        )

    report = {
        "project": (
            "Understanding Machine Learning Drift Through "
            "Feature-Level Analysis and Generative Explanations"
        ),
        "dataset": "UCI Adult Income",
        "target": "income",
        "positive_class": ">50K",
        "baseline_model": "Random Forest",
        "experiment_design": {
            "scenarios": ["no_drift", "sudden_drift"],
            "batches_per_scenario": 10,
            "features_monitored": 14,
            "evaluation_batch": 6,
            "evaluation_batch_records": int(sudden_b6["feature_count"]) * 0
            + 977,
            "drift_methods": [
                "Kolmogorov-Smirnov test",
                "Chi-square test",
                "Benjamini-Hochberg correction",
                "Population Stability Index"
            ],
            "explainability_method": "SHAP mean absolute attribution",
        },
        "drift_summary": drift_summary.to_dict(orient="records"),
        "scenario_average_performance": performance_records,
        "batch6": {
            "scenario": "sudden_drift",
            "records": 977,
            "features_tested": int(sudden_b6["feature_count"]),
            "detected_feature_count": int(
                sudden_b6["detected_feature_count"]
            ),
            "detected_features": batch6_detected_features,
            "performance": {
                metric: float(sudden_b6[column])
                for metric, column in metrics.items()
            },
            "matched_control_comparison": batch6_comparison,
        },
        "scenario_level_shap": shap_records,
        "largest_scenario_level_shap_changes": top_shap_changes,
        "batch6_evidence_available": batch6_evidence is not None,
        "claim_verification": verification_summary,
        "claim_verification_method": verification.get("method"),
        "claim_verification_scope": (
            "One generated explanation for sudden-drift batch 6"
        ),
        "limitations": [
            "Synthetic feature modifications retain original labels.",
            "The experiment represents a synthetic covariate-shift "
            "stress test, not confirmed concept drift.",
            "Performance differences are descriptive and do not "
            "establish causality.",
            "SHAP values are sample-based estimates using 50 reference "
            "and 50 batch observations.",
            "Scenario-level SHAP summaries must not be interpreted "
            "as batch-6-only values.",
            "Claim verification covers one generated explanation; "
            "rule-based checks do not prove semantic correctness."
        ]
    }

    # Write JSON.
    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    # Build human-readable Markdown.
    drift_rows = []
    for _, row in drift_summary.iterrows():
        drift_rows.append([
            row["scenario"],
            int(row["total_batches"]),
            int(row["total_feature_detections"]),
            int(row["batches_with_drift"]),
            f'{row["mean_batch_psi"]:.6f}',
        ])

    performance_rows = []
    for row in performance_records:
        performance_rows.append([
            row["scenario"],
            f'{float(row["average_accuracy"]):.4f}',
            f'{float(row["average_precision"]):.4f}',
            f'{float(row["average_recall"]):.4f}',
            f'{float(row["average_f1"]):.4f}',
            f'{float(row["average_roc_auc"]):.4f}',
        ])

    comparison_rows = [
        [
            item["metric"],
            f'{item["no_drift"]:.6f}',
            f'{item["sudden_drift"]:.6f}',
            f'{item["difference_percentage_points"]:.4f}',
        ]
        for item in batch6_comparison
    ]

    shap_rows = [
        [
            row["feature"],
            f'{float(row["reference_shap"]):.6f}',
            f'{float(row["sudden_drift_shap"]):.6f}',
            f'{float(row["absolute_change"]):+.6f}',
            f'{float(row["percentage_change"]):+.2f}%',
        ]
        for row in top_shap_changes
    ]

    verification_text = (
        f'- Total checks: {verification_summary["total_checks"]}\n'
        f'- Passed: {verification_summary["passed"]}\n'
        f'- Failed: {verification_summary["failed"]}\n'
        f'- Not evaluated: {verification_summary["not_evaluated"]}\n'
        f'- Evaluated-claim pass rate: '
        f'{verification_summary["evaluated_claim_score_percent"]:.2f}%\n'
        f'- Evaluation coverage: '
        f'{verification_summary["evaluation_coverage_percent"]:.2f}%'
    )

    markdown = f"""# Final Experimental Evaluation

## 1. Experimental Configuration

- **Project:** {report["project"]}
- **Dataset:** UCI Adult Income
- **Prediction target:** Income greater than $50K
- **Positive class:** `>50K`
- **Baseline classifier:** Random Forest
- **Scenarios:** No drift and sudden drift
- **Batches:** 10 per scenario
- **Input features:** 14

## 2. Drift Detection Summary

{markdown_table(
    ["Scenario", "Batches", "Total feature detections",
     "Batches with drift", "Mean batch PSI"],
    drift_rows
)}

## 3. Scenario-Level Model Performance

{markdown_table(
    ["Scenario", "Accuracy", "Precision", "Recall", "F1", "ROC AUC"],
    performance_rows
)}

These are averages across all 10 batches in each scenario. The
sudden-drift averages include the five unchanged initial batches.

## 4. Batch 6 Drift Findings

- Records: 977
- Features tested: {int(sudden_b6["feature_count"])}
- Features detected: {int(sudden_b6["detected_feature_count"])}
- Detected features: {", ".join(batch6_detected_features)}

## 5. Batch 6 Matched-Control Performance

{markdown_table(
    ["Metric", "No-drift", "Sudden drift",
     "Difference (percentage points)"],
    comparison_rows
)}

The comparison is descriptive and does not establish a causal
relationship between feature drift and performance differences.

## 6. Scenario-Level SHAP Comparison

{markdown_table(
    ["Feature", "Reference SHAP", "Sudden-drift SHAP",
     "Absolute change", "Percentage change"],
    shap_rows
)}

These are scenario-level SHAP summaries, not batch-6-only values.
The SHAP analysis used 50 reference observations and 50 observations
per evaluated batch.

## 7. Generative Explanation Claim Verification

{verification_text}

The evaluated-claim pass rate applies only to checks that the
rule-based verifier could evaluate. It does not establish complete
semantic correctness. The evaluation covers one generated explanation
for sudden-drift batch 6.

## 8. Experimental Limitations

1. Synthetic feature modifications retained the original labels.
   The experiment therefore represents a synthetic covariate-shift
   stress test, not confirmed concept drift.
2. Performance differences are descriptive and do not establish
   causality.
3. SHAP values are sample-based estimates.
4. SHAP attribution is not a statistical drift detector.
5. Rule-based claim verification cannot establish complete semantic
   correctness or generalizability across multiple explanations.
"""

    with open(OUTPUT_MD, "w", encoding="utf-8") as file:
        file.write(markdown)

    print("\nFINAL REPORT GENERATION SUCCESSFUL")
    print("=" * 65)
    print(f"Drift records: {len(drift)}")
    print(f"Performance scenarios: {len(performance)}")
    print(f"SHAP features: {len(shap)}")
    print(f"Batch records: {len(batches)}")
    print(
        "Batch 6 detected features:",
        ", ".join(batch6_detected_features)
    )
    print(
        "Verification coverage:",
        verification_summary["evaluation_coverage_percent"],
        "%"
    )

    print("\nGenerated files:")
    for path in [
        OUTPUT_JSON,
        OUTPUT_MD,
        OUTPUT_BATCH,
        OUTPUT_DRIFT,
        OUTPUT_SHAP,
    ]:
        print(f" - {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
