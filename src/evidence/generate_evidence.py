
from pathlib import Path
import json
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports"

DRIFT_FILE = REPORT_DIR / "drift_detection_results.csv"
PERFORMANCE_FILE = REPORT_DIR / "model_performance_results.csv"
SHAP_FILE = REPORT_DIR / "shap_feature_importance.csv"

OUTPUT_JSON = REPORT_DIR / "evidence_package.json"
OUTPUT_CSV = REPORT_DIR / "batch_evidence_summary.csv"

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc"
]


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def parse_bool(value):
    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in {
        "true", "1", "yes"
    }


def safe_float(value):
    if pd.isna(value):
        return None

    return float(value)


def load_csv(path, required_columns):

    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found: {path}"
        )

    df = pd.read_csv(path)

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {missing}"
        )

    return df


# ============================================================
# LOAD EXPERIMENTAL RESULTS
# ============================================================

def load_experimental_data():

    print("\nLOADING EXPERIMENTAL EVIDENCE")
    print("=" * 65)

    drift_df = load_csv(
        DRIFT_FILE,
        [
            "scenario",
            "batch",
            "feature",
            "test_name",
            "p_value",
            "adjusted_p_value",
            "psi",
            "statistical_drift",
            "psi_drift",
            "drift_detected"
        ]
    )

    performance_df = load_csv(
        PERFORMANCE_FILE,
        [
            "scenario",
            "batch",
            "records",
            *METRICS
        ]
    )

    shap_df = load_csv(
        SHAP_FILE,
        [
            "scenario",
            "batch",
            "feature",
            "mean_absolute_shap"
        ]
    )

    # Normalize identifiers.
    drift_df["batch"] = pd.to_numeric(
        drift_df["batch"], errors="raise"
    ).astype(int)

    performance_df["batch"] = pd.to_numeric(
        performance_df["batch"], errors="raise"
    ).astype(int)

    shap_df["batch"] = pd.to_numeric(
        shap_df["batch"], errors="raise"
    ).astype(int)

    # Normalize boolean columns.
    for column in [
        "statistical_drift",
        "psi_drift",
        "drift_detected"
    ]:
        drift_df[column] = drift_df[column].apply(parse_bool)

    print(f"Drift records: {len(drift_df)}")
    print(f"Performance records: {len(performance_df)}")
    print(f"SHAP records: {len(shap_df)}")

    return drift_df, performance_df, shap_df


# ============================================================
# VALIDATE EXPERIMENTAL DATA
# ============================================================

def validate_data(drift_df, performance_df, shap_df):

    print("\nVALIDATING INPUT DATA")
    print("=" * 65)

    if drift_df.duplicated(
        ["scenario", "batch", "feature"]
    ).any():
        raise ValueError(
            "Duplicate drift records found."
        )

    if performance_df.duplicated(
        ["scenario", "batch"]
    ).any():
        raise ValueError(
            "Duplicate performance records found."
        )

    if shap_df.duplicated(
        ["scenario", "batch", "feature"]
    ).any():
        raise ValueError(
            "Duplicate SHAP records found."
        )

    reference = shap_df[
        shap_df["scenario"] == "reference"
    ]

    if reference["feature"].duplicated().any():
        raise ValueError(
            "Duplicate reference SHAP features found."
        )

    reference_features = set(reference["feature"])

    if len(reference_features) != 14:
        raise ValueError(
            f"Expected 14 reference features, "
            f"found {len(reference_features)}."
        )

    sudden_shap = shap_df[
        shap_df["scenario"] == "sudden_drift"
    ]

    for batch in range(6, 11):

        batch_features = set(
            sudden_shap[
                sudden_shap["batch"] == batch
            ]["feature"]
        )

        if batch_features != reference_features:
            raise ValueError(
                f"SHAP feature mismatch in batch {batch}."
            )

    print("Duplicate checks passed.")
    print("Reference SHAP feature validation passed.")
    print("Sudden drift SHAP validation passed.")


# ============================================================
# REFERENCE SHAP LOOKUP
# ============================================================

def create_reference_shap_lookup(shap_df):

    reference = shap_df[
        shap_df["scenario"] == "reference"
    ]

    return dict(
        zip(
            reference["feature"],
            reference["mean_absolute_shap"]
        )
    )


# ============================================================
# PERFORMANCE COMPARISON
# ============================================================

def get_performance_evidence(
    performance_df,
    scenario,
    batch
):

    current = performance_df[
        (performance_df["scenario"] == scenario)
        & (performance_df["batch"] == batch)
    ]

    if len(current) != 1:
        raise ValueError(
            f"Expected one performance record for "
            f"{scenario}, batch {batch}."
        )

    current = current.iloc[0]

    result = {
        "scenario": scenario,
        "batch": int(batch),
        "records": int(current["records"]),
        "metrics": {
            metric: safe_float(current[metric])
            for metric in METRICS
        }
    }

    # Compare sudden drift against the same no-drift batch.
    if scenario == "sudden_drift":

        control = performance_df[
            (performance_df["scenario"] == "no_drift")
            & (performance_df["batch"] == batch)
        ]

        if len(control) != 1:
            raise ValueError(
                f"Missing matched no-drift batch {batch}."
            )

        control = control.iloc[0]

        differences = {}

        for metric in METRICS:

            differences[metric] = {
                "no_drift": safe_float(control[metric]),
                "sudden_drift": safe_float(current[metric]),
                "difference_percentage_points": (
                    float(current[metric] - control[metric]) * 100
                )
            }

        result["matched_control_comparison"] = differences

    return result


# ============================================================
# FEATURE-LEVEL EVIDENCE
# ============================================================

def build_feature_evidence(
    drift_batch,
    shap_batch,
    reference_shap
):

    feature_records = []

    for _, row in drift_batch.iterrows():

        feature = row["feature"]

        current_shap = None
        reference_value = reference_shap.get(feature)

        if shap_batch is not None:
            matched = shap_batch[
                shap_batch["feature"] == feature
            ]

            if len(matched) == 1:
                current_shap = float(
                    matched.iloc[0]["mean_absolute_shap"]
                )

        shap_evidence = None

        if (
            reference_value is not None
            and current_shap is not None
        ):

            shap_evidence = {
                "reference_mean_absolute_shap": float(
                    reference_value
                ),
                "batch_mean_absolute_shap": current_shap,
                "absolute_change": (
                    current_shap - float(reference_value)
                ),
                "interpretation": (
                    "Change in average absolute model attribution; "
                    "not a measure of statistical drift."
                )
            }

        feature_records.append({

            "feature": feature,

            "drift": {
                "test_name": str(row["test_name"]),
                "p_value": safe_float(row["p_value"]),
                "adjusted_p_value": safe_float(
                    row["adjusted_p_value"]
                ),
                "psi": safe_float(row["psi"]),
                "statistical_drift": bool(
                    row["statistical_drift"]
                ),
                "psi_drift": bool(row["psi_drift"]),
                "drift_detected": bool(
                    row["drift_detected"]
                ),
                "psi_severity": str(row["psi_severity"])
            },

            "shap": shap_evidence,

            "source": {
                "drift": "drift_detection_results.csv",
                "shap": (
                    "shap_feature_importance.csv"
                    if shap_evidence is not None
                    else None
                )
            }
        })

    return feature_records


# ============================================================
# BUILD BATCH EVIDENCE
# ============================================================

def build_batch_evidence(
    drift_df,
    performance_df,
    shap_df,
    reference_shap
):

    evidence_records = []

    scenarios = ["no_drift", "sudden_drift"]

    for scenario in scenarios:

        batches = sorted(
            drift_df[
                drift_df["scenario"] == scenario
            ]["batch"].unique()
        )

        for batch in batches:

            drift_batch = drift_df[
                (drift_df["scenario"] == scenario)
                & (drift_df["batch"] == batch)
            ]

            shap_batch = None

            matching_shap = shap_df[
                (shap_df["scenario"] == scenario)
                & (shap_df["batch"] == batch)
            ]

            if len(matching_shap) > 0:
                shap_batch = matching_shap

            features = build_feature_evidence(
                drift_batch,
                shap_batch,
                reference_shap
            )

            detected_features = [
                item["feature"]
                for item in features
                if item["drift"]["drift_detected"]
            ]

            evidence_records.append({

                "scenario": scenario,

                "batch": int(batch),

                "feature_count": len(features),

                "detected_feature_count": len(
                    detected_features
                ),

                "detected_features": detected_features,

                "feature_evidence": features,

                "performance": get_performance_evidence(
                    performance_df,
                    scenario,
                    batch
                ),

                "interpretation_constraints": [
                    "Statistical drift detection does not establish causation.",
                    "SHAP importance measures model attribution, not distribution drift.",
                    "Performance differences are descriptive comparisons.",
                    "Synthetic feature modifications retain original labels; "
                    "results represent a covariate-shift stress test."
                ]

            })

    return evidence_records


# ============================================================
# SAVE STRUCTURED EVIDENCE
# ============================================================

def save_evidence(evidence_records):

    package = {

        "project": {
            "title": (
                "Understanding Machine Learning Drift Through "
                "Feature-Level Analysis and Generative Explanations"
            ),
            "dataset": "UCI Adult Income",
            "baseline_model": "Random Forest",
            "positive_class": ">50K"
        },

        "evidence_methodology": {
            "drift_detection": [
                "Kolmogorov-Smirnov test",
                "Chi-square test",
                "Population Stability Index",
                "Benjamini-Hochberg correction"
            ],
            "performance_metrics": METRICS,
            "explainability": "SHAP mean absolute feature attribution",
            "control_comparison": (
                "Sudden-drift batches are compared with matching "
                "no-drift batches."
            )
        },

        "source_files": [
            DRIFT_FILE.name,
            PERFORMANCE_FILE.name,
            SHAP_FILE.name
        ],

        "batch_evidence": evidence_records

    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            package,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    # Create a compact batch summary CSV.
    summary_records = []

    for item in evidence_records:

        performance = item["performance"]

        summary_records.append({

            "scenario": item["scenario"],
            "batch": item["batch"],
            "feature_count": item["feature_count"],
            "detected_feature_count": (
                item["detected_feature_count"]
            ),
            "detected_features": ", ".join(
                item["detected_features"]
            ),
            "accuracy": performance["metrics"]["accuracy"],
            "precision": performance["metrics"]["precision"],
            "recall": performance["metrics"]["recall"],
            "f1_score": performance["metrics"]["f1_score"],
            "roc_auc": performance["metrics"]["roc_auc"]

        })

    summary_df = pd.DataFrame(summary_records)

    summary_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print(f"\nSaved evidence JSON: {OUTPUT_JSON}")
    print(f"Saved evidence summary: {OUTPUT_CSV}")


# ============================================================
# MAIN
# ============================================================

def main():

    drift_df, performance_df, shap_df = (
        load_experimental_data()
    )

    validate_data(
        drift_df,
        performance_df,
        shap_df
    )

    reference_shap = create_reference_shap_lookup(
        shap_df
    )

    print("\nGENERATING FEATURE-LEVEL EVIDENCE")
    print("=" * 65)

    evidence_records = build_batch_evidence(
        drift_df,
        performance_df,
        shap_df,
        reference_shap
    )

    print(
        f"Evidence records generated: "
        f"{len(evidence_records)}"
    )

    save_evidence(evidence_records)

    print("\nEVIDENCE GENERATION SUMMARY")
    print("=" * 65)

    for item in evidence_records:

        print(
            f"{item['scenario']:15s} "
            f"Batch {item['batch']:02d} | "
            f"Detected features: "
            f"{item['detected_feature_count']}/"
            f"{item['feature_count']}"
        )

    print("\nEVIDENCE GENERATION COMPLETED SUCCESSFULLY.")
    print("=" * 65)


if __name__ == "__main__":
    main()
