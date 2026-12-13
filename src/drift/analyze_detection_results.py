
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_FILE = (
    PROJECT_ROOT / "reports" / "drift_detection_results.csv"
)

df = pd.read_csv(RESULTS_FILE)

DISPLAY_COLUMNS = [
    "batch",
    "feature",
    "test_name",
    "test_statistic",
    "p_value",
    "adjusted_p_value",
    "psi",
    "statistical_drift",
    "psi_drift",
    "drift_detected"
]

# --------------------------------------------------
# FALSE-POSITIVE INVESTIGATION
# --------------------------------------------------

print("\nNO-DRIFT BATCH 9: DETECTED FEATURES")
print("=" * 100)

no_drift_batch_9 = df[
    (df["scenario"] == "no_drift")
    & (df["batch"] == 9)
    & (df["drift_detected"])
]

if no_drift_batch_9.empty:
    print("No detected features.")
else:
    print(no_drift_batch_9[DISPLAY_COLUMNS].to_string(index=False))


# --------------------------------------------------
# SUDDEN-DRIFT FEATURE INVESTIGATION
# --------------------------------------------------

print("\nSUDDEN-DRIFT: DETECTED FEATURES")
print("=" * 100)

sudden_drift = df[
    (df["scenario"] == "sudden_drift")
    & (df["batch"] >= 6)
    & (df["drift_detected"])
]

if sudden_drift.empty:
    print("No detected features.")
else:
    print(
        sudden_drift[DISPLAY_COLUMNS]
        .sort_values(["batch", "feature"])
        .to_string(index=False)
    )


# --------------------------------------------------
# INJECTED FEATURE DETECTION CHECK
# --------------------------------------------------

print("\nINJECTED FEATURE DETECTION CHECK")
print("=" * 100)

injected_features = [
    "age",
    "hours-per-week",
    "workclass"
]

for feature in injected_features:

    detected_batches = sudden_drift.loc[
        sudden_drift["feature"] == feature,
        "batch"
    ].tolist()

    print(
        f"{feature:<20} "
        f"Detected in batches: {detected_batches}"
    )
