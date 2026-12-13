
from pathlib import Path
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = PROJECT_ROOT / "data" / "processed" / "adult_train.csv"

NO_DRIFT_DIR = PROJECT_ROOT / "data" / "experiments" / "no_drift"
SUDDEN_DRIFT_DIR = PROJECT_ROOT / "data" / "experiments" / "sudden_drift"

NUMERIC_FEATURES = ["age", "hours-per-week"]
CATEGORICAL_FEATURE = "workclass"


# --------------------------------------------------
# FEATURE SUMMARY
# --------------------------------------------------

def get_feature_summary(df):
    return {
        "age_mean": df["age"].mean(),
        "hours_mean": df["hours-per-week"].mean(),
        "private_percentage": (
            df[CATEGORICAL_FEATURE].eq("Private").mean() * 100
        )
    }


# --------------------------------------------------
# VERIFICATION
# --------------------------------------------------

def verify_scenarios():

    print("\nLOADING REFERENCE DATA")
    print("=" * 65)

    reference_df = pd.read_csv(TRAIN_FILE)

    reference_summary = get_feature_summary(reference_df)

    print(f"Reference records: {len(reference_df)}")
    print(f"Average age: {reference_summary['age_mean']:.2f}")
    print(f"Average working hours: {reference_summary['hours_mean']:.2f}")
    print(
        f"Private workclass: "
        f"{reference_summary['private_percentage']:.2f}%"
    )

    print("\nBATCH-LEVEL DRIFT VERIFICATION")
    print("=" * 65)

    print(
        f"{'Batch':<10}"
        f"{'Age Mean':<13}"
        f"{'Hours Mean':<14}"
        f"{'Private %':<13}"
        f"{'Changed Rows':<14}"
    )

    print("-" * 65)

    for batch_number in range(1, 11):

        no_drift_file = (
            NO_DRIFT_DIR / f"batch_{batch_number:02d}.csv"
        )

        sudden_drift_file = (
            SUDDEN_DRIFT_DIR / f"batch_{batch_number:02d}.csv"
        )

        no_drift_df = pd.read_csv(no_drift_file)
        sudden_df = pd.read_csv(sudden_drift_file)

        # Check whether the two scenario batches are identical
        if batch_number <= 5:
            identical = no_drift_df.equals(sudden_df)

            if not identical:
                raise AssertionError(
                    f"Unexpected difference in batch {batch_number}"
                )

        # Count rows with at least one changed feature
        changed_rows = (
            no_drift_df[NUMERIC_FEATURES + [CATEGORICAL_FEATURE]]
            != sudden_df[NUMERIC_FEATURES + [CATEGORICAL_FEATURE]]
        ).any(axis=1).sum()

        summary = get_feature_summary(sudden_df)

        print(
            f"{batch_number:<10}"
            f"{summary['age_mean']:<13.2f}"
            f"{summary['hours_mean']:<14.2f}"
            f"{summary['private_percentage']:<13.2f}"
            f"{changed_rows:<14}"
        )

        # Confirm no changes in the first five batches
        if batch_number <= 5 and changed_rows != 0:
            raise AssertionError(
                f"Unexpected drift in batch {batch_number}"
            )

        # Confirm changes in the final five batches
        if batch_number >= 6 and changed_rows == 0:
            raise AssertionError(
                f"No feature changes detected in batch {batch_number}"
            )

    print("\n" + "=" * 65)
    print("DRIFT SCENARIO VERIFICATION PASSED")
    print("Batches 1-5: No injected changes")
    print("Batches 6-10: Feature modifications confirmed")
    print("=" * 65)


if __name__ == "__main__":
    verify_scenarios()
