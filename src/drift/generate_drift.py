
from pathlib import Path
import json

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = PROJECT_ROOT / "data" / "processed" / "adult_train.csv"
TEST_FILE = PROJECT_ROOT / "data" / "processed" / "adult_test.csv"

EXPERIMENT_DIR = PROJECT_ROOT / "data" / "experiments"

RANDOM_STATE = 42
NUMBER_OF_BATCHES = 10
DRIFT_START_BATCH = 6


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

def load_datasets():
    print("Loading incoming test dataset...")

    test_df = pd.read_csv(TEST_FILE)

    print(f"Loaded {len(test_df)} incoming records.")

    return test_df


# --------------------------------------------------
# BATCH CREATION
# --------------------------------------------------


def create_batches(test_df):
    """
    Shuffle incoming test records reproducibly
    and divide them into approximately equal
    Pandas DataFrame batches.
    """

    shuffled_df = test_df.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    # Split row indices instead of splitting the DataFrame
    batch_indices = np.array_split(
        np.arange(len(shuffled_df)),
        NUMBER_OF_BATCHES
    )

    batches = [
        shuffled_df.iloc[indices].copy().reset_index(drop=True)
        for indices in batch_indices
    ]

    return batches


# --------------------------------------------------
# SUDDEN DRIFT INJECTION
# --------------------------------------------------

def inject_sudden_drift(batch, seed):
    """
    Apply controlled feature-distribution changes.

    Changes:
    1. Increase age by 8 years.
    2. Increase hours-per-week by 5 hours.
    3. Change 20% of Private workclass records
       to Self-emp-not-inc.

    Income labels remain unchanged. This is a
    synthetic covariate-shift stress test.
    """

    drifted = batch.copy()

    rng = np.random.default_rng(seed)

    # Numerical feature drift: age
    drifted["age"] = (
        drifted["age"] + 8
    ).clip(lower=17, upper=90)

    # Numerical feature drift: working hours
    drifted["hours-per-week"] = (
        drifted["hours-per-week"] + 5
    ).clip(lower=1, upper=99)

    # Categorical feature drift: workclass
    private_mask = drifted["workclass"] == "Private"

    selected_mask = (
        private_mask
        & (rng.random(len(drifted)) < 0.20)
    )

    drifted.loc[
        selected_mask,
        "workclass"
    ] = "Self-emp-not-inc"

    return drifted


# --------------------------------------------------
# SCENARIO GENERATION
# --------------------------------------------------

def save_scenario(scenario_name, batches, apply_drift=False):

    scenario_dir = EXPERIMENT_DIR / scenario_name
    scenario_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "scenario": scenario_name,
        "random_state": RANDOM_STATE,
        "number_of_batches": NUMBER_OF_BATCHES,
        "drift_start_batch": (
            DRIFT_START_BATCH if apply_drift else None
        ),
        "batches": []
    }

    print(f"\nGenerating scenario: {scenario_name}")

    for batch_number, original_batch in enumerate(
        batches, start=1
    ):

        batch = original_batch.copy()

        drift_applied = (
            apply_drift
            and batch_number >= DRIFT_START_BATCH
        )

        if drift_applied:
            batch = inject_sudden_drift(
                batch,
                seed=RANDOM_STATE + batch_number
            )

        output_file = (
            scenario_dir
            / f"batch_{batch_number:02d}.csv"
        )

        batch.to_csv(output_file, index=False)

        manifest["batches"].append({
            "batch_number": batch_number,
            "records": len(batch),
            "drift_applied": drift_applied,
            "file": output_file.name
        })

        status = (
            "DRIFT APPLIED"
            if drift_applied
            else "NO INJECTED DRIFT"
        )

        print(
            f"Batch {batch_number:02d}: "
            f"{len(batch)} records | {status}"
        )

    manifest["interpretation"] = (
        "Synthetic covariate-shift stress test. "
        "Original income labels are retained after "
        "feature modifications; performance changes "
        "must be interpreted with this limitation."
    )

    manifest_file = scenario_dir / "manifest.json"

    with open(manifest_file, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print(f"Saved scenario to: {scenario_dir}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def generate_drift_scenarios():

    test_df = load_datasets()

    print("\nDATASET INFORMATION")
    print("=" * 50)
    print(f"Incoming testing records: {len(test_df)}")

    batches = create_batches(test_df)

    print(f"Number of batches: {len(batches)}")
    print(
        "Total incoming records:",
        sum(len(batch) for batch in batches)
    )

    # Scenario 1: No injected drift
    save_scenario(
        scenario_name="no_drift",
        batches=batches,
        apply_drift=False
    )

    # Scenario 2: Sudden drift
    save_scenario(
        scenario_name="sudden_drift",
        batches=batches,
        apply_drift=True
    )

    print("\nDRIFT SCENARIO GENERATION COMPLETED")


if __name__ == "__main__":
    generate_drift_scenarios()
