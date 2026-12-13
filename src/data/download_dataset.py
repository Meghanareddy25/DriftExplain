
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset storage location
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RAW_DATA_DIR / "adult_income.csv"


def download_adult_dataset():
    """Download the UCI Adult Income dataset and save it locally."""

    print("Downloading UCI Adult Income dataset...")

    adult = fetch_ucirepo(id=2)

    features = adult.data.features
    targets = adult.data.targets

    # Combine predictors and target
    dataset = pd.concat([features, targets], axis=1)

    # Save original dataset
    dataset.to_csv(OUTPUT_FILE, index=False)

    print("\nDataset downloaded successfully!")
    print(f"Saved to: {OUTPUT_FILE}")
    print(f"Dataset shape: {dataset.shape}")

    print("\nColumn names:")
    print(dataset.columns.tolist())

    print("\nMissing values:")
    print(dataset.isnull().sum())

    print("\nFirst five records:")
    print(dataset.head())


if __name__ == "__main__":
    download_adult_dataset()
    