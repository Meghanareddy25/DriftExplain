
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "adult_income.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "income"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def preprocess_dataset():
    print("Loading raw Adult Income dataset...")

    df = pd.read_csv(RAW_FILE)

    # 1. Normalize target labels
    df[TARGET_COLUMN] = (
        df[TARGET_COLUMN]
        .astype("string")
        .str.strip()
        .str.replace(r"\.$", "", regex=True)
    )

    # 2. Identify categorical and numerical features
    feature_columns = [
        column for column in df.columns
        if column != TARGET_COLUMN
    ]

    numerical_columns = df[feature_columns].select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = [
        column for column in feature_columns
        if column not in numerical_columns
    ]

    # 3. Handle missing categorical values
    # Keep missingness visible as its own category.
    for column in categorical_columns:
        df[column] = (
            df[column]
            .astype("string")
            .fillna("Unknown")
        )

    # 4. Inspect duplicates without deleting them
    duplicate_count = df.duplicated().sum()

    # 5. Validate target labels
    valid_labels = {"<=50K", ">50K"}

    if not set(df[TARGET_COLUMN].dropna().unique()).issubset(valid_labels):
        raise ValueError("Unexpected target labels found.")

    if df[TARGET_COLUMN].isnull().any():
        raise ValueError("Target column contains missing values.")

    # 6. Group-aware stratified train/test split
    # Identical predictor records must remain in the same split.

    X = df[feature_columns]
    y = df[TARGET_COLUMN]

    groups = pd.util.hash_pandas_object(
        X,
        index=False
    ).to_numpy()

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    train_df = df.iloc[train_indices].copy()
    test_df = df.iloc[test_indices].copy()

    # 7. Save processed datasets
    train_path = PROCESSED_DIR / "adult_train.csv"
    test_path = PROCESSED_DIR / "adult_test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    # 8. Print preprocessing summary
    print("\nPREPROCESSING COMPLETED")
    print("=" * 50)

    print(f"Total records: {len(df)}")
    print(f"Training records: {len(train_df)}")
    print(f"Testing records: {len(test_df)}")
    print(f"Duplicate records retained: {duplicate_count}")

    print("\nNumerical features:")
    print(numerical_columns)

    print("\nCategorical features:")
    print(categorical_columns)

    print("\nMissing values after preprocessing:")
    print(df.isnull().sum().sum())

    print("\nTraining target distribution:")
    print(train_df[TARGET_COLUMN].value_counts(normalize=True).round(4))

    print("\nTesting target distribution:")
    print(test_df[TARGET_COLUMN].value_counts(normalize=True).round(4))

    print("\nSaved files:")
    print(train_path)
    print(test_path)


if __name__ == "__main__":
    preprocess_dataset()
