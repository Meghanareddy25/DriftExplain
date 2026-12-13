
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "adult_income.csv"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

def inspect_dataset():
    print("Loading Adult Income dataset...")
    df = pd.read_csv(DATA_FILE)

    # Normalize target labels
    df["income"] = (
        df["income"]
        .astype("string")
        .str.strip()
        .str.replace(r"\.$", "", regex=True)
    )

    report = []

    report.append("ADULT INCOME DATASET PROFILE")
    report.append("=" * 60)

    # Basic information
    report.append("\n1. DATASET OVERVIEW")
    report.append(f"Rows: {df.shape[0]}")
    report.append(f"Columns: {df.shape[1]}")
    report.append(f"Duplicate rows: {df.duplicated().sum()}")

    # Data types
    report.append("\n2. COLUMN DATA TYPES")
    report.append(str(df.dtypes))

    # Missing values
    report.append("\n3. MISSING VALUES")
    missing = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (df.isnull().mean() * 100).round(2)
    })
    report.append(str(missing[missing["Missing Count"] > 0]))

    # Numerical statistics
    report.append("\n4. NUMERICAL FEATURE STATISTICS")
    report.append(str(df.describe().round(2).T))

    # Categorical distributions
    report.append("\n5. CATEGORICAL FEATURE DISTRIBUTIONS")

    categorical_columns = df.select_dtypes(
        include=["object", "str", "category"]
    ).columns

    for column in categorical_columns:
        report.append(f"\n{column}")
        report.append(str(df[column].value_counts(dropna=False).head(10)))

    # Target distribution
    report.append("\n6. TARGET DISTRIBUTION")
    report.append(str(df["income"].value_counts(dropna=False)))
    report.append(
        str((df["income"].value_counts(normalize=True) * 100).round(2))
    )

    # Save report
    output_file = REPORT_DIR / "dataset_profile.txt"
    output_file.write_text("\n".join(report), encoding="utf-8")

    print("\nDataset inspection completed!")
    print(f"Report saved to: {output_file}")

    print("\nTARGET DISTRIBUTION")
    print(df["income"].value_counts(normalize=True).mul(100).round(2))

    print("\nMISSING VALUES")
    print(missing[missing["Missing Count"] > 0])

if __name__ == "__main__":
    inspect_dataset()
