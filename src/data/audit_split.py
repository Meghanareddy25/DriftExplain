
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"

train = pd.read_csv(DATA_DIR / "adult_train.csv")
test = pd.read_csv(DATA_DIR / "adult_test.csv")

# Generate a stable hash for each complete record
train_hashes = pd.util.hash_pandas_object(train, index=False)
test_hashes = pd.util.hash_pandas_object(test, index=False)

train_unique = set(train_hashes)
test_unique = set(test_hashes)

overlap = train_unique.intersection(test_unique)

print("TRAIN/TEST DUPLICATE LEAKAGE AUDIT")
print("=" * 45)
print(f"Training records: {len(train)}")
print(f"Testing records: {len(test)}")
print(f"Unique training records: {len(train_unique)}")
print(f"Unique testing records: {len(test_unique)}")
print(f"Matching record signatures across splits: {len(overlap)}")

if overlap:
    print("\nWARNING: Identical records occur in both splits.")
else:
    print("\nNo identical records found across splits.")
