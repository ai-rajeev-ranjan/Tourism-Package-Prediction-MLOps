
"""
Tourism Package Prediction - Data Preparation

This script loads the registered tourism dataset, removes unnecessary
columns, performs a stratified train-test split, and saves the
prepared datasets for the model training pipeline.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------
# 1. Define Project Paths
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "tourism.csv"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. Load the Registered Dataset
# ---------------------------------------------------------

print("=" * 65)
print("TOURISM DATASET - DATA PREPARATION")
print("=" * 65)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print(f"Original dataset shape: {df.shape}")


# ---------------------------------------------------------
# 3. Clean the Dataset
# ---------------------------------------------------------

unnecessary_columns = ["Unnamed: 0", "CustomerID"]

df.drop(
    columns=unnecessary_columns,
    errors="ignore",
    inplace=True
)

print(f"Dataset shape after cleaning: {df.shape}")


# ---------------------------------------------------------
# 4. Separate Features and Target
# ---------------------------------------------------------

TARGET_COLUMN = "ProdTaken"

if TARGET_COLUMN not in df.columns:
    raise ValueError(f"Target column '{TARGET_COLUMN}' is missing.")

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

print(f"Number of features: {X.shape[1]}")
print(f"Target column: {TARGET_COLUMN}")


# ---------------------------------------------------------
# 5. Perform Stratified Train-Test Split
# ---------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")


# ---------------------------------------------------------
# 6. Save Prepared Datasets
# ---------------------------------------------------------

X_train.to_csv(ARTIFACTS_DIR / "X_train.csv", index=False)
X_test.to_csv(ARTIFACTS_DIR / "X_test.csv", index=False)

y_train.to_csv(ARTIFACTS_DIR / "y_train.csv", index=False)
y_test.to_csv(ARTIFACTS_DIR / "y_test.csv", index=False)

print("\nPrepared datasets saved successfully.")

for file_path in sorted(ARTIFACTS_DIR.glob("*.csv")):
    print(f"{file_path.name}: {file_path.stat().st_size:,} bytes")


# ---------------------------------------------------------
# 7. Display Preparation Summary
# ---------------------------------------------------------

print("\nTrain target distribution:")
print(y_train.value_counts().sort_index())

print("\nTest target distribution:")
print(y_test.value_counts().sort_index())

print("\nData preparation completed successfully.")
