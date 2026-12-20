
# ============================================================
# TOURISM PACKAGE PREDICTION - DATA VALIDATION
# ============================================================

from pathlib import Path
import pandas as pd


# ------------------------------------------------------------
# 1. DEFINE PROJECT AND DATASET PATHS
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "tourism.csv"


# ------------------------------------------------------------
# 2. DEFINE EXPECTED DATASET COLUMNS
# ------------------------------------------------------------

EXPECTED_COLUMNS = [
    "CustomerID",
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome",
    "PitchSatisfactionScore",
    "ProductPitched",
    "NumberOfFollowups",
    "DurationOfPitch"
]


# ------------------------------------------------------------
# 3. CREATE DATA VALIDATION FUNCTION
# ------------------------------------------------------------

def validate_dataset():

    print("=" * 65)
    print("TOURISM PACKAGE PREDICTION - DATA VALIDATION")
    print("=" * 65)

    # Check whether the registered dataset exists
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    # Load the registered tourism dataset
    df = pd.read_csv(DATA_PATH)

    # Identify missing and additional columns
    missing_columns = [
        col for col in EXPECTED_COLUMNS
        if col not in df.columns
    ]

    additional_columns = [
        col for col in df.columns
        if col not in EXPECTED_COLUMNS
    ]

    # Stop validation if expected columns are missing
    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    # Validate the target variable
    if df["ProdTaken"].isna().any():
        raise ValueError(
            "Target variable contains missing values."
        )

    invalid_targets = (
        set(df["ProdTaken"].unique()) - {0, 1}
    )

    if invalid_targets:
        raise ValueError(
            f"Unexpected target values: {invalid_targets}"
        )

    # --------------------------------------------------------
    # 4. DISPLAY DATASET INFORMATION
    # --------------------------------------------------------

    print("\\n1. DATASET INFORMATION")
    print(f"Dataset Path: {DATA_PATH}")
    print(f"Number of Rows: {df.shape[0]}")
    print(f"Number of Columns: {df.shape[1]}")

    # --------------------------------------------------------
    # 5. DISPLAY COLUMN VALIDATION RESULTS
    # --------------------------------------------------------

    print("\\n2. COLUMN VALIDATION")
    print(f"Expected Columns: {len(EXPECTED_COLUMNS)}")
    print(f"Available Columns: {len(df.columns)}")
    print(f"Missing Columns: {missing_columns}")
    print(f"Additional Columns: {additional_columns}")

    # --------------------------------------------------------
    # 6. DISPLAY DATA TYPES
    # --------------------------------------------------------

    print("\\n3. COLUMN DATA TYPES")
    print(df.dtypes.to_string())

    # --------------------------------------------------------
    # 7. CHECK MISSING VALUES
    # --------------------------------------------------------

    print("\\n4. MISSING VALUE SUMMARY")
    missing_values = df.isnull().sum()
    print(missing_values.to_string())

    # --------------------------------------------------------
    # 8. CHECK DUPLICATE RECORDS
    # --------------------------------------------------------

    print("\\n5. DUPLICATE RECORDS")
    print("Duplicate Count:", df.duplicated().sum())

    # --------------------------------------------------------
    # 9. DISPLAY TARGET DISTRIBUTION
    # --------------------------------------------------------

    print("\\n6. TARGET VARIABLE DISTRIBUTION")
    print(df["ProdTaken"].value_counts(dropna=False))

    # --------------------------------------------------------
    # 10. DISPLAY STATISTICAL SUMMARY
    # --------------------------------------------------------

    print("\\n7. STATISTICAL SUMMARY")
    print(df.describe(include="all").T.to_string())

    print("\\n" + "=" * 65)
    print("DATA VALIDATION COMPLETED SUCCESSFULLY")
    print("=" * 65)

    return df


# ------------------------------------------------------------
# 11. EXECUTE VALIDATION WHEN SCRIPT RUNS DIRECTLY
# ------------------------------------------------------------

if __name__ == "__main__":
    validate_dataset()
