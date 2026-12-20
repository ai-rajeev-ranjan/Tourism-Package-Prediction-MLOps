
"""
Tourism Package Prediction - Model Training

This script performs Random Forest hyperparameter tuning,
model evaluation, MLflow experiment tracking, and model saving.
"""

from pathlib import Path
import os
import json

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


# ---------------------------------------------------------
# 1. Define Project Paths and Configuration
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
MODEL_DIR = PROJECT_DIR / "models"
MLFLOW_DIR = PROJECT_DIR / "mlruns"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
MLFLOW_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "ProdTaken"
CLASSIFICATION_THRESHOLD = 0.40

RANDOM_STATE = 42


# ---------------------------------------------------------
# 2. Load Prepared Training and Testing Datasets
# ---------------------------------------------------------

print("=" * 65)
print("TOURISM PACKAGE PREDICTION - MODEL TRAINING")
print("=" * 65)

X_train = pd.read_csv(ARTIFACTS_DIR / "X_train.csv")
X_test = pd.read_csv(ARTIFACTS_DIR / "X_test.csv")

y_train = pd.read_csv(ARTIFACTS_DIR / "y_train.csv").squeeze("columns")
y_test = pd.read_csv(ARTIFACTS_DIR / "y_test.csv").squeeze("columns")

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")


# ---------------------------------------------------------
# 3. Identify Numerical and Categorical Features
# ---------------------------------------------------------

numerical_features = [
    "Age",
    "CityTier",
    "DurationOfPitch",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "PreferredPropertyStar",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "MonthlyIncome"
]

categorical_features = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "ProductPitched",
    "MaritalStatus",
    "Designation"
]

if set(numerical_features + categorical_features) != set(X_train.columns):
    raise ValueError("Feature columns do not match the expected schema.")


# ---------------------------------------------------------
# 4. Build the Preprocessing Pipeline
# ---------------------------------------------------------

numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])


# ---------------------------------------------------------
# 5. Define Random Forest Classification Pipeline
# ---------------------------------------------------------

rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=RANDOM_STATE))
])


# ---------------------------------------------------------
# 6. Define Hyperparameter Search
# ---------------------------------------------------------

param_distributions = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_depth": [None, 10, 20, 30],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__max_features": ["sqrt", "log2", 0.7],
    "classifier__class_weight": [
        None, "balanced", "balanced_subsample"
    ]
}

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

random_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=param_distributions,
    n_iter=20,
    scoring="f1",
    cv=cv_strategy,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)


# ---------------------------------------------------------
# 7. Train and Tune the Model
# ---------------------------------------------------------

print("\nStarting Random Forest hyperparameter tuning...")

random_search.fit(X_train, y_train)

best_model = random_search.best_estimator_

print("\nBest Hyperparameters:")
print(random_search.best_params_)

print(f"Best Cross-Validation F1 Score: {random_search.best_score_:.4f}")


# ---------------------------------------------------------
# 8. Evaluate the Tuned Model
# ---------------------------------------------------------

y_probability = best_model.predict_proba(X_test)[:, 1]

y_pred_050 = (y_probability >= 0.50).astype(int)

y_pred_040 = (
    y_probability >= CLASSIFICATION_THRESHOLD
).astype(int)


def calculate_metrics(y_true, predictions, probabilities):
    """Calculate classification evaluation metrics."""

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probabilities)
    }


metrics_050 = calculate_metrics(y_test, y_pred_050, y_probability)
metrics_040 = calculate_metrics(y_test, y_pred_040, y_probability)

print("\nEvaluation at Default Threshold (0.50):")
for metric, value in metrics_050.items():
    print(f"{metric}: {value:.4f}")

print("\nEvaluation at Selected Threshold (0.40):")
for metric, value in metrics_040.items():
    print(f"{metric}: {value:.4f}")

print("\nConfusion Matrix at Threshold 0.40:")
print(confusion_matrix(y_test, y_pred_040))

print("\nClassification Report at Threshold 0.40:")
print(classification_report(y_test, y_pred_040))


# ---------------------------------------------------------
# 9. Configure MLflow Experiment Tracking
# ---------------------------------------------------------

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

mlflow.set_tracking_uri(MLFLOW_DIR.resolve().as_uri())

EXPERIMENT_NAME = "Tourism_Package_Prediction"

mlflow.set_experiment(EXPERIMENT_NAME)


# ---------------------------------------------------------
# 10. Log Parameters, Metrics, and Model to MLflow
# ---------------------------------------------------------

with mlflow.start_run(run_name="Random_Forest_Automated_Training"):

    mlflow.log_params(random_search.best_params_)

    mlflow.log_param(
        "classification_threshold",
        CLASSIFICATION_THRESHOLD
    )

    mlflow.log_metric(
        "best_cv_f1_score",
        random_search.best_score_
    )

    for metric, value in metrics_050.items():
        mlflow.log_metric(f"default_050_{metric}", value)

    for metric, value in metrics_040.items():
        mlflow.log_metric(f"threshold_040_{metric}", value)

    model_info = mlflow.sklearn.log_model(
        sk_model=best_model,
        name="random_forest_pipeline",
        serialization_format="pickle"
    )

    print("\nMLflow experiment tracking completed.")
    print(f"MLflow Model URI: {model_info.model_uri}")


# ---------------------------------------------------------
# 11. Save the Final Model and Classification Threshold
# ---------------------------------------------------------

MODEL_PATH = MODEL_DIR / "best_model.joblib"
THRESHOLD_PATH = MODEL_DIR / "threshold.json"

joblib.dump(best_model, MODEL_PATH)

with open(THRESHOLD_PATH, "w") as file:
    json.dump(
        {"classification_threshold": CLASSIFICATION_THRESHOLD},
        file,
        indent=4
    )

print("\nFinal model saved successfully.")
print(f"Model path: {MODEL_PATH}")
print(f"Threshold path: {THRESHOLD_PATH}")
print(f"Model size: {MODEL_PATH.stat().st_size / (1024 * 1024):.2f} MB")


# ---------------------------------------------------------
# 12. Verify the Saved Model
# ---------------------------------------------------------

loaded_model = joblib.load(MODEL_PATH)

loaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

loaded_predictions = (
    loaded_probabilities >= CLASSIFICATION_THRESHOLD
).astype(int)

assert (loaded_predictions == y_pred_040).all(), (
    "Saved model predictions do not match the original model."
)

with open(THRESHOLD_PATH, "r") as file:
    saved_threshold = json.load(file)["classification_threshold"]

assert saved_threshold == CLASSIFICATION_THRESHOLD

print("\nModel verification successful.")
print("Saved model predictions match the original model.")
print(f"Verified classification threshold: {saved_threshold}")

print("\nAutomated model training completed successfully.")
