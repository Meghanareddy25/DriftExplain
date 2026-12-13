
from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "src" / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "income"

NUMERICAL_FEATURES = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week"
]

CATEGORICAL_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country"
]


def train_baseline():

    print("Loading processed datasets...")

    train_df = pd.read_csv(DATA_DIR / "adult_train.csv")
    test_df = pd.read_csv(DATA_DIR / "adult_test.csv")

    X_train = train_df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    X_test = test_df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]

    y_train = train_df[TARGET].str.strip()
    y_test = test_df[TARGET].str.strip()

    print("Preparing preprocessing pipeline...")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                "passthrough",
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            )
        ]
    )

    print("Building Random Forest model...")

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    )

    print("Training model...")

    model.fit(X_train, y_train)

    print("Evaluating model...")

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    positive_class_index = list(
        model.named_steps["classifier"].classes_
    ).index(">50K")

    positive_probabilities = probabilities[:, positive_class_index]

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, pos_label=">50K"
        ),
        "Recall": recall_score(
            y_test, predictions, pos_label=">50K"
        ),
        "F1 Score": f1_score(
            y_test, predictions, pos_label=">50K"
        ),
        "ROC-AUC": roc_auc_score(
            (y_test == ">50K").astype(int),
            positive_probabilities
        )
    }

    print("\nBASELINE MODEL RESULTS")
    print("=" * 50)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_test, predictions))

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=["<=50K", ">50K"]
    ))

    # Save trained pipeline
    model_path = MODEL_DIR / "random_forest_baseline.joblib"
    joblib.dump(model, model_path)

    # Save evaluation results
    report_path = REPORT_DIR / "baseline_metrics.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("RANDOM FOREST BASELINE EVALUATION\n")
        file.write("=" * 50 + "\n\n")

        for metric, value in metrics.items():
            file.write(f"{metric}: {value:.4f}\n")

        file.write("\nCLASSIFICATION REPORT\n")
        file.write(classification_report(y_test, predictions))

        file.write("\nCONFUSION MATRIX\n")
        file.write(str(confusion_matrix(
            y_test,
            predictions,
            labels=["<=50K", ">50K"]
        )))

    print("\nMODEL SAVED:")
    print(model_path)

    print("\nMETRICS SAVED:")
    print(report_path)


if __name__ == "__main__":
    train_baseline()
