import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODEL_DIR
from src.data_processing import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    prepare_evaluation_data,
    prepare_prediction_data,
    prepare_training_data,
)


class ModelTrainingError(ValueError):
    """An expected training or model-artifact problem."""


def build_pipeline(classifier):
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessing", preprocessing), ("classifier", classifier)])


def _training_summary(frame, labels):
    churn_counts = labels.value_counts().reindex(["No", "Yes"], fill_value=0)
    contract = pd.crosstab(frame["Contract"], labels).reindex(
        columns=["No", "Yes"], fill_value=0
    )
    tenure_bins = pd.cut(
        pd.to_numeric(frame["tenure"], errors="coerce"),
        bins=[-1, 12, 24, 36, 48, 60, 72],
        labels=["0–12", "13–24", "25–36", "37–48", "49–60", "61–72"],
    )
    tenure_summary = pd.DataFrame(
        {"tenure_group": tenure_bins, "churn": labels.eq("Yes").astype(int)}
    ).groupby("tenure_group", observed=False)["churn"].mean()
    monthly_summary = (
        pd.DataFrame(
            {
                "Churn": labels,
                "MonthlyCharges": pd.to_numeric(frame["MonthlyCharges"], errors="coerce"),
            }
        )
        .groupby("Churn", observed=True)["MonthlyCharges"]
        .mean()
    )
    return {
        "churn_distribution": [
            {"Churn": label, "Customers": int(churn_counts[label])}
            for label in ("No", "Yes")
        ],
        "contract_churn": [
            {
                "Contract": str(contract_type),
                "No": int(row.get("No", 0)),
                "Yes": int(row.get("Yes", 0)),
            }
            for contract_type, row in contract.iterrows()
        ],
        "tenure_churn": [
            {"Tenure group": str(group), "Churn rate": float(rate)}
            for group, rate in tenure_summary.dropna().items()
        ],
        "monthly_charges": [
            {"Churn": str(label), "Average monthly charges": float(value)}
            for label, value in monthly_summary.dropna().items()
        ],
    }


def _classification_metrics(actual, predicted):
    return {
        "Accuracy": float(accuracy_score(actual, predicted)),
        "Precision": float(
            precision_score(actual, predicted, pos_label="Yes", zero_division=0)
        ),
        "Recall": float(recall_score(actual, predicted, pos_label="Yes", zero_division=0)),
        "F1-score": float(f1_score(actual, predicted, pos_label="Yes", zero_division=0)),
    }, confusion_matrix(actual, predicted, labels=["No", "Yes"]).tolist()


def _churn_probabilities(pipeline, features):
    if not hasattr(pipeline, "predict_proba"):
        return None
    classifier = pipeline.named_steps["classifier"]
    class_labels = list(classifier.classes_)
    if "Yes" not in class_labels:
        return None
    return np.asarray(
        pipeline.predict_proba(features)[:, class_labels.index("Yes")], dtype=float
    )


def train_models(frame, random_state=42):
    features, labels, normalized, warnings = prepare_training_data(frame)
    try:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=max(0.2, 2 / len(labels)),
            random_state=random_state,
            stratify=labels,
        )
    except ValueError as exc:
        raise ModelTrainingError(f"Could not create a stratified train/test split: {exc}") from exc

    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }
    results = {}
    for name, classifier in classifiers.items():
        pipeline = build_pipeline(classifier)
        try:
            pipeline.fit(x_train, y_train)
            predictions = pipeline.predict(x_test)
        except (ValueError, TypeError) as exc:
            raise ModelTrainingError(f"{name} could not train on this dataset: {exc}") from exc
        metrics, matrix = _classification_metrics(y_test, predictions)
        results[name] = {
            "pipeline": pipeline,
            "metrics": metrics,
            "confusion_matrix": matrix,
        }

    best_name = max(results, key=lambda name: results[name]["metrics"]["F1-score"])
    return {
        "pipeline": results[best_name]["pipeline"],
        "selected_model": best_name,
        "feature_columns": list(FEATURE_COLUMNS),
        "comparison": [
            {"Model": name, **result["metrics"]} for name, result in results.items()
        ],
        "confusion_matrix": results[best_name]["confusion_matrix"],
        "metrics": results[best_name]["metrics"],
        "training_summary": _training_summary(normalized, labels),
        "training_rows": int(len(features)),
        "warnings": warnings,
    }


def evaluate_labeled_customers(model_bundle, frame):
    features, actual, normalized, warnings = prepare_evaluation_data(frame)
    pipeline = model_bundle["pipeline"]
    predicted = pipeline.predict(features)
    metrics, matrix = _classification_metrics(actual, predicted)
    results = normalized.copy()
    results["PredictedChurn"] = predicted
    probabilities = _churn_probabilities(pipeline, features)
    if probabilities is not None:
        results["ChurnProbability"] = probabilities
    return {
        "results": results,
        "metrics": metrics,
        "confusion_matrix": matrix,
        "warnings": warnings,
    }


def model_path(user_id, model_dir=MODEL_DIR):
    return Path(model_dir) / f"user_{int(user_id)}.joblib"


def save_model(user_id, model_bundle, model_dir=MODEL_DIR):
    path = model_path(user_id, model_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, suffix=".tmp", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        joblib.dump(model_bundle, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()
    return path


def load_model(user_id, model_dir=MODEL_DIR):
    path = model_path(user_id, model_dir)
    if not path.exists():
        return None
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or not {
        "pipeline", "feature_columns", "selected_model"
    }.issubset(bundle):
        raise ModelTrainingError("The saved model artifact is invalid. Train a new model.")
    return bundle


def predict_customers(model_bundle, frame):
    if TARGET_COLUMN in frame.columns:
        features, _, normalized, warnings = prepare_evaluation_data(frame)
    else:
        features, normalized, warnings = prepare_prediction_data(frame)
    pipeline = model_bundle["pipeline"]
    predictions = pipeline.predict(features)
    probabilities = _churn_probabilities(pipeline, features)
    results = normalized.copy()
    results["PredictedChurn"] = predictions
    if probabilities is not None:
        results["ChurnProbability"] = probabilities
    return results, warnings
