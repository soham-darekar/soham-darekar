import numpy as np
import pandas as pd

from src.data_processing import FEATURE_COLUMNS, TARGET_COLUMN, prepare_evaluation_data, prepare_prediction_data


def _positive_class_values(values, classes):
    values = np.asarray(values)
    if values.ndim == 3:
        positive_index = list(classes).index("Yes")
        values = values[:, :, positive_index]
    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP output shape: {values.shape}.")
    return values


def _base_feature_name(transformed_name):
    name = str(transformed_name).split("__", 1)[-1]
    for feature in sorted(FEATURE_COLUMNS, key=len, reverse=True):
        if name == feature or name.startswith(f"{feature}_"):
            return feature
    return name


def explain_customer(model_bundle, frame, row_index, sample_size=80, background_size=40):
    if TARGET_COLUMN in frame.columns:
        features, _, _, warnings = prepare_evaluation_data(frame)
    else:
        features, _, warnings = prepare_prediction_data(frame)
    if frame.empty:
        raise ValueError("Upload at least one customer row before generating SHAP insights.")
    if row_index not in frame.index:
        raise IndexError(f"Customer row {row_index!r} is not present in the dataset.")

    pipeline = model_bundle["pipeline"]
    preprocessing = pipeline.named_steps["preprocessing"]
    classifier = pipeline.named_steps["classifier"]
    transformed = preprocessing.transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=float)
    feature_names = preprocessing.get_feature_names_out()

    row_position = int(np.flatnonzero(frame.index == row_index)[0])
    selected = transformed[row_position : row_position + 1]
    sample_count = min(sample_size, len(transformed))
    sample_positions = np.linspace(
        0, len(transformed) - 1, num=sample_count, dtype=int
    )
    sample = transformed[sample_positions]
    background = sample[: min(background_size, len(sample))]

    import shap

    explainer = shap.Explainer(
        classifier,
        background,
        feature_names=list(feature_names),
    )
    explanation = explainer(sample)
    local_explanation = explainer(selected)
    global_values = _positive_class_values(explanation.values, classifier.classes_)
    local_values = _positive_class_values(local_explanation.values, classifier.classes_)[0]

    global_groups = {}
    for feature_name, feature_value in zip(feature_names, np.mean(np.abs(global_values), axis=0)):
        base_name = _base_feature_name(feature_name)
        global_groups[base_name] = global_groups.get(base_name, 0.0) + float(feature_value)
    global_importance = pd.DataFrame(
        [
            {"Feature": feature, "Mean |SHAP|": value}
            for feature, value in global_groups.items()
        ]
    ).sort_values("Mean |SHAP|", ascending=False, ignore_index=True)

    local_groups = {}
    for feature_name, contribution in zip(feature_names, local_values):
        base_name = _base_feature_name(feature_name)
        local_groups[base_name] = local_groups.get(base_name, 0.0) + float(contribution)
    customer = frame.loc[row_index]
    local_importance = pd.DataFrame(
        [
            {
                "Feature": feature,
                "SHAP value": value,
                "Direction": "Higher churn score" if value >= 0 else "Lower churn score",
                "Customer value": str(customer.get(feature, "Unavailable")),
            }
            for feature, value in local_groups.items()
        ]
    )
    local_importance["Absolute SHAP"] = local_importance["SHAP value"].abs()
    local_importance = local_importance.sort_values(
        "Absolute SHAP", ascending=False, ignore_index=True
    )
    probability = float(
        pipeline.predict_proba(features.iloc[[row_position]])[
            0, list(classifier.classes_).index("Yes")
        ]
    )
    return {
        "global_importance": global_importance,
        "local_importance": local_importance,
        "churn_probability": probability,
        "warnings": warnings,
    }
