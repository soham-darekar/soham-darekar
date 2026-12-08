import csv
import io
import re
from collections import Counter

import numpy as np
import pandas as pd

from src.config import MAX_UPLOAD_BYTES


TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"
NUMERIC_FEATURES = ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL_FEATURES = (
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
)
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
SUPPORTED_COLUMNS = set(FEATURE_COLUMNS) | {ID_COLUMN, TARGET_COLUMN}
SOURCE_COLUMN_ALIASES = {
    "gender": ("sex",),
    ID_COLUMN: ("customer_id", "customer number", "account id"),
    TARGET_COLUMN: ("churn_label", "churned", "churn status", "attrition"),
    "Partner": ("has_partner", "partner_status"),
    "Dependents": ("has_dependents", "dependent_status"),
    "SeniorCitizen": ("senior_citizen", "senior citizen", "is_senior"),
    "tenure": ("tenure_months", "months_tenure", "months_with_company"),
    "Contract": ("contract_type", "contract_term"),
    "MonthlyCharges": (
        "monthly_charges",
        "monthly_charge",
        "monthly_fee",
        "monthly_amount",
    ),
    "TotalCharges": ("total_charges", "total_charge", "lifetime_charges"),
    "InternetService": ("internet_type", "internet_service_type"),
    "PaymentMethod": ("payment_type", "payment_method_type"),
}


class DatasetValidationError(ValueError):
    """An expected uploaded-dataset format or schema problem."""


def _column_signature(column):
    return re.sub(r"[^a-z0-9]", "", str(column).casefold())


def auto_map_columns(frame):
    columns = [str(column) for column in frame.columns]
    normalized = {}
    for column in columns:
        normalized.setdefault(_column_signature(column), []).append(column)

    mapping = {}
    for target in (*FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN):
        canonical = _column_signature(target)
        exact = normalized.get(canonical, [])
        if len(exact) == 1:
            mapping[target] = exact[0]
            continue
        if len(exact) > 1:
            mapping[target] = None
            continue

        aliases = {
            _column_signature(alias)
            for alias in SOURCE_COLUMN_ALIASES.get(target, ())
        }
        candidates = [
            column
            for signature, matches in normalized.items()
            if signature in aliases
            for column in matches
        ]
        mapping[target] = candidates[0] if len(candidates) == 1 else None
    return mapping


def apply_column_mapping(frame, mapping):
    columns = [str(column).strip() for column in frame.columns]
    if len(set(columns)) != len(columns):
        raise DatasetValidationError(
            "Source column names must be unique after trimming spaces."
        )
    normalized = frame.copy()
    normalized.columns = columns

    selected = {
        target: source
        for target, source in mapping.items()
        if source not in (None, "")
    }
    unknown_targets = set(selected) - SUPPORTED_COLUMNS
    if unknown_targets:
        raise DatasetValidationError(
            "Unsupported target columns were selected: "
            + ", ".join(sorted(unknown_targets))
        )
    missing_sources = sorted(set(selected.values()) - set(columns))
    if missing_sources:
        raise DatasetValidationError(
            "Selected source columns no longer exist: " + ", ".join(missing_sources)
        )
    repeated_sources = sorted(
        source for source, count in Counter(selected.values()).items() if count > 1
    )
    if repeated_sources:
        raise DatasetValidationError(
            "Each source column can map to only one model feature: "
            + ", ".join(repeated_sources)
        )

    renames = {
        source: target for target, source in selected.items() if source != target
    }
    result = normalized.rename(columns=renames)
    duplicates = sorted(
        column
        for column, count in Counter(result.columns).items()
        if count > 1
    )
    if duplicates:
        raise DatasetValidationError(
            "Mapping creates duplicate target columns: " + ", ".join(duplicates)
        )
    return result


def load_csv_upload(payload, filename, max_bytes=MAX_UPLOAD_BYTES):
    if not filename.lower().endswith(".csv"):
        raise DatasetValidationError("Upload a .csv file.")
    if not payload:
        raise DatasetValidationError("The uploaded file is empty.")
    if len(payload) > max_bytes:
        raise DatasetValidationError(
            f"File is larger than the {max_bytes // (1024 * 1024)} MB upload limit."
        )
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(
            "Could not read this CSV as UTF-8. Save it as a UTF-8 CSV and try again."
        ) from exc
    reader = csv.reader(io.StringIO(text), strict=True)
    try:
        header = next(reader)
        expected_fields = len(header)
        for row in reader:
            if row and len(row) != expected_fields:
                raise DatasetValidationError(
                    f"Malformed CSV row near line {reader.line_num}: found {len(row)} "
                    f"fields; expected {expected_fields}."
                )
    except StopIteration as exc:
        raise DatasetValidationError("The CSV is empty or has an invalid header.") from exc
    except csv.Error as exc:
        raise DatasetValidationError(
            f"Malformed CSV quoting near line {reader.line_num}: {exc}"
        ) from exc
    normalized_header = [column.strip() for column in header]
    if not normalized_header or any(not column for column in normalized_header):
        raise DatasetValidationError("Every CSV column must have a name.")
    duplicates = sorted(
        column for column, count in Counter(normalized_header).items() if count > 1
    )
    if duplicates:
        raise DatasetValidationError(
            "CSV column names must be unique after trimming spaces. Duplicates: "
            + ", ".join(duplicates)
        )
    try:
        frame = pd.read_csv(io.StringIO(text), low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError("The CSV has no data or header row.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetValidationError(f"Could not parse this CSV: {exc}") from exc
    if frame.empty:
        raise DatasetValidationError("The CSV contains a header but no customer rows.")
    frame.columns = normalized_header
    return frame


def validate_schema(frame, require_target):
    normalized = frame.copy()
    normalized.columns = [str(column).strip() for column in normalized.columns]
    if len(set(normalized.columns)) != len(normalized.columns):
        raise DatasetValidationError(
            "Column names must be unique after trimming leading/trailing spaces."
        )
    required = set(FEATURE_COLUMNS)
    if require_target:
        required.add(TARGET_COLUMN)
    missing = sorted(required - set(normalized.columns))
    if missing:
        raise DatasetValidationError(
            "This initial version supports the IBM Telco Churn schema. "
            "Missing required columns: " + ", ".join(missing)
        )
    if not require_target and TARGET_COLUMN in normalized.columns:
        raise DatasetValidationError(
            "This file includes the Churn label. Use the training workflow for labelled data; "
            "prediction inputs must not include Churn."
        )
    unsupported = sorted(set(normalized.columns) - SUPPORTED_COLUMNS)
    warnings = []
    if unsupported:
        warnings.append(
            "These extra columns are not part of the IBM Telco schema and will be ignored: "
            + ", ".join(unsupported)
        )
    if ID_COLUMN not in normalized.columns:
        warnings.append(
            f"{ID_COLUMN} is optional; predictions will be identified by row number."
        )
    return normalized, warnings


def prepare_features(frame):
    features = frame.loc[:, FEATURE_COLUMNS].copy()
    for column in NUMERIC_FEATURES:
        original = features[column]
        converted = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & original.astype(str).str.strip().ne("") & converted.isna()
        if invalid.any():
            examples = original[invalid].astype(str).drop_duplicates().head(3).tolist()
            raise DatasetValidationError(
                f"Column '{column}' contains non-numeric values: {', '.join(examples)}."
            )
        features[column] = converted
    for column in CATEGORICAL_FEATURES:
        values = features[column].astype("string").str.strip()
        features[column] = values.mask(values.eq(""), np.nan).astype(object)
    return features


def _validated_target_labels(frame):
    labels = frame[TARGET_COLUMN].astype("string").str.strip().str.title()
    valid_labels = labels.isin(["Yes", "No"])
    if not valid_labels.all():
        invalid_values = labels[~valid_labels].drop_duplicates().head(5).tolist()
        raise DatasetValidationError(
            "Churn must contain only Yes or No labels. Invalid values: "
            + ", ".join(str(value) for value in invalid_values)
        )
    return labels


def prepare_training_data(frame):
    normalized, warnings = validate_schema(frame, require_target=True)
    normalized = normalized.drop_duplicates().reset_index(drop=True).copy()
    labels = _validated_target_labels(normalized)
    counts = labels.value_counts()
    if len(counts) != 2 or counts.min() < 2:
        raise DatasetValidationError(
            "Training requires at least two customers in each Churn class (Yes and No)."
        )
    features = prepare_features(normalized)
    features.index = range(len(features))
    labels.index = range(len(labels))
    return features, labels, normalized, warnings


def prepare_evaluation_data(frame):
    normalized, warnings = validate_schema(frame, require_target=True)
    labels = _validated_target_labels(normalized)
    features = prepare_features(normalized)
    return features, labels, normalized, warnings


def prepare_prediction_data(frame):
    normalized, warnings = validate_schema(frame, require_target=False)
    features = prepare_features(normalized)
    return features, normalized, warnings


def dataset_quality(frame):
    return {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "column_types": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
    }
