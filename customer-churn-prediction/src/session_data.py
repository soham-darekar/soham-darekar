import hashlib

import pandas as pd
import streamlit as st

from src.config import MAX_UPLOAD_BYTES
from src.data_processing import (
    DatasetValidationError,
    TARGET_COLUMN,
    load_csv_upload,
    prepare_evaluation_data,
    prepare_prediction_data,
)
from src.modeling import model_path, predict_customers


def _key(user_id, suffix):
    return f"{suffix}_{int(user_id)}"


def _safe_source_metadata(metadata, filename):
    allowed = {
        "source_type",
        "display_name",
        "connection_status",
        "database",
        "schema",
        "table",
        "endpoint_host",
        "sheet_name",
        "source_fingerprint",
    }
    clean = {
        key: str(value)[:300]
        for key, value in (metadata or {}).items()
        if key in allowed and value is not None
    }
    clean.setdefault("source_type", "File upload")
    clean.setdefault("display_name", str(filename)[:300])
    clean.setdefault("connection_status", "Loaded")
    return clean


def _frame_fingerprint(frame):
    row_hashes = pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
    columns = repr(tuple(str(column) for column in frame.columns)).encode("utf-8")
    return hashlib.sha256(columns + row_hashes).hexdigest()


def set_active_dataset(user_id, frame, filename, source_metadata=None):
    fingerprint = _frame_fingerprint(frame)
    safe_metadata = _safe_source_metadata(source_metadata, filename)
    if (
        st.session_state.get(_key(user_id, "active_dataset_fingerprint"))
        == fingerprint
        and st.session_state.get(_key(user_id, "active_dataset_name")) == str(filename)
        and st.session_state.get(_key(user_id, "active_dataset_source"))
        == safe_metadata
    ):
        return
    data_changed = (
        st.session_state.get(_key(user_id, "active_dataset_fingerprint"))
        != fingerprint
        or st.session_state.get(_key(user_id, "active_dataset_name")) != str(filename)
    )
    st.session_state[_key(user_id, "active_dataset")] = frame.copy(deep=True)
    st.session_state[_key(user_id, "active_dataset_name")] = str(filename)
    st.session_state[_key(user_id, "active_dataset_fingerprint")] = fingerprint
    st.session_state[_key(user_id, "active_dataset_source")] = safe_metadata
    if data_changed:
        for suffix in (
            "active_dataset_scores",
            "ai_shap",
            "ai_report_pdf",
            "ai_chat_history",
        ):
            cached_key = _key(user_id, suffix)
            if cached_key in st.session_state:
                del st.session_state[cached_key]


def get_active_dataset(user_id):
    return st.session_state.get(_key(user_id, "active_dataset"))


def get_active_dataset_name(user_id):
    return st.session_state.get(_key(user_id, "active_dataset_name"))


def get_active_dataset_source(user_id):
    return st.session_state.get(
        _key(user_id, "active_dataset_source"),
        {
            "source_type": "Unknown",
            "display_name": get_active_dataset_name(user_id) or "No dataset",
            "connection_status": "Unavailable",
        },
    )


def get_active_dataset_fingerprint(user_id):
    return st.session_state.get(_key(user_id, "active_dataset_fingerprint"))


def render_dataset_uploader(user_id, widget_scope):
    uploaded = st.file_uploader(
        "Upload a Telco-schema CSV for AI analysis",
        type=["csv"],
        key=f"ai_dataset_{widget_scope}_{int(user_id)}",
        help="Churn is optional. Uploaded rows stay in this signed-in session.",
    )
    if uploaded is None:
        return get_active_dataset(user_id)

    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error(
            f"File is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."
        )
        return None

    try:
        frame = load_csv_upload(uploaded.getvalue(), uploaded.name)
        if TARGET_COLUMN in frame.columns:
            prepare_evaluation_data(frame)
        else:
            prepare_prediction_data(frame)
    except DatasetValidationError as exc:
        st.error(f"Dataset could not be used for AI analysis: {exc}")
        return None

    set_active_dataset(user_id, frame, uploaded.name)
    st.success(f"Loaded {len(frame):,} customer rows from {uploaded.name}.")
    return frame


def get_scored_dataset(user_id, model_bundle, frame):
    artifact = model_path(user_id)
    artifact_stamp = artifact.stat().st_mtime_ns if artifact.is_file() else None
    fingerprint = _frame_fingerprint(frame)
    cache_key = _key(user_id, "active_dataset_scores")
    cached = st.session_state.get(cache_key)
    if (
        cached
        and cached["fingerprint"] == fingerprint
        and cached["artifact_stamp"] == artifact_stamp
    ):
        return cached["results"].copy(deep=True), list(cached["warnings"])

    results, warnings = predict_customers(model_bundle, frame)
    st.session_state[cache_key] = {
        "fingerprint": fingerprint,
        "artifact_stamp": artifact_stamp,
        "results": results.copy(deep=True),
        "warnings": list(warnings),
    }
    return results, warnings
