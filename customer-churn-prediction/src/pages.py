import hashlib

import pandas as pd
import streamlit as st

from src.auth import (
    AuthenticationError,
    authenticate_user,
    register_user,
    request_password_reset_otp,
    reset_password_with_otp,
    send_registration_otp,
    verify_registration_otp,
)
from src.config import MAX_UPLOAD_BYTES, SAMPLE_DATA_PATH
from src.data_processing import (
    DatasetValidationError,
    TARGET_COLUMN,
    dataset_quality,
    load_csv_upload,
    prepare_evaluation_data,
    prepare_prediction_data,
    prepare_training_data,
)
from src.database import record_prediction_activity
from src.modeling import (
    ModelTrainingError,
    evaluate_labeled_customers,
    load_model,
    predict_customers,
    save_model,
    train_models,
)
from src.visualizations import render_confusion_matrix
from src.session_data import (
    get_active_dataset,
    get_active_dataset_fingerprint,
    get_active_dataset_name,
    set_active_dataset,
)


def render_authentication():
    st.subheader("Welcome")
    login_tab, signup_tab, reset_tab = st.tabs(
        ["Log in", "Create account", "Forgot password"]
    )

    with login_tab:
        with st.form("login_form"):
            identifier = st.text_input("Username or email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in", use_container_width=True)
        if submitted:
            try:
                st.session_state["authenticated_user"] = authenticate_user(
                    identifier, password
                )
                st.rerun()
            except AuthenticationError as exc:
                if "valid email" in str(exc):
                    st.error(str(exc))
                else:
                    st.info(
                        "If the account is pending verification, a code was sent. "
                        "Wait before retrying if you recently requested one."
                    )

    with signup_tab:
        _render_signup_flow()

    with reset_tab:
        _render_password_reset_flow()


def _render_signup_flow():
    if st.session_state.pop("signup_verified_notice", False):
        st.success("Email verified. You can now log in.")

    with st.form("signup_form"):
        name = st.text_input("Name")
        username = st.text_input("Username")
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        confirmation = st.text_input("Confirm password", type="password")
        submitted = st.form_submit_button("Create account", use_container_width=True)
    if submitted:
        if password != confirmation:
            st.error("The password and confirmation do not match.")
        else:
            try:
                pending = register_user(username, email, password, name=name)
                st.session_state["pending_verification_email"] = pending["email"]
                if send_registration_otp(pending["email"]):
                    st.success("A verification code was sent to your email address.")
                else:
                    st.info("If the account is pending verification, a code can be sent.")
            except AuthenticationError as exc:
                st.error(str(exc))

    pending_email = st.session_state.get("pending_verification_email")
    if pending_email:
        st.info(f"Enter the six-digit code sent to **{pending_email}**.")
        with st.form("email_verification_form"):
            otp = st.text_input("Email verification code", type="password", max_chars=6)
            verify_submitted = st.form_submit_button(
                "Verify email", use_container_width=True
            )
        if verify_submitted:
            try:
                verify_registration_otp(pending_email, otp)
                del st.session_state["pending_verification_email"]
                st.session_state["signup_verified_notice"] = True
                st.rerun()
            except AuthenticationError as exc:
                st.error(str(exc))
        if st.button("Resend verification code", key="resend_signup_otp"):
            try:
                if send_registration_otp(pending_email):
                    st.success("A new verification code was sent.")
                else:
                    st.info("If the account is pending verification, a code can be sent.")
            except AuthenticationError as exc:
                if "valid email" in str(exc):
                    st.error(str(exc))
                else:
                    st.info(
                        "If the account is pending verification, a code was sent. "
                        "Wait before retrying if you recently requested one."
                    )
    else:
        with st.expander("Already signed up? Resend a verification code"):
            with st.form("resend_registration_form"):
                resend_email = st.text_input("Email address")
                resend_submitted = st.form_submit_button("Resend code")
            if resend_submitted:
                try:
                    if send_registration_otp(resend_email):
                        st.info("If the account is pending verification, a code was sent.")
                        st.session_state["pending_verification_email"] = (
                            resend_email.strip().casefold()
                        )
                        st.rerun()
                    else:
                        st.info("If the account is pending verification, a code was sent.")
                except AuthenticationError as exc:
                    if "valid email" in str(exc):
                        st.error(str(exc))
                    else:
                        st.info(
                            "If the account is pending verification, a code was sent. "
                            "Wait before retrying if you recently requested one."
                        )


def _render_password_reset_flow():
    if st.session_state.pop("password_reset_notice", False):
        st.success("Password reset successfully. You can now log in.")

    with st.form("password_reset_request_form"):
        email = st.text_input("Account email address")
        request_submitted = st.form_submit_button("Send password reset code")
    if request_submitted:
        try:
            request_password_reset_otp(email)
            st.session_state["pending_password_reset_email"] = (
                email.strip().casefold()
            )
            st.info(
                "If a verified account matches that address, a reset code was sent."
            )
        except AuthenticationError as exc:
            if "valid email" in str(exc):
                st.error(str(exc))
            else:
                st.info(
                    "If a verified account matches that address, a reset code was sent. "
                    "If no email arrives, wait before retrying or contact the administrator."
                )

    pending_email = st.session_state.get("pending_password_reset_email")
    if pending_email:
        st.caption("The code expires in five minutes. Check your email.")
        with st.form("password_reset_form"):
            otp = st.text_input("Password reset code", type="password", max_chars=6)
            password = st.text_input("New password", type="password")
            confirmation = st.text_input(
                "Confirm new password", type="password"
            )
            reset_submitted = st.form_submit_button(
                "Reset password", use_container_width=True
            )
        if reset_submitted:
            if password != confirmation:
                st.error("The password and confirmation do not match.")
            else:
                try:
                    reset_password_with_otp(pending_email, otp, password)
                    del st.session_state["pending_password_reset_email"]
                    st.session_state["password_reset_notice"] = True
                    st.rerun()
                except AuthenticationError as exc:
                    st.error(str(exc))
        if st.button("Resend reset code", key="resend_password_reset_otp"):
            try:
                request_password_reset_otp(pending_email)
                st.info(
                    "If a verified account matches that address, a reset code was sent."
                )
            except AuthenticationError:
                st.info(
                    "If a verified account matches that address, a reset code was sent. "
                    "Wait before retrying if you recently requested one."
                )


def _read_sample_dataset():
    if not SAMPLE_DATA_PATH.is_file():
        st.error(f"Sample dataset was not found at {SAMPLE_DATA_PATH}.")
        return None
    try:
        return load_csv_upload(SAMPLE_DATA_PATH.read_bytes(), SAMPLE_DATA_PATH.name)
    except DatasetValidationError as exc:
        st.error(f"The bundled sample dataset could not be read: {exc}")
        return None


def _read_uploaded_csv(uploaded):
    if uploaded.size > MAX_UPLOAD_BYTES:
        raise DatasetValidationError(
            f"File is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."
        )
    return load_csv_upload(uploaded.getvalue(), uploaded.name)


def _display_dataset_preview(frame):
    quality = dataset_quality(frame)
    columns = st.columns(4)
    columns[0].metric("Rows", f"{quality['rows']:,}")
    columns[1].metric("Columns", quality["columns"])
    columns[2].metric("Missing cells", f"{quality['missing_cells']:,}")
    columns[3].metric("Duplicate rows", f"{quality['duplicate_rows']:,}")
    st.dataframe(frame.head(10), width="stretch")
    st.caption("Column types")
    st.dataframe(
        pd.DataFrame(
            [{"Column": name, "Data type": dtype} for name, dtype in quality["column_types"].items()]
        ),
        hide_index=True,
        width="stretch",
    )


def render_training_page(user):
    st.header("Train and compare models")
    source = st.radio(
        "Training dataset",
        [
            "Bundled Telco sample",
            "Current active dataset",
            "Upload labelled CSV",
        ],
        horizontal=True,
    )
    frame = None
    source_filename = SAMPLE_DATA_PATH.name
    if source == "Bundled Telco sample":
        with st.spinner("Loading the bundled customer dataset..."):
            frame = _read_sample_dataset()
    elif source == "Current active dataset":
        frame = get_active_dataset(user["id"])
        source_filename = get_active_dataset_name(user["id"]) or "Active dataset"
        if frame is None:
            st.info("Import a dataset on the Data Sources page before training from it.")
    else:
        uploaded = st.file_uploader(
            "Upload a labelled IBM Telco-schema CSV (must include Churn)",
            type=["csv"],
            key="training_csv",
        )
        if uploaded is not None:
            try:
                with st.spinner("Validating your training CSV..."):
                    frame = _read_uploaded_csv(uploaded)
                source_filename = uploaded.name
            except DatasetValidationError as exc:
                st.error(str(exc))

    if frame is None:
        st.info("Choose the sample dataset or upload a labelled CSV to continue.")
        return

    try:
        features, _, _, warnings = prepare_training_data(frame)
    except DatasetValidationError as exc:
        st.error(str(exc))
        return

    if source != "Current active dataset":
        set_active_dataset(user["id"], frame, source_filename)
    for warning in warnings:
        st.warning(warning)
    st.success(f"Dataset ready · {len(frame):,} rows · {len(frame.columns)} columns")
    st.write("File:", source_filename)
    st.markdown(
        f"Validated **{len(features):,} customers** with "
        f"**{len(features.columns)} supported features**."
    )
    _display_dataset_preview(frame)
    if st.button("Train and compare models", type="primary"):
        try:
            with st.spinner("Training Logistic Regression and Random Forest..."):
                model_bundle = train_models(frame)
                save_model(user["id"], model_bundle)
            st.success(
                f"Saved **{model_bundle['selected_model']}** for your account. "
                f"Selected by test-set F1-score "
                f"({model_bundle['metrics']['F1-score']:.3f})."
            )
            for warning in model_bundle["warnings"]:
                st.warning(warning)
            st.session_state[f"trained_model_{user['id']}"] = model_bundle
        except (DatasetValidationError, ModelTrainingError, OSError) as exc:
            st.error(f"Training could not be completed: {exc}")

    model_bundle = st.session_state.get(f"trained_model_{user['id']}")
    if model_bundle:
        from src.visualizations import render_model_visualizations

        render_model_visualizations(model_bundle)


def render_prediction_page(user):
    st.header("Predict customer churn")
    model_bundle = load_model(user["id"])
    if model_bundle is None:
        st.warning("No model is available for your account. Train a model before predicting.")
        return

    st.caption(f"Using your **{model_bundle['selected_model']}** pipeline.")
    uploaded = st.file_uploader(
        "Optionally replace the active dataset with a CSV",
        type=["csv"],
        key="prediction_csv",
    )
    if uploaded is not None:
        if uploaded.size > MAX_UPLOAD_BYTES:
            st.error(
                f"File is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."
            )
            return
        payload = uploaded.getvalue()
        try:
            with st.spinner("Reading and validating customer CSV..."):
                frame = load_csv_upload(payload, uploaded.name)
                if TARGET_COLUMN in frame.columns:
                    prepare_evaluation_data(frame)
                else:
                    prepare_prediction_data(frame)
        except DatasetValidationError as exc:
            st.error(str(exc))
            return
        set_active_dataset(
            user["id"],
            frame,
            uploaded.name,
            source_metadata={
                "source_type": "CSV",
                "display_name": uploaded.name,
                "connection_status": "File read",
            },
        )
        upload_key = hashlib.sha256(payload).hexdigest()
        source_name = uploaded.name
    else:
        frame = get_active_dataset(user["id"])
        if frame is None:
            st.info(
                "Import a dataset on the Data Sources page or upload a CSV here. "
                "If Churn labels are present, the model evaluates them; otherwise, "
                "it predicts churn."
            )
            return
        upload_key = get_active_dataset_fingerprint(user["id"])
        source_name = get_active_dataset_name(user["id"]) or "Active dataset"
        if not upload_key:
            st.error("The active dataset could not be identified. Please import it again.")
            return
    st.success(f"Dataset ready · {len(frame):,} rows · {len(frame.columns)} columns")
    st.write("Source:", source_name)
    _display_dataset_preview(frame)
    result_key = f"prediction_results_{user['id']}"
    has_labels = TARGET_COLUMN in frame.columns

    if st.button("Predict churn", type="primary"):
        try:
            with st.spinner(
                "Evaluating uploaded Churn labels..."
                if has_labels
                else "Scoring customer records..."
            ):
                if has_labels:
                    evaluation = evaluate_labeled_customers(model_bundle, frame)
                    results = evaluation["results"]
                    warnings = evaluation["warnings"]
                    metrics = evaluation["metrics"]
                    matrix = evaluation["confusion_matrix"]
                else:
                    results, warnings = predict_customers(model_bundle, frame)
                    metrics = None
                    matrix = None
        except (DatasetValidationError, ModelTrainingError, ValueError) as exc:
            st.error(f"Churn analysis could not be completed: {exc}")
            return
        churn_count = int(results["PredictedChurn"].eq("Yes").sum())
        record_prediction_activity(user["id"], len(results), churn_count)
        st.session_state[result_key] = {
            "upload_hash": upload_key,
            "results": results,
            "warnings": warnings,
            "mode": "evaluation" if has_labels else "prediction",
            "metrics": metrics,
            "confusion_matrix": matrix,
        }

    saved_results = st.session_state.get(result_key)
    if not saved_results or saved_results["upload_hash"] != upload_key:
        return

    for warning in saved_results["warnings"]:
        st.warning(warning)
    if saved_results["mode"] == "evaluation":
        st.subheader("Evaluation against uploaded Churn labels")
        st.info(
            "Scores compare this model's predictions with the uploaded labels. If these rows "
            "were used to train the model, the scores are not an independent test result."
        )
        evaluation_metrics = saved_results["metrics"]
        metric_columns = st.columns(4)
        for column, metric_name in zip(
            metric_columns, ["Accuracy", "Precision", "Recall", "F1-score"]
        ):
            column.metric(metric_name, f"{evaluation_metrics[metric_name]:.3f}")
        render_confusion_matrix(
            saved_results["confusion_matrix"],
            title="Confusion matrix for uploaded labels",
        )
    results = saved_results["results"]
    churn_count = int(results["PredictedChurn"].eq("Yes").sum())
    non_churn_count = len(results) - churn_count
    metrics = st.columns(3)
    metrics[0].metric("Customers predicted", f"{len(results):,}")
    metrics[1].metric("Likely to churn", f"{churn_count:,}")
    metrics[2].metric("Likely to stay", f"{non_churn_count:,}")
    churn_rate = churn_count / len(results)
    st.progress(churn_rate, text=f"Predicted churn share · {churn_rate:.1%}")
    st.dataframe(results, hide_index=True, width="stretch")
    st.download_button(
        "Download predictions as CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="customer_churn_predictions.csv",
        mime="text/csv",
    )
