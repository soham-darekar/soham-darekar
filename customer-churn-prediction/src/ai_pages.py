import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics import risk_band, risk_counts
from src.business_report import generate_business_report
from src.chatbot import answer_question, groq_is_configured
from src.data_processing import DatasetValidationError
from src.explainability import explain_customer
from src.modeling import ModelTrainingError, load_model
from src.retention import build_retention_table
from src.session_data import (
    get_scored_dataset,
    render_dataset_uploader,
)


RISK_COLORS = {"High": "#F472B6", "Medium": "#A78BFA", "Low": "#22D3EE"}


def _style_figure(figure):
    figure.update_layout(
        paper_bgcolor="rgba(13, 20, 39, 0.62)",
        plot_bgcolor="rgba(13, 20, 39, 0.25)",
        font_color="#E2E8F0",
        margin=dict(l=18, r=18, t=54, b=18),
        title_font_color="#F8FAFC",
    )
    return figure


def _current_frame(user_id, widget_scope):
    frame = render_dataset_uploader(user_id, widget_scope)
    if frame is None:
        st.info(
            "Import and map data on the Data Sources page, or upload a supported "
            "Telco-schema CSV here."
        )
    return frame


def _current_scores(user, model, frame):
    try:
        scored, warnings = get_scored_dataset(user["id"], model, frame)
    except (DatasetValidationError, ModelTrainingError, ValueError) as exc:
        st.error(f"Could not score this dataset: {exc}")
        return None
    for warning in warnings:
        st.warning(warning)
    return scored


def _customer_label(frame, index):
    if "customerID" in frame.columns:
        identifier = frame.at[index, "customerID"]
        if pd.notna(identifier) and str(identifier).strip():
            return f"{identifier} · row {index + 1}"
    return f"Row {index + 1}"


def _render_risk_badge(probability):
    level = risk_band(probability)
    color = RISK_COLORS[level]
    st.markdown(
        f"""
        <div style="display:inline-flex;align-items:center;gap:.55rem;padding:.45rem .8rem;
        border:1px solid {color};border-radius:999px;background:rgba(15,23,42,.72);
        color:#F8FAFC;font-weight:650;box-shadow:0 0 18px {color}33">
        <span style="color:{color}">●</span>{level} risk · {probability:.1%}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_explainability_page(user):
    st.header("Why customers churn")
    st.caption(
        "SHAP explains the saved model's churn score using the actual customer attributes "
        "in the active dataset."
    )
    model = load_model(user["id"])
    if model is None:
        st.info("Train a model before generating customer-level explanations.")
        return
    frame = _current_frame(user["id"], "explainability")
    if frame is None:
        return
    scored = _current_scores(user, model, frame)
    if scored is None or "ChurnProbability" not in scored.columns:
        st.warning("The active model does not provide churn probabilities for explanations.")
        return

    indexes = list(frame.index)
    selected_index = st.selectbox(
        "Customer to explain",
        options=indexes,
        format_func=lambda index: _customer_label(frame, index),
    )
    probability = float(scored.loc[selected_index, "ChurnProbability"])
    _render_risk_badge(probability)
    st.caption(
        "Risk bands: High ≥70%, Medium 40–69.9%, Low <40%. These are score bands, "
        "not calibrated intervention outcomes."
    )

    if st.button("Generate SHAP explanation", type="primary"):
        try:
            with st.spinner("Calculating global and customer-level SHAP values..."):
                explanation = explain_customer(model, frame, selected_index)
            st.session_state[f"ai_shap_{user['id']}"] = {
                "row_index": selected_index,
                "explanation": explanation,
            }
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            st.error(f"SHAP explanation could not be generated: {exc}")

    saved = st.session_state.get(f"ai_shap_{user['id']}")
    if not saved or saved["row_index"] != selected_index:
        st.info("Select a customer and generate SHAP values to view explanations.")
        return

    explanation = saved["explanation"]
    for warning in explanation["warnings"]:
        st.warning(warning)
    left, right = st.columns(2)
    with left:
        st.subheader("Global feature importance")
        global_data = explanation["global_importance"].head(15).sort_values(
            "Mean |SHAP|"
        )
        figure = px.bar(
            global_data,
            x="Mean |SHAP|",
            y="Feature",
            orientation="h",
            title="Average absolute SHAP value",
            color="Mean |SHAP|",
            color_continuous_scale=["#312E81", "#7C3AED", "#22D3EE"],
        )
        st.plotly_chart(
            _style_figure(figure),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with right:
        st.subheader("Individual customer drivers")
        local_data = explanation["local_importance"].head(12).sort_values("SHAP value")
        figure = px.bar(
            local_data,
            x="SHAP value",
            y="Feature",
            orientation="h",
            color="Direction",
            color_discrete_map={
                "Higher churn score": "#F472B6",
                "Lower churn score": "#22D3EE",
            },
            hover_data=["Customer value"],
            title="Contribution to the churn score",
        )
        figure.add_vline(x=0, line_color="#CBD5E1", line_dash="dot")
        st.plotly_chart(
            _style_figure(figure),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    local = explanation["local_importance"]
    higher = local[local["SHAP value"] > 0].head(3)
    lower = local[local["SHAP value"] < 0].head(3)
    st.subheader("Explanation in plain language")
    if higher.empty and lower.empty:
        st.write("The calculated feature contributions are close to neutral.")
    else:
        if not higher.empty:
            st.write(
                "Features pushing this score higher: "
                + ", ".join(
                    f"{row['Feature']} ({row['Customer value']})"
                    for _, row in higher.iterrows()
                )
                + "."
            )
        if not lower.empty:
            st.write(
                "Features pushing this score lower: "
                + ", ".join(
                    f"{row['Feature']} ({row['Customer value']})"
                    for _, row in lower.iterrows()
                )
                + "."
            )


def render_chatbot_page(user):
    st.header("AI customer churn chatbot")
    st.caption(
        "Ask natural-language questions about churn, contracts, charges, demographics, "
        "risk segments, and retention strategies."
    )
    frame = _current_frame(user["id"], "chat")
    if frame is None:
        return

    model = load_model(user["id"])
    scored = _current_scores(user, model, frame) if model is not None else None
    if not groq_is_configured():
        st.info(
            "Groq is not configured. This page will use locally computed answers; add "
            "GROQ_API_KEY to the project .env file to enable AI-generated responses."
        )
    else:
        st.caption(
            "Responses use the active dataset and saved model. Groq receives the question "
            "and aggregate facts only; customer rows and identifiers stay local."
        )

    history_key = f"ai_chat_history_{user['id']}"
    history = st.session_state.setdefault(history_key, [])
    for message in history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input(
        "Ask about churn, contract types, demographics, customer segments, or retention"
    )
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Analyzing the dataset and preparing an answer..."):
                answer, notice = answer_question(
                    question,
                    frame,
                    scored=scored,
                    model_bundle=model,
                    history=history[-12:],
                )
            if notice:
                st.warning(notice)
            st.write(answer)
        history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        )
        st.session_state[history_key] = history[-20:]


def render_retention_page(user):
    st.header("AI retention strategy")
    st.caption(
        "Review higher-risk customers and suggested outreach based on their observed "
        "Telco attributes. Suggestions are prompts for human review, not causal guarantees."
    )
    model = load_model(user["id"])
    if model is None:
        st.info("Train a model before generating customer-specific retention strategies.")
        return
    frame = _current_frame(user["id"], "retention")
    if frame is None:
        return
    scored = _current_scores(user, model, frame)
    if scored is None:
        return
    if "ChurnProbability" not in scored.columns:
        st.warning("The saved model does not provide churn probabilities.")
        return

    table = build_retention_table(frame, scored)
    segments = risk_counts(scored)
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Risk bands")
        for _, row in segments.iterrows():
            st.metric(f"{row['Risk level']} risk", f"{int(row['Customers']):,}")
    with right:
        figure = px.bar(
            segments,
            x="Risk level",
            y="Customers",
            color="Risk level",
            color_discrete_map=RISK_COLORS,
            category_orders={"Risk level": ["High", "Medium", "Low"]},
            title="Customers by predicted risk",
        )
        st.plotly_chart(
            _style_figure(figure),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    st.subheader("Priority customer recommendations")
    for _, row in table.head(20).iterrows():
        with st.expander(
            f"{row['Customer']} · {row['Risk level']} risk · {row['Risk score']:.1%}"
        ):
            st.write(f"Predicted churn: **{row['Predicted churn']}**")
            for recommendation in row["Recommended actions"]:
                st.write(f"- {recommendation}")

    download = table.copy()
    download["Risk score"] = download["Risk score"].map(lambda value: f"{value:.5f}")
    download["Recommended actions"] = download["Recommended actions"].map("; ".join)
    st.download_button(
        "Download retention review as CSV",
        data=download.to_csv(index=False).encode("utf-8"),
        file_name="customer_retention_recommendations.csv",
        mime="text/csv",
    )


def render_business_report_page(user):
    st.header("AI business report")
    st.caption(
        "Build a downloadable PDF with computed dataset analysis, saved model performance, "
        "SHAP feature insights, and a priority retention review."
    )
    model = load_model(user["id"])
    if model is None:
        st.info("Train a model before generating a business report.")
        return
    frame = _current_frame(user["id"], "business_report")
    if frame is None:
        return
    scored = _current_scores(user, model, frame)
    if scored is None or "ChurnProbability" not in scored.columns:
        st.warning("A probability-producing saved model is required for the full report.")
        return

    if st.button("Generate PDF report", type="primary"):
        selected_index = scored["ChurnProbability"].idxmax()
        try:
            with st.spinner("Calculating SHAP insights and assembling the PDF..."):
                explanation = explain_customer(model, frame, selected_index)
                report = generate_business_report(
                    frame,
                    scored,
                    model,
                    explanation["global_importance"],
                )
            st.session_state[f"ai_report_pdf_{user['id']}"] = report
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            st.error(f"The business report could not be generated: {exc}")
            return

    report = st.session_state.get(f"ai_report_pdf_{user['id']}")
    if report:
        st.success("The PDF report is ready.")
        st.download_button(
            "Download business report",
            data=report,
            file_name="customer_churn_business_report.pdf",
            mime="application/pdf",
        )
