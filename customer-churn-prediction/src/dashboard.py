import html

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics import churn_status, dataset_profile, risk_counts
from src.data_processing import DatasetValidationError
from src.database import get_activity_summary, get_recent_activity
from src.modeling import ModelTrainingError, load_model
from src.session_data import get_active_dataset, get_active_dataset_name
from src.session_data import get_scored_dataset, render_dataset_uploader
from src.visualizations import render_model_visualizations, render_training_visualizations


PLOT_COLORS = {"No": "#22D3EE", "Yes": "#A78BFA"}


def _render_kpi(label, value, caption, progress=None, color="#22D3EE"):
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    safe_caption = html.escape(str(caption))
    if progress is None:
        indicator = '<div class="ai-kpi-count-mark" aria-hidden="true">●</div>'
    else:
        bounded = min(1.0, max(0.0, float(progress)))
        indicator = (
            f'<div class="ai-kpi-ring" style="--target:{bounded:.4%};'
            f'--ring-color:{color}"><span>{bounded:.1%}</span></div>'
        )
    st.markdown(
        f"""
        <div class="ai-kpi-card">
          <div class="ai-kpi-top">
            <span class="ai-kpi-label">{safe_label}</span>
            {indicator}
          </div>
          <div class="ai-kpi-value">{safe_value}</div>
          <div class="ai-kpi-caption">{safe_caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_styles():
    st.markdown(
        """
        <style>
        @property --ring-progress {
          syntax: "<percentage>";
          inherits: false;
          initial-value: 0%;
        }
        .ai-kpi-card {
          min-height: 145px;
          padding: 1.05rem 1.1rem;
          border: 1px solid rgba(148, 163, 184, .2);
          border-radius: 18px;
          background: linear-gradient(145deg, rgba(22, 31, 57, .88), rgba(11, 18, 37, .82));
          box-shadow: 0 16px 38px rgba(2, 6, 23, .28);
          backdrop-filter: blur(16px);
          transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
        }
        .ai-kpi-card:hover {
          transform: translateY(-3px);
          border-color: rgba(103, 232, 249, .52);
          box-shadow: 0 18px 40px rgba(34, 211, 238, .12);
        }
        .ai-kpi-top { display: flex; justify-content: space-between; align-items: center; }
        .ai-kpi-label { color: #A5B4FC; font-size: .88rem; font-weight: 600; }
        .ai-kpi-value { color: #F8FAFC; font-size: 1.75rem; font-weight: 700; margin-top: .4rem; }
        .ai-kpi-caption { color: #94A3B8; font-size: .78rem; margin-top: .2rem; }
        .ai-kpi-ring {
          position: relative;
          width: 43px; height: 43px; border-radius: 50%;
          display: grid; place-items: center;
          background: conic-gradient(var(--ring-color) var(--ring-progress), rgba(148,163,184,.18) 0);
          animation: ai-ring-fill 850ms cubic-bezier(.2,.8,.2,1) forwards;
          box-shadow: 0 0 18px color-mix(in srgb, var(--ring-color) 28%, transparent);
        }
        .ai-kpi-ring::before {
          content: ""; position: absolute; top: 50%; left: 50%;
          transform: translate(-50%, -50%);
          width: 34px; height: 34px; border-radius: 50%;
          background: #10182d;
        }
        .ai-kpi-ring span { position: relative; z-index: 1; color: #F8FAFC; font-size: .55rem; font-weight: 700; }
        .ai-kpi-count-mark { color: #67E8F9; font-size: 1.1rem; text-shadow: 0 0 16px #22D3EE; }
        @keyframes ai-ring-fill { to { --ring-progress: var(--target); } }
        @media (prefers-reduced-motion: reduce) {
          .ai-kpi-card, .ai-kpi-ring { animation: none; transition: none; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _plotly_theme(figure):
    figure.update_layout(
        paper_bgcolor="rgba(13, 20, 39, 0.62)",
        plot_bgcolor="rgba(13, 20, 39, 0.25)",
        font_color="#E2E8F0",
        margin=dict(l=18, r=18, t=54, b=18),
        title_font_color="#F8FAFC",
    )
    return figure


def _render_churn_distribution(frame, scored, summary):
    status = churn_status(frame, scored) if frame is not None else None
    if status is not None:
        counts = status[status.isin(["No", "Yes"])].value_counts()
        distribution = pd.DataFrame(
            [{"Status": name, "Customers": int(counts.get(name, 0))} for name in ("No", "Yes")]
        )
        title = (
            "Actual churn distribution"
            if frame is not None and "Churn" in frame.columns
            else "Predicted churn distribution"
        )
    else:
        distribution = pd.DataFrame(
            [
                {"Status": "Yes", "Customers": int(summary["churn_count"])},
                {"Status": "No", "Customers": int(summary["non_churn_count"])},
            ]
        )
        title = "Prediction history distribution"
    if distribution["Customers"].sum() == 0:
        st.info("Churn distribution will appear after customer analysis.")
        return
    figure = px.pie(
        distribution,
        names="Status",
        values="Customers",
        hole=0.68,
        color="Status",
        color_discrete_map=PLOT_COLORS,
        title=title,
    )
    st.plotly_chart(
        _plotly_theme(figure),
        use_container_width=True,
        config={"displayModeBar": False},
    )


def _render_dataset_charts(frame, scored):
    if frame is None:
        st.info("Upload customer rows to view segmentation and live feature analysis.")
        return
    profile = dataset_profile(frame, scored)
    if scored is not None and "ChurnProbability" in scored.columns:
        segments = risk_counts(scored)
        figure = px.bar(
            segments,
            x="Risk level",
            y="Customers",
            color="Risk level",
            color_discrete_map={"High": "#F472B6", "Medium": "#A78BFA", "Low": "#22D3EE"},
            title="Customer risk segmentation",
            category_orders={"Risk level": ["High", "Medium", "Low"]},
        )
        st.plotly_chart(
            _plotly_theme(figure),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    else:
        st.info("Train a model with probability output to view customer risk segments.")

    left, right = st.columns(2)
    with left:
        st.subheader("Churn by contract")
        contract = pd.DataFrame(profile["contract_churn"])
        if contract.empty:
            st.info("Contract churn analysis requires Contract and churn status values.")
        else:
            figure = px.bar(
                contract,
                x="contract",
                y="churn_rate",
                color="contract",
                hover_data=["customers", "churned"],
                labels={"contract": "Contract", "churn_rate": "Churn rate"},
                title="Contract churn rate",
            )
            figure.update_yaxes(tickformat=".0%")
            st.plotly_chart(
                _plotly_theme(figure),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    with right:
        st.subheader("Monthly charges vs churn")
        status = churn_status(frame, scored)
        if status is None or "MonthlyCharges" not in frame.columns:
            st.info("Monthly charge analysis requires churn status and MonthlyCharges.")
        else:
            charge_data = pd.DataFrame(
                {
                    "Churn status": status,
                    "MonthlyCharges": pd.to_numeric(frame["MonthlyCharges"], errors="coerce"),
                }
            ).dropna()
            if len(charge_data) > 1800:
                charge_data = charge_data.sample(1800, random_state=42)
            figure = px.box(
                charge_data,
                x="Churn status",
                y="MonthlyCharges",
                color="Churn status",
                color_discrete_map=PLOT_COLORS,
                title="Monthly charges by churn status",
                points="outliers",
            )
            st.plotly_chart(
                _plotly_theme(figure),
                use_container_width=True,
                config={"displayModeBar": False},
            )


def render_dashboard(user):
    st.header("Customer analytics")
    st.caption("Live churn risk, customer segmentation, and saved model performance.")
    frame = get_active_dataset(user["id"])
    with st.expander("Load or replace the dataset used for live analytics", expanded=frame is None):
        frame = render_dataset_uploader(user["id"], "dashboard")
    if frame is not None:
        st.caption(
            f"Current analysis dataset: {get_active_dataset_name(user['id']) or 'Uploaded in this session'}"
        )

    model = load_model(user["id"])
    scored = None
    score_warnings = []
    if model is not None and frame is not None:
        try:
            scored, score_warnings = get_scored_dataset(user["id"], model, frame)
        except (DatasetValidationError, ModelTrainingError, ValueError) as exc:
            st.error(f"Could not score the current dashboard dataset: {exc}")
    for warning in score_warnings:
        st.warning(warning)

    history = get_activity_summary(user["id"])
    if scored is not None:
        total = len(scored)
        churn_count = int(scored["PredictedChurn"].eq("Yes").sum())
        non_churn_count = total - churn_count
        volume_caption = "Rows in the current dataset"
    elif frame is None:
        total = int(history["total_count"])
        churn_count = int(history["churn_count"])
        non_churn_count = int(history["non_churn_count"])
        volume_caption = "Prediction rows across runs; customers may repeat"
    else:
        total = len(frame)
        churn_count = None
        non_churn_count = None
        volume_caption = "Rows in the current dataset"

    churn_rate = churn_count / total if total and churn_count is not None else None
    retention_rate = (
        non_churn_count / total if total and non_churn_count is not None else None
    )
    accuracy = model["metrics"].get("Accuracy") if model else None
    _render_kpi_styles()
    cards = st.columns(4)
    with cards[0]:
        _render_kpi("Total customers", f"{total:,}", volume_caption)
    with cards[1]:
        _render_kpi(
            "Predicted churn",
            f"{churn_count:,}" if churn_count is not None else "—",
            f"{churn_rate:.1%} of analyzed rows" if churn_rate is not None else "Train a model to score rows",
            progress=churn_rate,
            color="#F472B6",
        )
    with cards[2]:
        _render_kpi(
            "Retention rate",
            f"{retention_rate:.1%}" if retention_rate is not None else "—",
            f"{non_churn_count:,} predicted non-churn" if non_churn_count is not None else "No prediction data yet",
            progress=retention_rate,
            color="#22D3EE",
        )
    with cards[3]:
        _render_kpi(
            "Model accuracy",
            f"{accuracy:.1%}" if accuracy is not None else "—",
            "Saved training holdout score" if accuracy is not None else "Train a model to evaluate accuracy",
            progress=accuracy,
            color="#A78BFA",
        )

    if model is None:
        st.info("Train a model to enable churn prediction, risk segmentation, and explainability.")
    else:
        st.success(
            f"Active model: **{model['selected_model']}** · "
            f"holdout F1-score: **{model['metrics']['F1-score']:.3f}**"
        )

    left, right = st.columns(2)
    with left:
        _render_churn_distribution(frame, scored, history)
    with right:
        st.subheader("Interactive customer analytics")
        _render_dataset_charts(frame, scored)

    recent = get_recent_activity(user["id"])
    if recent:
        st.subheader("Recent prediction activity")
        activity = pd.DataFrame(recent)
        activity["created_at"] = pd.to_datetime(activity["created_at"], errors="coerce")
        activity = activity.dropna(subset=["created_at"]).sort_values("created_at")
        if not activity.empty:
            figure = px.bar(
                activity,
                x="created_at",
                y=["churn_count", "non_churn_count"],
                barmode="stack",
                labels={
                    "created_at": "Run date",
                    "value": "Customers",
                    "variable": "Prediction",
                },
                title="Prediction activity by run",
                color_discrete_map={
                    "churn_count": "#A78BFA",
                    "non_churn_count": "#22D3EE",
                },
            )
            st.plotly_chart(
                _plotly_theme(figure),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            activity = activity.rename(
                columns={
                    "created_at": "Date",
                    "total_count": "Customers",
                    "churn_count": "Predicted churn",
                    "non_churn_count": "Predicted non-churn",
                }
            )
            st.dataframe(activity, hide_index=True, width="stretch")
    else:
        st.caption("Prediction activity will appear here after your first CSV analysis.")


def render_insights(user):
    st.header("Model insights")
    model = load_model(user["id"])
    if model is None:
        st.info("Train a model first to generate churn and evaluation visualizations.")
        return
    st.caption(
        f"Insights from the most recent training run · selected model: "
        f"{model['selected_model']}"
    )
    render_training_visualizations(model)
    render_model_visualizations(model)
