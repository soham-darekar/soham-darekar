import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


def render_training_visualizations(model_bundle):
    summary = model_bundle.get("training_summary", {})
    st.subheader("Customer churn distribution")
    distribution = pd.DataFrame(summary.get("churn_distribution", []))
    if not distribution.empty:
        st.bar_chart(distribution, x="Churn", y="Customers", color="#3B82F6")

    left, right = st.columns(2)
    contract = pd.DataFrame(summary.get("contract_churn", []))
    with left:
        st.subheader("Churn by contract type")
        if not contract.empty:
            st.bar_chart(contract, x="Contract", y=["No", "Yes"])
        else:
            st.info("Contract breakdown is not available.")

    tenure = pd.DataFrame(summary.get("tenure_churn", []))
    with right:
        st.subheader("Churn by tenure")
        if not tenure.empty:
            st.bar_chart(tenure, x="Tenure group", y="Churn rate", color="#F97316")
        else:
            st.info("Tenure breakdown is not available.")

    monthly = pd.DataFrame(summary.get("monthly_charges", []))
    st.subheader("Monthly charges vs churn")
    if not monthly.empty:
        st.bar_chart(monthly, x="Churn", y="Average monthly charges", color="#14B8A6")


def render_model_visualizations(model_bundle):
    comparison = pd.DataFrame(model_bundle.get("comparison", []))
    left, right = st.columns(2)
    with left:
        st.subheader("Model comparison")
        if not comparison.empty:
            st.bar_chart(
                comparison,
                x="Model",
                y=["Accuracy", "Precision", "Recall", "F1-score"],
            )
            st.dataframe(comparison, hide_index=True, width="stretch")
    with right:
        matrix = model_bundle.get("confusion_matrix")
        if matrix:
            render_confusion_matrix(matrix, title="Selected model confusion matrix")


def render_confusion_matrix(matrix, title="Confusion matrix"):
    st.subheader(title)
    figure, axis = plt.subplots(figsize=(5, 4))
    figure.patch.set_facecolor("#0D1427")
    axis.set_facecolor("#0D1427")
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="mako",
        cbar=False,
        xticklabels=["Predicted No", "Predicted Yes"],
        yticklabels=["Actual No", "Actual Yes"],
        annot_kws={"color": "#F8FAFC"},
        ax=axis,
    )
    axis.set_xlabel("Prediction", color="#CBD5E1")
    axis.set_ylabel("Actual", color="#CBD5E1")
    axis.tick_params(colors="#CBD5E1")
    st.pyplot(figure)
    plt.close(figure)
