import streamlit as st

from src.ai_pages import (
    render_business_report_page,
    render_chatbot_page,
    render_explainability_page,
    render_retention_page,
)
from src.auth import logout
from src.config import APP_NAME
from src.dashboard import render_dashboard, render_insights
from src.database import initialize_database
from src.data_source_page import render_data_sources_page
from src.pages import render_authentication, render_prediction_page, render_training_page
from src.ui import apply_global_styles


def main():
    st.set_page_config(
        page_title=APP_NAME,
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_global_styles()
    initialize_database()
    st.title(APP_NAME)
    st.caption("Understand customer behavior. Make churn risk actionable.")

    user = st.session_state.get("authenticated_user")
    if user is None:
        render_authentication()
        return

    with st.sidebar:
        st.markdown("### Customer Churn")
        st.caption("Signed in as")
        st.write(user["username"])
        page = st.radio(
            "Navigate",
            [
                "Dashboard",
                "Data Sources",
                "Train model",
                "Predict customers",
                "Insights",
                "Why customers churn",
                "AI Chatbot",
                "AI retention strategy",
                "AI business report",
            ],
            label_visibility="collapsed",
        )
        if st.button("Log out", use_container_width=True):
            logout()
            st.rerun()

    if page == "Dashboard":
        render_dashboard(user)
    elif page == "Data Sources":
        render_data_sources_page(user)
    elif page == "Train model":
        render_training_page(user)
    elif page == "Predict customers":
        render_prediction_page(user)
    elif page == "Insights":
        render_insights(user)
    elif page == "Why customers churn":
        render_explainability_page(user)
    elif page == "AI Chatbot":
        render_chatbot_page(user)
    elif page == "AI retention strategy":
        render_retention_page(user)
    else:
        render_business_report_page(user)


if __name__ == "__main__":
    main()
