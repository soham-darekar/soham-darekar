import base64

import streamlit as st

from src.config import PROJECT_ROOT


BACKGROUND_IMAGE_PATH = PROJECT_ROOT / "assets" / "abstract_background.svg"


def apply_global_styles():
    image_data = base64.b64encode(BACKGROUND_IMAGE_PATH.read_bytes()).decode("ascii")
    st.markdown(
        f"""
        <style>
        .stApp {{
            color: #F1F5F9;
            background-color: #080D1C;
            background-image:
                linear-gradient(115deg, rgba(7, 11, 24, 0.38), rgba(8, 13, 28, 0.5)),
                url("data:image/svg+xml;base64,{image_data}");
            background-size: cover, 112% 112%;
            background-position: center, 50% 50%;
            background-attachment: fixed;
            isolation: isolate;
        }}

        .stApp::before {{
            content: "";
            position: fixed;
            inset: 0;
            z-index: 0;
            pointer-events: none;
            background-image:
                radial-gradient(ellipse at 12% 18%, rgba(124, 58, 237, 0.19), transparent 34%),
                radial-gradient(ellipse at 87% 24%, rgba(37, 99, 235, 0.18), transparent 31%),
                radial-gradient(ellipse at 72% 88%, rgba(6, 182, 212, 0.13), transparent 30%),
                radial-gradient(circle, rgba(226, 232, 240, 0.42) 1px, transparent 1.6px),
                radial-gradient(circle, rgba(165, 180, 252, 0.28) 1px, transparent 1.6px);
            background-size: 100% 100%, 100% 100%, 100% 100%, 190px 190px, 270px 270px;
            background-position: center, center, center, 12px 20px, 88px 106px;
            animation: atmosphere-drift 38s ease-in-out infinite alternate;
        }}

        [data-testid="stAppViewContainer"],
        [data-testid="stSidebar"],
        [data-testid="stHeader"] {{
            position: relative;
            z-index: 1;
        }}

        [data-testid="stMainBlockContainer"] {{
            padding-top: 2rem;
            animation: page-arrive 420ms ease-out both;
        }}

        h1, h2, h3 {{
            color: #F8FAFC;
            letter-spacing: -0.025em;
        }}

        h1 {{
            background: linear-gradient(100deg, #F8FAFC 5%, #C4B5FD 56%, #67E8F9 100%);
            background-clip: text;
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        p, label, [data-testid="stCaptionContainer"] {{
            color: #CBD5E1;
        }}

        [data-testid="stHeader"] {{
            background: rgba(8, 13, 28, 0.55);
            backdrop-filter: blur(14px);
        }}

        [data-testid="stSidebar"] {{
            background: rgba(8, 13, 28, 0.78);
            border-right: 1px solid rgba(148, 163, 184, 0.16);
            backdrop-filter: blur(18px);
            transition: background-color 200ms ease;
        }}

        [data-testid="stForm"],
        [data-testid="stMetric"],
        [data-testid="stExpander"],
        [data-testid="stAlert"] {{
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 18px;
            background: rgba(13, 20, 39, 0.74);
            box-shadow: 0 16px 42px rgba(2, 6, 23, 0.22);
            backdrop-filter: blur(16px);
        }}

        [data-testid="stForm"] {{
            padding: 1.4rem;
            animation: card-arrive 420ms ease-out both;
        }}

        [data-testid="stMetric"] {{
            padding: 1rem 1.1rem;
            transition: border-color 180ms ease, transform 180ms ease, box-shadow 180ms ease;
        }}

        [data-testid="stMetric"]:hover {{
            transform: translateY(-3px);
            border-color: rgba(103, 232, 249, 0.42);
            box-shadow: 0 16px 38px rgba(6, 182, 212, 0.1);
        }}

        [data-testid="stMetricLabel"] {{
            color: #A5B4FC;
        }}

        [data-testid="stMetricValue"] {{
            color: #F8FAFC;
        }}

        [data-testid="stFileUploaderDropzone"] {{
            border: 1px dashed rgba(103, 232, 249, 0.52);
            border-radius: 16px;
            background: rgba(15, 23, 42, 0.72);
            transition: border-color 180ms ease, background-color 180ms ease, box-shadow 180ms ease;
        }}

        [data-testid="stFileUploaderDropzone"]:hover {{
            border-color: #67E8F9;
            background: rgba(30, 41, 69, 0.82);
            box-shadow: 0 0 26px rgba(6, 182, 212, 0.12);
        }}

        [data-baseweb="input"] > div,
        [data-baseweb="textarea"] > div,
        [data-baseweb="select"] > div {{
            border-color: rgba(148, 163, 184, 0.24);
            border-radius: 10px;
            background-color: rgba(15, 23, 42, 0.82);
        }}

        [data-baseweb="input"] input,
        [data-baseweb="textarea"] textarea {{
            color: #F1F5F9;
        }}

        div.stButton > button,
        div.stFormSubmitButton > button,
        div.stDownloadButton > button {{
            border-radius: 11px;
            transition: transform 160ms ease, box-shadow 160ms ease, border-color 160ms ease;
        }}

        div.stButton > button:hover,
        div.stFormSubmitButton > button:hover,
        div.stDownloadButton > button:hover {{
            transform: translateY(-2px);
            border-color: rgba(103, 232, 249, 0.72);
            box-shadow: 0 8px 22px rgba(139, 92, 246, 0.22);
        }}

        button[data-baseweb="tab"] {{
            color: #94A3B8;
            transition: color 160ms ease;
        }}

        button[data-baseweb="tab"][aria-selected="true"] {{
            color: #C4B5FD;
        }}

        [data-testid="stVegaLiteChart"],
        [data-testid="stPyplot"],
        [data-testid="stDataFrame"] {{
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 16px;
            background: rgba(13, 20, 39, 0.66);
            animation: chart-arrive 480ms ease-out both;
        }}

        [data-testid="stProgressBar"] > div > div {{
            background: linear-gradient(90deg, #8B5CF6, #3B82F6, #22D3EE);
        }}

        @keyframes atmosphere-drift {{
            from {{ background-position: center, center, center, 12px 20px, 88px 106px; }}
            to {{ background-position: center, center, center, 72px 64px, 24px 42px; }}
        }}

        @keyframes page-arrive {{
            from {{ opacity: 0; transform: translateY(7px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        @keyframes card-arrive {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        @keyframes chart-arrive {{
            from {{ opacity: 0; transform: translateY(8px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        @media (max-width: 760px) {{
            [data-testid="stMainBlockContainer"] {{
                padding: 1.2rem 1rem 2rem;
            }}

            div[data-testid="stHorizontalBlock"] {{
                flex-wrap: wrap;
                gap: 0.8rem;
            }}

            div[data-testid="column"] {{
                flex: 1 1 100% !important;
                width: 100% !important;
                min-width: 0 !important;
            }}
        }}

        @media (prefers-reduced-motion: reduce) {{
            .stApp::before,
            [data-testid="stMainBlockContainer"],
            [data-testid="stForm"],
            [data-testid="stVegaLiteChart"],
            [data-testid="stPyplot"],
            [data-testid="stDataFrame"] {{
                animation: none;
            }}

            [data-testid="stMetric"],
            [data-testid="stSidebar"],
            div.stButton > button,
            div.stFormSubmitButton > button,
            div.stDownloadButton > button {{
                transition: none;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
