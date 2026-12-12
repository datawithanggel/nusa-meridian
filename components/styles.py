
import streamlit as st


def load_global_styles():

    st.markdown(
        """
        <style>

        /* =====================================
           WARNA UTAMA NUSA MERIDIAN
        ===================================== */

        :root {
            --ocean: #123B4A;
            --teal: #2A9D8F;
            --teal-light: #DDF0EB;
            --coral: #E87555;
            --sand: #E5CBA5;
            --mist: #F3F7F5;
            --white: #FFFFFF;
            --text: #173D48;
            --muted: #70868A;
            --border: #DFE9E5;
        }


        /* =====================================
           BACKGROUND DAN KONTEN
        ===================================== */

        .stApp {
            background-color: var(--mist);
            color: var(--text);
        }

        [data-testid="stHeader"] {
            background: rgba(243,247,245,0.96);
        }

        .block-container {
            max-width: 1440px;
            padding: 2.2rem 3rem 3rem;
        }

        h1, h2, h3, h4 {
            color: var(--ocean) !important;
            font-weight: 700;
        }


        /* =====================================
           SIDEBAR
        ===================================== */

        [data-testid="stSidebar"] {
            background-color: var(--ocean);
            border-right: 1px solid rgba(255,255,255,0.1);
        }

        [data-testid="stSidebar"] * {
            color: var(--white);
        }

        [data-testid="stSidebar"] hr {
            border-color: rgba(255,255,255,0.2);
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            padding: 9px 12px;
            border-radius: 9px;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: rgba(42,157,143,0.25);
        }


        /* =====================================
           TOMBOL
        ===================================== */

        .stButton > button,
        .stFormSubmitButton > button {
            background-color: var(--teal);
            color: white;
            border: 1px solid var(--teal);
            border-radius: 9px;
            font-weight: 650;
            transition: 0.2s ease;
        }

        .stButton > button:hover,
        .stFormSubmitButton > button:hover {
            background-color: var(--ocean);
            border-color: var(--ocean);
            color: white;
        }


        /* =====================================
           INPUT
        ===================================== */

        .stTextInput input,
        .stTextArea textarea,
        .stNumberInput input {
            background-color: white !important;
            color: var(--ocean) !important;
            border: 1px solid var(--border) !important;
            border-radius: 8px !important;
        }

        .stTextInput input:focus,
        .stTextArea textarea:focus {
            border-color: var(--teal) !important;
            box-shadow: 0 0 0 2px rgba(42,157,143,0.12);
        }

        [data-testid="stForm"] {
            background: white;
            padding: 1.5rem;
            border: 1px solid var(--border);
            border-radius: 14px;
        }


        /* =====================================
           HERO CARD
        ===================================== */

        .hero-card {
            background: linear-gradient(
                125deg,
                #123B4A,
                #176B70,
                #2A9D8F
            );
            padding: 2.5rem;
            border-radius: 18px;
            color: white;
            margin-bottom: 2rem;
            box-shadow: 0 8px 24px rgba(18,59,74,0.12);
        }

        .hero-card h1,
        .hero-card p {
            color: white !important;
        }

        .hero-eyebrow {
            color: #BCE7DB;
            font-size: 12px;
            letter-spacing: 2px;
            font-weight: 700;
        }


        /* =====================================
           METRIC CARD
        ===================================== */

        .metric-card {
            background: white;
            border: 1px solid var(--border);
            border-radius: 13px;
            padding: 20px;
            min-height: 115px;
            box-shadow: 0 3px 12px rgba(18,59,74,0.04);
        }

        .metric-label {
            color: var(--muted);
            font-size: 12px;
            margin-bottom: 12px;
        }

        .metric-value {
            color: var(--ocean);
            font-size: 27px;
            font-weight: 750;
        }


        /* =====================================
           SECTION CARD
        ===================================== */

        .section-card {
            background: white;
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 22px;
            min-height: 145px;
            box-shadow: 0 3px 12px rgba(18,59,74,0.04);
        }

        .section-card h3 {
            color: var(--ocean);
            margin-bottom: 10px;
        }

        .muted-text {
            color: var(--muted);
            font-size: 14px;
            line-height: 1.7;
        }


        /* =====================================
           LANDING PAGE
        ===================================== */

        .brand-title {
            color: var(--ocean);
            font-size: 38px;
            font-weight: 800;
            letter-spacing: 1px;
        }

        .brand-subtitle {
            color: var(--teal);
            font-size: 15px;
            font-weight: 650;
            letter-spacing: 1px;
            margin-top: 8px;
        }


        /* =====================================
           RESPONSIVE
        ===================================== */

        @media (max-width: 768px) {

            .block-container {
                padding: 1.5rem 1rem;
            }

            .hero-card {
                padding: 1.5rem;
            }

            .brand-title {
                font-size: 28px;
            }

            .metric-value {
                font-size: 22px;
            }
        }

        </style>
        """,
        unsafe_allow_html=True
    )
