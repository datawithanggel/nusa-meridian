
import streamlit as st


def load_global_styles():

    st.markdown(
        """
        <style>

        :root {
            --ocean: #123B4A;
            --teal: #2A9D8F;
            --teal-light: #DDF0EB;
            --coral: #E87555;
            --sand: #E5CBA5;
            --mist: #F3F7F5;
            --white: #FFFFFF;
            --text: #173D48;
            --muted: #647B80;
            --border: #DFE9E5;
        }

        /* BACKGROUND */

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

        /* TEKS UTAMA */

        h1, h2, h3, h4, h5 {
            color: var(--ocean) !important;
            font-weight: 700;
        }

        p, li, span, label,
        [data-testid="stMarkdownContainer"] p {
            color: var(--text);
        }

        /* LABEL INPUT DAN FORM */

        .stTextInput label,
        .stTextArea label,
        .stNumberInput label,
        .stSelectbox label,
        .stFileUploader label,
        .stRadio label,
        .stCheckbox label,
        [data-testid="stWidgetLabel"] p {
            color: var(--ocean) !important;
            font-weight: 600 !important;
        }

        /* INPUT */

        .stTextInput input,
        .stTextArea textarea,
        .stNumberInput input {
            background-color: #FFFFFF !important;
            color: var(--ocean) !important;
            border: 1px solid var(--border) !important;
            border-radius: 9px !important;
        }

        .stTextInput input::placeholder,
        .stTextArea textarea::placeholder {
            color: #71868A !important;
            opacity: 1 !important;
        }

        .stTextInput input:focus,
        .stTextArea textarea:focus {
            border-color: var(--teal) !important;
            box-shadow: 0 0 0 2px rgba(42,157,143,0.12);
        }

        /* RADIO BUTTON DAN REGISTER */

        [data-testid="stRadio"] label,
        [data-testid="stRadio"] label p,
        [data-testid="stRadio"] label span {
            color: var(--ocean) !important;
        }

        [data-testid="stRadio"] {
            color: var(--ocean) !important;
        }

        /* PASSWORD */

        [data-testid="stTextInputRootElement"] button {
            color: var(--ocean) !important;
            background-color: #FFFFFF !important;
        }

        /* FORM */

        [data-testid="stForm"] {
            background: #FFFFFF;
            padding: 1.5rem;
            border: 1px solid var(--border);
            border-radius: 14px;
        }

        /* BUTTON */

        .stButton > button,
        .stFormSubmitButton > button {
            background-color: var(--teal);
            color: #FFFFFF !important;
            border: 1px solid var(--teal);
            border-radius: 9px;
            font-weight: 650;
            transition: 0.2s ease;
        }

        .stButton > button p,
        .stFormSubmitButton > button p {
            color: #FFFFFF !important;
        }

        .stButton > button:hover,
        .stFormSubmitButton > button:hover {
            background-color: var(--ocean);
            border-color: var(--ocean);
            color: #FFFFFF !important;
        }

        /* SIDEBAR */

        [data-testid="stSidebar"] {
            background-color: var(--ocean);
            border-right: 1px solid rgba(255,255,255,0.1);
        }

        [data-testid="stSidebar"] * {
            color: #FFFFFF;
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

        /* HERO CARD */

        .hero-card {
            background: linear-gradient(
                125deg,
                #123B4A,
                #176B70,
                #2A9D8F
            );
            padding: 2.5rem;
            border-radius: 18px;
            color: #FFFFFF;
            margin-bottom: 2rem;
            box-shadow: 0 8px 24px rgba(18,59,74,0.12);
        }

        .hero-card h1,
        .hero-card p {
            color: #FFFFFF !important;
        }

        .hero-eyebrow {
            color: #BCE7DB !important;
            font-size: 12px;
            letter-spacing: 2px;
            font-weight: 700;
        }

        /* METRIC CARD */

        .metric-card {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: 13px;
            padding: 20px;
            min-height: 115px;
            box-shadow: 0 3px 12px rgba(18,59,74,0.04);
        }

        .metric-label {
            color: var(--muted) !important;
            font-size: 12px;
            margin-bottom: 12px;
        }

        .metric-value {
            color: var(--ocean) !important;
            font-size: 27px;
            font-weight: 750;
        }

        /* SECTION CARD */

        .section-card {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 22px;
            min-height: 145px;
            box-shadow: 0 3px 12px rgba(18,59,74,0.04);
        }

        .section-card h3 {
            color: var(--ocean) !important;
            margin-bottom: 10px;
        }

        .muted-text {
            color: var(--muted) !important;
            font-size: 14px;
            line-height: 1.7;
        }

        /* LANDING PAGE */

        .brand-title {
            color: var(--ocean) !important;
            font-size: 38px;
            font-weight: 800;
            letter-spacing: 1px;
        }

        .brand-subtitle {
            color: var(--teal) !important;
            font-size: 15px;
            font-weight: 650;
            letter-spacing: 1px;
            margin-top: 8px;
        }

        /* RESPONSIVE */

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

                /* PERBAIKAN KONTRAS LABEL LOGIN DAN REGISTER */

        section.main [data-testid="stWidgetLabel"],
        section.main [data-testid="stWidgetLabel"] *,
        section.main [data-testid="stRadio"] label,
        section.main [data-testid="stRadio"] label *,
        section.main [data-testid="stRadio"] p,
        section.main .stTextInput label,
        section.main .stTextInput label *,
        section.main .stTextInput p {
            color: #123B4A !important;
            opacity: 1 !important;
        }


/* ALERT DAN PESAN NOTIFIKASI */

[data-testid="stAlert"] {
    border-radius: 10px !important;
}

[data-testid="stAlert"][kind="error"] {
    background-color: #FDE8E7 !important;
    border: 1px solid #E8B5B1 !important;
}

[data-testid="stAlert"][kind="error"] p,
[data-testid="stAlert"][kind="error"] div,
[data-testid="stAlert"][kind="error"] span {
    color: #8F2525 !important;
    opacity: 1 !important;
}

[data-testid="stAlert"][kind="success"] {
    background-color: #E2F3E9 !important;
}

[data-testid="stAlert"][kind="success"] p,
[data-testid="stAlert"][kind="success"] div,
[data-testid="stAlert"][kind="success"] span {
    color: #17633B !important;
    opacity: 1 !important;
}

[data-testid="stAlert"][kind="warning"] {
    background-color: #FFF3D9 !important;
}

[data-testid="stAlert"][kind="warning"] p,
[data-testid="stAlert"][kind="warning"] div,
[data-testid="stAlert"][kind="warning"] span {
    color: #795000 !important;
    opacity: 1 !important;
}


        </style>

        </style>
        """,
        unsafe_allow_html=True
    )
