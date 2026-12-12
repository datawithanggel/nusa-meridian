
# ============================================================
# NUSA MERIDIAN
# Geographic Exploration and Tourism Discovery
# Complete Streamlit Website
# ============================================================

from pathlib import Path
from difflib import SequenceMatcher
from io import BytesIO
import base64
import html
import math
import warnings
import textwrap

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from PIL import Image, ImageOps
from sklearn.neighbors import NearestNeighbors
from streamlit_folium import st_folium


# ============================================================
# 1. KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="NUSA MERIDIAN | Discover Indonesia",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================
# HTML RENDERING COMPATIBILITY
# ============================================================
import textwrap

_original_st_markdown = st.markdown


def _render_markdown_with_html_fix(
    body,
    *args,
    **kwargs
):
    """
    Mengirim HTML langsung ke st.html()
    agar tidak ditampilkan sebagai blok kode.
    Markdown biasa tetap menggunakan st.markdown().
    """

    unsafe_html = kwargs.get(
        "unsafe_allow_html",
        args[0] if args else False
    )

    if unsafe_html and isinstance(body, str):

        html_content = textwrap.dedent(body).strip()

        return st.html(html_content)

    return _original_st_markdown(
        body,
        *args,
        **kwargs
    )


st.markdown = _render_markdown_with_html_fix

# ============================================================
# 2. DIREKTORI PROYEK
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

ASSET_DIR = PROJECT_DIR / "assets"
PHOTO_DIR = ASSET_DIR / "photos"
DATA_DIR = PROJECT_DIR / "data"
RESULT_DIR = PROJECT_DIR / "hasil"
IMAGE_DIR = PROJECT_DIR / "gambar_wisata"

BRAND_BOARD_FILE = ASSET_DIR / "logo_nusa_meridian.jpeg"
BRAND_SYMBOL_FILE = ASSET_DIR / "nusa_meridian_symbol.png"

DATA_FILE = DATA_DIR / "hasil_clustering_wisata.csv"
SOURCE_DATA_FILE = DATA_DIR / "wisata_indonesia_scope_final.csv"

KMEANS_RESULT_FILE = (
    RESULT_DIR
    / "kmeans_geografis_final"
    / "model_final"
    / "hasil_kmeans_k11.csv"
)

DBSCAN_RESULT_FILE = (
    RESULT_DIR
    / "dbscan_geografis"
    / "model_final"
    / "hasil_dbscan_final.csv"
)
AGGLOMERATIVE_RESULT_FILE = (
    RESULT_DIR
    / "agglomerative_geografis"
    / "analisis_kandidat"
    / "hasil_ward_k11.csv"
)

OPTICS_RESULT_FILE = (
    RESULT_DIR
    / "optics_geografis"
    / "optics_kandidat_C.csv"
)

# Buat folder aset jika belum tersedia.
ASSET_DIR.mkdir(parents=True, exist_ok=True)
PHOTO_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. IDENTITAS BRAND
# ============================================================

BRAND_NAME = "NUSA MERIDIAN"

BRAND_TAGLINE = (
    "ACROSS EVERY MERIDIAN, "
    "DISCOVER A WORLD OF WONDERS."
)

COLORS = {
    "ocean": "#123B4A",
    "teal": "#2A9D8F",
    "coral": "#E76F51",
    "sand": "#E9CBA7",
    "mist": "#F4F7F5",
    "white": "#FFFFFF",
    "dark": "#18323A",
    "muted": "#718187",
    "border": "#E2EBE8",
    "soft_teal": "#EAF5F1",
    "soft_coral": "#FCEDE8",
    "soft_sand": "#F8F1E8",
    "noise": "#929A9E"
}

KMEANS_PALETTE = [
    "#123B4A",
    "#2A9D8F",
    "#E76F51",
    "#D4A65A",
    "#527C8A",
    "#7A9E7E",
    "#9B789A",
    "#6486A5",
    "#C17B61",
    "#8B9B55",
    "#53616D"
]

DBSCAN_PALETTE = [
    "#123B4A",
    "#2A9D8F",
    "#E76F51",
    "#D4A65A",
    "#527C8A",
    "#7A9E7E",
    "#9B789A",
    "#6486A5",
    "#C17B61",
    "#8B9B55",
    "#53616D",
    "#B56D85",
    "#6D9C9A",
    "#A18B63"
]

# Konfigurasi final tidak diubah.
KMEANS_CONFIG = {
    "n_clusters": 11,
    "random_state": 42,
    "n_init": 20,
    "silhouette": 0.602172,
    "davies_bouldin": 0.639605
}

DBSCAN_CONFIG = {
    "eps_km": 50,
    "min_samples": 6,
    "metric": "haversine",
    "algorithm": "ball_tree",
    "n_clusters": 14,
    "clustered": 375,
    "noise": 190,
    "silhouette": 0.736008,
    "davies_bouldin": 0.199557
}

# ============================================================
# 5. CSS UTAMA WEBSITE
# ============================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap'
);

:root {
    --ocean: #123B4A;
    --teal: #2A9D8F;
    --coral: #E76F51;
    --sand: #E9CBA7;
    --mist: #F4F7F5;
    --white: #FFFFFF;
    --dark: #18323A;
    --muted: #718187;
    --border: #E2EBE8;
    --soft_teal: #EAF5F1;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #FFFFFF;
    color: var(--dark);
}

[data-testid="stHeader"] {
    background: rgba(255,255,255,0.97);
}

[data-testid="stToolbar"] {
    right: 1rem;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.1rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: var(--ocean) !important;
    font-family: 'DM Sans', sans-serif !important;
    letter-spacing: -0.035em;
}

p, label {
    color: var(--dark);
}

a {
    color: var(--teal);
}

/* BRAND HEADER */

.brandbar {
    display: flex;
    align-items: center;
    gap: 13px;
    padding: 5px 0 12px;
}

.brand-symbol {
    width: 65px;
    height: 58px;
    object-fit: contain;
}

.brandname {
    font-family: 'Playfair Display', serif;
    color: var(--ocean);
    font-size: 23px;
    font-weight: 700;
    letter-spacing: .04em;
    line-height: 1.2;
}

.brandtag {
    color: var(--teal);
    font-size: 9px;
    font-weight: 700;
    letter-spacing: .13em;
    margin-top: 5px;
}

/* NAVIGATION */

.nav-divider {
    height: 1px;
    background: var(--border);
    margin: 12px 0 18px;
}

.stButton > button {
    border-radius: 999px;
    min-height: 40px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--ocean);
    font-weight: 700;
    transition: all .2s ease;
}

.stButton > button:hover {
    background: var(--soft_teal);
    border-color: #D5E9E2;
    color: var(--teal);
}

.stButton > button[kind="primary"] {
    background: var(--ocean);
    border-color: var(--ocean);
    color: white;
}

.stButton > button[kind="primary"]:hover {
    background: var(--teal);
    border-color: var(--teal);
    color: white;
}

/* HERO */

.hero {
    min-height: 500px;
    border-radius: 24px;
    overflow: hidden;
    padding: 55px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    background-color: var(--ocean);
    background-position: center;
    background-size: cover;
    margin: 12px 0 28px;
}

.hero h1 {
    color: white !important;
    font-family: 'Playfair Display', serif !important;
    font-size: clamp(36px, 5vw, 65px);
    line-height: 1.12;
    max-width: 780px;
    margin: 9px 0 17px;
}

.hero p {
    color: rgba(255,255,255,.93);
    max-width: 610px;
    font-size: 15px;
    line-height: 1.8;
}

.hero-eyebrow {
    color: #D9F0E9;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: .18em;
}

/* SECTION */

.section-intro {
    margin-top: 35px;
    margin-bottom: 17px;
}

.eyebrow {
    color: var(--teal);
    font-size: 10px;
    font-weight: 800;
    letter-spacing: .16em;
    text-transform: uppercase;
    margin-bottom: 7px;
}

.section-intro h2 {
    color: var(--ocean);
    font-size: 27px;
    margin: 0;
}

.section-intro p {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.7;
    margin-top: 7px;
}

/* METRICS */

.metric-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 19px;
    min-height: 115px;
    box-shadow: 0 5px 20px rgba(18,59,74,.045);
}

.metric-icon {
    font-size: 20px;
}

.metric-label {
    color: var(--muted);
    font-size: 12px;
    margin-top: 6px;
}

.metric-value {
    color: var(--ocean);
    font-size: 27px;
    font-weight: 800;
    margin-top: 4px;
}

/* DESTINATION */

.destination-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 15px;
    margin-bottom: 12px;
    transition: all .2s ease;
}

.destination-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 9px 25px rgba(18,59,74,.09);
}

.destination-card h3 {
    font-size: 16px;
    margin: 11px 0 5px;
}

.destination-card p {
    color: var(--muted);
    font-size: 12px;
}

/* PANELS */

.soft-panel {
    background: linear-gradient(
        120deg,
        #EAF5F1,
        #F4F7F5,
        #F8F1E8
    );
    padding: 28px;
    border-radius: 20px;
    margin: 20px 0;
}

.soft-panel p {
    color: #526A6D;
    line-height: 1.8;
}

/* INPUTS */

.stTextInput input,
.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"] {
    border-radius: 12px;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border-radius: 13px;
    overflow: hidden;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* EXPANDER */

[data-testid="stExpander"] {
    border: 1px solid var(--border);
    border-radius: 13px;
}

/* FOOTER */

.site-footer {
    border-top: 1px solid var(--border);
    margin-top: 45px;
    padding-top: 22px;
    text-align: center;
    color: var(--muted);
    font-size: 11px;
    line-height: 1.8;
}

footer {
    visibility: hidden;
}

/* RESPONSIVE */

/* SECTION HEADING — KONSISTENSI SELURUH HALAMAN */

.section-heading {
    margin-top: 30px;
    margin-bottom: 18px;
}

.section-eyebrow {
    color: #2A9D8F;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.section-title {
    color: #123B4A;
    font-family: 'DM Sans', sans-serif;
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -0.035em;
    line-height: 1.3;
    margin-bottom: 8px;
}

.section-description {
    color: #718187;
    font-size: 13px;
    line-height: 1.8;
    max-width: 760px;
}

@media (max-width: 768px) {
    .section-heading {
        margin-top: 23px;
    }

    .section-title {
        font-size: 23px;
    }

    .section-description {
        font-size: 12px;
    }
}
@media (max-width: 768px) {

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero {
        min-height: 390px;
        padding: 27px;
    }

    .hero h1 {
        font-size: 37px;
    }

    .brandname {
        font-size: 18px;
    }

    .brand-symbol {
        width: 52px;
        height: 48px;
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# AKHIR BAGIAN 1
# LANJUTKAN DENGAN BAGIAN 2
# ============================================================


# ============================================================
# NUSA MERIDIAN
# BAGIAN 2 - DATA, MODEL, LOGO, DAN KOMPONEN GAMBAR
# ============================================================


# ============================================================
# 6. FUNGSI NORMALISASI DATA
# ============================================================

def normalize_text(value):
    """Membersihkan teks untuk proses pencocokan data."""

    if pd.isna(value):
        return ""

    return str(value).strip()


def normalize_destination_name(value):
    """Normalisasi nama destinasi."""

    return normalize_text(value).lower()


def clean_destination_data(df):
    """Membersihkan struktur dasar dataset wisata."""

    df = df.copy()

    text_columns = [
        "kategori",
        "nama_wisata",
        "alamat",
        "provinsi",
        "kota_kabupaten",
        "nama_lengkap",
        "deskripsi",
        "path",
        "path_gambar"
    ]

    for column in text_columns:
        if column in df.columns:
            df[column] = (
                df[column]
                .fillna("")
                .astype(str)
                .str.strip()
            )

    for column in ["latitude", "longitude"]:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    if "nama_wisata" in df.columns:
        df = df[
            df["nama_wisata"].astype(str).str.strip() != ""
        ]

    if {"latitude", "longitude"}.issubset(df.columns):

        df = df.dropna(
            subset=["latitude", "longitude"]
        )

        df = df[
            df["latitude"].between(-90, 90)
            & df["longitude"].between(-180, 180)
        ]

    df = df.drop_duplicates(
        subset=["nama_wisata", "latitude", "longitude"]
    )

    df = df.reset_index(drop=True)

    return df


# ============================================================
# 7. KUNCI PENGGABUNGAN DATASET
# ============================================================

def create_destination_key(df):
    """
    Membuat kunci berdasarkan nama destinasi
    dan koordinat geografis.
    """

    result = df.copy()

    result["_destination_key"] = (
        result["nama_wisata"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        + "|"
        + pd.to_numeric(
            result["latitude"],
            errors="coerce"
        ).round(6).astype(str)
        + "|"
        + pd.to_numeric(
            result["longitude"],
            errors="coerce"
        ).round(6).astype(str)
    )

    return result


# ============================================================
# 8. MEMUAT HASIL K-MEANS
# ============================================================

@st.cache_data(show_spinner=False)
def load_kmeans_result(file_path, modified_time):

    path = Path(file_path)

    if not path.exists():
        return None

    try:
        df = pd.read_csv(path)

        required = [
            "nama_wisata",
            "latitude",
            "longitude",
            "cluster"
        ]

        if not all(column in df.columns for column in required):
            return None

        df = create_destination_key(df)

        df = df[
            ["_destination_key", "cluster"]
        ].copy()

        df = df.rename(
            columns={"cluster": "cluster_kmeans"}
        )

        df["cluster_kmeans"] = pd.to_numeric(
            df["cluster_kmeans"],
            errors="coerce"
        )

        return df.drop_duplicates(
            subset=["_destination_key"]
        )

    except Exception as error:
        print("Gagal membaca hasil K-Means:", error)
        return None


# ============================================================
# 9. MEMUAT HASIL DBSCAN
# ============================================================

@st.cache_data(show_spinner=False)
def load_dbscan_result(file_path, modified_time):

    path = Path(file_path)

    if not path.exists():
        return None

    try:
        df = pd.read_csv(path)

        required = [
            "nama_wisata",
            "latitude",
            "longitude",
            "cluster"
        ]

        if not all(column in df.columns for column in required):
            return None

        df = create_destination_key(df)

        df = df[
            ["_destination_key", "cluster"]
        ].copy()

        df = df.rename(
            columns={"cluster": "cluster_dbscan"}
        )

        df["cluster_dbscan"] = pd.to_numeric(
            df["cluster_dbscan"],
            errors="coerce"
        )

        return df.drop_duplicates(
            subset=["_destination_key"]
        )

    except Exception as error:
        print("Gagal membaca hasil DBSCAN:", error)
        return None

    
# ============================================================
# 9A. MEMUAT HASIL AGGLOMERATIVE WARD
# ============================================================

@st.cache_data(show_spinner=False)
def load_agglomerative_result(file_path, modified_time):

    path = Path(file_path)

    if not path.exists():
        return None

    try:
        df = pd.read_csv(path)

        required = [
            "nama_wisata",
            "latitude",
            "longitude",
            "cluster"
        ]

        if not all(column in df.columns for column in required):
            return None

        df = create_destination_key(df)

        df = df[
            ["_destination_key", "cluster"]
        ].copy()

        df = df.rename(
            columns={"cluster": "cluster_agglomerative"}
        )

        df["cluster_agglomerative"] = pd.to_numeric(
            df["cluster_agglomerative"],
            errors="coerce"
        )

        return df.drop_duplicates(
            subset=["_destination_key"]
        )

    except Exception as error:
        print("Gagal membaca hasil Agglomerative Ward:", error)
        return None


# ============================================================
# 9B. MEMUAT HASIL OPTICS
# ============================================================

@st.cache_data(show_spinner=False)
def load_optics_result(file_path, modified_time):

    path = Path(file_path)

    if not path.exists():
        return None

    try:
        df = pd.read_csv(path)

        required = [
            "nama_wisata",
            "latitude",
            "longitude",
            "cluster_optics"
        ]

        if not all(column in df.columns for column in required):
            return None

        df = create_destination_key(df)

        df = df[
            ["_destination_key", "cluster_optics"]
        ].copy()

        df["cluster_optics"] = pd.to_numeric(
            df["cluster_optics"],
            errors="coerce"
        )

        return df.drop_duplicates(
            subset=["_destination_key"]
        )

    except Exception as error:
        print("Gagal membaca hasil OPTICS:", error)
        return None

# ============================================================
# 10. MEMUAT DATASET UTAMA
# ============================================================

@st.cache_data(show_spinner=False)
def load_main_dataset(file_path, modified_time):

    path = Path(file_path)

    if not path.exists():
        return None

    try:
        df = pd.read_csv(path)
        df = clean_destination_data(df)

        return df

    except Exception as error:
        print("Gagal membaca dataset:", error)
        return None


# ============================================================
# 11. INTEGRASI DATASET DAN HASIL CLUSTERING
# ============================================================

def integrate_tourism_data():

    # Dataset sumber utama
    source = load_main_dataset(
        str(SOURCE_DATA_FILE),
        SOURCE_DATA_FILE.stat().st_mtime
        if SOURCE_DATA_FILE.exists()
        else 0
    )

    # Fallback dataset
    if source is None:

        source = load_main_dataset(
            str(DATA_FILE),
            DATA_FILE.stat().st_mtime
            if DATA_FILE.exists()
            else 0
        )

    if source is None:
        return None

    source = clean_destination_data(source)
    source = create_destination_key(source)

    # Daftar empat algoritma clustering
    model_files = [
        (
            KMEANS_RESULT_FILE,
            load_kmeans_result,
            "cluster_kmeans"
        ),
        (
            DBSCAN_RESULT_FILE,
            load_dbscan_result,
            "cluster_dbscan"
        ),
        (
            AGGLOMERATIVE_RESULT_FILE,
            load_agglomerative_result,
            "cluster_agglomerative"
        ),
        (
            OPTICS_RESULT_FILE,
            load_optics_result,
            "cluster_optics"
        )
    ]

    # Integrasi label setiap algoritma
    for file_path, loader, cluster_column in model_files:

        result = loader(
            str(file_path),
            file_path.stat().st_mtime
            if file_path.exists()
            else 0
        )

        if result is not None:

            source = source.merge(
                result,
                on="_destination_key",
                how="left",
                validate="one_to_one"
            )

        else:

            source[cluster_column] = np.nan

    # Membersihkan kolom kunci sementara
    source = source.drop(
        columns=["_destination_key"],
        errors="ignore"
    )

    source = source.reset_index(drop=True)

    return source

# ============================================================
# 12. MEMUAT DATA APLIKASI
# ============================================================

try:

    DATA = integrate_tourism_data()

    if DATA is None:
        raise FileNotFoundError(
            "Dataset wisata atau file hasil clustering "
            "tidak ditemukan. Periksa folder data dan hasil."
        )

    DATA = clean_destination_data(DATA)

    DATA_AVAILABLE = True

except Exception as error:

    DATA = pd.DataFrame()
    DATA_AVAILABLE = False

    st.error(
        f"Terjadi masalah saat memuat dataset: {error}"
    )


# ============================================================
# 13. STATUS INTEGRASI MODEL
# ============================================================

if DATA_AVAILABLE:

    KMEANS_AVAILABLE = (
        "cluster_kmeans" in DATA.columns
        and DATA["cluster_kmeans"].notna().any()
    )

    DBSCAN_AVAILABLE = (
        "cluster_dbscan" in DATA.columns
        and DATA["cluster_dbscan"].notna().any()
    )

    AGGLOMERATIVE_AVAILABLE = (
        "cluster_agglomerative" in DATA.columns
        and DATA["cluster_agglomerative"].notna().any()
    )

    OPTICS_AVAILABLE = (
        "cluster_optics" in DATA.columns
        and DATA["cluster_optics"].notna().any()
    )

else:

    KMEANS_AVAILABLE = False
    DBSCAN_AVAILABLE = False
    AGGLOMERATIVE_AVAILABLE = False
    OPTICS_AVAILABLE = False


# ============================================================
# 13A. PEMERIKSAAN INTEGRITAS HASIL CLUSTERING
# ============================================================

with st.expander("Pemeriksaan Integrasi Empat Algoritma"):

    if DATA_AVAILABLE:

        st.write("Jumlah destinasi dalam dataset:", len(DATA))

        model_columns = {
            "K-Means": "cluster_kmeans",
            "DBSCAN": "cluster_dbscan",
            "Agglomerative Ward": "cluster_agglomerative",
            "OPTICS": "cluster_optics"
        }

        validation_rows = []

        for model_name, column in model_columns.items():

            if column in DATA.columns:

                labels = DATA[column]

                valid_count = int(labels.notna().sum())
                missing_count = int(labels.isna().sum())

                cluster_count = labels[
                    labels.notna() & (labels != -1)
                ].nunique()

                noise_count = int(
                    (labels == -1).sum()
                )

                validation_rows.append({
                    "Algoritma": model_name,
                    "Label Terbaca": valid_count,
                    "Label Kosong": missing_count,
                    "Jumlah Cluster": cluster_count,
                    "Noise": noise_count
                })

            else:

                validation_rows.append({
                    "Algoritma": model_name,
                    "Label Terbaca": 0,
                    "Label Kosong": len(DATA),
                    "Jumlah Cluster": 0,
                    "Noise": 0
                })

        validation_df = pd.DataFrame(validation_rows)

        st.dataframe(
            validation_df,
            use_container_width=True,
            hide_index=True
        )

        if len(DATA) == 565 and (
            validation_df["Label Terbaca"] == 565
        ).all():

            st.success(
                "Seluruh label empat algoritma berhasil "
                "terintegrasi pada 565 destinasi."
            )

        else:

            st.warning(
                "Integrasi belum sepenuhnya sesuai. "
                "Periksa jumlah label terbaca dan label kosong."
            )

    else:

        st.error("Dataset utama belum berhasil dimuat.")

# ============================================================
# 14. MEMPROSES LOGO BRAND
# ============================================================

def prepare_brand_symbol():

    if BRAND_SYMBOL_FILE.exists():
        return BRAND_SYMBOL_FILE

    if not BRAND_BOARD_FILE.exists():
        return None

    try:

        with Image.open(BRAND_BOARD_FILE) as original:

            image = ImageOps.exif_transpose(
                original
            ).convert("RGBA")

            # Crop simbol utama dari papan identitas.
            symbol = image.crop(
                (95, 65, 890, 390)
            )

            # Mempertahankan rasio gambar.
            symbol.thumbnail((700, 500))

            symbol.save(BRAND_SYMBOL_FILE)

        return BRAND_SYMBOL_FILE

    except Exception as error:

        print("Pemrosesan logo gagal:", error)

        return None


BRAND_SYMBOL = prepare_brand_symbol()


# ============================================================
# 15. MEMBUAT BASE64 GAMBAR
# ============================================================

def image_to_base64(image_path):

    path = Path(image_path)

    if not path.exists():
        return None

    try:

        with open(path, "rb") as image_file:

            return base64.b64encode(
                image_file.read()
            ).decode("utf-8")

    except Exception:
        return None


# ============================================================
# 16. MENCARI FOTO DESTINASI
# ============================================================

def resolve_destination_image(row):

    """
    Mencari foto berdasarkan:
    1. path_gambar
    2. path
    3. Folder gambar_wisata
    4. Folder assets/photos

    Tidak membuat gambar AI atau mengganti foto
    dengan destinasi lain.
    """

    candidates = []

    path_gambar = normalize_text(
        row.get("path_gambar", "")
    )

    path = normalize_text(
        row.get("path", "")
    )

    for value in [path_gambar, path]:

        if not value:
            continue

        candidate = Path(value)

        if candidate.is_absolute():
            candidates.append(candidate)
        else:
            candidates.extend([
                PROJECT_DIR / candidate,
                BASE_DIR / candidate,
                IMAGE_DIR / candidate.name,
                PHOTO_DIR / candidate.name
            ])

    name = normalize_text(
        row.get("nama_wisata", "")
    )

    safe_name = (
        name.replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
    )

    for folder in [IMAGE_DIR, PHOTO_DIR]:

        candidates.extend([
            folder / f"{safe_name}.jpg",
            folder / f"{safe_name}.jpeg",
            folder / f"{safe_name}.png",
            folder / f"{safe_name}.webp",
            folder / safe_name / "cover.jpg",
            folder / safe_name / "cover.jpeg"
        ])

    supported_extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    ]

    checked = set()

    for candidate in candidates:

        candidate = Path(candidate)

        if candidate in checked:
            continue

        checked.add(candidate)

        if candidate.is_file():
            if candidate.suffix.lower() in supported_extensions:
                return candidate

        # Mendukung path yang berupa folder.
        if candidate.is_dir():

            for extension in supported_extensions:

                images = sorted(
                    candidate.glob(f"*{extension}")
                )

                if images:
                    return images[0]

    return None


# ============================================================
# 17. MENAMPILKAN FOTO DESTINASI
# ============================================================

def display_destination_image(
    row,
    width=None,
    use_container_width=True
):

    image_path = resolve_destination_image(row)

    if image_path is not None:

        try:

            st.image(
                str(image_path),
                width=width,
                use_container_width=use_container_width
                if width is None else False
            )

            return True

        except Exception:
            pass

    st.markdown(
        """
        <div style="
            width:100%;
            min-height:180px;
            background:#F4F7F5;
            border:1px dashed #C9DAD4;
            border-radius:14px;
            display:flex;
            align-items:center;
            justify-content:center;
            flex-direction:column;
            color:#718187;
            text-align:center;
            padding:15px;
        ">
            <div style="font-size:32px;">🌿</div>
            <div style="
                font-size:11px;
                margin-top:8px;
                font-weight:600;
            ">
                Foto destinasi belum tersedia
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    return False


# ============================================================
# 18. FORMAT INFORMASI DESTINASI
# ============================================================

def get_destination_location(row):

    city = normalize_text(
        row.get("kota_kabupaten", "")
    )

    province = normalize_text(
        row.get("provinsi", "")
    )

    if city and province:
        return f"{city}, {province}"

    if province:
        return province

    if city:
        return city

    return "Indonesia"


def get_destination_description(row, max_length=260):

    description = normalize_text(
        row.get("deskripsi", "")
    )

    if not description or description.lower() == "deskripsi tidak ditemukan":
        return "Informasi destinasi belum tersedia."

    if len(description) > max_length:
        return description[:max_length].rsplit(" ", 1)[0] + "..."

    return description


def get_cluster_label(value):

    if pd.isna(value):
        return "Belum tersedia"

    try:

        cluster = int(value)

        if cluster == -1:
            return "Noise"

        return f"Cluster {cluster + 1}"

    except (ValueError, TypeError):
        return "Belum tersedia"
    
def get_cluster_column(model_name):
    """
    Mengembalikan nama kolom cluster
    berdasarkan algoritma yang dipilih.
    """

    cluster_columns = {
        "K-Means": "cluster_kmeans",
        "DBSCAN": "cluster_dbscan",
        "Agglomerative Ward": "cluster_agglomerative",
        "OPTICS": "cluster_optics"
    }

    return cluster_columns.get(model_name)


def is_density_based_model(model_name):
    """
    Menentukan algoritma yang memiliki label noise (-1).
    """

    return model_name in ["DBSCAN", "OPTICS"]

# ============================================================
# 19. FUNGSI RINGKASAN DATA
# ============================================================

def get_tourism_summary():

    if DATA.empty:
        return {
            "destinations": 0,
            "categories": 0,
            "provinces": 0
        }

    return {
        "destinations": len(DATA),
        "categories": DATA["kategori"].nunique()
        if "kategori" in DATA.columns else 0,
        "provinces": DATA["provinsi"].nunique()
        if "provinsi" in DATA.columns else 0
    }


# ============================================================
# AKHIR BAGIAN 2
# LANJUTKAN DENGAN BAGIAN 3
# ============================================================


# ============================================================
# NUSA MERIDIAN
# BAGIAN 3 - HEADER, NAVIGASI, BERANDA, DAN FOOTER
# ============================================================


# ============================================================
# 20. STATE NAVIGASI
# ============================================================

if "current_page" not in st.session_state:
    st.session_state["current_page"] = "Home"

if "selected_destination" not in st.session_state:
    st.session_state["selected_destination"] = None

if "destination_search" not in st.session_state:
    st.session_state["destination_search"] = ""


def navigate_to(page):

    if page in PAGES:
        st.session_state["current_page"] = page

def open_destination(destination_name):

    st.session_state["selected_destination"] = destination_name

    # Hapus data destinasi spesifik dari pilihan sebelumnya
    st.session_state["selected_destination_record"] = None

    st.session_state["current_page"] = "Destination"

# ============================================================
# 21. KOMPONEN HEADER BRAND
# ============================================================

def render_brand():

    logo_col, text_col, spacer_col = st.columns(
        [0.75, 3.8, 2.5],
        vertical_alignment="center"
    )

    with logo_col:

        if BRAND_SYMBOL and BRAND_SYMBOL.exists():
            st.image(
                str(BRAND_SYMBOL),
                width=72
            )
        else:
            st.markdown(
                """
                <div style="
                    font-size:42px;
                    color:#2A9D8F;
                    text-align:center;
                ">⌁</div>
                """,
                unsafe_allow_html=True
            )

    with text_col:

        st.markdown(
            f"""
            <div class="brandbar">
                <div>
                    <div class="brandname">
                        {BRAND_NAME}
                    </div>
                    <div class="brandtag">
                        {BRAND_TAGLINE}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with spacer_col:

        st.markdown(
            """
            <div style="
                text-align:right;
                color:#718187;
                font-size:10px;
                letter-spacing:1px;
                line-height:1.8;
                padding-top:8px;
            ">
                DISCOVER THE BEAUTY<br>
                OF INDONESIA
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# 22. NAVIGASI HORIZONTAL
# ============================================================

def render_navigation():

    render_brand()

    st.markdown(
        '<div class="nav-divider"></div>',
        unsafe_allow_html=True
    )

    navigation_items = [
    ("Home", "Home"),
    ("Travel", "Travel"),
    ("Destination", "Destination"),
    ("Nearby", "Nearby"),
    ("Analysis", "Analysis"),
    ("Statistics", "Statistics"),
    ("Our Story", "Our Story"),
    ("Login", "Login")
]

    column_widths = [
    0.75, 0.75, 1.1, 0.85,
    0.9, 0.95, 1.0, 0.75
]

    nav_columns = st.columns(
        column_widths,
        gap="small"
    )

    for index, (label, target) in enumerate(navigation_items):

        with nav_columns[index]:

            active = (
                st.session_state["current_page"] == target
            )

            st.button(
                label,
                key=f"main_nav_{index}",
                use_container_width=True,
                type="primary" if active else "secondary",
                on_click=navigate_to,
                args=(target,)
            )

    st.markdown(
        '<div class="nav-divider"></div>',
        unsafe_allow_html=True
    )


# ============================================================
# 23. KOMPONEN SECTION TITLE
# ============================================================

def render_section_title(
    eyebrow,
    title,
    description=None
):

    description_html = ""

    if description:

        description_html = f"""
        <p>{html.escape(str(description))}</p>
        """

    st.markdown(
        f"""
        <div class="section-intro">
            <div class="eyebrow">
                {html.escape(str(eyebrow))}
            </div>

            <h2>
                {html.escape(str(title))}
            </h2>

            {description_html}
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 24. KOMPONEN FOOTER
# ============================================================

def render_footer():

    st.markdown(
        """
        <div class="site-footer">

            <div style="
                color:#123B4A;
                font-family:Georgia,serif;
                font-size:18px;
                font-weight:700;
                letter-spacing:2px;
                margin-bottom:8px;
            ">
                NUSA MERIDIAN
            </div>

            <div style="
                color:#2A9D8F;
                letter-spacing:2px;
                font-size:9px;
                font-weight:700;
                margin-bottom:12px;
            ">
                ACROSS EVERY MERIDIAN,
                DISCOVER A WORLD OF WONDERS.
            </div>

            Exploring the beauty, diversity, and geography
            of Indonesian tourism.

            <br><br>

            © 2026 NUSA MERIDIAN · Data Science Capstone Project

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 25. KOMPONEN HERO BERANDA
# ============================================================

def render_home_hero():

    hero_candidates = [
        PHOTO_DIR / "hero_indonesia.jpg",
        PHOTO_DIR / "hero_indonesia.jpeg",
        PHOTO_DIR / "hero_indonesia.webp",
        PHOTO_DIR / "hero.jpg"
    ]

    hero_image = None

    for candidate in hero_candidates:

        if candidate.exists():
            hero_image = candidate
            break

    if hero_image:

        try:

            encoded_image = image_to_base64(hero_image)

            suffix = hero_image.suffix.lower()

            mime_types = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".webp": "image/webp"
            }

            mime = mime_types.get(
                suffix,
                "image/jpeg"
            )

            background_style = (
                "background-image:linear-gradient("
                "90deg,rgba(8,39,49,.78),"
                "rgba(8,39,49,.20)),"
                f"url(data:{mime};base64,{encoded_image});"
                "background-position:center;"
                "background-size:cover;"
            )

        except Exception:

            background_style = """
                background:
                linear-gradient(
                    125deg,
                    #123B4A,
                    #2A9D8F
                );
            """

    else:

        background_style = """
            background:
            linear-gradient(
                125deg,
                #123B4A,
                #1B6570,
                #2A9D8F
            );
        """


    st.html(
       f"""
       <div class="hero" style="{background_style}">

            <div class="hero-eyebrow">
            YOUR JOURNEY STARTS HERE
        </div>

        <h1>
            Start Your Exciting Journey
            to Explore the World
        </h1>

        <p>
            Discover Indonesia's remarkable destinations,
            breathtaking landscapes, and unforgettable
            cultural experiences.
        </p>

    </div>
    """
    )

    if hero_image is None:

        st.caption(
            "Foto hero asli akan ditampilkan setelah "
            "hero_indonesia.jpg dimasukkan ke assets/photos."
        )


# ============================================================
# 26. KOMPONEN PENCARIAN DESTINASI
# ============================================================

def render_home_search():

    st.markdown(
        """
        <div style="
            color:#123B4A;
            font-size:18px;
            font-weight:800;
            margin-bottom:8px;
        ">
            Where do you want to explore?
        </div>

        <div style="
            color:#718187;
            font-size:12px;
            margin-bottom:14px;
        ">
            Find your next destination across Indonesia.
        </div>
        """,
        unsafe_allow_html=True
    )

    search_col, button_col = st.columns(
        [5, 1.2],
        vertical_alignment="bottom"
    )

    with search_col:

        search_value = st.text_input(
            "Cari destinasi",
            placeholder="Contoh: Raja Ampat, Borobudur, Pink Beach...",
            label_visibility="collapsed",
            key="home_destination_search"
        )

    with button_col:

        search_clicked = st.button(
            "Explore",
            key="home_search_button",
            type="primary",
            use_container_width=True
        )

    if search_clicked:

        st.session_state["destination_search"] = (
            search_value.strip()
        )

        st.session_state["current_page"] = "Destination"

        st.rerun()


# ============================================================
# 27. KOMPONEN METRIK WEBSITE
# ============================================================

def render_home_metrics():

    summary = get_tourism_summary()

    metric_items = [
        {
            "icon": "📍",
            "label": "Tourist Destinations",
            "value": summary["destinations"]
        },
        {
            "icon": "🌿",
            "label": "Tourism Categories",
            "value": summary["categories"]
        },
        {
            "icon": "🗺️",
            "label": "Provinces",
            "value": summary["provinces"]
        }
    ]

    metric_columns = st.columns(3)

    for column, metric in zip(
        metric_columns,
        metric_items
    ):

        with column:

            st.markdown(
                f"""
                <div class="metric-card">

                    <div class="metric-icon">
                        {metric["icon"]}
                    </div>

                    <div class="metric-label">
                        {metric["label"]}
                    </div>

                    <div class="metric-value">
                        {metric["value"]:,}
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )


# ============================================================
# 28. MENENTUKAN DESTINASI PILIHAN
# ============================================================

def get_featured_destinations(limit=4):

    if DATA.empty:
        return pd.DataFrame()

    featured = DATA.copy()

    # Prioritaskan destinasi dengan informasi lebih lengkap.
    if "nama_wisata" in featured.columns:

        featured = featured[
            featured["nama_wisata"].astype(str).str.strip() != ""
        ]

    if "path_gambar" in featured.columns:

        featured["_has_image"] = (
            featured["path_gambar"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
        )

    else:

        featured["_has_image"] = False

    featured["_image_exists"] = featured.apply(
        lambda row: resolve_destination_image(row) is not None,
        axis=1
    )

    featured = featured.sort_values(
        ["_image_exists", "_has_image"],
        ascending=False
    )

    return featured.head(limit).drop(
        columns=[
            "_has_image",
            "_image_exists"
        ],
        errors="ignore"
    )


# ============================================================
# 29. KOMPONEN KARTU DESTINASI
# ============================================================

def render_destination_cards(
    destinations,
    columns_per_row=4,
    key_prefix="destination"
):

    if destinations is None or destinations.empty:

        st.info(
            "Belum ada destinasi yang dapat ditampilkan."
        )

        return

    records = destinations.to_dict("records")

    for start in range(
        0,
        len(records),
        columns_per_row
    ):

        current_records = records[
            start:start + columns_per_row
        ]

        columns = st.columns(
            columns_per_row,
            gap="medium"
        )

        for column, row in zip(
            columns,
            current_records
        ):

            name = normalize_text(
                row.get("nama_wisata", "")
            )

            category = normalize_text(
                row.get("kategori", "")
            )

            location = get_destination_location(row)

            with column:

                st.markdown(
                    '<div class="destination-card">',
                    unsafe_allow_html=True
                )

                display_destination_image(row)

                st.markdown(
                    f"""
                    <div style="
                        color:#2A9D8F;
                        font-size:10px;
                        font-weight:800;
                        text-transform:uppercase;
                        letter-spacing:1px;
                        margin-top:10px;
                    ">
                        {html.escape(category or "Destination")}
                    </div>

                    <div style="
                        color:#123B4A;
                        font-size:16px;
                        font-weight:800;
                        margin-top:5px;
                    ">
                        {html.escape(name)}
                    </div>

                    <div style="
                        color:#718187;
                        font-size:11px;
                        margin-top:5px;
                        margin-bottom:12px;
                    ">
                        📍 {html.escape(location)}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if st.button(
                    "Explore Destination",
                    key=f"{key_prefix}_{start}_{name}",
                    use_container_width=True
                ):

                    open_destination(name)
                    st.rerun()

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )


# ============================================================
# 30. BAGIAN DESTINASI PILIHAN BERANDA
# ============================================================

def render_featured_section():

    render_section_title(
        "CURATED FOR YOUR JOURNEY",
        "Discover Beautiful Destinations",
        "A glimpse of the wonderful places waiting to be explored."
    )

    featured = get_featured_destinations(
        limit=4
    )

    render_destination_cards(
        featured,
        columns_per_row=4,
        key_prefix="featured"
    )

    if st.button(
        "Explore All Destinations →",
        key="home_all_destinations"
    ):

        navigate_to("Destination")
        st.rerun()


# ============================================================
# 31. BAGIAN KATEGORI WISATA
# ============================================================

def render_category_section():

    if DATA.empty or "kategori" not in DATA.columns:
        return

    render_section_title(
        "EXPLORE BY INTEREST",
        "Find Your Kind of Adventure",
        "Choose the experience that matches your journey."
    )

    categories = (
        DATA["kategori"]
        .dropna()
        .astype(str)
        .str.strip()
    )

    categories = sorted([
        category
        for category in categories.unique()
        if category
    ])

    if not categories:
        st.info("Kategori wisata belum tersedia.")
        return

    category_icons = {
        "pantai": "🏖️",
        "gunung": "⛰️",
        "wisata alam": "🌿",
        "museum": "🏛️",
        "candi": "🛕",
        "air terjun": "💧",
        "danau": "🏞️",
        "pulau": "🏝️",
        "taman nasional": "🌳"
    }

    selected_categories = categories[:8]

    category_columns = st.columns(4)

    for index, category in enumerate(
        selected_categories
    ):

        icon = category_icons.get(
            category.lower(),
            "🧭"
        )

        with category_columns[index % 4]:

            if st.button(
                f"{icon}  {category}",
                key=f"category_home_{index}",
                use_container_width=True
            ):

                st.session_state["selected_category"] = category
                st.session_state["destination_category_filter"] = category
                st.session_state["destination_page"] = 1
                st.session_state["current_page"] = "Destination"
                st.rerun()

# ============================================================
# 32. BAGIAN AJAKAN EKSPLORASI
# ============================================================

def render_exploration_banner():

    st.markdown(
        """
        <div class="soft-panel">

            <div class="eyebrow">
                THE JOURNEY IS YOURS
            </div>

            <div style="
                font-family:Georgia,serif;
                font-size:29px;
                color:#123B4A;
                font-weight:700;
                line-height:1.3;
                margin-bottom:10px;
            ">
                Every Destination Has a Story.
            </div>

            <p>
                From breathtaking coastlines to cultural landmarks,
                discover Indonesia through a new perspective.
                Explore destinations, understand their geography,
                and find places worth visiting.
            </p>

        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button(
        "Start Exploring →",
        key="exploration_banner_button",
        type="primary"
    ):

        navigate_to("Destination")
        st.rerun()


# ============================================================
# 33. HALAMAN BERANDA UTAMA
# ============================================================

def page_home():

    if not DATA_AVAILABLE:
        st.error(
            "Dataset belum berhasil dimuat. "
            "Periksa file pada folder data dan hasil."
        )
        return

    # Hero sinematik.
    render_home_hero()

    # Kolom pencarian.
    render_home_search()

    # Statistik ringkas.
    render_section_title(
        "NUSA MERIDIAN AT A GLANCE",
        "Explore Indonesia, One Destination at a Time",
        "A geographic overview of the destinations in our dataset."
    )

    render_home_metrics()

    # Destinasi pilihan.
    render_featured_section()

    # Kategori wisata.
    render_category_section()

    # Ajakan eksplorasi.
    render_exploration_banner()


# ============================================================
# 34. FOOTER HALAMAN
# ============================================================

def render_page_footer():

    render_footer()


# ============================================================
# AKHIR BAGIAN 3
# LANJUTKAN DENGAN BAGIAN 4
# ============================================================


# ============================================================
# NUSA MERIDIAN
# BAGIAN 4 - DESTINATION EXPLORER, DETAIL, DAN KNN
# ============================================================


# ============================================================
# 35. STATE HALAMAN DESTINASI
# ============================================================

if "selected_category" not in st.session_state:
    st.session_state["selected_category"] = "Semua Kategori"

if "selected_province" not in st.session_state:
    st.session_state["selected_province"] = "Semua Provinsi"

if "destination_page" not in st.session_state:
    st.session_state["destination_page"] = 1

if "nearby_origin" not in st.session_state:
    st.session_state["nearby_origin"] = None


# ============================================================
# 36. FUNGSI FILTER DATASET
# ============================================================

def filter_destinations(
    df,
    keyword="",
    category="Semua Kategori",
    province="Semua Provinsi"
):

    if df is None or df.empty:
        return pd.DataFrame()

    filtered = df.copy()

    if category != "Semua Kategori":
        filtered = filtered[
            filtered["kategori"].astype(str) == category
        ]

    if province != "Semua Provinsi":
        filtered = filtered[
            filtered["provinsi"].astype(str) == province
        ]

    keyword = normalize_text(keyword).lower()

    if keyword:

        searchable_columns = [
            "nama_wisata",
            "kategori",
            "provinsi",
            "kota_kabupaten",
            "alamat",
            "deskripsi"
        ]

        available_columns = [
            column for column in searchable_columns
            if column in filtered.columns
        ]

        mask = pd.Series(
            False,
            index=filtered.index
        )

        for column in available_columns:

            mask |= (
                filtered[column]
                .fillna("")
                .astype(str)
                .str.lower()
                .str.contains(
                    keyword,
                    regex=False
                )
            )

        filtered = filtered[mask]

    return filtered.reset_index(drop=True)


# ============================================================
# 37. KOMPONEN FILTER DESTINASI
# ============================================================

def render_destination_filters():

    st.markdown(
        """
        <div style="
            color:#123B4A;
            font-size:17px;
            font-weight:800;
            margin-bottom:12px;
        ">
            Find Your Destination
        </div>
        """,
        unsafe_allow_html=True
    )

    search_col, category_col, province_col = st.columns(
        [2, 1.25, 1.25]
    )

    with search_col:

        keyword = st.text_input(
            "Search destination",
            value=st.session_state.get(
                "destination_search",
                ""
            ),
            placeholder="Search destination, city, or province...",
            key="destination_catalog_search"
        )

    categories = ["Semua Kategori"]

    if "kategori" in DATA.columns:

        categories += sorted([
            value
            for value in DATA["kategori"].dropna().astype(str).unique()
            if value.strip()
        ])

    provinces = ["Semua Provinsi"]

    if "provinsi" in DATA.columns:

        provinces += sorted([
            value
            for value in DATA["provinsi"].dropna().astype(str).unique()
            if value.strip()
        ])

    with category_col:

        category = st.selectbox(
            "Category",
            categories,
            index=(
                categories.index(
                    st.session_state["selected_category"]
                )
                if st.session_state["selected_category"] in categories
                else 0
            ),
            key="destination_category_filter"
        )

    with province_col:

        province = st.selectbox(
            "Province",
            provinces,
            index=(
                provinces.index(
                    st.session_state["selected_province"]
                )
                if st.session_state["selected_province"] in provinces
                else 0
            ),
            key="destination_province_filter"
        )

    st.session_state["selected_category"] = category
    st.session_state["selected_province"] = province
    st.session_state["destination_search"] = keyword

    return keyword, category, province


# ============================================================
# 38. HALAMAN KATALOG DESTINASI
# ============================================================

def page_destinations():

    render_section_title(
        "DESTINATION DISCOVERY",
        "Explore Indonesia",
        "Find destinations, discover new places, and plan your next journey."
    )

    keyword, category, province = render_destination_filters()

    filtered = filter_destinations(
        DATA,
        keyword=keyword,
        category=category,
        province=province
    )

    st.markdown(
        f"""
        <div style="
            background:#EAF5F1;
            border-radius:12px;
            padding:13px 17px;
            margin:17px 0;
            color:#123B4A;
            font-size:13px;
        ">
            <b>{len(filtered):,}</b>
            destinations found
        </div>
        """,
        unsafe_allow_html=True
    )

    if filtered.empty:

        st.info(
            "Destinasi tidak ditemukan. "
            "Coba ubah kata kunci atau filter."
        )

        return

    # Pagination.
    per_page = 12

    total_pages = max(
        1,
        math.ceil(len(filtered) / per_page)
    )

    current_page = min(
        max(
            1,
            st.session_state["destination_page"]
        ),
        total_pages
    )

    start = (current_page - 1) * per_page

    end = start + per_page

    page_data = filtered.iloc[start:end]

    render_destination_cards(
        page_data,
        columns_per_row=3,
        key_prefix=f"catalog_{current_page}"
    )

    st.markdown("---")

    previous_col, page_col, next_col = st.columns(
        [1, 2, 1]
    )

    with previous_col:

        if st.button(
            "← Previous",
            disabled=current_page <= 1,
            key="destination_previous"
        ):

            st.session_state["destination_page"] -= 1
            st.rerun()

    with page_col:

        st.markdown(
            f"""
            <div style="
                text-align:center;
                padding:10px;
                color:#718187;
                font-size:12px;
            ">
                Page <b>{current_page}</b> of <b>{total_pages}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    with next_col:

        if st.button(
            "Next →",
            disabled=current_page >= total_pages,
            key="destination_next"
        ):

            st.session_state["destination_page"] += 1
            st.rerun()


# ============================================================
# 39. MENCARI DETAIL DESTINASI
# ============================================================

def get_destination_by_name(name):

    if DATA.empty or not name:
        return None

    matched = DATA[
        DATA["nama_wisata"].astype(str) == str(name)
    ]

    if matched.empty:
        return None

    return matched.iloc[0]


# ============================================================
# 40. DETAIL DESTINASI
# ============================================================

def render_destination_detail():

    selected_name = st.session_state.get(
        "selected_destination"
    )

    if not selected_name:
        return False

    
    selected_record = st.session_state.get(
        "selected_destination_record"
    )

    if isinstance(selected_record, dict):

        matched = DATA[
            (DATA["nama_wisata"].astype(str) == str(selected_record["nama_wisata"]))
            & np.isclose(
                pd.to_numeric(DATA["latitude"], errors="coerce"),
                float(selected_record["latitude"]),
                equal_nan=False
            )
            & np.isclose(
                pd.to_numeric(DATA["longitude"], errors="coerce"),
                float(selected_record["longitude"]),
                equal_nan=False
            )
        ]

        if not matched.empty:
            destination = matched.iloc[0]
        else:
            destination = get_destination_by_name(selected_name)

    else:
        destination = get_destination_by_name(selected_name)


        st.warning(
            "Informasi destinasi tidak ditemukan."
        )

        return True

    if st.button(
        "← Back to Destinations",
        key="detail_back"
    ):

        st.session_state["selected_destination"] = None
        st.session_state["selected_destination_record"] = None
        st.session_state["current_page"] = "Destination"
        st.rerun()

    st.markdown(
        f"""
        <div class="section-intro">
            <div class="eyebrow">DESTINATION DETAILS</div>
            <h2>{html.escape(str(destination["nama_wisata"]))}</h2>
            <p>
                📍 {html.escape(get_destination_location(destination))}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    image_col, information_col = st.columns(
        [1.35, 1],
        gap="large"
    )

    with image_col:

        display_destination_image(destination)

    with information_col:

        st.markdown(
            f"""
            <div style="
                color:#2A9D8F;
                font-size:11px;
                font-weight:800;
                letter-spacing:1px;
                margin-bottom:9px;
            ">
                {html.escape(normalize_text(destination.get("kategori", "")))}
            </div>

            <div style="
                color:#123B4A;
                font-size:25px;
                font-weight:800;
                line-height:1.3;
                margin-bottom:15px;
            ">
                {html.escape(normalize_text(destination["nama_wisata"]))}
            </div>

            <div style="
                color:#718187;
                font-size:13px;
                line-height:1.9;
            ">
                <b>Province:</b>
                {html.escape(normalize_text(destination.get("provinsi", "")) or "-")}
                <br>

                <b>City / Regency:</b>
                {html.escape(normalize_text(destination.get("kota_kabupaten", "")) or "-")}
                <br>

                <b>Category:</b>
                {html.escape(normalize_text(destination.get("kategori", "")) or "-")}
            </div>
            """,
            unsafe_allow_html=True
        )

        latitude = destination.get("latitude")
        longitude = destination.get("longitude")

        if pd.notna(latitude) and pd.notna(longitude):

            st.markdown(
                f"""
                <div style="
                    background:#EAF5F1;
                    padding:12px;
                    border-radius:12px;
                    margin-top:17px;
                    color:#123B4A;
                    font-size:12px;
                ">
                    <b>Geographic Coordinates</b><br>
                    Latitude: {float(latitude):.6f}<br>
                    Longitude: {float(longitude):.6f}
                </div>
                """,
                unsafe_allow_html=True
            )

    render_section_title(
        "ABOUT THIS PLACE",
        "Destination Overview"
    )

    description = normalize_text(
        destination.get("deskripsi", "")
    )

    if description:
        st.write(description)
    else:
        st.info(
            "Deskripsi destinasi belum tersedia."
        )

    address = normalize_text(
        destination.get("alamat", "")
    )

    if address:

        st.markdown("**Address**")

        st.write(address)

    # Peta lokasi detail.
    if (
        pd.notna(destination.get("latitude"))
        and pd.notna(destination.get("longitude"))
    ):

        render_section_title(
            "LOCATION",
            "Find This Destination"
        )

        location_map = folium.Map(
            location=[
                float(destination["latitude"]),
                float(destination["longitude"])
            ],
            zoom_start=12,
            tiles="CartoDB positron"
        )

        folium.Marker(
            [
                float(destination["latitude"]),
                float(destination["longitude"])
            ],
            tooltip=normalize_text(
                destination["nama_wisata"]
            ),
            popup=normalize_text(
                destination["nama_wisata"]
            ),
            icon=folium.Icon(
                color="green",
                icon="map-marker"
            )
        ).add_to(location_map)

        st_folium(
            location_map,
            width=None,
            height=350,
            key="destination_detail_map"
        )

    if st.button(
        "Find Nearby Destinations →",
        type="primary",
        key="detail_nearby_button"
    ):

        st.session_state["nearby_origin"] = selected_name
        st.session_state["nearby_origin_selector"] = selected_name
        st.session_state["current_page"] = "Nearby"
        st.rerun()

    return True


# ============================================================
# 41. HALAMAN DESTINASI DENGAN DETAIL
# ============================================================

def page_destination():

    if not DATA_AVAILABLE:
        st.error("Dataset tidak tersedia.")
        return

    if st.session_state.get("selected_destination"):

        render_destination_detail()

    else:

        page_destinations()


# ============================================================
# 42. PERHITUNGAN JARAK HAVERSINE
# ============================================================

EARTH_RADIUS_KM = 6371.0088


def haversine_distance(
    latitude_1,
    longitude_1,
    latitude_2,
    longitude_2
):

    lat1 = np.radians(latitude_1)
    lon1 = np.radians(longitude_1)

    lat2 = np.radians(latitude_2)
    lon2 = np.radians(longitude_2)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    c = 2 * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )

    return EARTH_RADIUS_KM * c


# ============================================================
# 43. REKOMENDASI LIMA DESTINASI TERDEKAT
# ============================================================
def find_nearest_destinations(
    df,
    selected_destination,
    n_neighbors=5
):
    if df is None or df.empty:
        return pd.DataFrame()

    required_columns = [
        "nama_wisata",
        "latitude",
        "longitude"
    ]

    if not all(
        column in df.columns
        for column in required_columns
    ):
        return pd.DataFrame()

    if n_neighbors <= 0:
        return pd.DataFrame()

    # Destinasi asal harus berupa satu baris data.
    if not isinstance(selected_destination, pd.Series):
        return pd.DataFrame()

    selected_name = str(
        selected_destination["nama_wisata"]
    )

    selected_lat = pd.to_numeric(
        selected_destination["latitude"],
        errors="coerce"
    )

    selected_lon = pd.to_numeric(
        selected_destination["longitude"],
        errors="coerce"
    )

    if pd.isna(selected_lat) or pd.isna(selected_lon):
        return pd.DataFrame()

    # Konversi koordinat menjadi numerik.
    coordinates = df[
        ["latitude", "longitude"]
    ].apply(
        pd.to_numeric,
        errors="coerce"
    )

    valid_mask = (
        coordinates.notna().all(axis=1)
        & coordinates["latitude"].between(-90, 90)
        & coordinates["longitude"].between(-180, 180)
    )

    valid_positions = np.flatnonzero(
        valid_mask.to_numpy()
    )

    if len(valid_positions) <= 1:
        return pd.DataFrame()

    valid_data = df.iloc[
        valid_positions
    ].copy()

    valid_coordinates = coordinates.iloc[
        valid_positions
    ].to_numpy(dtype=float)

    # Identifikasi destinasi asal menggunakan nama
    # dan koordinat secara bersamaan.
    origin_mask = (
        (valid_data["nama_wisata"].astype(str) == selected_name)
        & np.isclose(
            valid_coordinates[:, 0],
            float(selected_lat)
        )
        & np.isclose(
            valid_coordinates[:, 1],
            float(selected_lon)
        )
    )

    origin_positions = np.flatnonzero(
        origin_mask.to_numpy()
    )

    if len(origin_positions) == 0:
        return pd.DataFrame()

    origin_local_position = origin_positions[0]

    origin_radians = np.radians([
        float(selected_lat),
        float(selected_lon)
    ])

    coordinate_radians = np.radians(
        valid_coordinates
    )

    # Model KNN Haversine menggunakan BallTree.
    model = NearestNeighbors(
        n_neighbors=len(valid_data),
        algorithm="ball_tree",
        metric="haversine"
    )

    model.fit(coordinate_radians)

    distances, indices = model.kneighbors(
        origin_radians.reshape(1, -1)
    )

    recommendations = []

    for distance, index in zip(
        distances[0],
        indices[0]
    ):

        # Keluarkan destinasi asal.
        if index == origin_local_position:
            continue

        candidate = valid_data.iloc[index].copy()

        candidate["distance_km"] = (
            distance * EARTH_RADIUS_KM
        )

        recommendations.append(candidate)

    if not recommendations:
        return pd.DataFrame()

    result = pd.DataFrame(
        recommendations
    )

    result = result.sort_values(
        "distance_km"
    )

    return result.head(
        n_neighbors
    ).reset_index(drop=True)

# ============================================================
# 44. KOMPONEN KARTU REKOMENDASI TERDEKAT
# ============================================================

def render_nearby_cards(
    recommendations,
    key_prefix="nearby"
):

    if recommendations.empty:

        st.info(
            "Belum ditemukan destinasi terdekat."
        )

        return

    columns = st.columns(3)

    for index, (_, row) in enumerate(
        recommendations.iterrows()
    ):

        with columns[index % 3]:

            st.markdown(
                '<div class="destination-card">',
                unsafe_allow_html=True
            )

            display_destination_image(row)

            st.markdown(
                f"""
                <div style="
                    color:#2A9D8F;
                    font-size:10px;
                    font-weight:800;
                    margin-top:10px;
                ">
                    {html.escape(normalize_text(row.get("kategori", "")))}
                </div>

                <div style="
                    color:#123B4A;
                    font-size:15px;
                    font-weight:800;
                    margin-top:5px;
                ">
                    {html.escape(normalize_text(row["nama_wisata"]))}
                </div>

                <div style="
                    color:#718187;
                    font-size:11px;
                    margin-top:6px;
                ">
                    📍 {html.escape(get_destination_location(row))}
                </div>

                <div style="
                    color:#123B4A;
                    font-size:14px;
                    font-weight:800;
                    margin-top:12px;
                ">
                    {float(row["distance_km"]):.2f} km
                </div>
                """,
                unsafe_allow_html=True
            )

            if st.button(
                "View Destination",
                key=f"{key_prefix}_{index}",
                use_container_width=True
            ):
                st.session_state["selected_destination"] = (
                normalize_text(row["nama_wisata"])
            )

                st.session_state["selected_destination_record"] = {
                "nama_wisata": row["nama_wisata"],
                "latitude": row["latitude"],
                "longitude": row["longitude"]
            }

                st.session_state["current_page"] = "Destination"

                st.rerun()

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )


# ============================================================
# 45. HALAMAN REKOMENDASI DESTINASI TERDEKAT
# ============================================================
def page_nearby():

    render_section_title(
        "GEOGRAPHIC RECOMMENDATION",
        "Discover Destinations Nearby",
        "Find five destinations geographically closest to your selected place."
    )

    if DATA.empty:
        st.error("Dataset tidak tersedia.")
        return

    # Gunakan posisi baris agar nama destinasi
    # yang sama tetap dapat dibedakan.
    nearby_data = DATA.reset_index(drop=True).copy()

    available_positions = nearby_data.index.tolist()

    def format_destination(position):
        row = nearby_data.iloc[position]

        name = normalize_text(row.get("nama_wisata", ""))
        location = get_destination_location(row)

        return f"{name} — {location}"

    selected_position = st.selectbox(
        "Choose your starting destination",
        options=available_positions,
        format_func=format_destination,
        key="nearby_origin_selector"
    )

    if st.button(
        "Find Nearby Destinations",
        type="primary",
        key="find_nearby_button"
    ):
        st.session_state["nearby_origin_position"] = selected_position

    origin_position = st.session_state.get(
        "nearby_origin_position"
    )

    if origin_position is None:
        return

    if not 0 <= origin_position < len(nearby_data):
        st.warning("Destinasi asal tidak ditemukan.")
        return

    origin = nearby_data.iloc[origin_position]

    recommendations = find_nearest_destinations(
        nearby_data,
        origin,
        n_neighbors=5
    )

    origin_name = normalize_text(
        origin.get("nama_wisata", "")
    )

    st.markdown(
        """
        <div class="soft-panel">
            <div class="eyebrow">
                YOUR SELECTED DESTINATION
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div style="
            color:#123B4A;
            font-size:21px;
            font-weight:800;
        ">
            {html.escape(origin_name)}
        </div>

        <div style="
            color:#718187;
            font-size:12px;
            margin-top:5px;
        ">
            📍 {html.escape(get_destination_location(origin))}
        </div>
        """,
        unsafe_allow_html=True
    )

    render_section_title(
        "RECOMMENDED FOR YOU",
        "Five Nearest Destinations",
        "Ranked by geographic distance using the Haversine metric."
    )

    render_nearby_cards(
        recommendations,
        key_prefix="nearby_recommendation"
    )

    with st.expander(
        "How does this recommendation work?"
    ):

        st.write(
            """
            The system uses the K-Nearest Neighbors (KNN)
            method with Haversine distance.

            The geographic coordinates of the selected
            destination are compared with the coordinates
            of other destinations.

            The system then returns the five closest
            destinations based on calculated geographic
            distance in kilometers.

            This is a geographic proximity recommendation,
            not a prediction of travel time or road distance.
            """
        )

# ============================================================
# AKHIR BAGIAN 4
# LANJUTKAN DENGAN BAGIAN 5
# ============================================================


# ============================================================
# BAGIAN 5 — PETA INTERAKTIF K-MEANS DAN DBSCAN
# ============================================================

def get_cluster_color(cluster_value, model_name):
    """
    Mengambil warna berdasarkan label cluster.
    DBSCAN dan OPTICS menggunakan warna abu-abu untuk noise.
    """

    try:
        cluster_value = int(cluster_value)
    except (TypeError, ValueError):
        return "#9CA3AF"

    if is_density_based_model(model_name) and cluster_value == -1:
        return "#6B7280"

    if model_name in ["K-Means", "Agglomerative Ward"]:
        palette = KMEANS_PALETTE
    else:
        palette = DBSCAN_PALETTE

    if not palette:
        return "#2A9D8F"

    return palette[cluster_value % len(palette)]

# ============================================================
# BAGIAN 6 — ANALISIS CLUSTER DAN EVALUASI MODEL
# ============================================================

# Hasil evaluasi berdasarkan eksperimen yang telah dilakukan.
# Nilai tidak dihitung ulang atau diubah pada bagian tampilan ini.

CLUSTERING_EVALUATION = pd.DataFrame([
    {
        "Model": "K-Means",
        "Jumlah Cluster": 11,
        "Silhouette Score": 0.602172,
        "Davies-Bouldin Index": 0.639605,
        "Keterangan": "Model utama"
    },
    {
        "Model": "DBSCAN",
        "Jumlah Cluster": 14,
        "Silhouette Score": 0.736008,
        "Davies-Bouldin Index": 0.199557,
        "Keterangan": "Dihitung pada data non-noise"
    },
    {
        "Model": "Agglomerative Ward",
        "Jumlah Cluster": 11,
        "Silhouette Score": 0.602740,
        "Davies-Bouldin Index": 0.639024,
        "Keterangan": "Model pembanding"
    }
])

WARD_CONSISTENCY = pd.DataFrame([
    {
        "Jumlah Kelompok": 5,
        "K-Means": 98.124,
        "Agglomerative Ward": 99.257
    },
    {
        "Jumlah Kelompok": 10,
        "K-Means": 96.779,
        "Agglomerative Ward": 98.000
    },
    {
        "Jumlah Kelompok": 15,
        "K-Means": 95.434,
        "Agglomerative Ward": 96.236
    }
])


def render_evaluation_metric_cards():
    """
    Menampilkan metrik evaluasi utama K-Means dan DBSCAN.
    """
    kmeans_result = CLUSTERING_EVALUATION[
        CLUSTERING_EVALUATION["Model"] == "K-Means"
    ].iloc[0]

    dbscan_result = CLUSTERING_EVALUATION[
        CLUSTERING_EVALUATION["Model"] == "DBSCAN"
    ].iloc[0]

    st.markdown("#### Evaluasi K-Means")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Jumlah Cluster",
        int(kmeans_result["Jumlah Cluster"])
    )
    col2.metric(
        "Silhouette Score",
        f'{kmeans_result["Silhouette Score"]:.6f}'
    )
    col3.metric(
        "Davies-Bouldin Index",
        f'{kmeans_result["Davies-Bouldin Index"]:.6f}'
    )

    st.markdown("#### Evaluasi DBSCAN")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Jumlah Cluster",
        int(dbscan_result["Jumlah Cluster"])
    )
    col2.metric(
        "Silhouette Score",
        f'{dbscan_result["Silhouette Score"]:.6f}'
    )
    col3.metric(
        "Davies-Bouldin Index",
        f'{dbscan_result["Davies-Bouldin Index"]:.6f}'
    )


def render_evaluation_explanation():
    """
    Menjelaskan interpretasi metrik evaluasi.
    """
    with st.expander("Memahami metrik evaluasi clustering"):
        st.markdown(
            """
            **1. Silhouette Score**

            Silhouette Score digunakan untuk melihat seberapa baik
            suatu objek berada di dalam cluster dibandingkan dengan
            cluster lainnya. Nilai yang semakin mendekati 1
            menunjukkan pemisahan cluster yang semakin baik.

            **2. Davies-Bouldin Index**

            Davies-Bouldin Index mengukur kemiripan antarcluster
            berdasarkan sebaran anggota dan jarak antarpusat cluster.
            Nilai yang semakin kecil menunjukkan kualitas pemisahan
            cluster yang semakin baik.

            **Catatan interpretasi**

            Nilai evaluasi perlu dibaca dengan memperhatikan metode
            dan data yang digunakan. Khusus DBSCAN, perhitungan
            Silhouette Score dan Davies-Bouldin Index pada eksperimen
            ini menggunakan data yang tidak termasuk noise.
            """
        )


def render_evaluation_comparison():
    """
    Membandingkan nilai evaluasi tiga model.
    """
    st.markdown(
        """
        <div class="section-heading">
            <div class="section-eyebrow">MODEL COMPARISON</div>
            <div class="section-title">Perbandingan Hasil Evaluasi</div>
            <div class="section-description">
                Perbandingan nilai evaluasi dari model clustering
                yang telah diuji.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    comparison = CLUSTERING_EVALUATION.copy()

    col1, col2 = st.columns(2)

    with col1:
        silhouette_chart = px.bar(
            comparison,
            x="Model",
            y="Silhouette Score",
            color="Model",
            text_auto=".4f",
            title="Perbandingan Silhouette Score",
            color_discrete_sequence=[
                COLORS["teal"],
                COLORS["coral"],
                COLORS["ocean"]
            ]
        )

        silhouette_chart.update_layout(
            showlegend=False,
            yaxis_title="Silhouette Score",
            xaxis_title="",
            margin=dict(l=10, r=10, t=55, b=10),
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(
            silhouette_chart,
            use_container_width=True
        )

    with col2:
        dbi_chart = px.bar(
            comparison,
            x="Model",
            y="Davies-Bouldin Index",
            color="Model",
            text_auto=".4f",
            title="Perbandingan Davies-Bouldin Index",
            color_discrete_sequence=[
                COLORS["teal"],
                COLORS["coral"],
                COLORS["ocean"]
            ]
        )

        dbi_chart.update_layout(
            showlegend=False,
            yaxis_title="Davies-Bouldin Index",
            xaxis_title="",
            margin=dict(l=10, r=10, t=55, b=10),
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(
            dbi_chart,
            use_container_width=True
        )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Metrik DBSCAN dihitung pada subset data non-noise, "
        "sehingga nilainya tidak sepenuhnya sebanding langsung "
        "dengan evaluasi K-Means dan Agglomerative Ward."
    )


def render_ward_comparison():
    """
    Menampilkan perbandingan konsistensi geografis
    K-Means dan Agglomerative Ward.
    """
    st.markdown("---")

    st.markdown(
        """
        <div class="section-heading">
            <div class="section-eyebrow">ADDITIONAL EXPERIMENT</div>
            <div class="section-title">Perbandingan dengan Agglomerative Ward</div>
            <div class="section-description">
                Mengamati konsistensi pengelompokan geografis
                pada beberapa jumlah kelompok.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    consistency_long = WARD_CONSISTENCY.melt(
        id_vars="Jumlah Kelompok",
        value_vars=["K-Means", "Agglomerative Ward"],
        var_name="Model",
        value_name="Konsistensi"
    )

    consistency_chart = px.line(
        consistency_long,
        x="Jumlah Kelompok",
        y="Konsistensi",
        color="Model",
        markers=True,
        text="Konsistensi",
        title="Konsistensi Pengelompokan Geografis",
        color_discrete_map={
            "K-Means": COLORS["teal"],
            "Agglomerative Ward": COLORS["coral"]
        }
    )

    consistency_chart.update_traces(
        texttemplate="%{text:.3f}%",
        textposition="top center"
    )

    consistency_chart.update_layout(
        xaxis_title="Jumlah Kelompok",
        yaxis_title="Konsistensi (%)",
        yaxis_range=[90, 101],
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=10, r=10, t=55, b=10)
    )

    st.plotly_chart(
        consistency_chart,
        use_container_width=True
    )

    st.dataframe(
        WARD_CONSISTENCY,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Agglomerative Ward digunakan sebagai model pembanding. "
        "Hasil eksperimen menunjukkan konsistensi geografis "
        "yang tinggi terhadap K-Means pada jumlah kelompok "
        "yang diuji."
    )


def render_model_interpretation():
    """
    Menampilkan interpretasi hasil eksperimen.
    """
    st.markdown("---")

    st.markdown(
        """
        <div class="section-heading">
            <div class="section-eyebrow">INSIGHT & INTERPRETATION</div>
            <div class="section-title">Interpretasi Hasil Model</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f"""
            <div style="
                background:#EAF3F0;
                padding:20px;
                border-radius:14px;
                height:100%;
                border:1px solid #D6E8E1;
            ">
                <div style="
                    color:{COLORS["teal"]};
                    font-size:12px;
                    font-weight:700;
                    letter-spacing:1px;
                ">MODEL UTAMA</div>

                <div style="
                    color:{COLORS["ocean"]};
                    font-size:22px;
                    font-weight:700;
                    margin:8px 0;
                ">K-Means K=11</div>

                <div style="
                    color:#49636A;
                    font-size:13px;
                    line-height:1.8;
                ">
                    Digunakan sebagai model utama untuk
                    pengelompokan geografis destinasi wisata.
                    Pembagian menjadi 11 cluster diterapkan
                    dalam visualisasi dan eksplorasi destinasi
                    pada aplikasi.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div style="
                background:#FFF2EC;
                padding:20px;
                border-radius:14px;
                height:100%;
                border:1px solid #F3DED3;
            ">
                <div style="
                    color:{COLORS["coral"]};
                    font-size:12px;
                    font-weight:700;
                    letter-spacing:1px;
                ">MODEL PEMBANDING</div>

                <div style="
                    color:{COLORS["ocean"]};
                    font-size:22px;
                    font-weight:700;
                    margin:8px 0;
                ">DBSCAN</div>

                <div style="
                    color:#49636A;
                    font-size:13px;
                    line-height:1.8;
                ">
                    Digunakan untuk mengidentifikasi kelompok
                    destinasi berdasarkan kepadatan geografis,
                    sekaligus mengidentifikasi titik yang
                    tidak memenuhi kriteria kepadatan
                    sebagai noise.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("")

    with st.expander("Mengapa K-Means K=11 digunakan sebagai model utama?"):
        st.markdown(
            """
            Pemilihan K-Means dengan 11 cluster mempertimbangkan
            hasil evaluasi dan kebutuhan penerapan pada aplikasi.
            Pengelompokan geografis ini ditujukan untuk membantu
            pengguna memahami persebaran destinasi wisata
            berdasarkan kelompok wilayah.

            Hasil K-Means juga dibandingkan dengan Agglomerative
            Ward untuk melihat konsistensi pengelompokan geografis.
            """
        )

    with st.expander("Mengapa DBSCAN tetap digunakan sebagai pembanding?"):
        st.markdown(
            """
            DBSCAN memiliki pendekatan berbasis kepadatan yang
            berbeda dari K-Means. Metode ini dapat membentuk
            kelompok tanpa menentukan jumlah cluster di awal
            dan dapat mengidentifikasi titik noise.

            Dengan demikian, DBSCAN memberikan sudut pandang
            tambahan untuk memahami pola persebaran destinasi
            wisata.
            """
        )


def page_analysis():
    """
    Halaman utama analisis dan evaluasi clustering.
    """
    render_section_title(
        "Clustering Analysis",
        "Analisis dan Evaluasi Model",
        "Pelajari hasil pengelompokan geografis destinasi wisata "
        "melalui evaluasi metrik dan perbandingan model."
    )

    render_evaluation_metric_cards()

    render_evaluation_explanation()

    st.markdown("---")

    render_evaluation_comparison()

    render_ward_comparison()

    render_model_interpretation()


# ============================================================
# BAGIAN 7 — STATISTIK DAN VISUALISASI DATA WISATA
# ============================================================

def get_statistics_data():
    """
    Menyiapkan dataset untuk kebutuhan visualisasi statistik.
    """
    if DATA.empty:
        return pd.DataFrame()

    stats = DATA.copy()

    if "kategori" in stats.columns:
        stats["kategori"] = (
            stats["kategori"]
            .fillna("Tidak Diketahui")
            .astype(str)
            .str.strip()
        )

    if "provinsi" in stats.columns:
        stats["provinsi"] = (
            stats["provinsi"]
            .fillna("Tidak Diketahui")
            .astype(str)
            .str.strip()
        )

    if "nama_wisata" in stats.columns:
        stats["nama_wisata"] = (
            stats["nama_wisata"]
            .fillna("Tanpa Nama")
            .astype(str)
            .str.strip()
        )

    return stats


def render_statistics_overview(stats):
    """
    Menampilkan angka ringkasan utama dataset.
    """
    total_destinations = len(stats)

    total_categories = (
        stats["kategori"].nunique()
        if "kategori" in stats.columns
        else 0
    )

    total_provinces = (
        stats.loc[
            stats["provinsi"] != "Tidak Diketahui",
            "provinsi"
        ].nunique()
        if "provinsi" in stats.columns
        else 0
    )

    total_cities = (
        stats["kota_kabupaten"].nunique()
        if "kota_kabupaten" in stats.columns
        else 0
    )

    st.markdown(
        """
        <div class="section-heading">
            <div class="section-eyebrow">DATA OVERVIEW</div>
            <div class="section-title">Sekilas Data Pariwisata Indonesia</div>
            <div class="section-description">
                Ringkasan dataset destinasi yang digunakan
                dalam platform NUSA MERIDIAN.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    metric_columns = st.columns(4)

    metrics = [
        ("Total Destinasi", total_destinations, "Destinasi wisata"),
        ("Kategori Wisata", total_categories, "Jenis wisata"),
        ("Provinsi", total_provinces, "Wilayah tercakup"),
        ("Kabupaten/Kota", total_cities, "Wilayah administrasi")
    ]

    for column, (label, value, description) in zip(
        metric_columns, metrics
    ):
        with column:
            st.markdown(
                f"""
                <div style="
                    background:#FFFFFF;
                    border:1px solid #E4EBE8;
                    border-radius:15px;
                    padding:19px 16px;
                    min-height:125px;
                    box-shadow:0 3px 12px rgba(18,59,74,0.035);
                ">
                    <div style="
                        color:#70858A;
                        font-size:12px;
                        font-weight:600;
                    ">{label}</div>

                    <div style="
                        color:{COLORS["ocean"]};
                        font-size:29px;
                        font-weight:750;
                        margin:9px 0 4px;
                    ">{value:,}</div>

                    <div style="
                        color:#829397;
                        font-size:11px;
                    ">{description}</div>
                </div>
                """,
                unsafe_allow_html=True
            )


def render_category_statistics(stats):
    """
    Visualisasi distribusi kategori wisata.
    """
    if "kategori" not in stats.columns:
        return

    st.markdown("---")

    st.markdown(
        """
        <div class="section-heading">
            <div class="section-eyebrow">TOURISM CATEGORIES</div>
            <div class="section-title">Distribusi Kategori Wisata</div>
            <div class="section-description">
                Mengetahui kategori wisata yang paling banyak
                ditemukan dalam dataset.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    category_counts = (
        stats["kategori"]
        .value_counts()
        .reset_index()
    )

    category_counts.columns = [
        "Kategori",
        "Jumlah Destinasi"
    ]

    col1, col2 = st.columns([1.35, 1])

    with col1:
        category_chart = px.bar(
            category_counts.head(12).sort_values(
                "Jumlah Destinasi",
                ascending=True
            ),
            x="Jumlah Destinasi",
            y="Kategori",
            orientation="h",
            text="Jumlah Destinasi",
            title="12 Kategori dengan Destinasi Terbanyak",
            color="Jumlah Destinasi",
            color_continuous_scale=[
                "#CDE8DF",
                COLORS["teal"],
                COLORS["ocean"]
            ]
        )

        category_chart.update_layout(
            showlegend=False,
            coloraxis_showscale=False,
            xaxis_title="Jumlah Destinasi",
            yaxis_title="",
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin=dict(l=10, r=10, t=55, b=10)
        )

        st.plotly_chart(
            category_chart,
            use_container_width=True
        )

    with col2:
        category_pie = px.pie(
            category_counts.head(8),
            names="Kategori",
            values="Jumlah Destinasi",
            hole=0.55,
            title="Komposisi 8 Kategori Teratas"
        )

        category_pie.update_layout(
            legend_title_text="Kategori",
            paper_bgcolor="white",
            margin=dict(l=5, r=5, t=55, b=10)
        )

        st.plotly_chart(
            category_pie,
            use_container_width=True
        )

    with st.expander("Lihat seluruh distribusi kategori"):
        st.dataframe(
            category_counts,
            use_container_width=True,
            hide_index=True
        )


def render_province_statistics(stats):
    """
    Visualisasi persebaran destinasi per provinsi.
    """
    if "provinsi" not in stats.columns:
        return

    st.markdown("---")

    st.markdown(
        """
        <div class="section-heading">
            <div class="section-eyebrow">REGIONAL DISTRIBUTION</div>
            <div class="section-title">Persebaran Destinasi per Provinsi</div>
            <div class="section-description">
                Melihat distribusi jumlah destinasi wisata
                pada berbagai wilayah Indonesia.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    province_data = stats[
        stats["provinsi"] != "Tidak Diketahui"
    ]

    province_counts = (
        province_data["provinsi"]
        .value_counts()
        .reset_index()
    )

    province_counts.columns = [
        "Provinsi",
        "Jumlah Destinasi"
    ]

    col1, col2 = st.columns([1.3, 1])

    with col1:
        province_chart = px.bar(
            province_counts.head(12).sort_values(
                "Jumlah Destinasi",
                ascending=True
            ),
            x="Jumlah Destinasi",
            y="Provinsi",
            orientation="h",
            text="Jumlah Destinasi",
            title="12 Provinsi dengan Destinasi Terbanyak",
            color="Jumlah Destinasi",
            color_continuous_scale=[
                "#F8DCCB",
                COLORS["coral"]
            ]
        )

        province_chart.update_layout(
            showlegend=False,
            coloraxis_showscale=False,
            xaxis_title="Jumlah Destinasi",
            yaxis_title="",
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin=dict(l=10, r=10, t=55, b=10)
        )

        st.plotly_chart(
            province_chart,
            use_container_width=True
        )

    with col2:
        top_provinces = province_counts.head(8)

        province_pie = px.pie(
            top_provinces,
            names="Provinsi",
            values="Jumlah Destinasi",
            hole=0.55,
            title="Komposisi 8 Provinsi Teratas"
        )

        province_pie.update_layout(
            legend_title_text="Provinsi",
            paper_bgcolor="white",
            margin=dict(l=5, r=5, t=55, b=10)
        )

        st.plotly_chart(
            province_pie,
            use_container_width=True
        )

    with st.expander("Lihat seluruh distribusi provinsi"):
        st.dataframe(
            province_counts,
            use_container_width=True,
            hide_index=True
        )


def render_cluster_statistics(stats):
    """
    Menampilkan komposisi anggota cluster.
    """
    st.markdown("---")

    st.markdown(
        """
        <div class="section-heading">
            <div class="section-eyebrow">CLUSTER DISTRIBUTION</div>
            <div class="section-title">Statistik Hasil Clustering</div>
            <div class="section-description">
                Melihat jumlah destinasi yang masuk ke
                setiap kelompok hasil clustering.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    available_columns = []

    if "cluster_kmeans" in stats.columns:
        available_columns.append("K-Means")

    if "cluster_dbscan" in stats.columns:
        available_columns.append("DBSCAN")

    if not available_columns:
        st.info("Label hasil clustering belum tersedia.")
        return

    selected_model = st.selectbox(
        "Pilih Model",
        available_columns,
        key="statistics_cluster_model"
    )

    cluster_column = (
        "cluster_kmeans"
        if selected_model == "K-Means"
        else "cluster_dbscan"
    )

    cluster_data = stats.copy()

    cluster_data[cluster_column] = pd.to_numeric(
        cluster_data[cluster_column],
        errors="coerce"
    )

    cluster_data = cluster_data.dropna(
        subset=[cluster_column]
    )

    cluster_data[cluster_column] = (
        cluster_data[cluster_column].astype(int)
    )

    cluster_counts = (
        cluster_data[cluster_column]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    cluster_counts.columns = [
        "Label Cluster",
        "Jumlah Destinasi"
    ]

    cluster_counts["Nama Kelompok"] = (
        cluster_counts["Label Cluster"].apply(
            lambda value: (
                "Noise"
                if selected_model == "DBSCAN" and value == -1
                else f"Cluster {value + 1}"
            )
        )
    )

    cluster_chart = px.bar(
        cluster_counts,
        x="Nama Kelompok",
        y="Jumlah Destinasi",
        text="Jumlah Destinasi",
        color="Jumlah Destinasi",
        color_continuous_scale=[
            "#D7EDE6",
            COLORS["teal"],
            COLORS["ocean"]
        ],
        title=f"Distribusi Destinasi {selected_model}"
    )

    cluster_chart.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Kelompok",
        yaxis_title="Jumlah Destinasi",
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=10, r=10, t=55, b=10)
    )

    st.plotly_chart(
        cluster_chart,
        use_container_width=True
    )

    st.dataframe(
        cluster_counts[
            ["Nama Kelompok", "Jumlah Destinasi"]
        ],
        use_container_width=True,
        hide_index=True
    )

    if selected_model == "DBSCAN":
        noise_count = int(
            (cluster_data[cluster_column] == -1).sum()
        )

        st.caption(
            f"Terdapat {noise_count:,} destinasi berlabel noise. "
            "Noise merupakan titik yang tidak memenuhi "
            "kriteria kepadatan DBSCAN."
        )


def render_tourism_data_table(stats):
    """
    Menampilkan tabel dataset destinasi.
    """
    st.markdown("---")

    st.markdown(
        """
        <div class="section-heading">
            <div class="section-eyebrow">DATA EXPLORER</div>
            <div class="section-title">Eksplorasi Data Destinasi</div>
            <div class="section-description">
                Cari dan lihat informasi destinasi
                yang tersedia dalam dataset.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    search = st.text_input(
        "Cari nama destinasi",
        placeholder="Contoh: Pantai, Candi, Gunung...",
        key="statistics_destination_search"
    )

    table_data = stats.copy()

    if search.strip():
        search_mask = (
            table_data["nama_wisata"]
            .str.contains(
                search.strip(),
                case=False,
                na=False
            )
        )

        table_data = table_data[search_mask]

    display_columns = [
        column for column in [
            "nama_wisata",
            "kategori",
            "kota_kabupaten",
            "provinsi"
        ]
        if column in table_data.columns
    ]

    display_data = table_data[display_columns].copy()

    display_data.columns = [
        {
            "nama_wisata": "Nama Destinasi",
            "kategori": "Kategori",
            "kota_kabupaten": "Kabupaten/Kota",
            "provinsi": "Provinsi"
        }.get(column, column)
        for column in display_data.columns
    ]

    st.caption(
        f"Menampilkan {len(display_data):,} data destinasi."
    )

    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True,
        height=350
    )


def page_statistics():
    """
    Halaman dashboard statistik wisata.
    """
    render_section_title(
        "Tourism Statistics",
        "Statistik Pariwisata Indonesia",
        "Kenali karakteristik dan persebaran destinasi "
        "wisata Indonesia melalui visualisasi data."
    )

    stats = get_statistics_data()

    if stats.empty:
        st.warning(
            "Dataset belum tersedia untuk menampilkan statistik."
        )
        return

    render_statistics_overview(stats)

    render_category_statistics(stats)

    render_province_statistics(stats)

    render_cluster_statistics(stats)

    render_tourism_data_table(stats)


# ============================================================
# BAGIAN 8 — OUR STORY, LOGIN, DAN ROUTING UTAMA
# ============================================================

# Memperbarui daftar halaman navigasi.
PAGES = [
    "Home",
    "Travel",
    "Destination",
    "Nearby",
    "Analysis",
    "Statistics",
    "Our Story",
    "Login"
]


def page_our_story():
    """
    Halaman Our Story yang memperkenalkan NUSA MERIDIAN.
    """
    render_section_title(
        "Our Story",
        "Discover the Beauty of Indonesia",
        "Mengenal lebih dekat NUSA MERIDIAN dan semangat "
        "kami dalam memperkenalkan kekayaan destinasi Indonesia."
    )

    # Hero Our Story
    st.markdown(
        f"""
        <div style="
            background:linear-gradient(
                120deg,
                {COLORS["ocean"]},
                #246B70
            );
            padding:38px 32px;
            border-radius:20px;
            color:white;
            margin:15px 0 28px;
        ">
            <div style="
                font-size:12px;
                letter-spacing:2px;
                font-weight:700;
                color:#C8E6DB;
                margin-bottom:13px;
            ">NUSA MERIDIAN</div>

            <div style="
                font-size:clamp(25px,4vw,38px);
                font-weight:750;
                line-height:1.25;
                max-width:750px;
                margin-bottom:16px;
            ">
                Every Destination Has a Story to Tell.
            </div>

            <div style="
                font-size:14px;
                line-height:1.9;
                color:#E2EFEB;
                max-width:720px;
            ">
                Indonesia memiliki keindahan alam, kekayaan budaya,
                dan beragam pengalaman perjalanan. NUSA MERIDIAN
                hadir untuk membantu pengguna mengenal dan
                menjelajahi destinasi wisata Indonesia melalui
                eksplorasi berbasis data.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Tentang platform
    st.markdown(
        """
        <div class="section-heading">
            <div class="section-eyebrow">WHO WE ARE</div>
            <div class="section-title">Tentang NUSA MERIDIAN</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([1.15, 1])

    with col1:
        st.markdown(
            """
            <div style="
                font-size:14px;
                color:#536B70;
                line-height:2;
            ">
                <p>
                    <b>NUSA MERIDIAN</b> merupakan platform
                    eksplorasi destinasi wisata Indonesia yang
                    memanfaatkan pendekatan data science untuk
                    membantu pengguna memahami persebaran
                    destinasi wisata.
                </p>

                <p>
                    Platform ini menggabungkan informasi destinasi,
                    visualisasi peta geografis, pengelompokan
                    menggunakan algoritma clustering, serta
                    rekomendasi destinasi terdekat.
                </p>

                <p>
                    Melalui pendekatan tersebut, pengguna dapat
                    mengeksplorasi berbagai destinasi berdasarkan
                    kategori, lokasi, dan kedekatan geografis.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div style="
                background:#F0F5F2;
                border-radius:16px;
                padding:23px;
                border:1px solid #E0EAE5;
            ">
                <div style="
                    color:{COLORS["teal"]};
                    font-size:12px;
                    font-weight:700;
                    letter-spacing:1px;
                ">OUR PURPOSE</div>

                <div style="
                    color:{COLORS["ocean"]};
                    font-size:21px;
                    font-weight:750;
                    line-height:1.4;
                    margin:12px 0;
                ">
                    Explore More, Discover More.
                </div>

                <div style="
                    color:#61777B;
                    font-size:13px;
                    line-height:1.8;
                ">
                    Menghubungkan eksplorasi wisata dengan
                    pemanfaatan data agar persebaran destinasi
                    Indonesia dapat dipahami secara lebih
                    informatif dan menarik.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    # Fitur utama platform
    st.markdown(
        """
        <div class="section-heading">
            <div class="section-eyebrow">WHAT YOU CAN EXPLORE</div>
            <div class="section-title">Apa yang Bisa Kamu Temukan?</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    feature_data = [
        (
            "01",
            "Explore Destinations",
            "Temukan beragam destinasi wisata berdasarkan "
            "kategori dan wilayah."
        ),
        (
            "02",
            "Geographic Clustering",
            "Jelajahi pengelompokan destinasi melalui "
            "visualisasi peta K-Means dan DBSCAN."
        ),
        (
            "03",
            "Nearby Recommendations",
            "Temukan lima destinasi terdekat menggunakan "
            "perhitungan jarak Haversine."
        ),
        (
            "04",
            "Tourism Insights",
            "Kenali karakteristik dataset melalui statistik "
            "dan visualisasi distribusi wisata."
        )
    ]

    feature_columns = st.columns(2)

    for index, (number, title, description) in enumerate(
        feature_data
    ):
        with feature_columns[index % 2]:
            st.markdown(
                f"""
                <div style="
                    padding:20px;
                    border:1px solid #E5EBE8;
                    border-radius:14px;
                    margin-bottom:14px;
                    min-height:145px;
                    background:#FFFFFF;
                ">
                    <div style="
                        font-size:12px;
                        font-weight:750;
                        color:{COLORS["coral"]};
                        margin-bottom:12px;
                    ">{number}</div>

                    <div style="
                        font-size:17px;
                        font-weight:700;
                        color:{COLORS["ocean"]};
                        margin-bottom:8px;
                    ">{title}</div>

                    <div style="
                        color:#718388;
                        font-size:13px;
                        line-height:1.7;
                    ">{description}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("---")

    # Teknologi yang digunakan
    st.markdown(
        """
        <div class="section-heading">
            <div class="section-eyebrow">BEHIND THE PLATFORM</div>
            <div class="section-title">Teknologi yang Digunakan</div>
            <div class="section-description">
                Teknologi yang mendukung pengolahan data,
                analisis geografis, dan visualisasi platform.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    technologies = [
        ("Python", "Bahasa pemrograman utama"),
        ("Pandas & NumPy", "Pengolahan dan manipulasi data"),
        ("Scikit-learn", "Pemodelan dan algoritma machine learning"),
        ("Folium", "Visualisasi peta geografis"),
        ("Streamlit", "Pengembangan antarmuka aplikasi"),
        ("Plotly", "Visualisasi statistik interaktif")
    ]

    tech_columns = st.columns(3)

    for index, (name, description) in enumerate(technologies):
        with tech_columns[index % 3]:
            st.markdown(
                f"""
                <div style="
                    background:#F7F9F8;
                    border-radius:12px;
                    padding:16px;
                    margin-bottom:12px;
                    border:1px solid #E7ECE9;
                    min-height:100px;
                ">
                    <div style="
                        font-size:15px;
                        font-weight:700;
                        color:{COLORS["ocean"]};
                        margin-bottom:7px;
                    ">{name}</div>

                    <div style="
                        font-size:12px;
                        color:#77898D;
                        line-height:1.6;
                    ">{description}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("---")

    # Penutup
    st.markdown(
        f"""
        <div style="
            text-align:center;
            padding:30px 18px;
            background:#F0F5F2;
            border-radius:17px;
        ">
            <div style="
                font-size:25px;
                font-weight:750;
                color:{COLORS["ocean"]};
                margin-bottom:10px;
            ">
                Your Journey Starts Here.
            </div>

            <div style="
                color:#708388;
                font-size:13px;
                line-height:1.8;
                margin-bottom:18px;
            ">
                Saatnya menjelajahi lebih banyak keindahan
                Indonesia bersama NUSA MERIDIAN.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button(
        "Mulai Jelajahi Destinasi",
        key="story_explore_button",
        type="primary",
        use_container_width=True
    ):
        navigate_to("Destination")
        st.rerun()


def page_login():
    """
    Halaman Login sementara.
    Belum terhubung dengan autentikasi pengguna.
    """
    render_section_title(
        "Welcome Back",
        "Login to NUSA MERIDIAN",
        "Halaman akun pengguna sedang dalam tahap pengembangan."
    )

    col1, col2, col3 = st.columns([1, 1.4, 1])

    with col2:
        st.markdown(
            f"""
            <div style="
                background:#FFFFFF;
                border:1px solid #E5EBE8;
                border-radius:18px;
                padding:27px;
                margin-top:10px;
                text-align:center;
            ">
                <div style="
                    color:{COLORS["ocean"]};
                    font-size:23px;
                    font-weight:750;
                    margin-bottom:10px;
                ">
                    Your Journey Awaits
                </div>

                <div style="
                    color:#718388;
                    font-size:13px;
                    line-height:1.8;
                ">
                    Fitur login dan akun pengguna akan
                    dikembangkan pada tahap berikutnya.
                    Saat ini kamu tetap dapat menjelajahi
                    seluruh fitur utama NUSA MERIDIAN.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.info(
            "Login belum aktif. Tidak ada data akun atau "
            "kata sandi yang disimpan oleh halaman ini."
        )

        if st.button(
            "Jelajahi Destinasi",
            type="primary",
            use_container_width=True,
            key="login_explore_button"
        ):
            navigate_to("Destination")
            st.rerun()


# ============================================================
# ROUTING UTAMA APLIKASI
# ============================================================

def main():
    """
    Mengatur navigasi dan pemanggilan seluruh halaman.
    """

    # Memastikan halaman awal tersedia.
    if "current_page" not in st.session_state:
        st.session_state.current_page = "Home"

    if st.session_state.current_page not in PAGES:
        st.session_state.current_page = "Home"

    # Header dan navigasi utama.
    render_navigation()

    # Pemanggilan halaman sesuai navigasi.
    current_page = st.session_state.current_page

    if current_page == "Home":
        page_home()

    elif current_page == "Travel":
        page_travel()

    elif current_page == "Destination":
        page_destination()

    elif current_page == "Nearby":
        page_nearby()

    elif current_page == "Analysis":
        page_analysis()

    elif current_page == "Statistics":
        page_statistics()

    elif current_page == "Our Story":
        page_our_story()

    elif current_page == "Login":
        page_login()

    else:
        page_home()

    # Footer ditampilkan pada setiap halaman.
    render_page_footer()


# ============================================================
# MENJALANKAN APLIKASI
# ============================================================

if __name__ == "__main__":
    main()
