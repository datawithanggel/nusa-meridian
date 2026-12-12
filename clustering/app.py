# ============================================================
# NUSA MERIDIAN
# Geographic Exploration and Tourism Clustering
# Aplikasi Streamlit - Integrasi hasil final K-Means & DBSCAN
# ============================================================

from pathlib import Path
import html
import textwrap

import folium
import pandas as pd
import streamlit as st
from sklearn.neighbors import NearestNeighbors

from PIL import Image, ImageOps
from streamlit_folium import folium_static
from difflib import SequenceMatcher
from branca.element import Element


# ============================================================
# 1. KONFIGURASI APLIKASI DAN DIREKTORI PROYEK
# ============================================================

st.set_page_config(
    page_title="NUSA MERIDIAN",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# app.py ditempatkan di folder: NUSA MERIDIAN/clustering/
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

DATA_DIR = PROJECT_DIR / "data"
RESULT_DIR = PROJECT_DIR / "hasil"
IMAGE_DIR = PROJECT_DIR / "gambar_wisata"

# Dataset gabungan destinasi dan label cluster final.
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


# ============================================================
# 2. KONFIGURASI MODEL FINAL
# ============================================================

KMEANS_CONFIG = {
    "n_clusters": 11,
    "random_state": 42,
    "n_init": 20,
    "silhouette": 0.602172,
    "davies_bouldin": 0.639605,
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
    "davies_bouldin": 0.199557,
}


# ============================================================
# 3. IDENTITAS WARNA
# ============================================================

COLORS = {
    "ocean": "#123B4A",
    "teal": "#2A9D8F",
    "coral": "#E76F51",
    "sand": "#E9CBA7",
    "mist": "#F4F7F5",
    "white": "#FFFFFF",
    "dark": "#18323A",
    "muted": "#64777A",
    "border": "#DCE8E5",
    "soft_teal": "#E5F2EF",
    "soft_coral": "#FCECE7",
    "soft_sand": "#F7F0E6",
    "noise": "#8A9296",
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
    "#53616D",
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
    "#A18B63",
]

CATEGORY_PALETTE = [
    "#2A9D8F",
    "#E76F51",
    "#D4A65A",
    "#527C8A",
    "#7A9E7E",
    "#9B789A",
    "#6486A5",
    "#C17B61",
    "#8B9B55",
]

# Warna kategori dibuat konsisten pada peta.
CATEGORY_COLORS = {
    "pantai": "#6486A5",
    "gunung": "#527C62",
    "air terjun": "#2A9D8F",
    "bukit": "#8B9B55",
    "candi": "#D4A65A",
    "lembah": "#7A9E7E",
    "museum": "#9B789A",
    "rumah adat": "#C17B61",
    "wisata alam": "#527C8A",
}


# ============================================================
# AKHIR BAGIAN 1
# BAGIAN 2 DIMULAI DARI CSS DAN IDENTITAS VISUAL
# ============================================================

# ============================================================
# 4. CSS DAN IDENTITAS VISUAL
# ============================================================

st.markdown(
    textwrap.dedent("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: #F4F7F5;
        color: #18323A;
    }

    [data-testid="stHeader"] {
        background: rgba(244,247,245,0.94);
    }

    .block-container {
        padding-top: 1.15rem;
        padding-bottom: 2.5rem;
        max-width: 1500px;
    }

    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif !important;
        color: #18323A !important;
        letter-spacing: -0.035em;
    }

    .brandbar {
        background: #123B4A;
        padding: 17px 24px;
        border-radius: 16px;
        color: white;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 15px;
        margin-bottom: 17px;
    }

    .brandname {
        color: white;
        font-family: 'Manrope', sans-serif;
        font-size: 19px;
        font-weight: 800;
        letter-spacing: .10em;
    }

    .brandtag {
        color: #D8E8E5;
        font-size: 10px;
        letter-spacing: .12em;
    }

    .eyebrow {
        color: #2A9D8F;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: 7px;
    }

    .hero {
        background: linear-gradient(
            115deg,
            #DCECE7 0%,
            #D8E8E5 55%,
            #F7F0E6 100%
        );
        border-radius: 20px;
        padding: 38px;
        min-height: 260px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        margin-bottom: 20px;
    }

    .hero h1 {
        font-size: clamp(30px, 4vw, 48px);
        line-height: 1.12;
        max-width: 800px;
        margin: 8px 0 12px;
    }

    .hero p {
        color: #526A6D;
        max-width: 720px;
        font-size: 15px;
        line-height: 1.75;
        margin-bottom: 0;
    }

    .metric-card {
        background: white;
        border: 1px solid #DCE8E5;
        border-radius: 15px;
        padding: 17px;
        min-height: 112px;
        box-shadow: 0 3px 12px rgba(18,59,74,.035);
    }

    .metric-icon {
        font-size: 19px;
    }

    .metric-label {
        color: #64777A;
        font-size: 12px;
        margin-top: 5px;
    }

    .metric-value {
        color: #123B4A;
        font-family: 'Manrope', sans-serif;
        font-size: 27px;
        font-weight: 800;
        margin-top: 4px;
    }

    .destination-card {
        background: white;
        border: 1px solid #DCE8E5;
        border-radius: 14px;
        padding: 14px;
        min-height: 112px;
        margin-bottom: 10px;
    }

    .destination-card h3 {
        font-size: 16px;
        margin: 11px 0 5px;
    }

    .destination-card p {
        color: #64777A;
        font-size: 12px;
        margin-bottom: 0;
    }

    .section-intro {
        margin-top: 27px;
        margin-bottom: 13px;
    }

    .about-banner {
        background: linear-gradient(
            115deg,
            #DCECE7,
            #D8E8E5,
            #F7F0E6
        );
        padding: 28px;
        border-radius: 18px;
        margin: 15px 0 25px;
    }

    .about-banner p {
        color: #526A6D;
        line-height: 1.8;
        max-width: 900px;
    }

    .stButton > button {
        border-radius: 10px;
        background: #2A9D8F;
        color: white;
        border: 1px solid #2A9D8F;
        font-weight: 700;
    }

    div[data-testid="stRadio"] > label {
        font-weight: 700;
    }

    footer {
        visibility: hidden;
    }
    </style>
    """).strip(),
    unsafe_allow_html=True,
)


# ============================================================
# AKHIR BAGIAN 2
# BAGIAN 3 DIMULAI DARI FUNGSI PENDUKUNG APLIKASI
# ============================================================

# ============================================================
# BAGIAN 2 - FUNGSI PENDUKUNG APLIKASI
# ============================================================


# ============================================================
# 1. FUNGSI FORMAT DATA
# ============================================================

def safe_text(value, fallback="Tidak tersedia"):
    """Mengubah nilai menjadi teks yang aman."""

    if value is None:
        return fallback

    try:
        if pd.isna(value):
            return fallback
    except (TypeError, ValueError):
        pass

    value = str(value).strip()

    return value if value else fallback


def format_number(value):
    """Format angka dengan pemisah ribuan Indonesia."""

    try:
        return f"{int(value):,}".replace(",", ".")
    except (TypeError, ValueError):
        return "0"


def search_destinations(data, keyword):
    """Mencari destinasi berdasarkan nama dan informasi wilayah."""

    if data.empty:
        return data.copy()

    keyword = str(keyword).strip().lower()

    if not keyword:
        return data.copy()

    search_columns = [
        "nama_wisata",
        "nama_lengkap",
        "kategori",
        "provinsi",
        "kota_kabupaten",
    ]

    available_columns = [
        col for col in search_columns
        if col in data.columns
    ]

    if not available_columns:
        return data.iloc[0:0].copy()

    searchable = data[available_columns].fillna("").astype(str)

    combined = searchable.apply(
        lambda row: " ".join(row).lower(),
        axis=1
    )

    # Pencarian normal.
    exact_mask = combined.str.contains(
        keyword,
        case=False,
        regex=False,
        na=False
    )

    if exact_mask.any():
        return data.loc[exact_mask].copy()

    # Pencarian dengan toleransi salah ketik.
    scores = combined.apply(
        lambda value: SequenceMatcher(
            None,
            keyword,
            value
        ).ratio()
    )

    fuzzy_mask = scores >= 0.65

    return data.loc[fuzzy_mask].copy()


def render_html(content):
    """Membersihkan indentasi HTML sebelum ditampilkan."""

    cleaned_content = "\n".join(
        line.lstrip()
        for line in str(content).splitlines()
    ).strip()

    if cleaned_content:
        st.markdown(
            cleaned_content,
            unsafe_allow_html=True
        )


# ============================================================
# 2. KOMPONEN KARTU STATISTIK
# ============================================================

def metric_card(icon, label, value, description=""):
    """Membuat kartu statistik."""

    card_html = f"""
    <div class="metric-card">
        <div class="metric-icon">{html.escape(str(icon))}</div>
        <div class="metric-label">{html.escape(str(label))}</div>
        <div class="metric-value">{html.escape(str(value))}</div>
        <div class="metric-label">{html.escape(str(description))}</div>
    </div>
    """

    render_html(card_html)


# ============================================================
# 3. JUDUL BAGIAN HALAMAN
# ============================================================

def section_heading(eyebrow, heading, description):
    """Membuat judul dan deskripsi bagian."""

    content = f"""
    <div class="section-intro">
        <div class="eyebrow">{html.escape(str(eyebrow))}</div>
        <h2>{html.escape(str(heading))}</h2>
        <p>{html.escape(str(description))}</p>
    </div>
    """

    render_html(content)


# ============================================================
# 4. MEMUAT DATASET
# ============================================================

def load_dataset(path):
    """Membaca CSV dan menyiapkan tipe data."""

    data = pd.read_csv(
        path,
        low_memory=False
    )

    text_columns = [
        "nama_wisata",
        "kategori",
        "provinsi",
        "kota_kabupaten",
        "alamat",
        "nama_lengkap",
        "deskripsi",
        "path",
        "path_gambar",
    ]

    for column in text_columns:

        if column not in data.columns:
            data[column] = ""

        data[column] = (
            data[column]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    numeric_columns = [
        "latitude",
        "longitude",
        "cluster_kmeans",
        "cluster_dbscan",
    ]

    for column in numeric_columns:

        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

    return data


# ============================================================
# 5. VALIDASI KOORDINAT
# ============================================================

def valid_coordinate_data(data):
    """Memilih baris dengan koordinat geografis valid."""

    if data is None or data.empty:
        return pd.DataFrame()

    required = {"latitude", "longitude"}

    if not required.issubset(data.columns):
        return pd.DataFrame()

    result = data.copy()

    result["latitude"] = pd.to_numeric(
        result["latitude"],
        errors="coerce"
    )

    result["longitude"] = pd.to_numeric(
        result["longitude"],
        errors="coerce"
    )

    result = result.dropna(
        subset=["latitude", "longitude"]
    )

    result = result[
        result["latitude"].between(-90, 90)
        & result["longitude"].between(-180, 180)
    ].copy()

    return result


# ============================================================
# 6. MENCARI FOTO DESTINASI
# ============================================================

def find_image_path(row):
    """Mencari foto melalui path dataset dan folder gambar."""

    values = [
        row.get("path_gambar", ""),
        row.get("path", ""),
    ]

    for value in values:

        value = safe_text(value, "")

        if not value:
            continue

        candidate = Path(value)

        # Path absolut.
        if candidate.is_absolute() and candidate.is_file():
            return candidate

        # Path relatif dari folder utama proyek.
        project_candidate = PROJECT_DIR / candidate

        if project_candidate.is_file():
            return project_candidate

        # Nama file di folder gambar_wisata.
        image_candidate = IMAGE_DIR / candidate.name

        if image_candidate.is_file():
            return image_candidate

    return None


# ============================================================
# 7. KARTU DESTINASI WISATA
# ============================================================

def show_destination_cards(data, limit=4, columns=4):
    """Menampilkan kartu destinasi dan foto jika tersedia."""

    if data is None or data.empty:
        st.info("Belum ada destinasi yang dapat ditampilkan.")
        return

    display_data = data.head(limit)

    column_count = max(1, min(int(columns), 4))
    card_columns = st.columns(column_count)

    for index, (_, row) in enumerate(display_data.iterrows()):

        with card_columns[index % column_count]:

            image_path = find_image_path(row)

            if image_path is not None:

                try:
                    with Image.open(image_path) as source:
                        photo = ImageOps.fit(
                            source.convert("RGB"),
                            (700, 430),
                            method=Image.Resampling.LANCZOS
                        )

                    st.image(
                        photo,
                        use_container_width=True
                    )

                except Exception:
                    render_html("""
                    <div style="
                        height:130px;
                        background:#E5F2EF;
                        border-radius:12px;
                        display:flex;
                        align-items:center;
                        justify-content:center;
                        font-size:32px;
                    ">🧭</div>
                    """)

            else:
                render_html("""
                <div style="
                    height:130px;
                    background:#E5F2EF;
                    border-radius:12px;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    font-size:32px;
                ">🧭</div>
                """)

            name = safe_text(row.get("nama_wisata"))
            category = safe_text(row.get("kategori"))

            province = safe_text(
                row.get("provinsi"),
                "Wilayah belum tersedia"
            )

            card_html = f"""
            <div class="destination-card">
                <h3>{html.escape(name)}</h3>
                <p>{html.escape(category)}</p>
                <p>{html.escape(province)}</p>
            </div>
            """

            render_html(card_html)


# ============================================================
# 8. RINGKASAN HASIL CLUSTERING
# ============================================================

def cluster_summary(data, label_column, noise_label=None):
    """Membuat ringkasan destinasi berdasarkan label cluster."""

    columns = [
        "Cluster",
        "Destinasi",
        "Provinsi dominan",
        "Kategori dominan",
    ]

    if data is None or data.empty:
        return pd.DataFrame(columns=columns)

    if label_column not in data.columns:
        return pd.DataFrame(columns=columns)

    working = data.copy()

    working[label_column] = pd.to_numeric(
        working[label_column],
        errors="coerce"
    )

    working = working.dropna(
        subset=[label_column]
    )

    if noise_label is not None:
        working = working[
            working[label_column] != noise_label
        ]

    if working.empty:
        return pd.DataFrame(columns=columns)

    rows = []

    for cluster_id, group in working.groupby(
        label_column,
        sort=True
    ):

        province = (
            group["provinsi"]
            .replace("", pd.NA)
            .dropna()
            .mode()
        )

        category = (
            group["kategori"]
            .replace("", pd.NA)
            .dropna()
            .mode()
        )

        rows.append({
            "Cluster": int(cluster_id),
            "Destinasi": len(group),
            "Provinsi dominan": (
                province.iloc[0]
                if not province.empty
                else "Tidak tersedia"
            ),
            "Kategori dominan": (
                category.iloc[0]
                if not category.empty
                else "Tidak tersedia"
            ),
        })

    return pd.DataFrame(
        rows,
        columns=columns
    )


# ============================================================
# AKHIR BAGIAN 3
# BAGIAN 4 DIMULAI DARI FUNGSI PEMBUATAN PETA FOLIUM
# ============================================================

# ============================================================
# BAGIAN 3 - FUNGSI PEMBUATAN PETA FOLIUM
# ============================================================


# ============================================================
# 9. MEMBUAT PETA FOLIUM
# ============================================================

def make_folium_map(
    data,
    color_by=None,
    algorithm=None,
    zoom_start=5
):
    """Membuat peta interaktif destinasi wisata."""

    if data is None or data.empty:
        return None

    map_data = valid_coordinate_data(data)

    if map_data.empty:
        return None

    required_text = [
        "nama_wisata",
        "kategori",
        "provinsi",
        "kota_kabupaten"
    ]

    for column in required_text:
        if column not in map_data.columns:
            map_data[column] = ""

    map_data["kategori"] = (
        map_data["kategori"]
        .replace("", "Tidak diketahui")
        .fillna("Tidak diketahui")
    )

    center = [
        float(map_data["latitude"].median()),
        float(map_data["longitude"].median())
    ]

    fmap = folium.Map(
        location=center,
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
        control_scale=True
    )

    # --------------------------------------------------------
    # MENENTUKAN KOLOM CLUSTER
    # --------------------------------------------------------

    cluster_column = None

    if color_by in ["cluster_kmeans", "cluster_dbscan"]:
        cluster_column = color_by

    elif color_by == "cluster":

        if algorithm == "K-Means":
            cluster_column = "cluster_kmeans"

        elif algorithm == "DBSCAN":
            cluster_column = "cluster_dbscan"

    if (
        cluster_column not in map_data.columns
        if cluster_column is not None
        else False
    ):
        cluster_column = None

    # --------------------------------------------------------
    # MENYIAPKAN WARNA KATEGORI
    # --------------------------------------------------------

    categories = sorted(
        map_data["kategori"].astype(str).unique()
    )

    category_colors = {}

    for index, category in enumerate(categories):

        normalized = category.lower()

        category_colors[category] = CATEGORY_COLORS.get(
            normalized,
            CATEGORY_PALETTE[index % len(CATEGORY_PALETTE)]
        )

    # --------------------------------------------------------
    # MENYIAPKAN WARNA CLUSTER
    # --------------------------------------------------------

    cluster_colors = {}

    if cluster_column is not None:

        labels = sorted(
            pd.to_numeric(
                map_data[cluster_column],
                errors="coerce"
            )
            .dropna()
            .unique()
            .tolist()
        )

        palette = (
            KMEANS_PALETTE
            if cluster_column == "cluster_kmeans"
            else DBSCAN_PALETTE
        )

        valid_labels = [
            label for label in labels
            if not (
                cluster_column == "cluster_dbscan"
                and label == -1
            )
        ]

        cluster_colors = {
            label: palette[index % len(palette)]
            for index, label in enumerate(valid_labels)
        }

    # --------------------------------------------------------
    # MEMBUAT MARKER DESTINASI
    # --------------------------------------------------------

    for _, row in map_data.iterrows():

        name = safe_text(row["nama_wisata"])
        category = safe_text(row["kategori"])
        province = safe_text(row["provinsi"], "")
        city = safe_text(row["kota_kabupaten"], "")

        latitude = float(row["latitude"])
        longitude = float(row["longitude"])

        cluster_text = ""

        if cluster_column is not None:

            label = pd.to_numeric(
                row[cluster_column],
                errors="coerce"
            )

            if pd.isna(label):

                color = COLORS["noise"]
                cluster_name = "Tidak diketahui"

            else:

                label = int(label)

                if (
                    cluster_column == "cluster_dbscan"
                    and label == -1
                ):
                    color = COLORS["noise"]
                    cluster_name = "Noise"

                else:

                    color = cluster_colors.get(
                        label,
                        COLORS["teal"]
                    )

                    cluster_name = str(label)

            cluster_text = (
                f"<br><b>Cluster:</b> "
                f"{html.escape(cluster_name)}"
            )

        else:

            color = category_colors.get(
                category,
                COLORS["teal"]
            )

        location_text = html.escape(
            f"{city}, {province}".strip(", ")
        )

        popup_html = f"""
        <div style="font-family:Arial;min-width:180px;">
            <b>{html.escape(name)}</b>
            <hr>
            <b>Kategori:</b> {html.escape(category)}<br>
            <b>Wilayah:</b> {location_text}
            {cluster_text}
        </div>
        """

        folium.CircleMarker(
            location=[latitude, longitude],
            radius=5,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.82,
            weight=1,
            tooltip=name,
            popup=folium.Popup(
                popup_html,
                max_width=330
            )
        ).add_to(fmap)

    # --------------------------------------------------------
    # LEGENDA WARNA PETA
    # --------------------------------------------------------

    legend_items = []

    if cluster_column == "cluster_kmeans":

        for label, color in cluster_colors.items():
            legend_items.append(
                f"""
                <div style="margin:4px 0;">
                    <span style="
                        display:inline-block;
                        width:11px;
                        height:11px;
                        border-radius:50%;
                        background:{color};
                        margin-right:7px;
                    "></span>
                    Cluster {int(label)}
                </div>
                """
            )

        legend_title = "Cluster K-Means"

    elif cluster_column == "cluster_dbscan":

        for label, color in cluster_colors.items():
            legend_items.append(
                f"""
                <div style="margin:4px 0;">
                    <span style="
                        display:inline-block;
                        width:11px;
                        height:11px;
                        border-radius:50%;
                        background:{color};
                        margin-right:7px;
                    "></span>
                    Cluster {int(label)}
                </div>
                """
            )

        legend_items.append(
            f"""
            <div style="margin:4px 0;">
                <span style="
                    display:inline-block;
                    width:11px;
                    height:11px;
                    border-radius:50%;
                    background:{COLORS['noise']};
                    margin-right:7px;
                "></span>
                Noise
            </div>
            """
        )

        legend_title = "Cluster DBSCAN"

    else:

        for category, color in category_colors.items():
            legend_items.append(
                f"""
                <div style="margin:4px 0;">
                    <span style="
                        display:inline-block;
                        width:11px;
                        height:11px;
                        border-radius:50%;
                        background:{color};
                        margin-right:7px;
                    "></span>
                    {html.escape(category.title())}
                </div>
                """
            )

        legend_title = "Kategori Wisata"

    legend_html = f"""
    <div style="
        position: fixed;
        bottom: 28px;
        left: 28px;
        z-index: 9999;
        background: white;
        padding: 12px 15px;
        border: 1px solid #DCE8E5;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.15);
        font-family: Arial, sans-serif;
        font-size: 11px;
        max-height: 260px;
        overflow-y: auto;
        min-width: 145px;
    ">
        <div style="
            font-weight: bold;
            font-size: 12px;
            margin-bottom: 8px;
            color: #123B4A;
        ">
            {legend_title}
        </div>
        {''.join(legend_items)}
    </div>
    """

    fmap.get_root().html.add_child(
        Element(legend_html)
    )

    # Kontrol layer cukup ditambahkan satu kali.
    folium.LayerControl(
        collapsed=True
    ).add_to(fmap)

    return fmap


# ============================================================
# 10. MENAMPILKAN PETA DI STREAMLIT
# ============================================================

def display_map(
    data,
    height=580,
    color_by=None,
    algorithm=None,
    zoom_start=5
):
    """Menampilkan peta Folium pada halaman Streamlit."""

    fmap = make_folium_map(
        data=data,
        color_by=color_by,
        algorithm=algorithm,
        zoom_start=zoom_start
    )

    if fmap is None:

        st.warning(
            "Tidak ada destinasi dengan koordinat valid "
            "untuk ditampilkan."
        )

        return

    folium_static(
        fmap,
        width=None,
        height=height
    )


# ============================================================
# AKHIR BAGIAN 4
# BAGIAN 5 DIMULAI DARI PERSIAPAN DATA DAN NAVIGASI APLIKASI
# ============================================================

# ============================================================
# BAGIAN 4 - MEMUAT DATASET DAN NAVIGASI
# ============================================================


# ============================================================
# 1. MEMERIKSA KEBERADAAN DATASET
# ============================================================

if not DATA_FILE.is_file():

    st.error("Dataset NUSA MERIDIAN tidak ditemukan.")

    st.markdown("**Lokasi file yang dicari:**")
    st.code(str(DATA_FILE))

    st.info(
        "Pastikan file hasil_clustering_wisata.csv "
        "berada di folder NUSA MERIDIAN/data."
    )

    st.stop()


# ============================================================
# 2. MEMBACA DATASET
# ============================================================

try:

    df = load_dataset(DATA_FILE)

except Exception as error:

    st.error("Dataset gagal dibaca.")
    st.exception(error)

    st.stop()


if df.empty:

    st.error("Dataset tidak memiliki data.")

    st.stop()


# ============================================================
# 3. VALIDASI KOLOM WAJIB
# ============================================================

required_columns = [
    "nama_wisata",
    "kategori",
    "latitude",
    "longitude",
    "cluster_kmeans",
    "cluster_dbscan"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(
        "Beberapa kolom wajib tidak ditemukan "
        "pada dataset:"
    )

    for column in missing_columns:
        st.write(f"- {column}")

    st.info(
        "Periksa kembali struktur file "
        "hasil_clustering_wisata.csv."
    )

    st.stop()


# ============================================================
# 4. MENYIAPKAN DATA KOORDINAT
# ============================================================

map_df = valid_coordinate_data(df)

total_destinasi = len(df)

total_koordinat_valid = len(map_df)

invalid_coordinate_count = (
    total_destinasi - total_koordinat_valid
)


# ============================================================
# 5. MENGHITUNG STATISTIK DATASET
# ============================================================

total_kategori = (
    df["kategori"]
    .replace("", pd.NA)
    .nunique()
)

total_provinsi = (
    df["provinsi"]
    .replace("", pd.NA)
    .nunique()
)

total_kota = (
    df["kota_kabupaten"]
    .replace("", pd.NA)
    .nunique()
)


# ============================================================
# 6. MENGHITUNG HASIL K-MEANS
# ============================================================

kmeans_numeric = pd.to_numeric(
    df["cluster_kmeans"],
    errors="coerce"
)

kmeans_labels = sorted(
    kmeans_numeric
    .dropna()
    .unique()
    .astype(int)
    .tolist()
)

kmeans_clustered_count = int(
    kmeans_numeric.notna().sum()
)


# ============================================================
# 7. MENGHITUNG HASIL DBSCAN
# ============================================================

dbscan_numeric = pd.to_numeric(
    df["cluster_dbscan"],
    errors="coerce"
)

dbscan_labels = sorted(
    dbscan_numeric[
        dbscan_numeric != -1
    ]
    .dropna()
    .unique()
    .astype(int)
    .tolist()
)

dbscan_noise_count = int(
    (dbscan_numeric == -1).sum()
)

dbscan_clustered_count = int(
    (
        dbscan_numeric.notna()
        & (dbscan_numeric != -1)
    ).sum()
)


# ============================================================
# 8. VALIDASI HASIL MODEL FINAL
# ============================================================

if total_destinasi != 565:

    st.warning(
        f"Jumlah destinasi yang terbaca adalah "
        f"{format_number(total_destinasi)}. "
        "Jumlah dataset final yang diharapkan adalah 565."
    )


if len(kmeans_labels) != 11:

    st.warning(
        f"Jumlah cluster K-Means yang terbaca adalah "
        f"{len(kmeans_labels)}, bukan 11."
    )


if len(dbscan_labels) != 14:

    st.warning(
        f"Jumlah cluster DBSCAN yang terbaca adalah "
        f"{len(dbscan_labels)}, bukan 14."
    )


if dbscan_noise_count != 190:

    st.warning(
        f"Jumlah noise DBSCAN yang terbaca adalah "
        f"{format_number(dbscan_noise_count)}, "
        "sedangkan hasil final yang diharapkan adalah 190."
    )


if invalid_coordinate_count > 0:

    st.warning(
        f"Terdapat {format_number(invalid_coordinate_count)} "
        "destinasi dengan koordinat tidak valid. "
        "Destinasi tersebut tidak ditampilkan pada peta."
    )


# ============================================================
# 9. HEADER NUSA MERIDIAN
# ============================================================

brand_html = """
<div class="brandbar">
    <div>
        <div class="brandname">
            🧭 NUSA MERIDIAN
        </div>
        <div class="brandtag">
            ACROSS EVERY MERIDIAN, DISCOVER A WORLD OF WONDERS.
        </div>
    </div>

    <div class="brandtag">
        INDONESIA · GEOGRAPHIC EXPLORATION · MACHINE LEARNING
    </div>
</div>
"""

render_html(brand_html)


# ============================================================
# 10. NAVIGASI HALAMAN
# ============================================================

pages = [
    "Beranda",
    "Peta Wisata",
    "Jelajahi Destinasi",
    "Analisis Cluster",
    "Statistik Wisata",
    "Tentang Proyek"
]

menu = st.radio(
    "Navigasi utama",
    pages,
    horizontal=True,
    label_visibility="collapsed",
    key="main_navigation"
)


# ============================================================
# AKHIR BAGIAN 5
# BAGIAN 6 DIMULAI DARI HALAMAN BERANDA
# ============================================================

# ============================================================
# BAGIAN 5 - HALAMAN UTAMA NUSA MERIDIAN
# ============================================================


# ============================================================
# 1. HALAMAN BERANDA
# ============================================================

if menu == "Beranda":

    # --------------------------------------------------------
    # HERO SECTION
    # --------------------------------------------------------

    render_html("""
    <div class="hero">
        <div class="eyebrow">EXPLORE INDONESIA</div>

        <h1>
            Temukan Keindahan<br>
            Destinasi Nusantara
        </h1>

        <p>
            Jelajahi beragam destinasi wisata Indonesia
            melalui pemetaan geografis dan pengelompokan
            destinasi.
        </p>
    </div>
    """)

    # --------------------------------------------------------
    # STATISTIK UTAMA
    # --------------------------------------------------------

    section_heading(
        "RINGKASAN DATA",
        "Indonesia dalam Angka",
        "Gambaran umum dataset destinasi wisata yang digunakan dalam sistem."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "📍",
            "Total Destinasi",
            format_number(total_destinasi),
            "Destinasi wisata"
        )

    with col2:
        metric_card(
            "🏷️",
            "Kategori Wisata",
            format_number(total_kategori),
            "Kategori berbeda"
        )

    with col3:
        metric_card(
            "🗺️",
            "Provinsi",
            format_number(total_provinsi),
            "Wilayah terwakili"
        )

    with col4:
        metric_card(
            "🏙️",
            "Kabupaten/Kota",
            format_number(total_kota),
            "Wilayah terwakili"
        )

    # --------------------------------------------------------
    # DESTINASI PILIHAN
    # --------------------------------------------------------

    section_heading(
        "JELAJAHI",
        "Destinasi Pilihan",
        "Beberapa destinasi yang tersedia dalam dataset NUSA MERIDIAN."
    )

    show_destination_cards(
        map_df,
        limit=4,
        columns=4
    )

    # --------------------------------------------------------
    # PETA PERSEBARAN
    # --------------------------------------------------------

    section_heading(
        "PEMETAAN GEOGRAFIS",
        "Persebaran Destinasi Wisata",
        "Lihat persebaran lokasi destinasi wisata di berbagai wilayah Indonesia."
    )

    if not map_df.empty:

        preview_map_data = map_df.sample(
            n=min(300, len(map_df)),
            random_state=42
        )

        display_map(
            preview_map_data,
            height=520
        )

    else:

        st.info(
            "Belum tersedia data koordinat yang valid untuk ditampilkan."
        )


# ============================================================
# AKHIR BAGIAN 6
# BAGIAN 7 DIMULAI DARI HALAMAN PETA WISATA
# ============================================================

# ============================================================
# 2. HALAMAN PETA WISATA
# ============================================================

elif menu == "Peta Wisata":

    section_heading(
        "PETA INTERAKTIF",
        "Peta Persebaran Wisata",
        "Telusuri lokasi destinasi wisata berdasarkan kategori maupun hasil clustering."
    )

    # --------------------------------------------------------
    # PILIHAN TAMPILAN PETA
    # --------------------------------------------------------

    map_mode = st.radio(
        "Pilih tampilan peta",
        [
            "Seluruh Destinasi",
            "Hasil K-Means",
            "Hasil DBSCAN"
        ],
        horizontal=True,
        key="map_mode"
    )

    # --------------------------------------------------------
    # MENENTUKAN DATA PETA
    # --------------------------------------------------------

    if map_mode == "Seluruh Destinasi":

        map_data = map_df.copy()
        map_color = None

    elif map_mode == "Hasil K-Means":

        map_data = map_df.dropna(
            subset=["cluster_kmeans"]
        ).copy()

        map_color = "cluster_kmeans"

    else:

        map_data = map_df.dropna(
            subset=["cluster_dbscan"]
        ).copy()

        map_color = "cluster_dbscan"

    # --------------------------------------------------------
    # MENAMPILKAN PETA
    # --------------------------------------------------------

    if not map_data.empty:

        display_map(
            map_data,
            height=650,
            color_by=map_color
        )

        st.caption(
            f"Jumlah destinasi yang ditampilkan: "
            f"{format_number(len(map_data))}"
        )

    else:

        st.warning(
            "Tidak ada data yang dapat ditampilkan pada peta ini."
        )

    # --------------------------------------------------------
    # KETERANGAN PETA
    # --------------------------------------------------------

    st.markdown("---")

    st.markdown("**Keterangan Peta**")

    st.write(
        "- Seluruh Destinasi: menampilkan lokasi berdasarkan kategori wisata."
    )

    st.write(
        "- Hasil K-Means: menampilkan pengelompokan berdasarkan kedekatan geografis."
    )

    st.write(
        "- Hasil DBSCAN: menampilkan kelompok geografis dan lokasi noise."
    )


# ============================================================
# AKHIR BAGIAN 7
# BAGIAN 8 DIMULAI DARI HALAMAN JELAJAHI DESTINASI
# ============================================================

# ============================================================
# BAGIAN 8 — HALAMAN JELAJAHI DESTINASI
# ============================================================

elif menu == "Jelajahi Destinasi":

    section_heading(
        "KATALOG WISATA",
        "Jelajahi Destinasi",
        "Cari dan temukan destinasi wisata berdasarkan nama, kategori, atau provinsi."
    )

    # --------------------------------------------------------
    # 1. PENCARIAN DESTINASI
    # --------------------------------------------------------

    search_keyword = st.text_input(
        "Cari nama destinasi",
        placeholder="Contoh: Pantai Kuta, Candi Borobudur...",
        key="destination_search"
    )

    # --------------------------------------------------------
    # 2. FILTER KATEGORI DAN PROVINSI
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    category_values = sorted(
        map_df["kategori"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    province_values = sorted(
        map_df["provinsi"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    with col1:
        selected_category = st.selectbox(
            "Kategori Wisata",
            options=["Semua Kategori"] + category_values,
            key="destination_category"
        )

    with col2:
        selected_province = st.selectbox(
            "Provinsi",
            options=["Semua Provinsi"] + province_values,
            key="destination_province"
        )

    # --------------------------------------------------------
    # 3. PROSES FILTER DATA
    # --------------------------------------------------------

    filtered_data = df.copy()

    # Filter berdasarkan kata kunci
    if search_keyword.strip():
        filtered_data = search_destinations(
            filtered_data,
            search_keyword
        )

    # Filter berdasarkan kategori
    if selected_category != "Semua Kategori":
        filtered_data = filtered_data[
            filtered_data["kategori"].astype(str) == selected_category
        ]

    # Filter berdasarkan provinsi
    if selected_province != "Semua Provinsi":
        filtered_data = filtered_data[
            filtered_data["provinsi"].astype(str) == selected_province
        ]

    filtered_data = filtered_data.reset_index(drop=True)

    # --------------------------------------------------------
    # 4. INFORMASI HASIL PENCARIAN
    # --------------------------------------------------------

    st.markdown(
        f"""
        <div style="
            background: #F0F7F7;
            border: 1px solid #DCEAEA;
            border-radius: 12px;
            padding: 13px 17px;
            margin: 18px 0;
        ">
            <span style="color: #527078; font-size: 14px;">
                Destinasi ditemukan
            </span>
            <span style="
                color: #087E83;
                font-size: 23px;
                font-weight: 800;
                margin-left: 10px;
            ">
                {len(filtered_data)}
            </span>
            <span style="color: #527078; font-size: 14px;">
                dari {len(df)} destinasi
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # 5. TAMPILAN KATALOG DESTINASI
    # --------------------------------------------------------

    if not filtered_data.empty:

        show_destination_cards(
            filtered_data,
            limit=min(len(filtered_data), 12),
            columns=3
        )

        # ----------------------------------------------------
        # 6. PILIH DESTINASI UNTUK MELIHAT DETAIL
        # ----------------------------------------------------

        st.markdown("---")

        section_heading(
            "INFORMASI DESTINASI",
            "Detail Destinasi",
            "Pilih salah satu destinasi untuk melihat informasi lebih lengkap."
        )

        destination_options = filtered_data[
            ["nama_wisata"]
        ].copy()

        destination_options["nama_wisata"] = (
            destination_options["nama_wisata"]
            .fillna("Destinasi tanpa nama")
            .astype(str)
        )

        selected_destination = st.selectbox(
            "Pilih destinasi",
            options=destination_options["nama_wisata"].tolist(),
            key="selected_destination_detail"
        )

        
        selected_rows = filtered_data[
            filtered_data["nama_wisata"].astype(str)
            == selected_destination
        ]

        if not selected_rows.empty:

            destination = selected_rows.iloc[0]

            detail_col1, detail_col2 = st.columns(
                [1, 1.4],
                gap="large"
            )

            # FOTO DESTINASI
            with detail_col1:

                image_path = find_image_path(destination)

                if image_path is not None:

                    try:
                        with Image.open(image_path) as image:
                            image = image.convert("RGB").copy()

                        st.image(
                            image,
                            use_container_width=True
                        )

                    except Exception:
                        st.info(
                            "Foto destinasi tidak dapat dibuka."
                        )

                else:
                    st.info(
                        "Foto destinasi belum tersedia."
                    )

            # INFORMASI DESTINASI
            with detail_col2:

                destination_html = f"""
                <div style="
                    background: #FFFFFF;
                    border: 1px solid #E2EAEA;
                    border-radius: 14px;
                    padding: 22px;
                    margin-bottom: 15px;
                ">

                    <div style="
                        color: #087E83;
                        font-size: 12px;
                        font-weight: 700;
                        letter-spacing: 1px;
                        text-transform: uppercase;
                        margin-bottom: 10px;
                    ">
                        {safe_text(destination.get("kategori"))}
                    </div>

                    <div style="
                        color: #18383D;
                        font-size: 24px;
                        font-weight: 800;
                        line-height: 1.3;
                        margin-bottom: 20px;
                    ">
                        {safe_text(destination.get("nama_wisata"))}
                    </div>

                    <div style="
                        color: #60777B;
                        font-size: 14px;
                        line-height: 1.9;
                    ">

                        <b>Provinsi</b><br>
                        {safe_text(destination.get("provinsi"))}

                        <br><br>

                        <b>Kabupaten/Kota</b><br>
                        {safe_text(destination.get("kota_kabupaten"))}

                        <br><br>

                        <b>Alamat</b><br>
                        {safe_text(destination.get("alamat"))}

                        <br><br>

                        <b>Koordinat Geografis</b><br>
                        Latitude: {safe_text(destination.get("latitude"))}
                        <br>
                        Longitude: {safe_text(destination.get("longitude"))}

                    </div>
                </div>
                """

                render_html(destination_html)

        # DESKRIPSI DESTINASI
        st.markdown("#### Deskripsi Destinasi")

        description = safe_text(
        destination.get("deskripsi"),
        fallback=(
        "Informasi deskripsi untuk destinasi ini "
        "belum tersedia dalam dataset."
    )
)
        st.markdown(
    f"""
    <div style="
        background: #FFFFFF;
        border: 1px solid #DCE8E5;
        border-radius: 14px;
        padding: 20px 22px;
        margin-top: 10px;
        color: #18323A;
        font-size: 14px;
        line-height: 1.9;
    ">
        {html.escape(description)}
    </div>
    """,
    unsafe_allow_html=True
)
    else:

        st.warning(
            "Destinasi tidak ditemukan. "
            "Silakan ubah kata kunci atau filter pencarian."
        )


# AKHIR BAGIAN 8
# BAGIAN 9 DIMULAI DARI HALAMAN ANALISIS CLUSTER

# ============================================================
# BAGIAN 9 — HALAMAN ANALISIS CLUSTER
# ============================================================

elif menu == "Analisis Cluster":

    section_heading(
        "ANALISIS SPASIAL",
        "Analisis Hasil Clustering",
        "Perbandingan hasil pengelompokan destinasi wisata "
        "menggunakan K-Means dan DBSCAN."
    )

    algorithm_choice = st.radio(
        "Pilih algoritma clustering",
        ["K-Means", "DBSCAN"],
        horizontal=True,
        key="algorithm_choice"
    )

    # ========================================================
    # ANALISIS K-MEANS
    # ========================================================

    if algorithm_choice == "K-Means":

        st.subheader("K-Means Clustering")

        col1, col2, col3 = st.columns(3)

        with col1:
            metric_card(
                "🔵",
                "Jumlah Cluster",
                format_number(len(kmeans_labels)),
                "Cluster terbentuk"
            )

        with col2:
            metric_card(
                "📍",
                "Data Terklaster",
                format_number(kmeans_clustered_count),
                "Destinasi"
            )

        with col3:
            metric_card(
                "📊",
                "Silhouette Score",
                f"{KMEANS_CONFIG['silhouette']:.6f}",
                "Evaluasi kualitas cluster"
            )

        st.write(
            "K-Means digunakan untuk mengelompokkan destinasi "
            "wisata berdasarkan kedekatan koordinat geografis."
        )

        kmeans_data = map_df.dropna(
            subset=["cluster_kmeans"]
        ).copy()

        if not kmeans_data.empty:

            st.markdown("**Peta Hasil K-Means**")

            display_map(
                kmeans_data,
                height=620,
                color_by="cluster_kmeans"
            )

            st.markdown("**Distribusi Destinasi per Cluster**")

            kmeans_distribution = (
                kmeans_data["cluster_kmeans"]
                .value_counts()
                .sort_index()
            )

            st.bar_chart(
            kmeans_distribution.to_frame(
            name="Jumlah Destinasi"
    ),
            horizontal=True
)

            st.markdown("**Ringkasan Cluster K-Means**")

            kmeans_summary = cluster_summary(
                kmeans_data,
                "cluster_kmeans"
            )

            st.dataframe(
                kmeans_summary,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "Data hasil K-Means belum tersedia."
            )

        st.markdown("---")

        st.markdown("**Parameter Model K-Means**")

        st.write(
            f"- Jumlah cluster (K): "
            f"{KMEANS_CONFIG['n_clusters']}"
        )

        st.write(
            f"- Random state: "
            f"{KMEANS_CONFIG['random_state']}"
        )

        st.write(
            f"- N init: "
            f"{KMEANS_CONFIG['n_init']}"
        )

        st.markdown("**Hasil Evaluasi K-Means**")

        st.write(
            f"- Silhouette Score: "
            f"{KMEANS_CONFIG['silhouette']:.6f}"
        )

        st.write(
            f"- Davies-Bouldin Index: "
            f"{KMEANS_CONFIG['davies_bouldin']:.6f}"
        )

    # ========================================================
    # ANALISIS DBSCAN
    # ========================================================

    else:

        st.subheader("DBSCAN Clustering")

        col1, col2, col3 = st.columns(3)

        with col1:
            metric_card(
                "🟢",
                "Jumlah Cluster",
                format_number(len(dbscan_labels)),
                "Cluster terbentuk"
            )

        with col2:
            metric_card(
                "📍",
                "Data Terklaster",
                format_number(dbscan_clustered_count),
                "Destinasi"
            )

        with col3:
            metric_card(
                "⚪",
                "Data Noise",
                format_number(dbscan_noise_count),
                "Destinasi"
            )

        st.write(
            "DBSCAN mengelompokkan destinasi berdasarkan "
            "kepadatan lokasi geografis dan dapat "
            "mengidentifikasi data noise."
        )

        dbscan_data = map_df.dropna(
            subset=["cluster_dbscan"]
        ).copy()

        if not dbscan_data.empty:

            st.markdown("**Peta Hasil DBSCAN**")

            display_map(
                dbscan_data,
                height=620,
                color_by="cluster_dbscan"
            )

            # Noise tidak dihitung sebagai cluster.
            dbscan_clustered_data = dbscan_data[
                dbscan_data["cluster_dbscan"] != -1
            ].copy()

            st.markdown("**Distribusi Destinasi per Cluster**")

            dbscan_distribution = (
                dbscan_clustered_data["cluster_dbscan"]
                .value_counts()
                .sort_index()
            )

            if not dbscan_distribution.empty:

                st.bar_chart(
                    dbscan_distribution.to_frame(
                        name="Jumlah Destinasi"
                    ),
                    horizontal=True
                )

            st.markdown("**Ringkasan Cluster DBSCAN**")

            dbscan_summary = cluster_summary(
                dbscan_data,
                "cluster_dbscan",
                noise_label=-1
            )

            st.dataframe(
                dbscan_summary,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "Data hasil DBSCAN belum tersedia."
            )

        st.markdown("---")

        st.markdown("**Parameter Model DBSCAN**")

        st.write(
            f"- Epsilon: {DBSCAN_CONFIG['eps_km']} km"
        )

        st.write(
            f"- Min samples: {DBSCAN_CONFIG['min_samples']}"
        )

        st.write(
            f"- Metric: {DBSCAN_CONFIG['metric']}"
        )

        st.write(
            f"- Algorithm: {DBSCAN_CONFIG['algorithm']}"
        )

        st.markdown("**Hasil Evaluasi DBSCAN**")

        st.write(
            f"- Silhouette Score: "
            f"{DBSCAN_CONFIG['silhouette']:.6f}"
        )

        st.write(
            f"- Davies-Bouldin Index: "
            f"{DBSCAN_CONFIG['davies_bouldin']:.6f}"
        )

        st.write(
            f"- Jumlah cluster: "
            f"{DBSCAN_CONFIG['n_clusters']}"
        )

        st.write(
            f"- Jumlah noise: "
            f"{DBSCAN_CONFIG['noise']}"
        )


# AKHIR BAGIAN 9
# BAGIAN 10 DIMULAI DARI HALAMAN STATISTIK WISATA

# ============================================================
# BAGIAN 10 — HALAMAN STATISTIK WISATA
# ============================================================

elif menu == "Statistik Wisata":

    section_heading(
        "STATISTIK DATA",
        "Statistik Destinasi Wisata",
        "Eksplorasi karakteristik dan persebaran destinasi "
        "wisata dalam dataset."
    )

    # ========================================================
    # 1. DISTRIBUSI KATEGORI DAN PROVINSI
    # ========================================================

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Distribusi Kategori Wisata**")

        category_stats = (
            df["kategori"]
            .replace("", "Tidak diketahui")
            .fillna("Tidak diketahui")
            .value_counts()
            .head(15)
        )

        st.bar_chart(
            category_stats.to_frame(
                name="Jumlah Destinasi"
            ),
            horizontal=True
        )

    with col2:

        st.markdown("**Distribusi Destinasi per Provinsi**")

        province_stats = (
            df["provinsi"]
            .replace("", "Tidak diketahui")
            .fillna("Tidak diketahui")
            .value_counts()
            .head(15)
        )

        st.bar_chart(
            province_stats.to_frame(
                name="Jumlah Destinasi"
            ),
            horizontal=True
        )

    st.markdown("---")

    # ========================================================
    # 2. DISTRIBUSI KABUPATEN/KOTA
    # ========================================================

    st.markdown("**Distribusi Kabupaten/Kota**")

    city_stats = (
        df["kota_kabupaten"]
        .replace("", "Tidak diketahui")
        .fillna("Tidak diketahui")
        .value_counts()
        .head(15)
    )

    st.bar_chart(
        city_stats.to_frame(
            name="Jumlah Destinasi"
        ),
        horizontal=True
    )

    st.markdown("---")

    # ========================================================
    # 3. TABEL DATA DESTINASI
    # ========================================================

    st.markdown("**Data Destinasi Wisata**")

    display_columns = [
        column
        for column in [
            "nama_wisata",
            "kategori",
            "provinsi",
            "kota_kabupaten",
            "latitude",
            "longitude",
            "cluster_kmeans",
            "cluster_dbscan"
        ]
        if column in df.columns
    ]

    st.dataframe(
        df[display_columns],
        use_container_width=True,
        hide_index=True
    )

    # ========================================================
    # 4. UNDUH DATASET
    # ========================================================

    csv_data = df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Unduh Data Destinasi (CSV)",
        data=csv_data,
        file_name="nusa_meridian_data.csv",
        mime="text/csv"
    )


# AKHIR BAGIAN 10
# BAGIAN 11 DIMULAI DARI HALAMAN TENTANG PROYEK

# ============================================================
# BAGIAN 11 — HALAMAN TENTANG PROYEK
# ============================================================


# ============================================================
# 6. HALAMAN TENTANG PROYEK
# ============================================================

# ============================================================
# 6. HALAMAN TENTANG PROYEK
# ============================================================

elif menu == "Tentang Proyek":

    # STYLE HALAMAN
    render_html("""
    <style>
        .about-hero {
            background: linear-gradient(115deg, #123B4A, #2A9D8F);
            border-radius: 20px;
            padding: 46px 38px;
            color: #FFFFFF;
            margin: 12px 0 30px 0;
        }
        .about-hero .eyebrow {
            color: #E9CBA7;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 2px;
            margin-bottom: 12px;
        }
        .about-hero h1 {
            color: #FFFFFF !important;
            font-size: 42px;
            font-weight: 800;
            letter-spacing: 2px;
            margin: 0 0 12px 0;
        }
        .about-hero .tagline {
            color: #E9CBA7 !important;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 1.2px;
            line-height: 1.8;
            margin-bottom: 18px;
        }
        .about-hero .description {
            color: #FFFFFF !important;
            font-size: 15px;
            line-height: 1.8;
            max-width: 720px;
            margin: 0;
        }
        .about-heading {
            color: #123B4A;
            font-size: 25px;
            font-weight: 800;
            margin: 24px 0 5px 0;
        }
        .about-subheading {
            color: #64777A;
            font-size: 13px;
            line-height: 1.8;
            margin-bottom: 16px;
        }
        .about-note {
            background: #E5F2EF;
            border-left: 4px solid #2A9D8F;
            border-radius: 8px;
            padding: 15px 18px;
            color: #18323A;
            font-size: 13px;
            line-height: 1.8;
            margin: 15px 0;
        }
        .about-ending {
            background: #123B4A;
            border-radius: 18px;
            padding: 36px 24px;
            text-align: center;
            margin: 30px 0 12px 0;
        }
        .about-ending .small {
            color: #E9CBA7 !important;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 2px;
        }
        .about-ending h2 {
            color: #FFFFFF !important;
            font-size: 25px;
            line-height: 1.5;
            margin: 12px 0;
        }
        .about-ending p {
            color: #FFFFFF !important;
            font-size: 14px;
            line-height: 1.8;
            margin: 0;
        }
        .about-palette {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            margin: 16px 0;
        }
        .palette-item {
            width: 105px;
            text-align: center;
            font-size: 11px;
            color: #64777A;
        }
        .palette-color {
            height: 38px;
            border-radius: 8px;
            margin-bottom: 6px;
            border: 1px solid #DCE8E5;
        }
        div[data-testid="stExpander"] {
            border: 1px solid #DCE8E5;
            border-radius: 12px;
            background: #FFFFFF;
            margin-bottom: 10px;
        }
        div[data-testid="stExpander"] summary {
            color: #123B4A;
            font-weight: 700;
        }
    </style>
    """)

    # 1. HERO
    render_html("""
    <div class="about-hero">
        <div class="eyebrow">
            GEOGRAPHIC EXPLORATION AND TOURISM CLUSTERING
        </div>
        <h1>NUSA MERIDIAN</h1>
        <div class="tagline">
            ACROSS EVERY MERIDIAN, DISCOVER A WORLD OF WONDERS.
        </div>
        <p class="description">
            Mengenal dan menjelajahi persebaran destinasi wisata
            Indonesia melalui pemetaan geografis dan analisis data.
        </p>
    </div>
    """)

    # 2. MENGENAL NUSA MERIDIAN
    st.markdown(
        '<div class="about-heading">Mengenal NUSA MERIDIAN</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="about-subheading">Kenali sistem dan pendekatan '
        'yang digunakan dalam eksplorasi destinasi wisata Indonesia.</div>',
        unsafe_allow_html=True
    )

    with st.expander("🌏 Apa itu NUSA MERIDIAN?"):
        st.write(
            "NUSA MERIDIAN merupakan sistem eksplorasi destinasi "
            "wisata Indonesia berbasis web yang dikembangkan untuk "
            "menyajikan informasi dan gambaran persebaran destinasi "
            "wisata di berbagai wilayah Indonesia. Sistem ini menjadi "
            "sarana bagi pengguna untuk mengenali, menelusuri, dan "
            "memahami sebaran lokasi destinasi wisata melalui "
            "informasi yang terintegrasi."
        )

    with st.expander("📍 Bagaimana sistem mengenali lokasi wisata?"):
        st.write(
            "Sistem memanfaatkan koordinat geografis berupa latitude "
            "(garis lintang) dan longitude (garis bujur) untuk "
            "menunjukkan posisi setiap destinasi pada peta. Data lokasi "
            "tersebut kemudian dikelompokkan menggunakan metode "
            "clustering berdasarkan kedekatan geografis, sehingga "
            "pola persebaran destinasi dapat diamati dengan lebih mudah."
        )

    with st.expander("🗺️ Informasi apa saja yang disajikan?"):
        st.write(
            "Informasi destinasi disajikan melalui peta interaktif, "
            "katalog wisata, statistik, dan visualisasi hasil "
            "pengelompokan. Pengguna dapat melihat informasi setiap "
            "destinasi sekaligus memperoleh gambaran persebaran "
            "wisata di Indonesia."
        )

    st.divider()

    # 3. MENGAPA NUSA MERIDIAN?
    st.markdown(
        '<div class="about-heading">Mengapa NUSA MERIDIAN?</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="about-subheading">Latar belakang pengembangan '
        'sistem eksplorasi persebaran destinasi wisata.</div>',
        unsafe_allow_html=True
    )

    with st.expander("🇮🇩 Keberagaman destinasi wisata Indonesia"):
        st.write(
            "Indonesia memiliki beragam destinasi wisata dengan "
            "karakteristik dan daya tarik yang berbeda-beda. Destinasi "
            "tersebut tersebar di berbagai wilayah, sehingga informasi "
            "mengenai lokasi dan persebarannya menjadi salah satu "
            "aspek penting dalam mengenali potensi wisata Nusantara."
        )

    with st.expander("🧭 Pentingnya informasi geografis"):
        st.write(
            "Informasi wisata yang hanya disajikan dalam bentuk daftar "
            "belum tentu memberikan gambaran yang jelas mengenai "
            "hubungan lokasi antardestinasi. Oleh karena itu, diperlukan "
            "penyajian informasi yang juga memperhatikan aspek geografis "
            "agar persebaran destinasi dapat diamati secara lebih mudah."
        )

    with st.expander("✨ Tujuan pengembangan sistem"):
        st.write(
            "NUSA MERIDIAN dikembangkan sebagai sistem yang "
            "mengintegrasikan informasi destinasi wisata, pemetaan "
            "geografis, dan analisis clustering. Pengembangan ini "
            "bertujuan menyajikan gambaran persebaran destinasi wisata "
            "Indonesia melalui peta interaktif dan hasil pengelompokan "
            "berdasarkan kedekatan lokasi."
        )

    st.divider()

    # 4. DATA DI BALIK PETA
    st.markdown(
        '<div class="about-heading">Data di Balik Peta</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="about-subheading">Dataset menjadi dasar dalam '
        'penyajian informasi, pemetaan, dan analisis destinasi wisata.</div>',
        unsafe_allow_html=True
    )

    data_cols = st.columns(4)
    data_metrics = [
        ("Destinasi Wisata", total_destinasi),
        ("Kategori Wisata", total_kategori),
        ("Provinsi", total_provinsi),
        ("Kabupaten/Kota", total_kota)
    ]

    for col, metric in zip(data_cols, data_metrics):
        with col:
            st.metric(metric[0], format_number(metric[1]))

    with st.expander("🗂️ Informasi yang terdapat dalam dataset"):
        st.write(
            "Data mencakup nama destinasi, kategori wisata, alamat, "
            "wilayah administratif, dan deskripsi sebagai informasi "
            "pendukung eksplorasi."
        )

    with st.expander("📌 Peran koordinat geografis"):
        st.write(
            "Latitude dan longitude digunakan untuk menentukan posisi "
            "destinasi pada peta sekaligus menjadi dasar analisis "
            "kedekatan lokasi."
        )

    st.markdown(
        '<div class="about-note"><b>Peran data geografis:</b> Setiap '
        'destinasi memiliki posisi berdasarkan koordinat geografis. '
        'Informasi tersebut memungkinkan sistem menampilkan lokasi '
        'pada peta dan melakukan pengelompokan berdasarkan kedekatan '
        'antarlokasi.</div>',
        unsafe_allow_html=True
    )

    st.divider()

        # 5. BAGAIMANA SISTEM BEKERJA?
    st.markdown(
        '<div class="about-heading">Bagaimana Sistem Bekerja?</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="about-subheading">Tahapan pengolahan data hingga '
        'menghasilkan informasi persebaran destinasi wisata.</div>',
        unsafe_allow_html=True
    )

    with st.expander("⚙️ Pengolahan dan persiapan data"):
        st.write(
            "Data diperiksa dan dibersihkan sebelum digunakan dalam "
            "analisis. Tahap ini mempersiapkan informasi koordinat "
            "agar dapat digunakan dalam proses pengelompokan geografis."
        )

    with st.expander("🔵 K-Means Clustering"):
        st.write(
            "K-Means merupakan metode pengelompokan data berdasarkan "
            "kedekatan terhadap pusat kelompok atau centroid. Dalam "
            "sistem ini digunakan 11 cluster."
        )
        st.write(
            "Parameter utama: K = 11, random_state = 42, dan n_init = 20."
        )

    with st.expander("🟢 DBSCAN Clustering"):
        st.write(
            "DBSCAN merupakan metode pengelompokan berdasarkan kepadatan "
            "lokasi. Metode ini dapat membentuk kelompok sekaligus "
            "mengidentifikasi lokasi yang tidak termasuk dalam kelompok "
            "tertentu atau disebut noise."
        )
        st.write(
            "Parameter utama: eps = 50 km, min_samples = 6, "
            "metric = haversine, dan algorithm = ball_tree."
        )

    with st.expander("📊 Evaluasi dan visualisasi"):
        st.write(
            "Hasil clustering dievaluasi menggunakan Silhouette Score "
            "dan Davies-Bouldin Index. Hasil analisis kemudian disajikan "
            "melalui peta dan visualisasi data agar persebaran destinasi "
            "lebih mudah dipahami."
        )

    st.markdown(
        '<div class="about-note"><b>Perbedaan pendekatan:</b> K-Means '
        'membagi data ke dalam jumlah kelompok yang telah ditentukan, '
        'sedangkan DBSCAN membentuk kelompok berdasarkan kepadatan '
        'lokasi dan dapat menandai sejumlah data sebagai noise.</div>',
        unsafe_allow_html=True
    )

    st.divider()

    # 6. HASIL ANALISIS
    st.markdown(
        '<div class="about-heading">Hasil Analisis</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="about-subheading">Ringkasan hasil pengelompokan '
        'dan evaluasi metode clustering.</div>',
        unsafe_allow_html=True
    )

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            "K-Means",
            f"{KMEANS_CONFIG['n_clusters']} Cluster"
        )

    with result_col2:
        st.metric(
            "DBSCAN",
            f"{DBSCAN_CONFIG['n_clusters']} Cluster"
        )

    with st.expander("🔍 Lihat rincian hasil pengelompokan DBSCAN"):
        st.write(
            f"Destinasi yang masuk dalam kelompok: "
            f"{format_number(DBSCAN_CONFIG['clustered'])}"
        )
        st.write(
            f"Data yang teridentifikasi sebagai noise: "
            f"{format_number(DBSCAN_CONFIG['noise'])}"
        )

    with st.expander("📈 Lihat perbandingan evaluasi metode"):
        evaluation_df = pd.DataFrame({
            "Metode": ["K-Means", "DBSCAN"],
            "Silhouette Score": [
                KMEANS_CONFIG["silhouette"],
                DBSCAN_CONFIG["silhouette"]
            ],
            "Davies-Bouldin Index": [
                KMEANS_CONFIG["davies_bouldin"],
                DBSCAN_CONFIG["davies_bouldin"]
            ]
        })

        st.dataframe(
            evaluation_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Silhouette Score": st.column_config.NumberColumn(
                    format="%.6f"
                ),
                "Davies-Bouldin Index": st.column_config.NumberColumn(
                    format="%.6f"
                )
            }
        )

        st.caption(
            "Silhouette Score yang lebih tinggi menunjukkan pemisahan "
            "kelompok yang lebih baik, sedangkan Davies-Bouldin Index "
            "yang lebih rendah menunjukkan kelompok yang lebih kompak "
            "dan terpisah. Hasil kedua metode tetap perlu dipahami "
            "sesuai karakteristik pendekatan masing-masing."
        )

    st.divider()

    # 7. JELAJAHI FITUR
    st.markdown(
        '<div class="about-heading">Jelajahi Fitur</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="about-subheading">Kenali berbagai fitur yang '
        'tersedia di dalam sistem.</div>',
        unsafe_allow_html=True
    )

    feature_items = [
        (
            "🏡 Beranda",
            "Halaman utama yang menyajikan pengenalan sistem "
            "dan ringkasan informasi destinasi wisata."
        ),
        (
            "🗺️ Peta Wisata",
            "Menampilkan persebaran lokasi destinasi wisata "
            "melalui peta interaktif."
        ),
        (
            "🔎 Jelajahi Destinasi",
            "Membantu pengguna menelusuri katalog destinasi "
            "berdasarkan informasi dan kategori wisata."
        ),
        (
            "📊 Analisis Cluster",
            "Menyajikan hasil pengelompokan destinasi "
            "menggunakan K-Means dan DBSCAN."
        ),
        (
            "📈 Statistik Wisata",
            "Menyediakan ringkasan dan visualisasi statistik "
            "data destinasi wisata."
        ),
        (
            "🧭 Tentang Proyek",
            "Memberikan informasi mengenai profil sistem, "
            "data, metode, dan ruang lingkup pengembangan."
        )
    ]

    feature_cols = st.columns(2)

    for index, feature in enumerate(feature_items):
        with feature_cols[index % 2]:
            with st.expander(feature[0]):
                st.write(feature[1])

    st.divider()

# ============================================================
# BAGIAN 12 — FOOTER APLIKASI
# ============================================================

st.markdown("---")

render_html("""
<div style="
    text-align:center;
    padding:18px 8px 10px 8px;
    color:#64777A;
    font-size:13px;
">

    <strong style="color:#123B4A;">
        NUSA MERIDIAN
    </strong>

    <br>

    Eksplorasi Destinasi Wisata Nusantara

    <br>

    <span style="font-size:11px;">
        Data Science Capstone Project
    </span>

</div>
""")

# ============================================================
# AKHIR APLIKASI NUSA MERIDIAN
# ============================================================