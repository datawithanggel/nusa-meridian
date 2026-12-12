import html
import streamlit as st

from utils.config import (
    APP_NAME,
    APP_TAGLINE,
    TOTAL_DESTINATIONS,
    TOTAL_KMEANS_CLUSTERS,
    TOTAL_CLUSTERING_ALGORITHMS,
)


def render_dashboard(user_name):

    safe_name = html.escape(user_name or "Pengguna")

    # ==========================================
    # HEADER
    # ==========================================

    st.markdown(
        f"""
        <div style="
            background: linear-gradient(120deg, #123B4A, #176B70, #2A9D8F);
            padding: 34px;
            border-radius: 16px;
            color: white;
            margin-bottom: 24px;
        ">
            <p style="
                color: #BDE5DC;
                font-size: 12px;
                letter-spacing: 2px;
                font-weight: 700;
            ">
                WELCOME TO {APP_NAME.upper()}
            </p>

            <h1 style="
                color: white !important;
                margin: 8px 0;
            ">
                Selamat datang, {safe_name}!
            </h1>

            <p style="
                font-size: 15px;
                color: #E8F3F0;
                line-height: 1.7;
            ">
                Jelajahi keindahan Nusantara melalui informasi
                geografis, persebaran destinasi, dan analisis
                data pariwisata Indonesia.
            </p>

            <p style="
                color: #BDE5DC;
                font-size: 12px;
                letter-spacing: 1.2px;
                margin-top: 20px;
            ">
                {APP_TAGLINE}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ==========================================
    # RINGKASAN PARIWISATA
    # ==========================================

    st.subheader("Ringkasan Pariwisata")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Destinasi Penelitian",
        f"{TOTAL_DESTINATIONS:,}".replace(",", "."),
    )

    col2.metric(
        "Algoritma Clustering",
        TOTAL_CLUSTERING_ALGORITHMS,
    )

    col3.metric(
        "Cluster K-Means",
        TOTAL_KMEANS_CLUSTERS,
    )

    col4.metric(
        "Metode Rekomendasi",
        "KNN",
    )

    st.write("")

    # ==========================================
    # MENU FITUR
    # ==========================================

    st.subheader("Jelajahi NUSA MERIDIAN")

    st.caption(
        "Gunakan menu navigasi di sebelah kiri untuk membuka "
        "fitur eksplorasi dan analisis."
    )

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("### 🗺️ Peta Wisata")
            st.write(
                "Jelajahi persebaran destinasi wisata Indonesia "
                "berdasarkan lokasi geografis."
            )

    with col2:
        with st.container(border=True):
            st.markdown("### 🧭 Jelajahi Destinasi")
            st.write(
                "Temukan destinasi berdasarkan nama, kategori, "
                "provinsi, dan informasi lokasi."
            )

    col3, col4 = st.columns(2)

    with col3:
        with st.container(border=True):
            st.markdown("### 📊 Analisis Cluster")
            st.write(
                "Pelajari pola pengelompokan geografis melalui "
                "empat algoritma clustering."
            )

    with col4:
        with st.container(border=True):
            st.markdown("### ✨ Rekomendasi Wisata")
            st.write(
                "Temukan destinasi berdasarkan kedekatan lokasi "
                "menggunakan pendekatan KNN."
            )

    st.write("")

    st.info(
        "Pilih fitur melalui sidebar untuk mulai menjelajahi "
        "NUSA MERIDIAN."
    )