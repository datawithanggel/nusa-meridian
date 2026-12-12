import streamlit as st

from utils.config import (
    APP_NAME,
    APP_TAGLINE,
    APP_DESCRIPTION,
)


def render_about_page():

    st.title("🌏 Tentang NUSA MERIDIAN")

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-eyebrow">
                INDONESIAN TOURISM EXPLORATION
            </div>
            <h1>{APP_NAME}</h1>
            <p>{APP_TAGLINE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Tentang Proyek")

    st.write(APP_DESCRIPTION)

    st.write(
        """
        NUSA MERIDIAN merupakan platform eksplorasi pariwisata
        Indonesia yang memanfaatkan informasi geografis dan
        analisis data untuk membantu pengguna mengenali
        persebaran serta karakteristik destinasi wisata.
        """
    )

    st.divider()

    st.subheader("Tujuan Pengembangan")

    st.markdown(
        """
        - Menyediakan informasi destinasi wisata Indonesia.
        - Menampilkan persebaran destinasi melalui peta geografis.
        - Menganalisis pengelompokan destinasi menggunakan
          algoritma clustering.
        - Memberikan rekomendasi destinasi berdasarkan
          kedekatan geografis.
        - Menyajikan statistik pariwisata dalam bentuk visualisasi.
        """
    )

    st.divider()

    st.subheader("Metode Analisis")

    methods = [
        ("K-Means", "Pengelompokan geografis dengan 11 cluster."),
        ("DBSCAN", "Pengelompokan berdasarkan kepadatan lokasi."),
        ("Agglomerative Clustering", "Pengelompokan hierarkis metode Ward."),
        ("OPTICS", "Pengelompokan berdasarkan struktur kepadatan."),
        ("K-Nearest Neighbors", "Rekomendasi berdasarkan kedekatan geografis."),
    ]

    for name, description in methods:

        with st.container(border=True):
            st.markdown(f"**{name}**")
            st.write(description)

    st.divider()

    st.subheader("Sumber Data")

    st.write(
        """
        Platform menggunakan dataset destinasi wisata Indonesia
        yang telah melalui tahapan pengolahan dan persiapan data
        untuk kebutuhan penelitian.
        """
    )

    st.divider()

    st.caption(
        "NUSA MERIDIAN — Geographic Exploration and Tourism Discovery."
    )