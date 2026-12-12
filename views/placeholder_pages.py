
import streamlit as st


PAGE_CONTENT = {

    "Peta Wisata": {
        "title": "Peta Wisata Indonesia",
        "icon": "🗺️",
        "description": (
            "Jelajahi persebaran geografis destinasi "
            "wisata di seluruh Indonesia."
        ),
        "status": (
            "Peta interaktif akan diintegrasikan "
            "dengan dataset penelitian."
        ),
    },

    "Jelajahi Destinasi": {
        "title": "Jelajahi Destinasi",
        "icon": "🧭",
        "description": (
            "Temukan destinasi wisata berdasarkan nama, "
            "kategori, provinsi, dan lokasi."
        ),
        "status": (
            "Katalog dan halaman detail destinasi "
            "akan dikembangkan berikutnya."
        ),
    },

    "Analisis Cluster": {
        "title": "Analisis Clustering Geografis",
        "icon": "📊",
        "description": (
            "Pelajari pola persebaran destinasi wisata "
            "menggunakan empat algoritma clustering."
        ),
        "status": (
            "Hasil K-Means, DBSCAN, Agglomerative, "
            "dan OPTICS akan diintegrasikan dari "
            "folder hasil penelitian."
        ),
    },

    "Statistik Wisata": {
        "title": "Statistik Pariwisata",
        "icon": "📈",
        "description": (
            "Lihat ringkasan data, distribusi kategori, "
            "dan persebaran destinasi wisata."
        ),
        "status": (
            "Grafik dan statistik akan dibuat berdasarkan "
            "dataset final penelitian."
        ),
    },

    "Rekomendasi Wisata": {
        "title": "Rekomendasi Destinasi",
        "icon": "✧",
        "description": (
            "Temukan destinasi wisata terdekat "
            "berdasarkan lokasi geografis."
        ),
        "status": (
            "Fitur rekomendasi menggunakan pendekatan "
            "KNN dan perhitungan jarak Haversine."
        ),
    },

    "Tambah Destinasi": {
        "title": "Kontribusi Destinasi",
        "icon": "➕",
        "description": (
            "Bagikan informasi destinasi wisata baru "
            "untuk memperkaya eksplorasi pariwisata."
        ),
        "status": (
            "Form kontribusi akan terhubung dengan "
            "Supabase Database dan Storage."
        ),
    },

    "Tentang Proyek": {
        "title": "Tentang NUSA MERIDIAN",
        "icon": "🌏",
        "description": (
            "Platform eksplorasi pariwisata Indonesia "
            "berbasis informasi geografis dan analisis data."
        ),
        "status": (
            "NUSA MERIDIAN menggabungkan eksplorasi "
            "destinasi, pemetaan geografis, dan "
            "analisis data pariwisata."
        ),
    },
}


def render_placeholder_page(page_name):

    page = PAGE_CONTENT.get(page_name)

    if page is None:
        st.error("Halaman tidak ditemukan.")
        return

    st.title(f"{page['icon']} {page['title']}")

    st.write(page["description"])

    st.divider()

    st.info(page["status"])
