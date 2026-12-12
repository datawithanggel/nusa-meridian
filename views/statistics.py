
import plotly.express as px
import streamlit as st

from utils.data_loader import load_tourism_data


def render_statistics_page():

    st.title("📈 Statistik Pariwisata")
    st.write(
        "Ringkasan statistik destinasi wisata Indonesia "
        "berdasarkan dataset penelitian NUSA MERIDIAN."
    )

    df = load_tourism_data()

    if df.empty:
        st.error("Dataset belum berhasil dimuat.")
        return

    # ------------------------------------------
    # RINGKASAN UTAMA
    # ------------------------------------------

    total_destinations = len(df)
    total_categories = df["kategori"].nunique()
    total_provinces = df["provinsi"].nunique()
    total_cities = df["kota_kabupaten"].nunique()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Destinasi", f"{total_destinations:,}".replace(",", "."))
    c2.metric("Kategori Wisata", total_categories)
    c3.metric("Provinsi", total_provinces)
    c4.metric("Kabupaten/Kota", total_cities)

    st.divider()

    # ------------------------------------------
    # DISTRIBUSI KATEGORI
    # ------------------------------------------

    st.subheader("Distribusi Kategori Wisata")

    category_data = (
        df["kategori"]
        .fillna("Tidak diketahui")
        .value_counts()
        .rename_axis("Kategori")
        .reset_index(name="Jumlah Destinasi")
    )

    category_chart = px.bar(
        category_data,
        x="Jumlah Destinasi",
        y="Kategori",
        orientation="h",
        text="Jumlah Destinasi",
        title="Jumlah Destinasi Berdasarkan Kategori",
    )

    category_chart.update_layout(
        yaxis={"categoryorder": "total ascending"},
        xaxis_title="Jumlah Destinasi",
        yaxis_title="Kategori",
    )

    st.plotly_chart(
        category_chart,
        use_container_width=True,
    )

    # ------------------------------------------
    # DISTRIBUSI PROVINSI
    # ------------------------------------------

    st.subheader("Distribusi Destinasi per Provinsi")

    province_data = (
        df["provinsi"]
        .fillna("Tidak diketahui")
        .value_counts()
        .head(15)
        .rename_axis("Provinsi")
        .reset_index(name="Jumlah Destinasi")
    )

    province_chart = px.bar(
        province_data,
        x="Provinsi",
        y="Jumlah Destinasi",
        text="Jumlah Destinasi",
        title="15 Provinsi dengan Destinasi Terbanyak",
    )

    province_chart.update_layout(
        xaxis_title="Provinsi",
        yaxis_title="Jumlah Destinasi",
    )

    st.plotly_chart(
        province_chart,
        use_container_width=True,
    )

    # ------------------------------------------
    # KOMPOSISI KATEGORI
    # ------------------------------------------

    st.subheader("Komposisi Kategori Wisata")

    pie_chart = px.pie(
        category_data,
        names="Kategori",
        values="Jumlah Destinasi",
        hole=0.45,
        title="Proporsi Destinasi Berdasarkan Kategori",
    )

    st.plotly_chart(
        pie_chart,
        use_container_width=True,
    )

    # ------------------------------------------
    # TABEL DATA RINGKASAN
    # ------------------------------------------

    with st.expander("Lihat tabel statistik kategori"):
        st.dataframe(
            category_data,
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Lihat tabel statistik provinsi"):
        all_provinces = (
            df["provinsi"]
            .fillna("Tidak diketahui")
            .value_counts()
            .rename_axis("Provinsi")
            .reset_index(name="Jumlah Destinasi")
        )

        st.dataframe(
            all_provinces,
            use_container_width=True,
            hide_index=True,
        )
