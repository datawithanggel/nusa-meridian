
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.data_loader import load_tourism_data


EVALUATION_RESULTS = pd.DataFrame([
    {
        "Algoritma": "K-Means",
        "Cluster": 11,
        "Data Terklaster": 565,
        "Noise": 0,
        "Silhouette Score": 0.602172,
        "Davies-Bouldin Index": 0.639605,
    },
    {
        "Algoritma": "DBSCAN",
        "Cluster": 14,
        "Data Terklaster": 375,
        "Noise": 190,
        "Silhouette Score": 0.736008,
        "Davies-Bouldin Index": 0.199557,
    },
    {
        "Algoritma": "Agglomerative Ward",
        "Cluster": 11,
        "Data Terklaster": 565,
        "Noise": 0,
        "Silhouette Score": 0.602740,
        "Davies-Bouldin Index": 0.639024,
    },
    {
        "Algoritma": "OPTICS",
        "Cluster": 9,
        "Data Terklaster": 345,
        "Noise": 220,
        "Silhouette Score": 0.647484,
        "Davies-Bouldin Index": 0.528129,
    },
])

MODEL_COLUMNS = {
    "K-Means": "cluster_kmeans",
    "DBSCAN": "cluster_dbscan",
    "Agglomerative Ward": "cluster_agglomerative",
    "OPTICS": "cluster_optics",
}


def render_cluster_analysis_page():

    st.title("📊 Analisis Clustering Geografis")
    st.write(
        "Bandingkan hasil pengelompokan destinasi wisata "
        "menggunakan empat algoritma clustering."
    )

    df = load_tourism_data()

    if df.empty:
        st.error("Dataset belum berhasil dimuat.")
        return

    selected_model = st.selectbox(
        "Pilih algoritma",
        list(MODEL_COLUMNS.keys()),
        key="cluster_model_choice",
    )

    cluster_column = MODEL_COLUMNS[selected_model]

    if cluster_column not in df.columns:
        st.warning("Kolom hasil clustering belum tersedia.")
        return

    model_df = df.copy()
    model_df[cluster_column] = pd.to_numeric(
        model_df[cluster_column],
        errors="coerce",
    )

    assigned = model_df[cluster_column].notna()
    noise = model_df[cluster_column] == -1

    valid_clusters = model_df.loc[
        assigned & ~noise,
        cluster_column,
    ]

    cluster_count = valid_clusters.nunique()
    assigned_count = int(assigned.sum())
    noise_count = int(noise.sum())
    unassigned_count = int(model_df[cluster_column].isna().sum())

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("Jumlah Cluster", cluster_count)
    metric2.metric("Label Terbaca", assigned_count)
    metric3.metric("Noise", noise_count)
    metric4.metric("Belum Terlabel", unassigned_count)

    st.divider()

    if assigned_count == 0:
        st.warning(
            "Hasil algoritma ini belum berhasil terintegrasi "
            "dengan dataset."
        )
        return

    
    # ------------------------------------------
    # PERBANDINGAN EVALUASI EMPAT ALGORITMA
    # ------------------------------------------

    st.divider()
    st.subheader("Perbandingan Evaluasi Algoritma")

    st.write(
        "Tabel berikut menampilkan hasil evaluasi model "
        "berdasarkan eksperimen clustering penelitian."
    )

    st.dataframe(
        EVALUATION_RESULTS,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Silhouette Score dan Davies-Bouldin Index untuk "
        "DBSCAN dan OPTICS dihitung pada data non-noise. "
        "Karena cakupan data yang dievaluasi berbeda, "
        "nilai metrik algoritma berbasis kepadatan perlu "
        "dibaca bersama jumlah data terklaster dan noise."
    )

    # ------------------------------------------
    # DISTRIBUSI CLUSTER
    # ------------------------------------------

    st.subheader("Distribusi Anggota Cluster")

    distribution = (
        model_df.loc[assigned]
        .assign(
            label=model_df.loc[assigned, cluster_column].astype(int).astype(str)
        )
        .groupby("label")
        .size()
        .reset_index(name="Jumlah Destinasi")
    )

    distribution["Kelompok"] = distribution["label"].apply(
        lambda value: "Noise" if value == "-1" else f"Cluster {value}"
    )

    chart = px.bar(
        distribution,
        x="Kelompok",
        y="Jumlah Destinasi",
        color="Kelompok",
        title=f"Distribusi Hasil {selected_model}",
        text="Jumlah Destinasi",
    )

    chart.update_layout(
        showlegend=False,
        xaxis_title="Kelompok",
        yaxis_title="Jumlah Destinasi",
    )

    st.plotly_chart(chart, use_container_width=True)

    # ------------------------------------------
    # PETA SEBARAN
    # ------------------------------------------

    st.subheader("Persebaran Geografis Cluster")

    map_df = model_df.loc[
        assigned & model_df["latitude"].notna()
        & model_df["longitude"].notna()
    ].copy()

    map_df["label_cluster"] = map_df[cluster_column].apply(
        lambda value: (
            "Noise" if value == -1 else f"Cluster {int(value)}"
        )
    )

    geo_chart = px.scatter_geo(
        map_df,
        lat="latitude",
        lon="longitude",
        color="label_cluster",
        hover_name="nama_wisata",
        hover_data=["provinsi", "kategori"],
        scope="asia",
        projection="natural earth",
        title=f"Persebaran Destinasi — {selected_model}",
    )

    geo_chart.update_geos(
        lataxis_range=[-12, 8],
        lonaxis_range=[93, 143],
        showcountries=True,
    )

    st.plotly_chart(geo_chart, use_container_width=True)

    # ------------------------------------------
    # TABEL PROFIL CLUSTER
    # ------------------------------------------

    st.subheader("Ringkasan Anggota Cluster")

    summary_df = model_df.loc[assigned].copy()

    summary_df["Kelompok"] = summary_df[cluster_column].apply(
        lambda value: (
            "Noise" if value == -1 else f"Cluster {int(value)}"
        )
    )

    summary = (
        summary_df.groupby("Kelompok")
        .agg(
            Jumlah_Destinasi=("nama_wisata", "count"),
            Jumlah_Provinsi=("provinsi", "nunique"),
            Kategori_Terbanyak=(
                "kategori",
                lambda values: (
                    values.mode().iloc[0]
                    if not values.mode().empty else "-"
                ),
            ),
        )
        .reset_index()
        .rename(
            columns={
                "Jumlah_Destinasi": "Jumlah Destinasi",
                "Jumlah_Provinsi": "Jumlah Provinsi",
                "Kategori_Terbanyak": "Kategori Terbanyak",
            }
        )
    )

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Noise merupakan data yang tidak dimasukkan ke cluster "
        "oleh algoritma berbasis kepadatan. Jumlah cluster tidak "
        "menghitung label noise (-1)."
    )
