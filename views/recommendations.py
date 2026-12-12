import html

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.neighbors import NearestNeighbors

from utils.data_loader import load_tourism_data


EARTH_RADIUS_KM = 6371.0088


def calculate_nearest_destinations(
    df,
    selected_name,
    n_neighbors=5
):

    required = [
        "nama_wisata",
        "latitude",
        "longitude",
    ]

    if df.empty or not all(col in df.columns for col in required):
        return pd.DataFrame()

    coordinates = df[
        ["latitude", "longitude"]
    ].apply(pd.to_numeric, errors="coerce")

    valid = (
        coordinates.notna().all(axis=1)
        & coordinates["latitude"].between(-90, 90)
        & coordinates["longitude"].between(-180, 180)
    )

    valid_df = df.loc[valid].copy()
    valid_coordinates = coordinates.loc[valid].to_numpy(
        dtype=float
    )

    origins = valid_df[
        valid_df["nama_wisata"] == selected_name
    ]

    if origins.empty or len(valid_df) <= 1:
        return pd.DataFrame()

    origin = origins.iloc[0]

    origin_coordinates = np.radians([[
        float(origin["latitude"]),
        float(origin["longitude"]),
    ]])

    radians = np.radians(valid_coordinates)

    model = NearestNeighbors(
        n_neighbors=min(len(valid_df), n_neighbors + 1),
        algorithm="ball_tree",
        metric="haversine",
    )

    model.fit(radians)

    distances, indices = model.kneighbors(
        origin_coordinates
    )

    results = []

    for distance, index in zip(distances[0], indices[0]):

        candidate = valid_df.iloc[index].copy()

        if candidate["nama_wisata"] == selected_name:
            continue

        candidate["jarak_km"] = float(
            distance * EARTH_RADIUS_KM
        )

        results.append(candidate)

    if not results:
        return pd.DataFrame()

    return (
        pd.DataFrame(results)
        .sort_values("jarak_km")
        .head(n_neighbors)
        .reset_index(drop=True)
    )


def render_recommendations_page():

    st.title("✨ Rekomendasi Wisata")

    st.write(
        "Temukan destinasi lain yang berdekatan secara "
        "geografis dengan destinasi pilihanmu."
    )

    df = load_tourism_data()

    if df.empty:
        st.error("Dataset belum berhasil dimuat.")
        return

    names = sorted(
        df["nama_wisata"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    selected_name = st.selectbox(
        "Pilih destinasi awal",
        names,
        index=None,
        placeholder="Cari dan pilih destinasi...",
        key="recommendation_origin",
    )

    number = st.slider(
        "Jumlah rekomendasi",
        min_value=1,
        max_value=10,
        value=5,
        key="recommendation_count",
    )

    if not selected_name:
        st.info(
            "Pilih satu destinasi terlebih dahulu "
            "untuk mendapatkan rekomendasi."
        )
        return

    origin_rows = df[
        df["nama_wisata"] == selected_name
    ]

    if origin_rows.empty:
        st.warning("Destinasi awal tidak ditemukan.")
        return

    origin = origin_rows.iloc[0]

    st.subheader("Destinasi Pilihan")

    with st.container(border=True):

        st.markdown(
            f"### {html.escape(str(origin['nama_wisata']))}"
        )

        st.write(
            f"📍 {origin.get('kota_kabupaten', '-')}, "
            f"{origin.get('provinsi', '-')}"
        )

        st.caption(
            f"Koordinat: {origin['latitude']}, "
            f"{origin['longitude']}"
        )

    recommendations = calculate_nearest_destinations(
        df,
        selected_name,
        number,
    )

    st.subheader("Destinasi Terdekat")

    if recommendations.empty:
        st.warning(
            "Belum ditemukan destinasi lain "
            "dengan koordinat valid."
        )
        return

    st.caption(
        "Urutan rekomendasi berdasarkan jarak geografis "
        "terpendek menggunakan metrik Haversine."
    )

    for index, row in recommendations.iterrows():

        with st.container(border=True):

            left, right = st.columns([4, 1])

            with left:

                st.markdown(
                    f"**{index + 1}. "
                    f"{html.escape(str(row['nama_wisata']))}**"
                )

                st.write(
                    f"{row.get('kategori', '-')} · "
                    f"{row.get('kota_kabupaten', '-')}, "
                    f"{row.get('provinsi', '-')}"
                )

            with right:

                st.metric(
                    "Jarak",
                    f"{row['jarak_km']:.2f} km",
                )

            maps_url = (
                "https://www.google.com/maps/search/?api=1&query="
                f"{row['latitude']},{row['longitude']}"
            )

            st.link_button(
                "Lihat di Google Maps",
                maps_url,
            )

    st.info(
        "Jarak dihitung berdasarkan koordinat geografis "
        "garis lurus menggunakan Haversine, bukan jarak "
        "tempuh jalan."
    )