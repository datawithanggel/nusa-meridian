
import uuid
from pathlib import Path

import streamlit as st

from services.supabase_client import get_supabase_client


# =====================================================
# KONFIGURASI
# =====================================================

INDONESIA_LAT_MIN = -11.5
INDONESIA_LAT_MAX = 6.5
INDONESIA_LON_MIN = 95.0
INDONESIA_LON_MAX = 141.0

BUCKET_NAME = "destination-photos"

ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]


# =====================================================
# UPLOAD FOTO DESTINASI
# =====================================================

def upload_destination_photo(uploaded_file, user_id):

    if uploaded_file is None:
        return None

    extension = Path(uploaded_file.name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(
            "Format foto harus JPG, JPEG, PNG, atau WEBP."
        )

    object_path = f"{user_id}/{uuid.uuid4().hex}{extension}"

    content_type = uploaded_file.type or "image/jpeg"

    supabase = get_supabase_client()

    supabase.storage.from_(BUCKET_NAME).upload(
        path=object_path,
        file=uploaded_file.getvalue(),
        file_options={
            "content-type": content_type,
            "upsert": "false"
        }
    )

    return object_path


# =====================================================
# HALAMAN TAMBAH DESTINASI
# =====================================================

def render_add_destination_page():

    st.title("➕ Tambah Destinasi")

    st.write(
        "Bagikan informasi destinasi wisata untuk memperkaya "
        "eksplorasi NUSA MERIDIAN."
    )

    user_id = st.session_state.get("user_id")

    if not user_id:
        st.error(
            "Identitas pengguna tidak ditemukan. "
            "Silakan login kembali."
        )
        return

    st.info(
        "Destinasi yang kamu tambahkan akan disimpan sebagai "
        "kontribusi pengguna dan tidak mengubah dataset penelitian."
    )

    # =================================================
    # FORM INPUT
    # =================================================

    with st.form("add_destination_form"):

        name = st.text_input(
            "Nama destinasi *",
            placeholder="Contoh: Pantai Indrayanti"
        )

        col1, col2 = st.columns(2)

        with col1:

            category = st.text_input(
                "Kategori wisata *",
                placeholder="Contoh: Pantai"
            )

            province = st.text_input(
                "Provinsi *",
                placeholder="Contoh: DI Yogyakarta"
            )

            city_regency = st.text_input(
                "Kabupaten/Kota *",
                placeholder="Contoh: Gunungkidul"
            )

        with col2:

            latitude = st.number_input(
                "Latitude *",
                min_value=INDONESIA_LAT_MIN,
                max_value=INDONESIA_LAT_MAX,
                value=-7.8,
                step=0.000001,
                format="%.6f"
            )

            longitude = st.number_input(
                "Longitude *",
                min_value=INDONESIA_LON_MIN,
                max_value=INDONESIA_LON_MAX,
                value=110.3,
                step=0.000001,
                format="%.6f"
            )

        address = st.text_area(
            "Alamat lengkap *",
            placeholder="Masukkan alamat atau petunjuk lokasi."
        )

        description = st.text_area(
            "Deskripsi destinasi",
            placeholder="Ceritakan daya tarik destinasi tersebut.",
            height=130
        )

        photo = st.file_uploader(
            "Foto destinasi (opsional)",
            type=["jpg", "jpeg", "png", "webp"]
        )

        submitted = st.form_submit_button(
            "Kirim Destinasi",
            type="primary",
            use_container_width=True
        )

    if not submitted:
        return

    # =================================================
    # VALIDASI INPUT
    # =================================================

    required_values = [
        name.strip(),
        category.strip(),
        province.strip(),
        city_regency.strip(),
        address.strip()
    ]

    if not all(required_values):
        st.warning(
            "Lengkapi seluruh kolom wajib yang bertanda *."
        )
        return

    if not (
        INDONESIA_LAT_MIN <= latitude <= INDONESIA_LAT_MAX
        and INDONESIA_LON_MIN <= longitude <= INDONESIA_LON_MAX
    ):
        st.error("Koordinat berada di luar rentang Indonesia.")
        return

    # =================================================
    # SIMPAN KONTRIBUSI
    # =================================================

    image_path = None

    try:

        with st.spinner("Menyimpan kontribusi destinasi..."):

            supabase = get_supabase_client()

            # Upload foto jika pengguna menyertakannya
            if photo is not None:

                image_path = upload_destination_photo(
                    photo,
                    user_id
                )

            payload = {
                "user_id": user_id,
                "name": name.strip(),
                "category": category.strip(),
                "province": province.strip(),
                "city_regency": city_regency.strip(),
                "address": address.strip(),
                "latitude": float(latitude),
                "longitude": float(longitude),
                "description": description.strip(),
                "image_url": image_path
            }

            response = (
                supabase
                .table("user_destinations")
                .insert(payload)
                .execute()
            )

        if response.data:

            st.success(
                "Destinasi berhasil ditambahkan. "
                "Terima kasih sudah berkontribusi!"
            )

        else:

            st.warning(
                "Permintaan telah dikirim, tetapi data belum "
                "dapat dikonfirmasi dari respons database."
            )

    except Exception as error:

        st.error(
            "Gagal menyimpan destinasi. "
            "Periksa koneksi Supabase dan kebijakan akses database."
        )

        st.caption(f"Detail teknis: {error}")
