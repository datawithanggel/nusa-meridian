
import streamlit as st

# ============================================================
# 1. IMPORT KONFIGURASI DAN AUTENTIKASI
# ============================================================

from utils.config import (
    APP_NAME,
    APP_TAGLINE,
    APP_DESCRIPTION,
)

from components.styles import load_global_styles
from components.sidebar import render_sidebar

from services.auth_service import (
    register_user,
    login_user,
    logout_user,
    get_current_user,
    get_user_profile,
    resend_signup_confirmation,
)

# ============================================================
# 2. IMPORT SELURUH HALAMAN
# ============================================================

from views.dashboard import render_dashboard
from views.destinations import render_destinations_page
from views.map_page import render_map_page
from views.cluster_analysis import render_cluster_analysis_page
from views.recommendations import render_recommendations_page
from views.statistics import render_statistics_page
from views.add_destination import render_add_destination_page
from views.about import render_about_page


# ============================================================
# 3. KONFIGURASI APLIKASI
# ============================================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🌏",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_global_styles()


# ============================================================
# 4. SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "authenticated": False,
    "user_id": None,
    "user_email": None,
    "user_name": None,
    "auth_page": "Login",
    "selected_destination_name": None,
    "destination_page_number": 1,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 5. HELPER AUTENTIKASI
# ============================================================

def set_authenticated_user(user, full_name=None):

    if user is None:
        return False

    profile = get_user_profile(user.id)
    metadata = getattr(user, "user_metadata", {}) or {}

    resolved_name = (
        full_name
        or (profile or {}).get("full_name")
        or metadata.get("full_name")
        or user.email
        or "Pengguna"
    )

    st.session_state.authenticated = True
    st.session_state.user_id = user.id
    st.session_state.user_email = user.email
    st.session_state.user_name = resolved_name

    return True


def restore_session():

    if st.session_state.authenticated:
        return

    try:
        user = get_current_user()

        if user is None:
            return

        set_authenticated_user(user)

    except Exception:
        st.session_state.authenticated = False
        st.session_state.user_id = None
        st.session_state.user_email = None
        st.session_state.user_name = None


def clear_user_session():

    keys_to_clear = [
        "authenticated",
        "user_id",
        "user_email",
        "user_name",
        "main_navigation",
        "selected_destination_name",
        "destination_page_number",
        "recommendation_origin",
        "cluster_model_choice",
    ]

    for key in keys_to_clear:
        st.session_state.pop(key, None)

    st.session_state.authenticated = False
    st.session_state.user_id = None
    st.session_state.user_email = None
    st.session_state.user_name = None
    st.session_state.auth_page = "Login"


# ============================================================
# 6. LANDING PAGE
# ============================================================

def render_landing_page():

    st.markdown("")
    left, right = st.columns(
        [1.3, 1],
        vertical_alignment="center",
    )

    # --------------------------------------------------------
    # KOLOM KIRI: IDENTITAS PLATFORM
    # --------------------------------------------------------

    with left:

        st.markdown(
            f"""
            <div class="brand-title">
                🌏 {APP_NAME}
            </div>

            <div class="brand-subtitle">
                {APP_TAGLINE}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        st.write("")

        st.markdown(
            """
            <h1 style="font-size:36px;">
                Jelajahi Keindahan Nusantara.
            </h1>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <p style="
                color:#70868A;
                font-size:16px;
                line-height:1.8;
                max-width:650px;
            ">
                {APP_DESCRIPTION}
                Temukan destinasi wisata, pahami persebaran
                geografis, dan jelajahi kekayaan pariwisata
                Indonesia melalui analisis data.
            </p>
            """,
            unsafe_allow_html=True,
        )

        st.write("")

        features = [
            "Eksplorasi destinasi wisata Indonesia",
            "Pemetaan persebaran geografis",
            "Analisis empat algoritma clustering",
            "Rekomendasi destinasi menggunakan KNN",
        ]

        for feature in features:
            st.markdown(f"✓  {feature}")

    # --------------------------------------------------------
    # KOLOM KANAN: FORM AUTENTIKASI
    # --------------------------------------------------------

    with right:

        st.markdown(
            """
            <div class="section-card">
                <h3>Mulai Perjalananmu</h3>
                <p class="muted-text">
                    Masuk atau buat akun untuk mengakses
                    seluruh fitur NUSA MERIDIAN.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")

        auth_choice = st.radio(
            "Pilih akses",
            ["Login", "Register"],
            horizontal=True,
            key="auth_page",
        )

        if auth_choice == "Login":
            render_login_form()

        else:
            render_register_form()


# ============================================================
# 7. FORM REGISTER
# ============================================================

def render_register_form():

    st.subheader("Buat Akun NUSA MERIDIAN")

    with st.form("register_form"):

        full_name = st.text_input(
            "Nama lengkap",
            placeholder="Masukkan nama lengkap",
        )

        email = st.text_input(
            "Email",
            placeholder="nama@email.com",
        )

        password = st.text_input(
            "Password",
            type="password",
            placeholder="Minimal 8 karakter",
        )

        confirm_password = st.text_input(
            "Konfirmasi password",
            type="password",
            placeholder="Masukkan kembali password",
        )

        submitted = st.form_submit_button(
            "Daftar Sekarang",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        return

    # VALIDASI INPUT

    if not all([
        full_name.strip(),
        email.strip(),
        password,
        confirm_password,
    ]):
        st.warning("Semua kolom wajib diisi.")
        return

    email = email.strip().lower()

    if "@" not in email or "." not in email.split("@")[-1]:
        st.warning("Masukkan alamat email yang valid.")
        return

    if len(password) < 8:
        st.warning("Password minimal 8 karakter.")
        return

    if password != confirm_password:
        st.error("Konfirmasi password tidak cocok.")
        return

    # PROSES REGISTER

    try:

        with st.spinner("Sedang membuat akun..."):

            response = register_user(
                full_name.strip(),
                email,
                password,
            )

        if response.user is None:
            st.error("Pendaftaran belum berhasil.")
            return

        if response.session is None:

            st.success(
                "Pendaftaran berhasil! Silakan periksa email "
                "untuk melakukan verifikasi akun."
            )

            st.info(
                "Setelah email diverifikasi, kembali ke "
                "halaman Login untuk masuk ke aplikasi."
            )

            st.session_state.auth_page = "Login"

        else:

            set_authenticated_user(
                response.user,
                full_name.strip(),
            )

            st.success("Akun berhasil dibuat.")

            st.rerun()

    except Exception as error:

        st.error("Pendaftaran gagal.")
        st.caption(f"Detail teknis: {error}")


# ============================================================
# 8. FORM LOGIN
# ============================================================

def render_login_form():

    st.subheader("Login NUSA MERIDIAN")

    # Email dibuat di luar form agar dapat digunakan
    # kembali oleh tombol kirim ulang verifikasi.

    email = st.text_input(
        "Email",
        placeholder="Masukkan email",
        key="login_email",
    )

    with st.form("login_form"):

        password = st.text_input(
            "Password",
            type="password",
            placeholder="Masukkan password",
        )

        submitted = st.form_submit_button(
            "Masuk",
            type="primary",
            use_container_width=True,
        )

    if submitted:

        if not email.strip() or not password:

            st.warning("Email dan password wajib diisi.")

        else:

            try:

                with st.spinner("Memeriksa akun..."):

                    response = login_user(
                        email.strip(),
                        password,
                    )

                if response.user is None:

                    st.error("Pengguna tidak ditemukan.")

                else:

                    set_authenticated_user(response.user)

                    st.session_state.pop(
                        "main_navigation",
                        None,
                    )

                    st.rerun()

            except Exception as error:

                error_message = str(error).lower()

                if (
                    "email not confirmed" in error_message
                    or "email_not_confirmed" in error_message
                ):

                    st.error(
                        "Email belum diverifikasi. "
                        "Silakan gunakan tombol kirim ulang "
                        "verifikasi di bawah."
                    )

                else:

                    st.error(
                        "Login gagal. Periksa kembali email "
                        "dan password yang kamu masukkan."
                    )

                    st.caption(f"Detail teknis: {error}")

    # --------------------------------------------------------
    # KIRIM ULANG EMAIL VERIFIKASI
    # --------------------------------------------------------

    st.write("")

    if st.button(
        "Kirim Ulang Email Verifikasi",
        use_container_width=True,
        key="resend_verification_button",
    ):

        if not email.strip():

            st.warning(
                "Masukkan email pada kolom Login terlebih dahulu."
            )

        elif (
            "@" not in email
            or "." not in email.split("@")[-1]
        ):

            st.warning("Masukkan alamat email yang valid.")

        else:

            try:

                with st.spinner(
                    "Mengirim ulang email verifikasi..."
                ):

                    resend_signup_confirmation(
                        email.strip()
                    )

                st.success(
                    "Permintaan pengiriman ulang berhasil diproses. "
                    "Silakan periksa email masuk dan folder spam."
                )

            except Exception as error:

                st.error(
                    "Gagal mengirim email verifikasi."
                )

                st.caption(f"Detail teknis: {error}")


# ============================================================
# 9. SIDEBAR DAN HALAMAN SETELAH LOGIN
# ============================================================

def render_authenticated_app():

    user_name = (
        st.session_state.user_name or "Pengguna"
    )

    user_email = (
        st.session_state.user_email or ""
    )

    selected_page, logout_clicked = render_sidebar(
        user_name,
        user_email,
    )

    # --------------------------------------------------------
    # LOGOUT
    # --------------------------------------------------------

    if logout_clicked:

        try:

            logout_user()
            clear_user_session()

            st.rerun()

        except Exception as error:

            st.error("Gagal keluar dari aplikasi.")
            st.caption(f"Detail teknis: {error}")

        return

    # --------------------------------------------------------
    # ROUTING HALAMAN
    # --------------------------------------------------------

    page_routes = {
        "Beranda": render_dashboard,
        "Peta Wisata": render_map_page,
        "Jelajahi Destinasi": render_destinations_page,
        "Analisis Cluster": render_cluster_analysis_page,
        "Rekomendasi Wisata": render_recommendations_page,
        "Statistik Wisata": render_statistics_page,
        "Tambah Destinasi": render_add_destination_page,
        "Tentang Proyek": render_about_page,
    }

    page_function = page_routes.get(selected_page)

    if page_function is None:

        st.warning(
            f"Halaman '{selected_page}' belum tersedia."
        )

        return

    # --------------------------------------------------------
    # RENDER HALAMAN YANG DIPILIH
    # --------------------------------------------------------

    try:

        page_function(user_name) if selected_page == "Beranda" else page_function()

    except FileNotFoundError as error:

        st.error(
            "File dataset atau hasil analisis belum ditemukan."
        )

        st.caption(f"Detail teknis: {error}")

    except Exception as error:

        st.error(
            f"Terjadi kesalahan saat membuka halaman "
            f"{selected_page}."
        )

        st.caption(f"Detail teknis: {error}")


# ============================================================
# 10. ROUTING UTAMA APLIKASI
# ============================================================

def main():

    restore_session()

    if st.session_state.authenticated:

        render_authenticated_app()

    else:

        render_landing_page()


# ============================================================
# 11. JALANKAN APLIKASI
# ============================================================

if __name__ == "__main__":
    main()
