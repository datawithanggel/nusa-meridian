
import os
import streamlit as st

from dotenv import load_dotenv
from supabase import create_client, Client


# =====================================================
# 1. MEMUAT KONFIGURASI
# =====================================================

load_dotenv()


def get_supabase_config():

    supabase_url = os.getenv("SUPABASE_URL", "").strip()
    supabase_key = os.getenv("SUPABASE_KEY", "").strip()

    # Fallback untuk Streamlit Cloud
    if not supabase_url:
        try:
            supabase_url = st.secrets.get("SUPABASE_URL", "")
        except Exception:
            pass

    if not supabase_key:
        try:
            supabase_key = st.secrets.get("SUPABASE_KEY", "")
        except Exception:
            pass

    supabase_url = supabase_url.strip()
    supabase_key = supabase_key.strip()

    if not supabase_url or not supabase_key:
        raise ValueError(
            "Konfigurasi Supabase belum ditemukan. "
            "Periksa file .env atau Streamlit Secrets."
        )

    return supabase_url, supabase_key


# =====================================================
# 2. CLIENT SUPABASE PER SESI PENGGUNA
# =====================================================

def get_supabase_client() -> Client:

    if "supabase_session_client" not in st.session_state:

        supabase_url, supabase_key = get_supabase_config()

        st.session_state["supabase_session_client"] = create_client(
            supabase_url,
            supabase_key
        )

    return st.session_state["supabase_session_client"]
