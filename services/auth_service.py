
import os
import streamlit as st

from services.supabase_client import get_supabase_client


# =====================================================
# KONFIGURASI REDIRECT EMAIL
# =====================================================

def get_auth_redirect_url():

    redirect_url = os.getenv("APP_REDIRECT_URL", "")

    if not redirect_url:
        try:
            redirect_url = st.secrets.get("APP_REDIRECT_URL", "")
        except Exception:
            redirect_url = ""

    if not redirect_url:
        redirect_url = "http://localhost:8501"

    return redirect_url.strip().rstrip("/")


# =====================================================
# REGISTER USER
# =====================================================

def register_user(full_name, email, password):

    full_name = full_name.strip()
    email = email.strip().lower()

    if not full_name:
        raise ValueError("Nama lengkap wajib diisi.")

    if not email:
        raise ValueError("Email wajib diisi.")

    if len(password) < 8:
        raise ValueError("Password minimal 8 karakter.")

    supabase = get_supabase_client()

    response = supabase.auth.sign_up({
        "email": email,
        "password": password,
        "options": {
            "data": {
                "full_name": full_name
            },
            "email_redirect_to": get_auth_redirect_url()
        }
    })

    return response


# =====================================================
# LOGIN USER
# =====================================================

def login_user(email, password):

    email = email.strip().lower()

    if not email or not password:
        raise ValueError("Email dan password wajib diisi.")

    supabase = get_supabase_client()

    response = supabase.auth.sign_in_with_password({
        "email": email,
        "password": password
    })

    return response


# =====================================================
# LOGOUT USER
# =====================================================

def logout_user():

    supabase = get_supabase_client()

    response = supabase.auth.sign_out()

    return response


# =====================================================
# MENDAPATKAN USER YANG SEDANG LOGIN
# =====================================================

def get_current_user():

    try:
        supabase = get_supabase_client()

        session = supabase.auth.get_session()

        if session is None:
            return None

        return session.user

    except Exception:
        return None


# =====================================================
# MENDAPATKAN PROFIL USER
# =====================================================

def get_user_profile(user_id):

    if not user_id:
        return None

    supabase = get_supabase_client()

    response = (
        supabase
        .table("profiles")
        .select("*")
        .eq("id", user_id)
        .limit(1)
        .execute()
    )

    if response.data:
        return response.data[0]

    return None


# =====================================================
# KIRIM ULANG EMAIL VERIFIKASI
# =====================================================

def resend_signup_confirmation(email):

    email = email.strip().lower()

    if not email:
        raise ValueError("Email wajib diisi.")

    supabase = get_supabase_client()

    response = supabase.auth.resend({
        "type": "signup",
        "email": email,
        "options": {
            "email_redirect_to": get_auth_redirect_url()
        }
    })

    return response
