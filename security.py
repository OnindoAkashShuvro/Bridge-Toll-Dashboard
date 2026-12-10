"""Access control and input limits for the dashboard.

Password gate
-------------
The gate is active when a password is stored in the app's secrets (Streamlit Cloud: app menu > Settings >
Secrets; locally: .streamlit/secrets.toml, which is git-ignored):

    APP_PASSWORD = "choose-a-long-passphrase"

Without that secret the dashboard stays open, so a missing secret never locks the owner out.
The password is compared in constant time, failed attempts are counted per browser session and the
form is locked for a while after repeated failures, and the password is never stored in the session.
"""
import hashlib
import hmac
import time

import streamlit as st

MAX_TRIES = 5            # failed attempts before a lock-out
LOCK_SECONDS = 300       # length of the lock-out
SESSION_HOURS = 12       # a signed-in session must sign in again after this

MAX_UPLOAD_MB = 25       # also set as server.maxUploadSize in .streamlit/config.toml
MAX_ROWS = 200_000       # rows accepted from any uploaded table


def _secret():
    try:
        return st.secrets.get("APP_PASSWORD")
    except Exception:    # no secrets file at all
        return None


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


def require_password():
    """Stop the script unless the visitor has entered the password (only when one is configured)."""
    pw = _secret()
    if not pw:
        return
    ss = st.session_state
    if ss.get("_auth_ok") and time.time() - ss.get("_auth_t", 0) < SESSION_HOURS * 3600:
        return
    ss["_auth_ok"] = False
    st.title("Bridge Toll Timing")
    st.write("This dashboard is restricted. Enter the access password.")
    locked_for = ss.get("_auth_lock", 0) - time.time()
    if locked_for > 0:
        st.error(f"Too many failed attempts. Try again in {int(locked_for // 60) + 1} min.")
        st.stop()
    with st.form("login", clear_on_submit=True):
        entered = st.text_input("Password", type="password")
        ok = st.form_submit_button("Sign in")
    if ok:
        if hmac.compare_digest(_digest(entered), _digest(str(pw))):
            ss.update(_auth_ok=True, _auth_t=time.time(), _auth_fail=0)
            st.rerun()
        ss["_auth_fail"] = ss.get("_auth_fail", 0) + 1
        time.sleep(1.0)                     # slows repeated guessing
        if ss["_auth_fail"] >= MAX_TRIES:
            ss.update(_auth_lock=time.time() + LOCK_SECONDS, _auth_fail=0)
            st.error("Too many failed attempts. The form is locked for 5 minutes.")
        else:
            st.error("Incorrect password.")
    st.stop()


def sign_out_button(container):
    if _secret() and st.session_state.get("_auth_ok"):
        if container.button("Sign out"):
            st.session_state["_auth_ok"] = False
            st.rerun()


def check_upload(upl):
    """Reject oversized uploads before they are parsed."""
    if upl is None:
        return None
    if upl.size > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"file larger than {MAX_UPLOAD_MB} MB")
    return upl


def cap_rows(df):
    if len(df) > MAX_ROWS:
        raise ValueError(f"more than {MAX_ROWS:,} rows")
    return df
