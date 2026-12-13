import os
import io
import re
import ssl
import time
import uuid
import hmac
import hashlib
import secrets
import smtplib
import threading
from collections import Counter
from datetime import datetime, timedelta
from email.message import EmailMessage
from html import escape as html_escape

import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()   # read .env first, so every module imported below can use its settings

from fastapi import (
    FastAPI, UploadFile, File, Form, HTTPException, Request, Depends, BackgroundTasks,
)
from fastapi.responses import Response, RedirectResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from PIL import Image, ImageOps
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from ultralytics import YOLO
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer

from backend.severity import severity_score
from backend.database import (
    SessionLocal, Damage, User, PasswordReset, SignupCode, Complaint, make_complaint_no,
)
from backend.auth import hash_password, verify_password
from backend.agent import run_agent
from backend.priority import (
    get_hospitals, nearest_hospital, HOSPITAL_RADIUS_M, haversine_m, CENTER_LAT, CENTER_LON,
)

DEFAULT_SESSION_SECRET = "roadguard-demo-secret-change-me"
SESSION_SECRET = os.getenv("SESSION_SECRET", DEFAULT_SESSION_SECRET)
HTTPS_ONLY = os.getenv("HTTPS_ONLY", "false").strip().lower() == "true"

# Optional: an email address for the admin account, so the admin can also use the "email me a code" option
ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "").strip().lower()
ADMIN_EMAIL_PLACEHOLDERS = {"your_admin_email@gmail.com", "admin@example.com", "you@example.com"}

# Email settings (Gmail App Password). If empty, emails are not sent: codes are printed in the server terminal.
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "").strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "").replace(" ", "")

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
CODE_MINUTES = 10        # how long a code works
RESEND_SECONDS = 60      # wait before another code can be sent
MAX_ATTEMPTS = 5         # wrong tries allowed per code
MIN_PASSWORD = 8         # shortest password that is accepted

MAX_UPLOAD_MB = 15                                  # biggest photo that is accepted
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
LOGIN_FAIL_LIMIT = 8                                # wrong login tries allowed ...
LOGIN_FAIL_WINDOW = 600                             # ... within this many seconds

# Limits against uploading the same pothole again and again
UPLOAD_GAP_SECONDS = 30         # a user must wait this long between two uploads (0 = no limit, handy for testing)
DUPLICATE_RADIUS_M = 20         # same user + pending complaint within this many metres = "already raised"

# Photos must be inside the area the app serves (centre = the hospital search centre in priority.py)
SERVICE_RADIUS_M = float(os.getenv("SERVICE_RADIUS_KM", "50")) * 1000

app = FastAPI(title="RoadGuard AI")
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    same_site="lax",
    https_only=HTTPS_ONLY,
)

WEIGHTS = "ml/best.pt" if os.path.exists("ml/best.pt") else "yolov8n.pt"
model = YOLO(WEIGHTS)
_model_lock = threading.Lock()   # one photo is analysed at a time (one model must not be shared by several threads)
os.makedirs("data/uploads", exist_ok=True)

if WEIGHTS == "yolov8n.pt":
    print("WARNING: ml/best.pt was not found, so the generic yolov8n.pt model is loaded. "
          "It does not know what a pothole is, so its results are not reliable.")

DEFAULT_CITY = "Madurai, Tamil Nadu, India"   # added to area names typed in the chatbot


# ---------- default admin account ----------
def seed_admin():
    """
    Creates the admin account on the first run.
    The password comes from ADMIN_PASSWORD in .env. If it is empty, a random one is made and printed once.
    """
    db = SessionLocal()
    try:
        admin = db.query(User).filter(User.username == "admin").first()
        if not admin:
            pw = os.getenv("ADMIN_PASSWORD", "").strip()
            generated = not pw
            if generated:
                pw = secrets.token_urlsafe(10)
            db.add(User(username="admin", password_hash=hash_password(pw), role="admin"))
            db.commit()
            if generated:
                print(f"FIRST RUN: admin account created. Username: admin  Password: {pw}  (save it now)")
            admin = db.query(User).filter(User.username == "admin").first()

        # Old databases may contain the literal placeholder shown in setup examples.
        # Never display it or send password codes to it. A real ADMIN_EMAIL setting replaces it.
        if admin and (admin.email or "").strip().lower() in ADMIN_EMAIL_PLACEHOLDERS:
            admin.email = None
        if admin and EMAIL_RE.match(ADMIN_EMAIL) and ADMIN_EMAIL not in ADMIN_EMAIL_PLACEHOLDERS:
            existing = db.query(User).filter(User.email == ADMIN_EMAIL, User.id != admin.id).first()
            if not existing and (not admin.email or admin.email.strip().lower() in ADMIN_EMAIL_PLACEHOLDERS):
                admin.email = ADMIN_EMAIL
        if admin:
            db.commit()
    finally:
        db.close()


def warn_if_unsafe():
    """Prints a reminder in the terminal while the demo secret is still in use."""
    if SESSION_SECRET == DEFAULT_SESSION_SECRET:
        print("WARNING: SESSION_SECRET is not set in .env, so the built-in demo secret is used. "
              "Add a long random SESSION_SECRET before sharing this app.")


seed_admin()
warn_if_unsafe()

# Load the hospital list (a download starts in the background the first time, then it is saved in data/)
get_hospitals()


# ---------- login helpers ----------
def current_user(request: Request):
    uid = request.session.get("user_id")
    if not uid:
        raise HTTPException(status_code=401, detail="Please log in")
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.id == uid).first()
        if not user:
            raise HTTPException(status_code=401, detail="Please log in")
        return {"id": user.id, "username": user.username, "email": user.email or "", "role": user.role}
    finally:
        db.close()


def admin_only(user=Depends(current_user)):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admins only")
    return user


# ---------- photo helpers ----------
def _to_deg(value):
    d, m, s = [float(x) for x in value]
    return d + m / 60 + s / 3600


def gps_from_image(img):
    """Return (lat, lon) from photo EXIF data, or None if there is no GPS."""
    try:
        gps = img.getexif().get_ifd(0x8825)
        if not gps or 2 not in gps or 4 not in gps:
            return None
        lat = _to_deg(gps[2])
        lon = _to_deg(gps[4])
        if gps.get(1) == "S":
            lat = -lat
        if gps.get(3) == "W":
            lon = -lon
        return lat, lon
    except Exception:
        return None


def size_label(ratio):
    if ratio >= 0.05:
        return "Large"
    if ratio >= 0.01:
        return "Medium"
    return "Small"


def to_ist(dt):
    """Stored times are UTC; show Indian Standard Time."""
    return dt + timedelta(hours=5, minutes=30)


# ---------- basic routes ----------
@app.get("/")
def home():
    return RedirectResponse("/dashboard/login.html")


@app.get("/health")
def health():
    return {"status": "ok", "model": WEIGHTS}


# ---------- sending email ----------
def _deliver(msg):
    """Send one prepared email through the SMTP account from .env."""
    with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=15) as server:
        server.starttls(context=ssl.create_default_context())
        server.login(SMTP_USER, SMTP_PASSWORD)
        server.send_message(msg)


def send_email_code(to_email, code, subject, purpose):
    if not SMTP_USER or not SMTP_PASSWORD:
        # Email not set up yet: show the code in the terminal so you can still test
        print(f"[DEV MODE] {purpose} code for {to_email}: {code}")
        return
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = f"RoadGuard AI <{SMTP_USER}>"
    msg["To"] = to_email
    msg.set_content(
        f"Your RoadGuard AI {purpose} code is: {code}\n\n"
        f"It works for {CODE_MINUTES} minutes. If you did not ask for it, ignore this email."
    )
    _deliver(msg)


def send_repair_email(report_id, to_email, username, complaint_no, location, uploaded, repaired, potholes):
    """Tell a citizen that their complaint has been repaired. Runs in the background."""
    subject = f"Your complaint {complaint_no} has been repaired"
    plain = (
        f"Hello {username},\n\n"
        f"Good news! The road damage you reported has been repaired.\n\n"
        f"Complaint number: {complaint_no}\n"
        f"Location: {location}\n"
        f"Potholes in your photo: {potholes}\n"
        f"Reported on: {uploaded} (IST)\n"
        f"Repaired on: {repaired} (IST)\n\n"
        f"Thank you for helping keep our roads safe.\n"
        f"- RoadGuard AI"
    )
    page = f"""\
<div style="font-family:Segoe UI,Arial,sans-serif;max-width:520px;margin:auto;border:1px solid #D9E2EC;border-radius:12px;overflow:hidden">
  <div style="background:#102A43;color:#fff;padding:18px 22px;border-bottom:4px solid #F97316">
    <div style="font-size:20px;font-weight:700">RoadGuard AI</div>
    <div style="font-size:13px;color:#BCCCDC">Your complaint has been repaired</div>
  </div>
  <div style="padding:22px;color:#102A43;font-size:14px;line-height:1.6">
    <p>Hello <b>{html_escape(username)}</b>,</p>
    <p>Good news! The road damage you reported has been <b>repaired</b>.</p>
    <p style="margin:16px 0">
      <span style="font-family:Consolas,monospace;font-size:16px;font-weight:700;background:#FFF1E6;border:1px solid #F97316;border-radius:8px;padding:5px 12px">{html_escape(complaint_no)}</span>
    </p>
    <table style="font-size:14px;border-collapse:collapse">
      <tr><td style="padding:3px 14px 3px 0;color:#627D98">Location</td><td>{html_escape(location)}</td></tr>
      <tr><td style="padding:3px 14px 3px 0;color:#627D98">Potholes in your photo</td><td>{potholes}</td></tr>
      <tr><td style="padding:3px 14px 3px 0;color:#627D98">Reported on</td><td>{html_escape(uploaded)} (IST)</td></tr>
      <tr><td style="padding:3px 14px 3px 0;color:#627D98">Repaired on</td><td>{html_escape(repaired)} (IST)</td></tr>
    </table>
    <p style="margin-top:18px">Thank you for helping keep our roads safe.</p>
  </div>
</div>"""

    try:
        if not SMTP_USER or not SMTP_PASSWORD:
            print(f"[DEV MODE] Repair email for {to_email}: complaint {complaint_no} was repaired on {repaired}")
        else:
            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = f"RoadGuard AI <{SMTP_USER}>"
            msg["To"] = to_email
            msg.set_content(plain)
            msg.add_alternative(page, subtype="html")
            _deliver(msg)
            print(f"REPAIR EMAIL sent to {to_email} for {complaint_no}")
    except Exception as e:
        print("EMAIL ERROR (repair):", str(e)[:200])
        return

    # remember that this complaint has been emailed, so it can never be sent twice
    db = SessionLocal()
    try:
        comp = db.query(Complaint).filter(Complaint.report_id == report_id).first()
        if comp:
            comp.repair_emailed_at = datetime.utcnow()
            db.commit()
    finally:
        db.close()


# ---------- register (email is verified with a code) ----------
def _signup_hash(email, code):
    return hashlib.sha256(f"signup:{email}:{code}:{SESSION_SECRET}".encode()).hexdigest()


def _username_taken(db, username):
    """Names are case-sensitive: Harish and harish are two different names. Only an exact match is 'taken'."""
    return db.query(User).filter(User.username == username).first() is not None


def _check_signup_fields(db, username, email, password):
    if len(username) < 3 or len(password) < MIN_PASSWORD:
        raise HTTPException(
            status_code=400,
            detail=f"Username needs 3+ characters, password {MIN_PASSWORD}+",
        )
    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Enter a valid email address")
    if _username_taken(db, username):
        raise HTTPException(status_code=400, detail="Name already taken")
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=400, detail="Email already registered")


@app.get("/auth/check-username")
def check_username(username: str):
    """Used by the register form to tell the person, while typing, if a name is free."""
    name = username.strip()
    if len(name) < 3:
        return {"available": False, "reason": "Username needs at least 3 characters"}
    db = SessionLocal()
    try:
        if _username_taken(db, name):
            return {"available": False, "reason": "Name already taken"}
        return {"available": True, "reason": ""}
    finally:
        db.close()


@app.post("/auth/register-send-code")
def register_send_code(
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
):
    """Step 1 of registering: check the details and email a 6-digit code."""
    username = username.strip()
    email = email.strip().lower()
    code = f"{secrets.randbelow(1_000_000):06d}"

    db = SessionLocal()
    try:
        _check_signup_fields(db, username, email, password)
        now = datetime.utcnow()
        row = db.query(SignupCode).filter(SignupCode.email == email).first()
        if row and (now - row.created_at).total_seconds() < RESEND_SECONDS:
            raise HTTPException(status_code=429, detail="Please wait a minute before asking for a new code")
        if not row:
            row = SignupCode(email=email)
            db.add(row)
        row.code_hash = _signup_hash(email, code)
        row.expires_at = now + timedelta(minutes=CODE_MINUTES)
        row.attempts = 0
        row.created_at = now
        db.commit()
    finally:
        db.close()

    try:
        send_email_code(email, code, "Verify your RoadGuard AI email", "verification")
    except Exception as e:
        print("EMAIL ERROR:", str(e)[:200])
        raise HTTPException(status_code=502, detail="Could not send the email. Please check the address and try again")
    return {"ok": True}


@app.post("/auth/register")
def register(
    request: Request,
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    code: str = Form(...),
):
    """Step 2 of registering: the account is created only if the emailed code is right."""
    username = username.strip()
    email = email.strip().lower()
    bad = HTTPException(status_code=400, detail="Wrong or expired code. Please ask for a new one")

    db = SessionLocal()
    try:
        _check_signup_fields(db, username, email, password)

        row = db.query(SignupCode).filter(SignupCode.email == email).first()
        if not row or row.expires_at < datetime.utcnow():
            raise bad
        if row.attempts >= MAX_ATTEMPTS:
            db.delete(row)
            db.commit()
            raise bad
        if not hmac.compare_digest(row.code_hash, _signup_hash(email, code.strip())):
            row.attempts += 1
            db.commit()
            raise bad

        db.delete(row)          # a code works only once
        user = User(username=username, email=email,
                    password_hash=hash_password(password), role="user")
        db.add(user)
        try:
            db.commit()
        except IntegrityError:
            # someone else took this name or email at the very same moment
            db.rollback()
            _check_signup_fields(db, username, email, password)    # raises the exact reason
            raise HTTPException(status_code=400, detail="Name already taken")
        db.refresh(user)
        request.session["user_id"] = user.id
        return {"username": user.username, "role": user.role}
    finally:
        db.close()


# ---------- login (with a limit on wrong tries) ----------
_login_fails = {}            # "computer|name" -> [number of wrong tries, time of the first one]


def _login_key(request, ident):
    host = request.client.host if request.client else "-"
    return f"{host}|{ident.lower()}"


def _login_locked(key):
    rec = _login_fails.get(key)
    if not rec:
        return False
    if time.time() - rec[1] > LOGIN_FAIL_WINDOW:
        _login_fails.pop(key, None)
        return False
    return rec[0] >= LOGIN_FAIL_LIMIT


def _login_failed(key):
    now = time.time()
    if len(_login_fails) > 5000:         # keep the memory small
        _login_fails.clear()
    rec = _login_fails.get(key)
    if not rec or now - rec[1] > LOGIN_FAIL_WINDOW:
        _login_fails[key] = [1, now]
    else:
        rec[0] += 1


# ---------- finding a person by username or email ----------
def _find_user(db, identifier):
    """
    Username must match EXACTLY (capital letters count).
    An email address is matched without caring about capitals, because emails are saved in lowercase.
    """
    ident = identifier.strip()
    user = db.query(User).filter(User.username == ident).first()
    if user:
        return user
    return db.query(User).filter(func.lower(User.email) == ident.lower()).first()


@app.post("/auth/login")
def login(request: Request, username: str = Form(...), password: str = Form(...)):
    identifier = username.strip()
    key = _login_key(request, identifier)
    if _login_locked(key):
        raise HTTPException(status_code=429, detail="Too many wrong tries. Please wait a few minutes and try again")

    db = SessionLocal()
    try:
        # username must match exactly; an email can be typed in any case
        user = _find_user(db, identifier)
        if not user or not verify_password(password, user.password_hash):
            _login_failed(key)
            raise HTTPException(status_code=400, detail="Wrong username or password")
        _login_fails.pop(key, None)
        request.session["user_id"] = user.id
        return {"username": user.username, "role": user.role}
    finally:
        db.close()


@app.post("/auth/logout")
def logout(request: Request):
    request.session.clear()
    return {"ok": True}


@app.get("/auth/me")
def me(user=Depends(current_user)):
    return user


# ---------- password codes (used by "Forgot password" and by "Change password" with a code) ----------
def _code_hash(user_id, code):
    return hashlib.sha256(f"{user_id}:{code}:{SESSION_SECRET}".encode()).hexdigest()


def _issue_reset_code(db, user):
    """Make a fresh 6-digit code for this user. Returns the code, or None when it is asked again too soon."""
    now = datetime.utcnow()
    row = db.query(PasswordReset).filter(PasswordReset.user_id == user.id).first()
    if row and (now - row.created_at).total_seconds() < RESEND_SECONDS:
        return None
    code = f"{secrets.randbelow(1_000_000):06d}"
    if not row:
        row = PasswordReset(user_id=user.id)
        db.add(row)
    row.code_hash = _code_hash(user.id, code)
    row.expires_at = now + timedelta(minutes=CODE_MINUTES)
    row.attempts = 0
    row.created_at = now
    db.commit()
    return code


def _verify_reset_code(db, user, code):
    """Raises an error unless the code is right. A right code is used up (the caller saves with commit)."""
    bad = HTTPException(status_code=400, detail="Wrong or expired code. Please ask for a new one")
    row = db.query(PasswordReset).filter(PasswordReset.user_id == user.id).first()
    if not row or row.expires_at < datetime.utcnow():
        raise bad
    if row.attempts >= MAX_ATTEMPTS:
        db.delete(row)
        db.commit()
        raise bad
    if not hmac.compare_digest(row.code_hash, _code_hash(user.id, code.strip())):
        row.attempts += 1
        db.commit()
        raise bad
    db.delete(row)          # a code works only once


# ---------- forgot password (code sent by email) ----------
@app.post("/auth/forgot")
def forgot_password(identifier: str = Form(...)):
    """
    Sends a reset code to the email registered on the account.
    The answer is always the same, so nobody can use this page to find out which usernames or emails exist.
    """
    db = SessionLocal()
    try:
        user = _find_user(db, identifier)
        code, email = None, None
        if user and user.email:
            code = _issue_reset_code(db, user)       # None when a code was sent less than a minute ago
            email = user.email
    finally:
        db.close()

    if code:
        try:
            send_email_code(email, code, "RoadGuard AI password reset code", "password reset")
        except Exception as e:
            print("EMAIL ERROR:", str(e)[:200])
    return {"ok": True}


@app.post("/auth/reset-password")
def reset_password(
    identifier: str = Form(...),
    code: str = Form(...),
    new_password: str = Form(...),
):
    if len(new_password) < MIN_PASSWORD:
        raise HTTPException(status_code=400, detail=f"Password needs {MIN_PASSWORD}+ characters")

    db = SessionLocal()
    try:
        user = _find_user(db, identifier)
        if not user:
            raise HTTPException(status_code=400, detail="Wrong or expired code. Please ask for a new one")
        _verify_reset_code(db, user, code)
        user.password_hash = hash_password(new_password)
        db.commit()
        return {"ok": True}
    finally:
        db.close()


# ---------- change password (for a person who is logged in) ----------
PW_FAIL_LIMIT = 5            # wrong "current password" tries allowed ...
PW_FAIL_WINDOW = 600         # ... within this many seconds
_pw_fails = {}               # user id -> [number of wrong tries, time of the first one]


def _pw_locked(user_id):
    rec = _pw_fails.get(user_id)
    if not rec:
        return False
    if time.time() - rec[1] > PW_FAIL_WINDOW:
        _pw_fails.pop(user_id, None)
        return False
    return rec[0] >= PW_FAIL_LIMIT


def _pw_failed(user_id):
    now = time.time()
    rec = _pw_fails.get(user_id)
    if not rec or now - rec[1] > PW_FAIL_WINDOW:
        _pw_fails[user_id] = [1, now]
    else:
        rec[0] += 1


@app.post("/auth/change-password")
def change_password(
    current_password: str = Form(...),
    new_password: str = Form(...),
    user=Depends(current_user),
):
    """Change the password by typing the current one."""
    if len(new_password) < MIN_PASSWORD:
        raise HTTPException(status_code=400, detail=f"New password needs {MIN_PASSWORD}+ characters")
    if _pw_locked(user["id"]):
        raise HTTPException(
            status_code=429,
            detail="Too many wrong tries. Please wait a few minutes, or use the email code option",
        )
    db = SessionLocal()
    try:
        row = db.query(User).filter(User.id == user["id"]).first()
        if not row or not verify_password(current_password, row.password_hash):
            _pw_failed(user["id"])
            raise HTTPException(status_code=400, detail="Current password is wrong")
        if current_password == new_password:
            raise HTTPException(status_code=400, detail="New password must be different from the current one")
        row.password_hash = hash_password(new_password)
        db.commit()
        _pw_fails.pop(user["id"], None)
        return {"ok": True}
    finally:
        db.close()


@app.post("/auth/change-password-send-code")
def change_password_send_code(user=Depends(current_user)):
    """Email a 6-digit code to the address saved on this account."""
    db = SessionLocal()
    try:
        row = db.query(User).filter(User.id == user["id"]).first()
        if not row or not row.email:
            raise HTTPException(
                status_code=400,
                detail="No email is saved on this account, so a code cannot be sent. Use your current password instead",
            )
        code = _issue_reset_code(db, row)
        if code is None:
            raise HTTPException(status_code=429, detail="Please wait a minute before asking for a new code")
        email = row.email
    finally:
        db.close()

    try:
        send_email_code(email, code, "RoadGuard AI password change code", "password change")
    except Exception as e:
        print("EMAIL ERROR:", str(e)[:200])
        raise HTTPException(status_code=502, detail="Could not send the email. Please try again later")
    return {"ok": True, "email": email}


@app.post("/auth/change-password-with-code")
def change_password_with_code(
    code: str = Form(...),
    new_password: str = Form(...),
    user=Depends(current_user),
):
    """Change the password using the code that was emailed."""
    if len(new_password) < MIN_PASSWORD:
        raise HTTPException(status_code=400, detail=f"New password needs {MIN_PASSWORD}+ characters")
    db = SessionLocal()
    try:
        row = db.query(User).filter(User.id == user["id"]).first()
        if not row:
            raise HTTPException(status_code=401, detail="Please log in")
        _verify_reset_code(db, row, code)
        row.password_hash = hash_password(new_password)
        db.commit()
        return {"ok": True}
    finally:
        db.close()


# ---------- find coordinates for an area name (used by the chatbot) ----------
@app.get("/geocode")
def geocode(area: str, user=Depends(current_user)):
    query = area.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Type an area name")
    if "madurai" not in query.lower():
        query += ", " + DEFAULT_CITY
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": query, "format": "jsonv2", "limit": 1},
            headers={"User-Agent": "RoadGuardAI-college-project/1.0"},
            timeout=8,
        )
        data = r.json()
    except Exception:
        return {"found": False, "error": "Could not reach the map service"}
    if not data:
        return {"found": False}
    top = data[0]
    return {
        "found": True,
        "lat": float(top["lat"]),
        "lon": float(top["lon"]),
        "name": ", ".join(top.get("display_name", "").split(",")[:3]),
    }


# ---------- upload limits (against the same pothole being reported again and again) ----------
_last_upload = {}      # user id -> time of that user's last upload attempt


def check_upload_gap(user_id):
    """
    Stops one user from sending uploads again and again without a break.
    EVERY attempt counts, also photos without a pothole, so nobody can keep the AI model busy.
    """
    if UPLOAD_GAP_SECONDS <= 0:
        return
    now = time.time()
    wait = UPLOAD_GAP_SECONDS - (now - _last_upload.get(user_id, 0))
    if wait > 0:
        mins, secs = divmod(int(wait) + 1, 60)
        text = f"{mins} min {secs} sec" if mins else f"{secs} sec"
        raise HTTPException(
            status_code=429,
            detail=f"Please wait {text} before uploading another photo.",
        )
    if len(_last_upload) > 5000:         # keep the memory small
        _last_upload.clear()
    _last_upload[user_id] = now


def check_not_duplicate(db, user_id, lat, lon):
    """The same user cannot raise the same pothole again while their earlier complaint is still pending."""
    rows = (
        db.query(Damage)
        .filter(Damage.user_id == user_id, Damage.status != "Repaired")
        .all()
    )
    for r in rows:
        if r.lat is None or r.lon is None:
            continue
        if haversine_m(lat, lon, r.lat, r.lon) <= DUPLICATE_RADIUS_M:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"This complaint has already been raised by you (complaint {r.complaint_no or 'earlier report'}, "
                    "still pending). You do not need to report the same pothole again."
                ),
            )


# ---------- upload (any logged-in user) ----------
@app.post("/detect")
def detect(
    file: UploadFile = File(...),
    lat: float | None = Form(None),
    lon: float | None = Form(None),
    area: str = Form(""),
    use_photo_gps: bool = Form(False),
    user=Depends(current_user),
):
    # This is a normal (not async) function on purpose: FastAPI runs it in a worker thread,
    # so analysing one photo no longer freezes every other request.

    # a user must wait a little between two uploads
    check_upload_gap(user["id"])

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"The photo is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller photo.",
        )
    try:
        raw = Image.open(io.BytesIO(data))
        raw.load()
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="This file could not be read as a photo. Please upload a JPG or PNG image.",
        )

    photo_gps = gps_from_image(raw)      # read the GPS first, because turning the photo upright drops this data
    raw = ImageOps.exif_transpose(raw)   # phone photos: turn them the way the phone was held

    # A photo's own GPS is the most accurate; otherwise use typed coordinates
    if use_photo_gps and photo_gps:
        lat, lon = photo_gps
    elif lat is None or lon is None or (lat == 0 and lon == 0):
        if not photo_gps:
            raise HTTPException(
                status_code=400,
                detail="No location found. Upload a geotagged photo or enter lat and lon.",
            )
        lat, lon = photo_gps

    # the location must be inside the area this app serves
    if haversine_m(lat, lon, CENTER_LAT, CENTER_LON) > SERVICE_RADIUS_M:
        raise HTTPException(
            status_code=400,
            detail="This location is outside the service area. Please check the latitude and longitude.",
        )

    # the same user cannot raise the same pothole again while it is still pending
    db = SessionLocal()
    try:
        check_not_duplicate(db, user["id"], lat, lon)
    finally:
        db.close()

    img = raw.convert("RGB")
    w, h = img.size

    with _model_lock:
        result = model(img, verbose=False)[0]
    boxes = list(result.boxes)

    report_id = uuid.uuid4().hex   # one id for this uploaded photo
    if not boxes:
        # nothing found: save nothing (no photo file and no complaint number)
        return {"report_id": report_id, "complaint_no": None, "area": area.strip(), "count": 0, "detections": []}

    image_path = os.path.join("data", "uploads", f"{uuid.uuid4().hex}.jpg")
    img.save(image_path, quality=92)

    detections = []
    complaint_no = None
    db = SessionLocal()
    try:
        # A new, never-repeated complaint number for every upload that contains potholes
        now = datetime.utcnow()
        comp = Complaint(report_id=report_id, user_id=user["id"], created_at=now)
        db.add(comp)
        db.flush()                                   # the database gives the next number here
        complaint_no = make_complaint_no(comp.id, now)
        comp.complaint_no = complaint_no

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_name = result.names[int(box.cls)]
            conf = float(box.conf)
            box_area = (x2 - x1) * (y2 - y1)
            size_ratio = box_area / (w * h)
            score, level = severity_score(cls_name, box_area, w * h, conf)

            row = Damage(
                user_id=user["id"],
                report_id=report_id,
                complaint_no=complaint_no,
                area=area.strip()[:80],
                damage_class=cls_name,
                confidence=round(conf, 3),
                size_ratio=round(size_ratio, 4),
                severity_score=score,
                severity=level,
                lat=lat,
                lon=lon,
                image_path=image_path,
            )
            db.add(row)
            db.flush()  # assigns row.id

            detections.append({
                "id": row.id,
                "class": cls_name,
                "confidence": round(conf, 3),
                "size": size_label(size_ratio),
                "severity_score": score,
                "severity": level,
                "lat": lat,
                "lon": lon,
            })
        db.commit()
    except Exception:
        db.rollback()
        try:
            os.remove(image_path)            # do not leave a photo behind when saving failed
        except OSError:
            pass
        raise
    finally:
        db.close()

    return {
        "report_id": report_id,
        "complaint_no": complaint_no,
        "area": area.strip(),
        "count": len(detections),
        "detections": detections,
    }


@app.get("/my-reports")
def my_reports(user=Depends(current_user)):
    db = SessionLocal()
    try:
        rows = (
            db.query(Damage)
            .filter(Damage.user_id == user["id"])
            .order_by(Damage.detected_at.desc())
            .all()
        )
        reports = {}
        for r in rows:
            rep = reports.setdefault(r.report_id, {
                "complaint_no": r.complaint_no or "",
                "time": to_ist(r.detected_at).strftime("%d %b %Y, %I:%M %p"),
                "area": r.area or "",
                "potholes": 0,
                "max_size": 0.0,
                "lat": round(r.lat, 5),
                "lon": round(r.lon, 5),
                "status": r.status,
            })
            rep["potholes"] += 1
            rep["max_size"] = max(rep["max_size"], r.size_ratio)
        return [
            {
                "complaint_no": v["complaint_no"],
                "time": v["time"], "area": v["area"], "potholes": v["potholes"],
                "size": size_label(v["max_size"]),
                "lat": v["lat"], "lon": v["lon"], "status": v["status"],
            }
            for v in reports.values()
        ]
    finally:
        db.close()


# ---------- admin only ----------
@app.get("/damages")
def list_damages(severity: str | None = None, user=Depends(admin_only)):
    db = SessionLocal()
    try:
        q = db.query(Damage)
        if severity:
            q = q.filter(Damage.severity == severity)
        rows = q.order_by(Damage.severity_score.desc()).all()
        return [
            {
                "id": r.id,
                "report_id": r.report_id,
                "complaint_no": r.complaint_no or "",
                "class": r.damage_class,
                "confidence": r.confidence,
                "size": size_label(r.size_ratio),
                "severity_score": r.severity_score,
                "severity": r.severity,
                "lat": r.lat,
                "lon": r.lon,
                "status": r.status,
                "detected_at": r.detected_at.isoformat(),
            }
            for r in rows
        ]
    finally:
        db.close()


# ---------- grouping: many detections / complaints at the same spot = ONE location ----------
def _group_rows(rows, radius_m):
    """
    Groups detections into places. Every detection in a place is within radius_m metres of EVERY other
    one in that place (complete linkage), so a row of potholes along a road is not merged into one big place.
    Returns a list of lists.
    """
    rows = [r for r in rows if r.lat is not None and r.lon is not None]
    if not rows:
        return []
    if len(rows) == 1:
        return [rows]

    lat = np.radians(np.array([r.lat for r in rows], dtype=float))
    lon = np.radians(np.array([r.lon for r in rows], dtype=float))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2) ** 2
    dist = 2 * 6371000.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))     # distances in metres
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2

    labels = fcluster(
        linkage(squareform(dist, checks=False), method="complete"),
        t=radius_m, criterion="distance",
    )
    groups = {}
    for r, lab in zip(rows, labels):
        groups.setdefault(int(lab), []).append(r)
    return list(groups.values())


def compute_priority(radius_m: float = 15):
    """
    One entry per pending LOCATION (not per detection and not per complaint).

    priority  (High / Medium / Low): same pothole reported by several users, then size.
    emergency (True / False)       : a SEPARATE alert. True when the place is within
                                     HOSPITAL_RADIUS_M metres of a hospital (ambulance route).
    Emergency places are listed first, and each group is then ordered by the normal priority rule.
    The AI severity score is the last tiebreaker between places that are otherwise equal.
    """
    db = SessionLocal()
    try:
        rows = db.query(Damage).filter(Damage.status != "Repaired").all()
        groups = _group_rows(rows, radius_m)
        if not groups:
            return []

        hospitals = get_hospitals()
        now = datetime.utcnow()
        results = []
        for members in groups:
            reports = len({m.user_id for m in members})     # different users
            max_size = max((m.size_ratio or 0.0) for m in members)
            max_score = max((m.severity_score or 0.0) for m in members)
            days = max((now - m.detected_at).days for m in members)
            complaint_nos = sorted({m.complaint_no for m in members if m.complaint_no})
            per_photo = Counter(m.report_id for m in members)

            if reports >= 2:
                level = "High"        # same pothole reported by several users
            elif max_size >= 0.05:
                level = "Medium"      # single user, large pothole
            else:
                level = "Low"         # single user, small pothole

            lat = round(sum(m.lat for m in members) / len(members), 6)
            lon = round(sum(m.lon for m in members) / len(members), 6)

            hospital, dist = nearest_hospital(lat, lon, hospitals)
            emergency = hospital is not None and dist <= HOSPITAL_RADIUS_M

            results.append({
                "lat": lat,
                "lon": lon,
                "reports": reports,
                "complaint_nos": complaint_nos,
                "complaints": len(complaint_nos),
                "potholes": max(per_photo.values()),        # most potholes seen in one photo of this spot
                "size": size_label(max_size),
                "size_percent": round(max_size * 100, 1),
                "severity_score": round(max_score, 3),
                "days_unrepaired": days,
                "priority": level,
                "emergency": bool(emergency),
                "hospital": hospital["name"] if emergency else "",
                "hospital_distance_m": round(dist) if emergency else None,
                "ids": [m.id for m in members],
            })

        # Emergency places first, then repeated complaints (most users on top), then single reports by size,
        # and finally the AI severity score as a tiebreaker
        results.sort(
            key=lambda x: (x["emergency"], x["reports"] >= 2, x["reports"], x["size_percent"], x["severity_score"]),
            reverse=True,
        )
        for i, item in enumerate(results, start=1):
            item["rank"] = i
        return results
    finally:
        db.close()


def compute_repaired_locations(radius_m: float = 15):
    """One entry per repaired LOCATION. Several complaints at the same spot count as one location."""
    db = SessionLocal()
    try:
        rows = db.query(Damage).filter(Damage.status == "Repaired").all()
        results = []
        for members in _group_rows(rows, radius_m):
            complaint_nos = sorted({m.complaint_no for m in members if m.complaint_no})
            per_photo = Counter(m.report_id for m in members)
            max_size = max((m.size_ratio or 0.0) for m in members)
            times = [m.repaired_at for m in members if m.repaired_at]
            last = max(times) if times else None
            results.append({
                "lat": round(sum(m.lat for m in members) / len(members), 6),
                "lon": round(sum(m.lon for m in members) / len(members), 6),
                "complaint_nos": complaint_nos,
                "complaints": len(complaint_nos),
                "reporters": len({m.user_id for m in members}),
                "potholes": max(per_photo.values()),
                "size": size_label(max_size),
                "repaired_on": to_ist(last).strftime("%d %b %Y, %I:%M %p") if last else "",
                "repaired_at": last.isoformat() if last else "",
                "ids": [m.id for m in members],
            })
        results.sort(key=lambda x: x["repaired_at"], reverse=True)
        return results
    finally:
        db.close()


@app.get("/priority")
def priority(radius_m: float = 15, user=Depends(admin_only)):
    return compute_priority(radius_m)


@app.get("/repaired-locations")
def repaired_locations(radius_m: float = 15, user=Depends(admin_only)):
    return compute_repaired_locations(radius_m)


@app.get("/hospitals")
def hospitals(user=Depends(admin_only)):
    """Hospitals used for the emergency zones (empty while the first download is still running)."""
    items = get_hospitals()
    return {"radius_m": HOSPITAL_RADIUS_M, "count": len(items), "hospitals": items}


def _queue_repair_email(db, row, background_tasks):
    """
    Called right after a pothole was marked repaired.
    Emails the citizen once, when every pothole in their photo is repaired.
    Returns True when an email was queued.
    """
    siblings = db.query(Damage).filter(Damage.report_id == row.report_id).all()
    if any(s.status != "Repaired" for s in siblings):
        return False                                   # other potholes in this photo are still pending

    comp = db.query(Complaint).filter(Complaint.report_id == row.report_id).first()
    if comp is None or comp.repair_emailed_at is not None:
        return False                                   # no complaint record, or already emailed

    owner = db.query(User).filter(User.id == row.user_id).first()
    if owner is None or not owner.email:
        return False                                   # the user has no email address saved

    location = (row.area or "").strip() or f"{row.lat:.5f}, {row.lon:.5f}"
    uploaded = to_ist(min(s.detected_at for s in siblings)).strftime("%d %b %Y, %I:%M %p")
    repaired = to_ist(row.repaired_at).strftime("%d %b %Y, %I:%M %p")

    background_tasks.add_task(
        send_repair_email,
        row.report_id, owner.email, owner.username, comp.complaint_no,
        location, uploaded, repaired, len(siblings),
    )
    return True


@app.patch("/damages/{damage_id}/repair")
def mark_repaired(damage_id: int, background_tasks: BackgroundTasks, user=Depends(admin_only)):
    db = SessionLocal()
    try:
        row = db.query(Damage).filter(Damage.id == damage_id).first()
        if not row:
            raise HTTPException(status_code=404, detail="Place not found")
        emailed = False
        if row.status != "Repaired":
            row.status = "Repaired"
            row.repaired_at = datetime.utcnow()      # remember when it was marked
            db.flush()                               # so the check below sees the new status
            emailed = _queue_repair_email(db, row, background_tasks)
            db.commit()
        return {"id": damage_id, "status": "Repaired", "emailed": emailed}
    finally:
        db.close()


@app.get("/report")
def report(user=Depends(admin_only)):
    items = compute_priority()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title="RoadGuard AI Report")
    styles = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=styles["Normal"], fontSize=7, leading=9)

    story = [
        Paragraph("RoadGuard AI - Maintenance Priority Report", styles["Title"]),
        Paragraph(f"Generated: {to_ist(datetime.utcnow()):%d %b %Y %I:%M %p} IST", styles["Normal"]),
        Spacer(1, 12),
    ]

    data = [["Rank", "Priority", "Emergency", "Complaint no.", "Reports", "Size", "Size %", "Days", "Location (lat, lon)"]]
    emergency_rows = []
    for i, d in enumerate(items, start=1):
        if d["emergency"]:
            emergency_rows.append(i)
            emergency_cell = Paragraph(
                f"<b>EMERGENCY</b><br/>{html_escape(d['hospital'])}<br/>{d['hospital_distance_m']} m", small
            )
        else:
            emergency_cell = "-"
        data.append([
            d["rank"], d["priority"], emergency_cell,
            Paragraph("<br/>".join(d["complaint_nos"]) or "-", small),
            d["reports"], d["size"],
            d["size_percent"], d["days_unrepaired"], f'{d["lat"]}, {d["lon"]}',
        ])

    table = Table(data, repeatRows=1, colWidths=[26, 44, 64, 88, 36, 38, 32, 26, 92])
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
    ]
    for i in emergency_rows:                      # emergency rows get a light red background
        style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#FEE2E2")))
    table.setStyle(TableStyle(style))
    story.append(table)

    doc.build(story)
    return Response(
        buf.getvalue(),
        media_type="application/pdf",
        headers={"Content-Disposition": "inline; filename=roadguard_report.pdf"},
    )


# ---------- all uploaded reports: who, when, where (admin only) ----------
@app.get("/reports")
def all_reports(user=Depends(admin_only)):
    db = SessionLocal()
    try:
        names = {u.id: u.username for u in db.query(User).all()}
        rows = db.query(Damage).order_by(Damage.detected_at.desc()).all()

        reports = {}
        for r in rows:
            rep = reports.setdefault(r.report_id, {
                "report_id": r.report_id,
                "complaint_no": r.complaint_no or "",
                "username": names.get(r.user_id, "unknown"),
                "time": to_ist(r.detected_at).strftime("%d %b %Y, %I:%M %p"),
                "area": r.area or "",
                "lat": round(r.lat, 5),
                "lon": round(r.lon, 5),
                "potholes": 0,
                "max_size": 0.0,
                "all_repaired": True,
                "repaired_times": [],
            })
            rep["potholes"] += 1
            rep["max_size"] = max(rep["max_size"], r.size_ratio)
            if r.status != "Repaired":
                rep["all_repaired"] = False
            if r.repaired_at:
                rep["repaired_times"].append(r.repaired_at)

        result = []
        for v in reports.values():
            repaired_time, repaired_at = "", ""
            if v["all_repaired"] and v["repaired_times"]:
                # the report counts as repaired when its last pothole was marked
                last = max(v["repaired_times"])
                repaired_time = to_ist(last).strftime("%d %b %Y, %I:%M %p")
                repaired_at = last.isoformat()
            result.append({
                "report_id": v["report_id"],
                "complaint_no": v["complaint_no"],
                "username": v["username"],
                "time": v["time"],
                "area": v["area"],
                "lat": v["lat"],
                "lon": v["lon"],
                "potholes": v["potholes"],
                "size": size_label(v["max_size"]),
                "status": "Repaired" if v["all_repaired"] else "Pending",
                "repaired_time": repaired_time,     # shown to the admin (IST)
                "repaired_at": repaired_at,         # used for sorting
            })
        return result
    finally:
        db.close()


@app.get("/report-photo/{report_id}")
def report_photo(report_id: str, user=Depends(admin_only)):
    db = SessionLocal()
    try:
        row = db.query(Damage).filter(Damage.report_id == report_id).first()
        if not row or not row.image_path or not os.path.exists(row.image_path):
            raise HTTPException(status_code=404, detail="Photo not found")
        return FileResponse(row.image_path)
    finally:
        db.close()


# ---------- AI agent (admin only) ----------
@app.post("/agent/ask")
def agent_ask(question: str = Form(...), user=Depends(admin_only)):
    try:
        return {"answer": run_agent(question, compute_priority)}
    except Exception as e:
        return {"answer": f"The assistant had a problem: {e}"}


# Keep this as the LAST line of the file
app.mount("/dashboard", StaticFiles(directory="frontend", html=True), name="dashboard")
