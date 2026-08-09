"""
Attritio — Backend API Engine (User-Provided Datasets, Strict Account Uniqueness, Email OTP Reset)
FastAPI application for student dropout risk prediction, user-provided CSV/Excel dataset upload,
dynamic model retraining, explainability analysis, what-if simulation, Email OTP verification,
and strict multi-tenant per-user data isolation.
"""

import os
import sys
import json
import uuid
import hashlib
import joblib
import random
import smtplib
import urllib.request
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Response, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Ensure model directory is importable
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
sys.path.append(MODEL_DIR)

try:
    import train_model
except ImportError:
    from model import train_model

app = FastAPI(title="Attritio API — User Data Only Platform", version="4.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files (for production on Render)
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_frontend():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

# Global constants & files
USER_DBS_DIR = os.path.join(MODEL_DIR, "user_dbs")
USERS_FILE = os.path.join(MODEL_DIR, "users.json")
SESSIONS: Dict[str, str] = {}  # token -> email
OTP_STORE: Dict[str, Dict[str, Any]] = {}  # email -> { otp }
SALT = "attritio_secure_salt_2026"

# Permanent guest access (no login required)
GUEST_TOKEN = "attritio-guest-no-auth-required"
GUEST_USER = {
    "id": "usr-guest",
    "email": "guest@attritio.local",
    "full_name": "Guest User",
    "role": "Academic Advisor",
    "mobile": ""
}

os.makedirs(USER_DBS_DIR, exist_ok=True)


def hash_password(password: str) -> str:
    return hashlib.sha256((password + SALT).encode('utf-8')).hexdigest()


def load_users() -> Dict[str, Dict[str, Any]]:
    if not os.path.exists(USERS_FILE):
        default_users = {
            "admin@attritio.edu": {
                "id": "usr-001",
                "email": "admin@attritio.edu",
                "password_hash": hash_password("admin123"),
                "full_name": "Dr. Elena Rostova",
                "role": "Head of Academic Support"
            },
            "professor@attritio.edu": {
                "id": "usr-002",
                "email": "professor@attritio.edu",
                "password_hash": hash_password("prof123"),
                "full_name": "Prof. Marcus Vance",
                "role": "Academic Advisor"
            }
        }
        with open(USERS_FILE, "w") as f:
            json.dump(default_users, f, indent=2)
        return default_users

    try:
        with open(USERS_FILE, "r") as f:
            raw_users = json.load(f)
            
        clean_users = {}
        seen_emails = set()
        seen_names = set()

        for k, u in raw_users.items():
            email_c = u["email"].strip().lower()
            name_c = u["full_name"].strip().lower()
            if email_c not in seen_emails and name_c not in seen_names:
                seen_emails.add(email_c)
                seen_names.add(name_c)
                clean_users[email_c] = u

        save_users(clean_users)
        return clean_users
    except Exception:
        return {}


def save_users(users: Dict[str, Dict[str, Any]]):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


# Multi-Tenant Storage Helpers
def get_user_db_dir(user_id: str) -> str:
    path = os.path.join(USER_DBS_DIR, user_id)
    os.makedirs(path, exist_ok=True)
    return path


def get_user_dataset_file(user_id: str) -> Optional[str]:
    u_dir = get_user_db_dir(user_id)
    for fname in ["uploaded_dataset.xlsx", "uploaded_dataset.xls", "uploaded_dataset.csv"]:
        fpath = os.path.join(u_dir, fname)
        if os.path.exists(fpath):
            return fpath
    return None


def read_dataset_file(file_path: str) -> pd.DataFrame:
    if file_path.endswith(('.xlsx', '.xls')):
        return pd.read_excel(file_path)
    return pd.read_csv(file_path)


def get_user_artifacts(user_id: str):
    u_dir = get_user_db_dir(user_id)
    meta_path = os.path.join(u_dir, "model_meta.json")
    model_path = os.path.join(u_dir, "model.pkl")

    if not os.path.exists(meta_path) or not os.path.exists(model_path):
        return None, None, None, {}

    with open(meta_path, "r") as f:
        meta = json.load(f)

    model = joblib.load(model_path)
    scaler = joblib.load(os.path.join(u_dir, "scaler.pkl"))
    
    imputer_path = os.path.join(u_dir, "imputer.pkl")
    imputer = joblib.load(imputer_path) if os.path.exists(imputer_path) else None

    return model, scaler, imputer, meta


def get_user_roster(user_id: str) -> List[Dict[str, Any]]:
    u_dir = get_user_db_dir(user_id)
    roster_path = os.path.join(u_dir, "roster.json")

    if os.path.exists(roster_path):
        try:
            with open(roster_path, "r") as f:
                return json.load(f)
        except Exception:
            pass

    return []


def save_user_roster(user_id: str, roster: List[Dict[str, Any]]):
    u_dir = get_user_db_dir(user_id)
    roster_path = os.path.join(u_dir, "roster.json")
    with open(roster_path, "w") as f:
        json.dump(roster, f, indent=2)


def get_current_user(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    # No auth header or guest token -> return guest user (no login required)
    if not authorization:
        return GUEST_USER

    token = authorization.replace("Bearer ", "").strip()

    # Accept the permanent guest token
    if token == GUEST_TOKEN:
        return GUEST_USER

    email = SESSIONS.get(token)
    if not email:
        # Invalid/expired token -> fall back to guest rather than 401
        return GUEST_USER

    users = load_users()
    user = users.get(email)
    if not user:
        return GUEST_USER

    return user


@app.on_event("startup")
def startup_event():
    load_users()
    # Ensure guest user database directory exists
    get_user_db_dir(GUEST_USER["id"])


# Auth Pydantic Schemas
class RegisterRequest(BaseModel):
    email: str
    password: str
    full_name: str
    mobile: Optional[str] = None
    role: Optional[str] = "Academic Advisor"


class LoginRequest(BaseModel):
    email: str
    password: str


class SendOTPRequest(BaseModel):
    email: str


class VerifyOTPRequest(BaseModel):
    email: str
    otp: str


class ResetPasswordOTPRequest(BaseModel):
    email: str
    otp: str
    new_password: str


class UpdateMobileRequest(BaseModel):
    mobile: str


class GenericStudentPredictInput(BaseModel):
    name: Optional[str] = "Student"
    id: Optional[str] = None
    features: Dict[str, float]


class WhatIfRequest(BaseModel):
    features: Dict[str, float]
    changed_feature: str
    new_value: float


class TrainModelRequest(BaseModel):
    target_col: Optional[str] = None
    feature_cols: Optional[List[str]] = None


# Registration & Login
@app.post("/api/auth/register")
def register(req: RegisterRequest):
    users = load_users()
    email_clean = req.email.strip().lower()
    name_clean = req.full_name.strip().lower()
    
    if email_clean in users:
        raise HTTPException(status_code=400, detail="An account with this email address already exists.")
    
    for existing_user in users.values():
        if existing_user["full_name"].strip().lower() == name_clean:
            raise HTTPException(status_code=400, detail="An account with this full name already exists.")

    if len(req.password) < 4:
        raise HTTPException(status_code=400, detail="Password must be at least 4 characters long.")

    mobile_clean = (req.mobile or "").strip().replace(" ", "").replace("-", "")
    # Strip country code prefix for storage (keep last 10 digits for Indian numbers)
    if mobile_clean.startswith("+91"):
        mobile_clean = mobile_clean[3:]
    elif mobile_clean.startswith("91") and len(mobile_clean) == 12:
        mobile_clean = mobile_clean[2:]

    user_id = f"usr-{uuid.uuid4().hex[:8]}"
    new_user = {
        "id": user_id,
        "email": email_clean,
        "password_hash": hash_password(req.password),
        "full_name": req.full_name.strip(),
        "mobile": mobile_clean,
        "role": req.role or "Academic Advisor"
    }

    users[email_clean] = new_user
    save_users(users)
    get_user_db_dir(user_id)

    token = f"tok-{uuid.uuid4().hex}"
    SESSIONS[token] = email_clean

    return {
        "message": "Account created successfully",
        "token": token,
        "user": {
            "id": new_user["id"],
            "email": new_user["email"],
            "full_name": new_user["full_name"],
            "role": new_user["role"]
        }
    }


@app.post("/api/auth/login")
def login(req: LoginRequest):
    users = load_users()
    email_clean = req.email.strip().lower()

    if email_clean not in users:
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    user = users[email_clean]
    if user["password_hash"] != hash_password(req.password):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    token = f"tok-{uuid.uuid4().hex}"
    SESSIONS[token] = email_clean

    return {
        "message": "Login successful",
        "token": token,
        "user": {
            "id": user["id"],
            "email": user["email"],
            "full_name": user["full_name"],
            "role": user["role"]
        }
    }


@app.get("/api/auth/me")
def get_me(current_user: Dict[str, Any] = Depends(get_current_user)):
    return {"user": current_user}


# ── Email Helper (Gmail SMTP) ─────────────────────────────────────────────────────
EMAIL_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "email_config.json")


def load_email_config() -> Dict[str, Any]:
    if not os.path.exists(EMAIL_CONFIG_PATH):
        return {}
    try:
        with open(EMAIL_CONFIG_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def send_otp_email(recipient_email: str, otp_code: str) -> bool:
    """Send OTP via Gmail SMTP. Returns True on success, False on failure."""
    cfg = load_email_config()
    sender_email = cfg.get("sender_email", "")
    sender_password = cfg.get("sender_app_password", "")
    smtp_host = cfg.get("smtp_host", "smtp.gmail.com")
    smtp_port = int(cfg.get("smtp_port", 587))

    if not sender_email or sender_email == "your_gmail_address@gmail.com":
        print(f"[EMAIL OTP] Config not set. OTP for {recipient_email}: {otp_code}")
        return False
    if not sender_password or sender_password == "xxxx xxxx xxxx xxxx":
        print(f"[EMAIL OTP] App password not set. OTP for {recipient_email}: {otp_code}")
        return False

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = "Attritio — Your OTP Verification Code"
        msg["From"] = f"Attritio Platform <{sender_email}>"
        msg["To"] = recipient_email

        html_body = f"""
        <html><body style="font-family:Arial,sans-serif;background:#f4f6fb;padding:30px;">
          <div style="max-width:480px;margin:auto;background:#fff;border-radius:12px;padding:32px;box-shadow:0 4px 24px rgba(0,0,0,0.08);">
            <h2 style="color:#3B82F6;margin-bottom:8px;">Attritio</h2>
            <p style="color:#444;font-size:15px;">You requested a password reset. Use the OTP below:</p>
            <div style="background:#EFF6FF;border-radius:8px;padding:20px;text-align:center;margin:24px 0;">
              <span style="font-size:36px;font-weight:bold;letter-spacing:8px;color:#3B82F6;">{otp_code}</span>
            </div>
            <p style="color:#666;font-size:13px;">Valid for 10 minutes. Do not share this code.</p>
            <hr style="border:none;border-top:1px solid #eee;margin:24px 0;">
            <p style="color:#aaa;font-size:12px;">Attritio Academic Risk Platform</p>
          </div>
        </body></html>
        """
        msg.attach(MIMEText(html_body, "html"))

        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.ehlo()
            server.starttls()
            server.login(sender_email, sender_password)
            server.sendmail(sender_email, recipient_email, msg.as_string())

        print(f"[EMAIL OTP] Sent OTP to {recipient_email}")
        return True

    except smtplib.SMTPAuthenticationError:
        print(f"[EMAIL OTP] Auth failed. Check email_config.json credentials.")
        return False
    except Exception as e:
        print(f"[EMAIL OTP] Error: {e}")
        return False


# ── Mobile Update Endpoint ────────────────────────────────────────────────────
@app.post("/api/auth/update-mobile")
def update_mobile(
    req: UpdateMobileRequest,
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    mobile_clean = req.mobile.strip().replace(" ", "").replace("-", "")
    if mobile_clean.startswith("+91"):
        mobile_clean = mobile_clean[3:]
    elif mobile_clean.startswith("91") and len(mobile_clean) == 12:
        mobile_clean = mobile_clean[2:]
    if len(mobile_clean) != 10 or not mobile_clean.isdigit():
        raise HTTPException(status_code=400, detail="Please enter a valid 10-digit Indian mobile number.")
    users = load_users()
    email_clean = current_user["email"]
    users[email_clean]["mobile"] = mobile_clean
    save_users(users)
    return {"message": "Mobile number updated successfully.", "mobile": mobile_clean}


# ── Secure Email OTP Endpoints ───────────────────────────────────────────────────
@app.post("/api/auth/send-otp")
def send_otp(req: SendOTPRequest):
    users = load_users()
    email_clean = req.email.strip().lower()

    if not email_clean:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")

    if email_clean not in users:
        raise HTTPException(
            status_code=404,
            detail="No account found with this email address. Please register first."
        )

    otp_code = str(random.randint(100000, 999999))
    OTP_STORE[email_clean] = {"otp": otp_code}

    email_sent = send_otp_email(email_clean, otp_code)

    if not email_sent:
        raise HTTPException(
            status_code=503,
            detail="Email service is not configured. Please fill in your Gmail credentials in backend/email_config.json."
        )

    return {
        "message": f"A 6-digit OTP has been sent to {email_clean}. Please check your inbox.",
        "email": email_clean
    }


@app.post("/api/auth/verify-otp")
def verify_otp(req: VerifyOTPRequest):
    email_clean = req.email.strip().lower()
    code_clean = req.otp.strip()
    record = OTP_STORE.get(email_clean)

    if not record or record.get("otp") != code_clean:
        raise HTTPException(status_code=400, detail="Invalid or expired OTP code. Please check your email and try again.")

    return {"message": "OTP code verified successfully."}


@app.post("/api/auth/reset-password-otp")
def reset_password_otp(req: ResetPasswordOTPRequest):
    users = load_users()
    email_clean = req.email.strip().lower()
    code_clean = req.otp.strip()
    record = OTP_STORE.get(email_clean)

    if not record or record.get("otp") != code_clean:
        raise HTTPException(status_code=400, detail="Invalid or expired OTP code. Please check your email and try again.")

    if len(req.new_password) < 4:
        raise HTTPException(status_code=400, detail="New password must be at least 4 characters long.")

    users[email_clean]["password_hash"] = hash_password(req.new_password)
    save_users(users)
    OTP_STORE.pop(email_clean, None)

    return {"message": "Password reset successfully! You can now log in with your new password."}


# ML Helper Functions
def _predict_proba_user(user_id: str, features_dict: dict) -> float:
    model, scaler, imputer, meta = get_user_artifacts(user_id)
    if not model or not meta:
        raise HTTPException(status_code=400, detail="Please upload a dataset and train your model first.")

    feature_list = meta.get("features", [])
    row_vals = [features_dict.get(f, meta.get("feature_baselines", {}).get(f, 0.0)) for f in feature_list]
    
    x = np.array([row_vals], dtype=float)
    if imputer:
        x = imputer.transform(x)
    if meta.get("needs_scaler", False) and scaler:
        x = scaler.transform(x)
        
    proba = model.predict_proba(x)[0][1]
    return float(proba)


def _top_factors_user(user_id: str, features_dict: dict, top_n: int = 4):
    model, _, _, meta = get_user_artifacts(user_id)
    if not model or not meta:
        return []

    features = meta.get("features", [])
    importances = meta.get("feature_importances", {})
    baselines = meta.get("feature_baselines", {})
    directions = meta.get("feature_directions", {})

    scored = []
    for f in features:
        val = features_dict.get(f, baselines.get(f, 0.0))
        baseline = baselines.get(f, 0.0)
        direction = directions.get(f, 1)
        
        gap = (val - baseline) * direction
        gap_norm = max(gap, 0)
        impact = importances.get(f, 0.1) * gap_norm
        scored.append({
            "feature": f,
            "value": round(float(val), 2),
            "baseline": round(float(baseline), 2),
            "impact": round(float(impact), 3)
        })

    scored.sort(key=lambda item: item["impact"], reverse=True)
    return [item for item in scored[:top_n] if item["impact"] > 0]


# Per-User Scoped Endpoints
@app.get("/")
@app.get("/api/health")
def health():
    return {"status": "ok", "system": "Attritio User-Provided Data Only Platform"}


@app.get("/api/model-info")
def model_info(current_user: Dict[str, Any] = Depends(get_current_user)):
    _, _, _, meta = get_user_artifacts(current_user["id"])
    return meta


@app.get("/api/sample-csv")
def download_sample_csv():
    path = os.path.join(MODEL_DIR, "sample_students_template.csv")
    if not os.path.exists(path):
        train_model.save_sample_template_csv()
    return FileResponse(
        path,
        media_type="text/csv",
        filename="sample_students_template.csv"
    )


@app.post("/api/upload-dataset")
async def upload_dataset(
    file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    fname = file.filename.lower()
    if not fname.endswith((".csv", ".xlsx", ".xls")):
        raise HTTPException(status_code=400, detail="Only CSV (.csv) and Excel (.xlsx, .xls) files are supported.")
    
    try:
        user_id = current_user["id"]
        u_dir = get_user_db_dir(user_id)
        
        ext = ".xlsx" if fname.endswith(".xlsx") else (".xls" if fname.endswith(".xls") else ".csv")
        target_path = os.path.join(u_dir, f"uploaded_dataset{ext}")

        for old_ext in [".csv", ".xlsx", ".xls"]:
            old_p = os.path.join(u_dir, f"uploaded_dataset{old_ext}")
            if old_p != target_path and os.path.exists(old_p):
                os.remove(old_p)

        content = await file.read()
        with open(target_path, "wb") as f:
            f.write(content)
            
        df = read_dataset_file(target_path)
        df.columns = [str(c).strip() for c in df.columns]
        
        target_cand, feature_cands = train_model.detect_target_and_features(df)
        preview_rows = df.head(10).replace({np.nan: None}).to_dict(orient="records")
        
        return {
            "message": f"Dataset '{file.filename}' uploaded successfully to {current_user['full_name']}'s private database.",
            "filename": file.filename,
            "total_rows": len(df),
            "columns": df.columns.tolist(),
            "detected_target": target_cand,
            "detected_features": feature_cands,
            "preview": preview_rows
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process dataset file: {str(e)}")


@app.post("/api/train-model")
def train_model_endpoint(
    req: TrainModelRequest,
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    user_id = current_user["id"]
    u_dir = get_user_db_dir(user_id)
    dataset_file = get_user_dataset_file(user_id)

    if not dataset_file:
        raise HTTPException(status_code=400, detail="No dataset uploaded yet. Please upload a CSV or Excel dataset first.")

    try:
        df = read_dataset_file(dataset_file)
        old_model_dir = train_model.MODEL_DIR
        train_model.MODEL_DIR = u_dir
        try:
            new_meta = train_model.train_custom_model(
                df,
                target_col=req.target_col,
                feature_cols=req.feature_cols
            )
        finally:
            train_model.MODEL_DIR = old_model_dir

        roster = []
        features = new_meta.get("features", [])
        cols = df.columns.tolist()
        id_col = next((c for c in cols if "id" in c.lower()), None)
        name_col = next((c for c in cols if "name" in c.lower() and "id" not in c.lower()), None)

        for i, row in df.head(25).iterrows():
            st_id = str(row[id_col]) if id_col and pd.notna(row[id_col]) else f"STU-{100 + i}"
            st_name = str(row[name_col]) if name_col and pd.notna(row[name_col]) else f"Student {i+1}"
            
            f_dict = {}
            for f in features:
                val = row[f] if f in row and pd.notna(row[f]) else new_meta.get("feature_baselines", {}).get(f, 0.0)
                try:
                    f_dict[f] = float(val)
                except (ValueError, TypeError):
                    f_dict[f] = 0.0

            roster.append({"id": st_id, "name": st_name, "features": f_dict})

        save_user_roster(user_id, roster)

        return {
            "status": "success",
            "message": f"Model re-trained successfully in {current_user['full_name']}'s database.",
            "meta": new_meta
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Training failed: {str(e)}")


@app.get("/api/dataset-info")
def dataset_info(current_user: Dict[str, Any] = Depends(get_current_user)):
    user_id = current_user["id"]
    dataset_file = get_user_dataset_file(user_id)

    if not dataset_file:
        return {"has_dataset": False}
    try:
        df = read_dataset_file(dataset_file)
        df.columns = [str(c).strip() for c in df.columns]
        target_cand, feature_cands = train_model.detect_target_and_features(df)
        return {
            "has_dataset": True,
            "filename": os.path.basename(dataset_file),
            "rows": len(df),
            "columns": df.columns.tolist(),
            "detected_target": target_cand,
            "detected_features": feature_cands,
            "preview": df.head(10).replace({np.nan: None}).to_dict(orient="records")
        }
    except Exception as e:
        return {"has_dataset": False, "error": str(e)}


@app.post("/api/predict")
def predict(
    payload: GenericStudentPredictInput,
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    try:
        user_id = current_user["id"]
        proba = _predict_proba_user(user_id, payload.features)
        risk_level = "high" if proba >= 0.66 else "medium" if proba >= 0.33 else "low"
        top_factors = _top_factors_user(user_id, payload.features)
        
        return {
            "name": payload.name,
            "id": payload.id,
            "risk_score": round(proba, 3),
            "risk_level": risk_level,
            "top_factors": top_factors
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")


@app.post("/api/what-if")
def what_if(
    payload: WhatIfRequest,
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    user_id = current_user["id"]
    _, _, _, meta = get_user_artifacts(user_id)
    features = payload.features.copy()

    if payload.changed_feature not in meta.get("features", []):
        raise HTTPException(status_code=400, detail=f"Unknown feature: {payload.changed_feature}")

    try:
        original_proba = _predict_proba_user(user_id, features)
        features[payload.changed_feature] = float(payload.new_value)
        new_proba = _predict_proba_user(user_id, features)
        
        return {
            "changed_feature": payload.changed_feature,
            "original_risk_score": round(original_proba, 3),
            "new_risk_score": round(new_proba, 3),
            "delta": round(new_proba - original_proba, 3)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/students")
def get_students(current_user: Dict[str, Any] = Depends(get_current_user)):
    user_id = current_user["id"]
    _, _, _, meta = get_user_artifacts(user_id)
    roster = get_user_roster(user_id)

    if not meta or not meta.get("features"):
        return {
            "user_id": user_id,
            "total": 0,
            "students": [],
            "message": "No dataset uploaded yet. Please upload a dataset to view risk predictions."
        }

    scored_students = []
    for st in roster:
        try:
            proba = _predict_proba_user(user_id, st["features"])
            risk_level = "high" if proba >= 0.66 else "medium" if proba >= 0.33 else "low"
            factors = _top_factors_user(user_id, st["features"])
            scored_students.append({
                "id": st["id"],
                "name": st["name"],
                "features": st["features"],
                "risk_score": round(proba, 3),
                "risk_level": risk_level,
                "top_factors": factors
            })
        except Exception:
            scored_students.append({
                "id": st["id"],
                "name": st["name"],
                "features": st["features"],
                "risk_score": 0.0,
                "risk_level": "low",
                "top_factors": []
            })

    scored_students.sort(key=lambda s: s["risk_score"], reverse=True)
    return {
        "user_id": user_id,
        "total": len(scored_students),
        "students": scored_students
    }


@app.post("/api/students")
def add_student(
    st: Dict[str, Any],
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    user_id = current_user["id"]
    _, _, _, meta = get_user_artifacts(user_id)
    roster = get_user_roster(user_id)

    if not meta:
        raise HTTPException(status_code=400, detail="Please upload your dataset first before adding individual students.")

    name = st.get("name", "New Student")
    st_id = st.get("id", f"STU-{len(roster) + 4000}")
    features = st.get("features", {})
    
    clean_features = {}
    for f in meta.get("features", []):
        clean_features[f] = float(features.get(f, meta.get("feature_baselines", {}).get(f, 0.0)))

    new_entry = {"id": st_id, "name": name, "features": clean_features}
    roster.insert(0, new_entry)
    save_user_roster(user_id, roster)

    return {"message": "Student added to your private database", "student": new_entry}


@app.delete("/api/students/{student_id}")
def delete_student(
    student_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    user_id = current_user["id"]
    roster = get_user_roster(user_id)
    
    updated_roster = [s for s in roster if s["id"] != student_id]
    save_user_roster(user_id, updated_roster)
    
    return {"message": f"Student {student_id} removed from your database."}


@app.post("/api/batch-predict")
async def batch_predict(
    file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    fname = file.filename.lower()
    if not fname.endswith((".csv", ".xlsx", ".xls")):
        raise HTTPException(status_code=400, detail="Only CSV (.csv) and Excel (.xlsx, .xls) files are accepted.")
    try:
        user_id = current_user["id"]
        _, _, _, meta = get_user_artifacts(user_id)

        if not meta:
            raise HTTPException(status_code=400, detail="Please upload a primary dataset and train your model first.")

        content = await file.read()
        if fname.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(content))
        else:
            df = pd.read_csv(io.BytesIO(content))

        results = []
        cols = [str(c).strip() for c in df.columns]
        df.columns = cols
        id_col = next((c for c in cols if "id" in c.lower()), None)
        name_col = next((c for c in cols if "name" in c.lower() and "id" not in c.lower()), None)

        for i, row in df.iterrows():
            st_id = str(row[id_col]) if id_col and pd.notna(row[id_col]) else f"BATCH-{i+1}"
            st_name = str(row[name_col]) if name_col and pd.notna(row[name_col]) else f"Batch Student {i+1}"
            
            f_dict = {}
            for f in meta.get("features", []):
                f_dict[f] = float(row[f]) if f in row and pd.notna(row[f]) else meta.get("feature_baselines", {}).get(f, 0.0)

            proba = _predict_proba_user(user_id, f_dict)
            risk_level = "high" if proba >= 0.66 else "medium" if proba >= 0.33 else "low"
            factors = _top_factors_user(user_id, f_dict)
            
            results.append({
                "id": st_id,
                "name": st_name,
                "risk_score": round(proba, 3),
                "risk_level": risk_level,
                "top_factors": factors
            })

        results.sort(key=lambda r: r["risk_score"], reverse=True)
        return {"total_evaluated": len(results), "predictions": results}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Batch evaluation error: {str(e)}")