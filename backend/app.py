from flask import Flask, request, jsonify, make_response
from flask_cors import CORS
import pandas as pd
import io
import os
import joblib
from sqlalchemy import create_engine, Column, Integer, Float, String, Boolean, DateTime, func, case
from sqlalchemy.orm import sessionmaker, declarative_base
from datetime import datetime, timedelta
import uuid

# Auth utils
import jwt
from werkzeug.security import generate_password_hash, check_password_hash

# ===========================
# Paths & model (load once)
# ===========================
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.pkl")

model = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        print("✅ Loaded model.pkl")
    except Exception as e:
        print(f"⚠️ Failed to load model.pkl: {e}")
else:
    print("ℹ️ model.pkl not found; using heuristic fallback.")

# Features your model expects
FEATURE_COLS = [
    "V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
    "V11","V12","V13","V14","V15","V16","V17","V18","V19",
    "V20","V21","V22","V23","V24","V25","V26","V27","V28","Amount"
]

# ===========================
# Database (SQLite)
# ===========================
DB_URL = f"sqlite:///{os.path.join(HERE, 'creditfraud.db')}"
engine = create_engine(DB_URL, echo=False, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

class Transaction(Base):
    __tablename__ = "transactions"
    id = Column(Integer, primary_key=True, autoincrement=True)
    upload_id = Column(String(64), index=True)
    time = Column(Float, nullable=True)
    amount = Column(Float, nullable=True)
    is_fraud = Column(Boolean, nullable=True)
    score = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class Upload(Base):
    __tablename__ = "uploads"
    id = Column(String(64), primary_key=True)
    filename = Column(String(255))
    rows = Column(Integer)
    mean_score = Column(Float)
    result = Column(String(32))
    confidence = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, autoincrement=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

# ===========================
# Flask app + CORS
# ===========================
app = Flask(__name__)

JWT_SECRET = os.environ.get("JWT_SECRET", "dev-secret-change-me")
JWT_ALG = "HS256"
JWT_EXP_HOURS = 12

CORS(app, resources={r"/api/*": {"origins": "*"}}, supports_credentials=False)

# -------- OPTIONS preflight fix --------
@app.before_request
def handle_preflight():
    if request.method == "OPTIONS" and request.path.startswith("/api/"):
        resp = make_response("", 200)
        origin = request.headers.get("Origin", "*")
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        req_hdrs = request.headers.get("Access-Control-Request-Headers", "Authorization, Content-Type")
        resp.headers["Access-Control-Allow-Headers"] = req_hdrs
        resp.headers["Access-Control-Max-Age"] = "86400"
        return resp

@app.after_request
def add_cors_headers(response):
    try:
        if request.path.startswith("/api/"):
            origin = request.headers.get("Origin", "*")
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
    except:
        pass
    return response

# ===========================
# Auth helpers
# ===========================
def issue_token(email: str) -> str:
    payload = {
        "sub": email,
        "iat": datetime.utcnow(),
        "exp": datetime.utcnow() + timedelta(hours=JWT_EXP_HOURS),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALG)

def parse_json():
    data = request.get_json(silent=True)
    if not data:
        return None, jsonify(error="JSON body required"), 400
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    if not email or not password:
        return None, jsonify(error="Email and password are required"), 400
    return (email, password), None, None

# ===========================
# AUTH ENDPOINTS
# supports BOTH:
#   /api/login and /api/auth/login
#   /api/register and /api/auth/register
# ===========================
def _register_user():
    parsed, err_resp, code = parse_json()
    if err_resp: return err_resp, code
    email, password = parsed

    session = SessionLocal()
    try:
        u = session.query(User).filter_by(email=email).one_or_none()
        if u:
            if not check_password_hash(u.password_hash, password):
                return jsonify(error="Incorrect password"), 401
            token = issue_token(email)
            return jsonify(message="Already registered, logged in", token=token)
        u = User(email=email, password_hash=generate_password_hash(password))
        session.add(u)
        session.commit()
        return jsonify(message="Registered", token=issue_token(email))
    finally:
        session.close()

def _login_user():
    parsed, err_resp, code = parse_json()
    if err_resp: return err_resp, code
    email, password = parsed

    session = SessionLocal()
    try:
        u = session.query(User).filter_by(email=email).one_or_none()
        if not u:
            return jsonify(error="User not found"), 404
        if not check_password_hash(u.password_hash, password):
            return jsonify(error="Incorrect password"), 401
        return jsonify(message="Logged in", token=issue_token(email))
    finally:
        session.close()

@app.route("/api/register", methods=["POST"])
def root_register(): return _register_user()

@app.route("/api/auth/register", methods=["POST"])
def alt_register(): return _register_user()

@app.route("/api/login", methods=["POST"])
def root_login(): return _login_user()

@app.route("/api/auth/login", methods=["POST"])
def alt_login(): return _login_user()

# ===========================
# Health
# ===========================
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(status="ok")

# ===========================
# Metrics
# ===========================
@app.route("/api/metrics", methods=["GET"])
def metrics():
    session = SessionLocal()
    try:
        total = session.query(func.count(Transaction.id)).scalar() or 0
        fraud = session.query(func.count(Transaction.id)).filter(Transaction.is_fraud == True).scalar() or 0
        genuine = total - fraud

        rows = (
            session.query(
                func.strftime("%Y-%m-%d", Transaction.created_at).label("day"),
                func.sum(case((Transaction.is_fraud == True, 1), else_=0)).label("fraud"),
                func.sum(case((Transaction.is_fraud == False, 1), else_=0)).label("genuine"),
                func.count(Transaction.id).label("total"),
            )
            .group_by("day")
            .order_by("day")
            .all()
        )

        timeseries = [
            {"day": r.day, "fraud": int(r.fraud or 0), "genuine": int(r.genuine or 0), "total": int(r.total or 0)}
            for r in rows
        ]

        return jsonify(
            {
                "total_transactions": int(total),
                "fraud_cases": int(fraud),
                "genuine_cases": int(genuine),
                "timeseries": timeseries,
            }
        )
    finally:
        session.close()

# ===========================
# Predict
# ===========================
@app.route("/api/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify(error="No file part named 'file'"), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify(error="Empty filename"), 400

    try:
        df = pd.read_csv(io.BytesIO(file.read()))
    except Exception as e:
        return jsonify(error=f"Failed to read CSV: {e}"), 400

    df.columns = [str(c).strip() for c in df.columns]

    for col in set(FEATURE_COLS).intersection(df.columns):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if model:
        missing = sorted(set(FEATURE_COLS) - set(df.columns))
        if missing:
            return jsonify(error=f"CSV is missing model columns: {missing}"), 400

        X = df[FEATURE_COLS].fillna(0.0)
        df["score"] = model.predict_proba(X)[:, 1]
    else:
        if "Amount" in df.columns:
            df["score"] = (
                pd.to_numeric(df["Amount"], errors="coerce")
                .fillna(0.0).clip(lower=0) / 1000.0
            ).clip(0, 0.99)
        else:
            df["score"] = 0.15

    if "Class" in df.columns:
        df["Class"] = pd.to_numeric(df["Class"], errors="coerce").fillna(0).astype(int)
        df["is_fraud"] = df["Class"] == 1
    else:
        df["is_fraud"] = df["score"] >= 0.5

    session = SessionLocal()
    upload_id = uuid.uuid4().hex
    try:
        items = []
        has_time = "Time" in df.columns
        has_amount = "Amount" in df.columns

        for _, r in df.iterrows():
            items.append(
                Transaction(
                    upload_id=upload_id,
                    time=float(r["Time"]) if has_time and pd.notnull(r["Time"]) else None,
                    amount=float(r["Amount"]) if has_amount and pd.notnull(r["Amount"]) else None,
                    is_fraud=bool(r["is_fraud"]),
                    score=float(r["score"]),
                )
            )

        if items:
            session.add_all(items)

        rows_cnt = len(df)
        mean_score = float(df["score"].mean()) if rows_cnt else 0.0
        fraud_rate = float(df["is_fraud"].mean()) if rows_cnt else 0.0
        result = "Fraudulent" if fraud_rate >= 0.5 else "Legitimate"
        confidence = mean_score

        session.add(
            Upload(
                id=upload_id,
                filename=file.filename,
                rows=rows_cnt,
                mean_score=mean_score,
                result=result,
                confidence=confidence,
            )
        )

        session.commit()
        return jsonify(
            result=result,
            confidence=round(confidence, 4),
            upload_id=upload_id
        )
    except Exception as e:
        session.rollback()
        return jsonify(error=str(e)), 500
    finally:
        session.close()

# ===========================
# Run
# ===========================
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
