"""Cozy Check-In Flask API: ML scoring, Gemini feedback, accounts and private data."""
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from flask import Flask, request, jsonify, g
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import jwt
from dotenv import load_dotenv
from google import genai

from inference import model_fn, input_fn, predict_fn, output_fn

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv(
    "DATABASE_URL", f"sqlite:///{(BASE_DIR / 'cozy_checkin.db').as_posix()}"
)
# Render-style PostgreSQL URLs may use postgres://; SQLAlchemy expects postgresql://.
database_url = app.config["SQLALCHEMY_DATABASE_URI"]

if database_url.startswith("postgres://"):
    database_url = database_url.replace(
        "postgres://", "postgresql+psycopg://", 1
    )
elif database_url.startswith("postgresql://"):
    database_url = database_url.replace(
        "postgresql://", "postgresql+psycopg://", 1
    )

app.config["SQLALCHEMY_DATABASE_URI"] = database_url
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "")
db = SQLAlchemy(app)
CORS(app, resources={r"/*": {"origins": os.getenv("CORS_ORIGINS", "*").split(",")}})

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(254), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    checkins = db.relationship("Checkin", backref="user", cascade="all, delete-orphan")
    profile = db.relationship("UserProfile", backref="user", uselist=False, cascade="all, delete-orphan")

class Checkin(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False, index=True)
    date = db.Column(db.String(10), nullable=False)
    sleep = db.Column(db.Float, nullable=False)
    study = db.Column(db.Float, nullable=False)
    screen = db.Column(db.Float, nullable=False)
    meals = db.Column(db.Float, nullable=False)
    activity = db.Column(db.Float, nullable=False)
    mood = db.Column(db.Float, nullable=False)
    score = db.Column(db.Float, nullable=False)
    factors = db.Column(db.JSON, nullable=False, default=list)
    __table_args__ = (db.UniqueConstraint("user_id", "date", name="uq_checkin_user_date"),)

class UserProfile(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), unique=True, nullable=False)
    character = db.Column(db.JSON, nullable=False, default=dict)
    settings = db.Column(db.JSON, nullable=False, default=dict)

with app.app_context():
    db.create_all()

model_bundle = model_fn(str(BASE_DIR))
api_key = os.getenv("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=api_key) if api_key else None
GEMINI_MODEL = "gemini-3.5-flash-lite"

FEATURES = ["sleep", "study", "screen", "meals", "activity", "mood"]

def issue_token(user):
    secret = app.config["SECRET_KEY"]
    if not secret:
        raise RuntimeError("FLASK_SECRET_KEY is not configured. Add it to backend/.env.")
    now = datetime.now(timezone.utc)
    return jwt.encode({"sub": str(user.id), "iat": now, "exp": now + timedelta(days=7)}, secret, algorithm="HS256")

def require_auth(fn):
    from functools import wraps
    @wraps(fn)
    def wrapper(*args, **kwargs):
        header = request.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return jsonify({"error": "Please log in."}), 401
        try:
            payload = jwt.decode(header[7:], app.config["SECRET_KEY"], algorithms=["HS256"])
            g.user = db.session.get(User, int(payload["sub"]))
            if g.user is None:
                raise jwt.InvalidTokenError("Account not found")
        except (jwt.InvalidTokenError, ValueError, TypeError):
            return jsonify({"error": "Your login has expired. Please log in again."}), 401
        return fn(*args, **kwargs)
    return wrapper

@app.get("/")
def home():
    return jsonify({"status": "running", "message": "Cozy Check-In API is ready."})

@app.post("/auth/register")
def register():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    password = data.get("password", "")
    if len(email) > 254 or "@" not in email or "." not in email.rsplit("@", 1)[-1]:
        return jsonify({"error": "Enter a valid email address."}), 400
    if not isinstance(password, str) or len(password) < 8:
        return jsonify({"error": "Password must contain at least 8 characters."}), 400
    if User.query.filter_by(email=email).first():
        return jsonify({"error": "An account with this email already exists."}), 409
    user = User(email=email, password_hash=generate_password_hash(password))
    db.session.add(user); db.session.flush()
    db.session.add(UserProfile(user_id=user.id, character={}, settings={}))
    db.session.commit()
    return jsonify({"token": issue_token(user), "user": {"id": user.id, "email": user.email}}), 201

@app.post("/auth/login")
def login():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    password = data.get("password", "")
    user = User.query.filter_by(email=email).first()
    if not user or not check_password_hash(user.password_hash, password if isinstance(password, str) else ""):
        return jsonify({"error": "Email or password is incorrect."}), 401
    return jsonify({"token": issue_token(user), "user": {"id": user.id, "email": user.email}})

@app.get("/auth/me")
@require_auth
def me():
    return jsonify({"id": g.user.id, "email": g.user.email})

@app.route("/checkins", methods=["GET", "POST"])
@require_auth
def checkins():
    if request.method == "GET":
        rows = Checkin.query.filter_by(user_id=g.user.id).order_by(Checkin.date.asc()).all()
        return jsonify([{"date": x.date, **{k: getattr(x, k) for k in FEATURES}, "score": x.score, "factors": x.factors or []} for x in rows])
    data = request.get_json(silent=True) or {}
    date = data.get("date")
    if not isinstance(date, str) or len(date) != 10:
        return jsonify({"error": "A date in YYYY-MM-DD format is required."}), 400
    try:
        values = {k: float(data[k]) for k in FEATURES}
        prediction = predict_fn(values, model_bundle)
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    row = Checkin.query.filter_by(user_id=g.user.id, date=date).first()
    if row is None:
        row = Checkin(user_id=g.user.id, date=date)
        db.session.add(row)
    for key, value in values.items(): setattr(row, key, value)
    row.score = prediction["score"]; row.factors = prediction["factors"]
    db.session.commit()
    return jsonify(prediction)

@app.route("/profile", methods=["GET", "PUT"])
@require_auth
def profile():
    item = UserProfile.query.filter_by(user_id=g.user.id).first()
    if item is None:
        item = UserProfile(user_id=g.user.id); db.session.add(item)
    if request.method == "GET":
        return jsonify({"character": item.character or {}, "settings": item.settings or {}})
    data = request.get_json(silent=True) or {}
    if "character" in data:
        if not isinstance(data["character"], dict): return jsonify({"error": "character must be an object."}), 400
        item.character = data["character"]
    if "settings" in data:
        if not isinstance(data["settings"], dict): return jsonify({"error": "settings must be an object."}), 400
        # Never persist API keys or identity supplied by the browser in profile settings.
        safe = {k: v for k, v in data["settings"].items() if k not in {"studentId", "student_id", "GEMINI_API_KEY", "apiKey"}}
        item.settings = safe
    db.session.commit()
    return jsonify({"status": "saved"})

@app.post("/predict")
def predict():
    try:
        data = input_fn(request.get_data(as_text=True), request.content_type or "application/json")
        prediction = predict_fn(data, model_bundle)
        response, content_type = output_fn(prediction)
        return response, 200, {"Content-Type": content_type}
    except (ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed. Check the server terminal."}), 500

@app.post("/feedback")
def feedback():
    if gemini_client is None:
        return jsonify({"error": "Gemini API key is not configured."}), 503
    data = request.get_json(silent=True)
    if not isinstance(data, dict): return jsonify({"error": "Please send valid JSON."}), 400
    checkin = {}
    for field in FEATURES + ["score"]:
        if field in data:
            value = data[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return jsonify({"error": f"{field} must be a number."}), 400
            checkin[field] = value
    missing = [f for f in FEATURES if f not in checkin]
    if missing: return jsonify({"error": "Missing fields: " + ", ".join(missing)}), 400
    prompt = f"""You are the friendly wellbeing companion in Cozy Check-In. Review these daily check-in measurements: {checkin}. Write under 100 words with one positive observation, one practical suggestion for tomorrow, and an encouraging closing. Use simple language. Do not diagnose medical or mental health conditions, assume identity, shame, or alarm the student."""
    try:
        response = gemini_client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        if not response.text: raise ValueError("Gemini returned an empty response.")
        return jsonify({"feedback": response.text.strip(), "source": "Gemini AI"})
    except Exception:
        app.logger.exception("Gemini feedback failed")
        return jsonify({"error": "Gemini could not generate feedback. Check the server terminal."}), 502

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
