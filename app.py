import csv
import io
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from pathlib import Path

import joblib
import pandas as pd
from flask import (Flask, Response, abort, flash, redirect, render_template,
                   request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("CLAIMS_DB", ROOT / "claims.db"))
MODEL_PATH = ROOT / "claim_model.joblib"
META_PATH = ROOT / "model_metadata.json"
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-local-demo-key")
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")

model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
metadata = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
FEATURES = metadata.get("features", [])


@contextmanager
def db():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS claims (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id),
            profile_json TEXT NOT NULL,
            score REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'Pending review',
            claim_occurred INTEGER CHECK (claim_occurred IN (0,1) OR claim_occurred IS NULL),
            admin_note TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            reviewed_at TEXT
        );
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            admin_id INTEGER NOT NULL REFERENCES users(id),
            claim_id INTEGER NOT NULL REFERENCES claims(id),
            action TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """)
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(claims)").fetchall()}
        if "claim_occurred" not in columns:
            conn.execute("ALTER TABLE claims ADD COLUMN claim_occurred INTEGER")


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            flash("Log in to continue.", "info")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login"))
        if session.get("role") != "admin":
            abort(403)
        return view(*args, **kwargs)
    return wrapped


@app.context_processor
def inject_user():
    if session.get("user_id"):
        with db() as conn:
            user = conn.execute("SELECT id,name,email,role FROM users WHERE id=?", (session["user_id"],)).fetchone()
        return {"current_user": user}
    return {"current_user": None}


@app.route("/")
def index():
    if session.get("user_id"):
        return redirect(url_for("admin_dashboard" if session.get("role") == "admin" else "dashboard"))
    return render_template("index.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not name or "@" not in email or len(password) < 8:
            flash("Enter your name, a valid email, and a password of at least 8 characters.", "error")
        else:
            try:
                with db() as conn:
                    conn.execute("INSERT INTO users(name,email,password_hash,role,created_at) VALUES(?,?,?,'user',?)",
                        (name, email, generate_password_hash(password), datetime.now().isoformat(timespec="minutes")))
                flash("Account created. Log in to continue.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("That email already has an account.", "error")
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        with db() as conn:
            user = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if user and check_password_hash(user["password_hash"], request.form.get("password", "")):
            session.clear()
            session["user_id"], session["role"] = user["id"], user["role"]
            return redirect(url_for("admin_dashboard" if user["role"] == "admin" else "dashboard"))
        flash("Email or password was not recognized.", "error")
    return render_template("login.html")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("index"))


@app.route("/dashboard")
@login_required
def dashboard():
    if session.get("role") == "admin":
        return redirect(url_for("admin_dashboard"))
    with db() as conn:
        claims = conn.execute("SELECT * FROM claims WHERE user_id=? ORDER BY id DESC LIMIT 5", (session["user_id"],)).fetchall()
        total = conn.execute("SELECT COUNT(*) FROM claims WHERE user_id=?", (session["user_id"],)).fetchone()[0]
    return render_template("dashboard.html", claims=claims, total=total)


@app.route("/claims/new", methods=["GET", "POST"])
@login_required
def new_claim():
    if session.get("role") == "admin":
        abort(403)
    if model is None or not FEATURES:
        flash("The trained prediction model is not available. Run train_model.py first.", "error")
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        try:
            values = {
                "subscription_length": float(request.form["subscription_length"]),
                "vehicle_age": float(request.form["vehicle_age"]),
                "customer_age": int(request.form["customer_age"]),
                "region_code": request.form["region_code"],
                "segment": request.form["segment"],
                "model": request.form["model"],
                "fuel_type": request.form["fuel_type"],
                "ncap_rating": int(request.form["ncap_rating"]),
            }
            if not (0 <= values["subscription_length"] <= 100 and 0 <= values["vehicle_age"] <= 100
                    and 18 <= values["customer_age"] <= 110 and 0 <= values["ncap_rating"] <= 5):
                raise ValueError
            for field in ("region_code", "segment", "model", "fuel_type", "ncap_rating"):
                allowed = metadata.get(field, [])
                if str(values[field]) not in [str(item) for item in allowed]:
                    raise ValueError
        except (KeyError, ValueError):
            flash("Please check all the vehicle and policy details.", "error")
            return render_template("new_claim.html", metadata=metadata)

        score = float(model.predict_proba(pd.DataFrame([values], columns=FEATURES))[0, 1])
        with db() as conn:
            cursor = conn.execute("INSERT INTO claims(user_id,profile_json,score,created_at) VALUES(?,?,?,?)",
                (session["user_id"], json.dumps(values), score, datetime.now().isoformat(timespec="minutes")))
            claim_id = cursor.lastrowid
        return redirect(url_for("claim_detail", claim_id=claim_id))
    return render_template("new_claim.html", metadata=metadata)


@app.route("/claims")
@login_required
def my_claims():
    if session.get("role") == "admin":
        return redirect(url_for("admin_dashboard"))
    with db() as conn:
        claims = conn.execute("SELECT * FROM claims WHERE user_id=? ORDER BY id DESC", (session["user_id"],)).fetchall()
    return render_template("claims.html", claims=claims)


@app.route("/claims/<int:claim_id>")
@login_required
def claim_detail(claim_id):
    with db() as conn:
        claim = conn.execute("SELECT c.*,u.name AS owner_name,u.email AS owner_email FROM claims c JOIN users u ON u.id=c.user_id WHERE c.id=?", (claim_id,)).fetchone()
    if not claim or (session.get("role") != "admin" and claim["user_id"] != session["user_id"]):
        abort(404)
    profile = json.loads(claim["profile_json"])
    return render_template("claim_detail.html", claim=claim, profile=profile)


@app.route("/admin")
@admin_required
def admin_dashboard():
    with db() as conn:
        stats = {
            "users": conn.execute("SELECT COUNT(*) FROM users WHERE role='user'").fetchone()[0],
            "claims": conn.execute("SELECT COUNT(*) FROM claims").fetchone()[0],
            "pending": conn.execute("SELECT COUNT(*) FROM claims WHERE status='Pending review'").fetchone()[0],
            "reviewed": conn.execute("SELECT COUNT(*) FROM claims WHERE status='Reviewed'").fetchone()[0],
            "yes": conn.execute("SELECT COUNT(*) FROM claims WHERE claim_occurred=1").fetchone()[0],
            "no": conn.execute("SELECT COUNT(*) FROM claims WHERE claim_occurred=0").fetchone()[0],
            "unrecorded": conn.execute("SELECT COUNT(*) FROM claims WHERE claim_occurred IS NULL").fetchone()[0],
        }
        claims = conn.execute("SELECT c.*,u.name AS owner_name FROM claims c JOIN users u ON u.id=c.user_id ORDER BY c.id DESC LIMIT 100").fetchall()
        types = conn.execute("SELECT json_extract(profile_json,'$.fuel_type') AS fuel_type,COUNT(*) AS n FROM claims GROUP BY fuel_type ORDER BY n DESC").fetchall()
        users = conn.execute("SELECT id,name,email,created_at FROM users WHERE role='user' ORDER BY id DESC LIMIT 50").fetchall()
    return render_template("admin.html", stats=stats, claims=claims, types=types, users=users)


@app.route("/admin/claims/<int:claim_id>/review", methods=["POST"])
@admin_required
def review_claim(claim_id):
    status = request.form.get("status")
    outcome = request.form.get("claim_occurred", "unknown")
    note = request.form.get("admin_note", "").strip()[:500]
    if status not in ("Pending review", "Reviewed"):
        abort(400)
    if outcome not in ("unknown", "yes", "no"):
        abort(400)
    claim_occurred = {"unknown": None, "yes": 1, "no": 0}[outcome]
    now = datetime.now().isoformat(timespec="minutes")
    with db() as conn:
        if not conn.execute("SELECT id FROM claims WHERE id=?", (claim_id,)).fetchone():
            abort(404)
        conn.execute("UPDATE claims SET status=?,claim_occurred=?,admin_note=?,reviewed_at=? WHERE id=?", (status, claim_occurred, note, now, claim_id))
        outcome_text = {None: "Not recorded", 1: "Yes", 0: "No"}[claim_occurred]
        conn.execute("INSERT INTO audit_log(admin_id,claim_id,action,created_at) VALUES(?,?,?,?)",
                     (session["user_id"], claim_id, f"Review: {status}; claim occurred: {outcome_text}", now))
    flash(f"Assessment #{claim_id} updated.", "success")
    return redirect(url_for("claim_detail", claim_id=claim_id))


@app.route("/admin/export.csv")
@admin_required
def export_csv():
    with db() as conn:
        rows = conn.execute("SELECT c.id,u.name,u.email,c.score,c.status,c.claim_occurred,c.created_at,c.reviewed_at,c.profile_json FROM claims c JOIN users u ON u.id=c.user_id ORDER BY c.id DESC").fetchall()
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["Assessment ID", "Customer", "Email", "Predicted claim score", "Review status", "Claim actually made", "Submitted", "Reviewed", *FEATURES])
    for row in rows:
        profile = json.loads(row["profile_json"])
        writer.writerow([row["id"], row["name"], row["email"], row["score"], row["status"], row["claim_occurred"], row["created_at"], row["reviewed_at"], *[profile.get(field, "") for field in FEATURES]])
    return Response(stream.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=claim-assessments.csv"})


@app.cli.command("init-db")
def init_db_command():
    init_db()
    print(f"Database initialized at {DB_PATH}")


@app.cli.command("create-admin")
def create_admin_command():
    import getpass
    name = input("Admin name: ").strip()
    email = input("Admin email: ").strip().lower()
    password = getpass.getpass("Admin password (8+ characters): ")
    if not name or "@" not in email or len(password) < 8:
        raise SystemExit("Enter a name, valid email, and password of at least 8 characters.")
    try:
        with db() as conn:
            conn.execute("INSERT INTO users(name,email,password_hash,role,created_at) VALUES(?,?,?,'admin',?)",
                (name, email, generate_password_hash(password), datetime.now().isoformat(timespec="minutes")))
        print("Admin created.")
    except sqlite3.IntegrityError:
        raise SystemExit("An account with that email already exists.")


init_db()

if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")), debug=False)
