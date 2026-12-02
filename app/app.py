"""Cassava Mosaic Disease Prediction System - Flask web application.

Run (development):  python app.py
Run (production):   gunicorn -w 2 -b 127.0.0.1:8000 "app:create_app()"
"""
import os
import secrets
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from functools import wraps

from flask import (Flask, abort, flash, g, redirect, render_template, request, send_file, session, url_for)
from PIL import Image, UnidentifiedImageError
from werkzeug.security import check_password_hash, generate_password_hash

import db as dbm
from advice import CLASS_INFO

BASE = os.path.dirname(os.path.abspath(__file__))
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}
MAX_FAILED_LOGINS = 5
LOCK_MINUTES = 15
PREDICT_LIMIT_PER_MINUTE = 20

try:                                   # bcrypt is used when installed (see requirements.txt)
    import bcrypt
except ImportError:                    # fallback: Werkzeug's salted scrypt hash
    bcrypt = None


def hash_password(pw):
    if bcrypt:
        return bcrypt.hashpw(pw.encode(), bcrypt.gensalt(rounds=12)).decode()
    return generate_password_hash(pw)


def verify_password(stored, pw):
    if stored.startswith("$2"):
        return bcrypt is not None and bcrypt.checkpw(pw.encode(), stored.encode())
    return check_password_hash(stored, pw)


def create_app(config=None, predictor=None):
    app = Flask(__name__, template_folder=os.path.join(BASE, "templates"), static_folder=os.path.join(BASE, "static"))
    app.config.update(
        SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
        DATABASE=os.environ.get("DATABASE", os.path.join(BASE, "instance", "cassava_cmd.sqlite3")),
        UPLOAD_DIR=os.environ.get("UPLOAD_DIR", os.path.join(BASE, "instance", "uploads")),
        MODEL_DIR=os.environ.get("MODEL_DIR", os.path.join(BASE, "..", "models")),
        MAX_CONTENT_LENGTH=10 * 1024 * 1024,             # 10 MB upload limit
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "0") == "1",
        PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
    )
    if config:
        app.config.update(config)
    os.makedirs(os.path.dirname(app.config["DATABASE"]), exist_ok=True)
    os.makedirs(app.config["UPLOAD_DIR"], exist_ok=True)
    dbm.init_db(app.config["DATABASE"])

    if predictor is None:
        from predictor import PredictionModel
        predictor = PredictionModel(app.config["MODEL_DIR"])
    app.predictor = predictor
    app.teardown_appcontext(dbm.close_db)
    rate = defaultdict(deque)

    # ------------------------------------------------------------------ helpers
    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        return session["csrf"]
    app.jinja_env.globals["csrf_token"] = csrf_token

    @app.before_request
    def before():
        session.permanent = True
        g.user = None
        if "uid" in session:
            g.user = dbm.get_db().execute("SELECT * FROM users WHERE user_id = ?", (session["uid"],)).fetchone()
        if request.method == "POST":
            sent = request.form.get("csrf")
            if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
                abort(400, "Invalid or missing form token. Please reload the page and try again.")

    @app.after_request
    def headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "same-origin"
        resp.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; style-src 'self'"
        return resp

    def login_required(view):
        @wraps(view)
        def wrapped(*a, **k):
            if g.user is None:
                return redirect(url_for("login", next=request.path))
            return view(*a, **k)
        return wrapped

    def role_required(*roles):
        def deco(view):
            @wraps(view)
            def wrapped(*a, **k):
                if g.user is None:
                    return redirect(url_for("login"))
                if g.user["role"] not in roles:
                    abort(403)
                return view(*a, **k)
            return login_required(wrapped)
        return deco

    def can_view(owner_id):
        return g.user["user_id"] == owner_id or g.user["role"] in ("agent", "admin")

    @app.errorhandler(413)
    def too_large(_e):
        return render_template("message.html", title="File too large",
                               message="The image is larger than 10 MB. Please upload a smaller photograph."), 413

    @app.errorhandler(403)
    def forbidden(_e):
        return render_template("message.html", title="Not allowed",
                               message="You do not have permission to view this page."), 403

    @app.errorhandler(400)
    def bad_request(e):
        return render_template("message.html", title="Request rejected", message=e.description), 400

    # ------------------------------------------------------------------ authentication
    @app.route("/")
    def index():
        return redirect(url_for("predict") if g.user else url_for("login"))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            f = request.form
            full_name, username = f.get("full_name", "").strip(), f.get("username", "").strip().lower()
            pw, phone = f.get("password", ""), f.get("phone_number", "").strip()
            error = None
            if not full_name or not username:
                error = "Full name and username are required."
            elif not username.replace("_", "").replace(".", "").isalnum() or len(username) > 40:
                error = "Username may contain only letters, numbers, dots and underscores."
            elif len(pw) < 8:
                error = "Password must be at least 8 characters long."
            elif pw != f.get("confirm", ""):
                error = "The two passwords do not match."
            elif dbm.get_db().execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
                error = "That username is already taken."
            if error:
                flash(error, "error")
            else:
                db = dbm.get_db()
                db.execute("INSERT INTO users (full_name, username, password_hash, role, phone_number) "
                           "VALUES (?, ?, ?, 'farmer', ?)", (full_name, username, hash_password(pw), phone))
                db.commit()
                flash("Account created. Please log in.", "ok")
                return redirect(url_for("login"))
        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "").strip().lower()
            pw = request.form.get("password", "")
            db = dbm.get_db()
            user = db.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            now = datetime.now(timezone.utc).replace(tzinfo=None)
            if user and user["locked_until"] and datetime.fromisoformat(user["locked_until"]) > now:
                flash("This account is temporarily locked after several failed attempts. Try again later.", "error")
            elif user and verify_password(user["password_hash"], pw):
                db.execute("UPDATE users SET failed_logins = 0, locked_until = NULL WHERE user_id = ?", (user["user_id"],))
                db.commit()
                session.clear()
                session["uid"] = user["user_id"]
                nxt = request.args.get("next", "")
                return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("predict"))
            else:
                if user:
                    fails = user["failed_logins"] + 1
                    locked = (now + timedelta(minutes=LOCK_MINUTES)).isoformat() if fails >= MAX_FAILED_LOGINS else None
                    db.execute("UPDATE users SET failed_logins = ?, locked_until = ? WHERE user_id = ?",
                               (0 if locked else fails, locked, user["user_id"]))
                    db.commit()
                flash("Incorrect username or password.", "error")
        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    # ------------------------------------------------------------------ farms
    @app.route("/farms", methods=["GET", "POST"])
    @login_required
    def farms():
        db = dbm.get_db()
        if request.method == "POST":
            name, lga, state = (request.form.get(k, "").strip() for k in ("farm_name", "lga", "state"))
            if not (name and lga and state):
                flash("Farm name, LGA and state are all required.", "error")
            else:
                db.execute("INSERT INTO farms (user_id, farm_name, lga, state) VALUES (?, ?, ?, ?)",
                           (g.user["user_id"], name, lga, state))
                db.commit()
                flash("Farm added.", "ok")
                return redirect(url_for("farms"))
        rows = db.execute("SELECT * FROM farms WHERE user_id = ? ORDER BY farm_name", (g.user["user_id"],)).fetchall()
        return render_template("farms.html", farms=rows)

    # ------------------------------------------------------------------ prediction
    def alert_level(db, farm_id):
        if farm_id is None:
            return "low"
        n = db.execute("""SELECT COUNT(*) FROM alerts a JOIN farms f ON a.farm_id = f.farm_id
                          WHERE f.lga = (SELECT lga FROM farms WHERE farm_id = ?)
                          AND a.alert_date >= datetime('now', '-30 days')""", (farm_id,)).fetchone()[0] + 1
        return "high" if n >= 10 else "medium" if n >= 3 else "low"

    @app.route("/predict", methods=["GET", "POST"])
    @login_required
    def predict():
        db = dbm.get_db()
        my_farms = db.execute("SELECT * FROM farms WHERE user_id = ? ORDER BY farm_name", (g.user["user_id"],)).fetchall()
        if request.method == "POST":
            q = rate[g.user["user_id"]]
            now = time.time()
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= PREDICT_LIMIT_PER_MINUTE:
                abort(429)
            q.append(now)

            file = request.files.get("leaf_image")
            if not file or not file.filename:
                flash("Please choose or capture a leaf photograph.", "error")
                return render_template("predict.html", farms=my_farms)
            ext = os.path.splitext(file.filename)[1].lower()
            if ext not in ALLOWED_EXT:
                flash("Only JPEG and PNG images are accepted.", "error")
                return render_template("predict.html", farms=my_farms)
            try:                                              # check that the file really is an image
                with Image.open(file.stream) as im:
                    im.verify()
                file.stream.seek(0)
            except (UnidentifiedImageError, OSError, SyntaxError):
                flash("The file could not be read as an image. Please upload a clear photograph.", "error")
                return render_template("predict.html", farms=my_farms)
            farm_id = request.form.get("farm_id") or None
            if farm_id is not None:
                ok = db.execute("SELECT 1 FROM farms WHERE farm_id = ? AND user_id = ?",
                                (farm_id, g.user["user_id"])).fetchone()
                if not ok:
                    abort(403)
            stored = f"{uuid.uuid4().hex}{ext}"               # server-chosen name, stored outside the web root
            path = os.path.join(app.config["UPLOAD_DIR"], stored)
            file.save(path)
            result = app.predictor.predict(path)
            model_id = dbm.register_model(db, app.predictor)
            cur = db.execute("INSERT INTO leaf_images (user_id, farm_id, image_path) VALUES (?, ?, ?)",
                             (g.user["user_id"], farm_id, stored))
            image_id = cur.lastrowid
            cur = db.execute("INSERT INTO predictions (image_id, model_id, disease_class, confidence, advice) "
                             "VALUES (?, ?, ?, ?, ?)",
                             (image_id, model_id, result["class_code"], result["confidence"], result["advice"]))
            pred_id = cur.lastrowid
            if result["class_code"] == "CMD" and result["is_confident"]:
                db.execute("INSERT INTO alerts (prediction_id, farm_id, alert_level) VALUES (?, ?, ?)",
                           (pred_id, farm_id, alert_level(db, farm_id)))
            db.commit()
            return redirect(url_for("result", prediction_id=pred_id))
        return render_template("predict.html", farms=my_farms)

    def load_prediction(prediction_id):
        row = dbm.get_db().execute("""SELECT p.*, i.user_id AS owner_id, i.image_id, i.capture_date, f.farm_name,
                                             r.full_name AS reviewer_name
                                      FROM predictions p JOIN leaf_images i ON p.image_id = i.image_id
                                      LEFT JOIN farms f ON i.farm_id = f.farm_id
                                      LEFT JOIN users r ON p.reviewed_by = r.user_id
                                      WHERE p.prediction_id = ?""", (prediction_id,)).fetchone()
        if row is None:
            abort(404)
        if not can_view(row["owner_id"]):
            abort(403)
        return row

    @app.route("/result/<int:prediction_id>")
    @login_required
    def result(prediction_id):
        p = load_prediction(prediction_id)
        confident = p["confidence"] >= app.predictor.threshold
        return render_template("result.html", p=p, info=CLASS_INFO[p["disease_class"]], confident=confident,
                               pct=round(p["confidence"] * 100, 1))

    @app.route("/image/<int:image_id>")
    @login_required
    def image(image_id):
        row = dbm.get_db().execute("SELECT * FROM leaf_images WHERE image_id = ?", (image_id,)).fetchone()
        if row is None:
            abort(404)
        if not can_view(row["user_id"]):
            abort(403)
        return send_file(os.path.join(app.config["UPLOAD_DIR"], os.path.basename(row["image_path"])))

    @app.route("/history")
    @login_required
    def history():
        rows = dbm.get_db().execute("""SELECT p.prediction_id, p.disease_class, p.confidence, p.prediction_date,
                                              p.confirmed_class, f.farm_name
                                       FROM predictions p JOIN leaf_images i ON p.image_id = i.image_id
                                       LEFT JOIN farms f ON i.farm_id = f.farm_id
                                       WHERE i.user_id = ? ORDER BY p.prediction_id DESC""",
                                    (g.user["user_id"],)).fetchall()
        return render_template("history.html", rows=rows, names=CLASS_INFO)

    # ------------------------------------------------------------------ extension agent review
    @app.route("/review")
    @role_required("agent", "admin")
    def review():
        rows = dbm.get_db().execute("""SELECT p.*, u.full_name, f.farm_name, f.lga FROM predictions p
                                       JOIN leaf_images i ON p.image_id = i.image_id JOIN users u ON i.user_id = u.user_id
                                       LEFT JOIN farms f ON i.farm_id = f.farm_id
                                       WHERE p.reviewed_by IS NULL ORDER BY p.prediction_id DESC LIMIT 100""").fetchall()
        return render_template("review.html", rows=rows, codes=list(CLASS_INFO))

    @app.route("/review/<int:prediction_id>", methods=["POST"])
    @role_required("agent", "admin")
    def review_submit(prediction_id):
        load_prediction(prediction_id)
        confirmed = request.form.get("confirmed_class")
        if confirmed not in CLASS_INFO:
            abort(400, "Unknown disease class.")
        db = dbm.get_db()
        db.execute("UPDATE predictions SET reviewed_by = ?, confirmed_class = ? WHERE prediction_id = ?",
                   (g.user["user_id"], confirmed, prediction_id))
        db.commit()
        flash("Review saved.", "ok")
        return redirect(url_for("review"))

    # ------------------------------------------------------------------ administrator
    @app.route("/admin")
    @role_required("admin")
    def admin():
        db = dbm.get_db()
        by_class = db.execute("SELECT disease_class, COUNT(*) n FROM predictions GROUP BY disease_class").fetchall()
        by_lga = db.execute("""SELECT f.lga, COUNT(*) n FROM predictions p JOIN leaf_images i ON p.image_id = i.image_id
                               JOIN farms f ON i.farm_id = f.farm_id WHERE p.disease_class = 'CMD'
                               GROUP BY f.lga ORDER BY n DESC""").fetchall()
        by_month = db.execute("""SELECT strftime('%Y-%m', prediction_date) m, COUNT(*) n FROM predictions
                                 WHERE disease_class = 'CMD' GROUP BY m ORDER BY m""").fetchall()
        alerts = db.execute("""SELECT a.*, f.farm_name, f.lga, u.full_name FROM alerts a
                               JOIN predictions p ON a.prediction_id = p.prediction_id
                               JOIN leaf_images i ON p.image_id = i.image_id JOIN users u ON i.user_id = u.user_id
                               LEFT JOIN farms f ON a.farm_id = f.farm_id
                               WHERE a.status = 'open' ORDER BY a.alert_id DESC""").fetchall()
        users = db.execute("SELECT user_id, full_name, username, role, created_at FROM users ORDER BY user_id").fetchall()
        total = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        return render_template("admin.html", by_class=by_class, by_lga=by_lga, by_month=by_month, alerts=alerts,
                               users=users, total=total, names=CLASS_INFO)

    @app.route("/admin/alerts/<int:alert_id>/resolve", methods=["POST"])
    @role_required("admin", "agent")
    def resolve_alert(alert_id):
        db = dbm.get_db()
        db.execute("UPDATE alerts SET status = 'resolved' WHERE alert_id = ?", (alert_id,))
        db.commit()
        return redirect(request.referrer if request.referrer and request.referrer.startswith(request.host_url)
                        else url_for("admin"))

    @app.route("/admin/users/<int:user_id>/role", methods=["POST"])
    @role_required("admin")
    def change_role(user_id):
        role = request.form.get("role")
        if role not in ("farmer", "agent", "admin"):
            abort(400, "Unknown role.")
        db = dbm.get_db()
        db.execute("UPDATE users SET role = ? WHERE user_id = ?", (role, user_id))
        db.commit()
        return redirect(url_for("admin"))

    @app.errorhandler(429)
    def too_many(_e):
        return render_template("message.html", title="Too many requests",
                               message="You have submitted too many images in a short time. Please wait a minute."), 429

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
