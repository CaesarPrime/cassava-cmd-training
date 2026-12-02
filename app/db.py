"""Database layer: the six tables of the entity-relationship diagram (Figure 3.8).
All queries use parameterised statements to prevent SQL injection."""
import sqlite3

from flask import current_app, g

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS users (
    user_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name      TEXT NOT NULL,
    username       TEXT NOT NULL UNIQUE,
    password_hash  TEXT NOT NULL,
    role           TEXT NOT NULL DEFAULT 'farmer' CHECK (role IN ('farmer', 'agent', 'admin')),
    phone_number   TEXT,
    failed_logins  INTEGER NOT NULL DEFAULT 0,
    locked_until   TEXT,
    created_at     TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS farms (
    farm_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(user_id),
    farm_name  TEXT NOT NULL,
    lga        TEXT NOT NULL,
    state      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS leaf_images (
    image_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER NOT NULL REFERENCES users(user_id),
    farm_id       INTEGER REFERENCES farms(farm_id),
    image_path    TEXT NOT NULL,
    capture_date  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS models (
    model_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    backbone       TEXT NOT NULL,
    classifier     TEXT NOT NULL,
    version        TEXT NOT NULL UNIQUE,
    test_f1_score  REAL
);
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id         INTEGER NOT NULL UNIQUE REFERENCES leaf_images(image_id),
    model_id         INTEGER NOT NULL REFERENCES models(model_id),
    reviewed_by      INTEGER REFERENCES users(user_id),
    disease_class    TEXT NOT NULL,
    confidence       REAL NOT NULL,
    advice           TEXT NOT NULL,
    confirmed_class  TEXT,
    prediction_date  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS alerts (
    alert_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id  INTEGER NOT NULL UNIQUE REFERENCES predictions(prediction_id),
    farm_id        INTEGER REFERENCES farms(farm_id),
    alert_level    TEXT NOT NULL CHECK (alert_level IN ('low', 'medium', 'high')),
    status         TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'resolved')),
    alert_date     TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(current_app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def close_db(_exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db(path):
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.commit()
    con.close()


def register_model(db, predictor):
    """Record the model version in the models table and return its model_id."""
    row = db.execute("SELECT model_id FROM models WHERE version = ?", (str(predictor.version),)).fetchone()
    if row:
        return row["model_id"]
    cur = db.execute("INSERT INTO models (backbone, classifier, version, test_f1_score) VALUES (?, ?, ?, ?)",
                     (predictor.backbone, predictor.classifier, str(predictor.version), predictor.test_f1_score))
    db.commit()
    return cur.lastrowid
