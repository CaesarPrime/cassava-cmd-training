"""Unit and integration tests of the web application (Section 4.2.1 of Chapter Four)."""
import io
import sqlite3

from conftest import jpeg_bytes, login, register, token, upload


def q(app, sql, args=()):
    con = sqlite3.connect(app.config["DATABASE"]); con.row_factory = sqlite3.Row
    rows = con.execute(sql, args).fetchall(); con.close(); return rows


def make_role(app, username, role):
    con = sqlite3.connect(app.config["DATABASE"])
    con.execute("UPDATE users SET role = ? WHERE username = ?", (role, username)); con.commit(); con.close()


# ---------------- registration and login
def test_register_and_login_success(client):
    assert register(client).status_code == 302
    r = login(client)
    assert r.status_code == 302 and r.headers["Location"].endswith("/predict")


def test_password_is_stored_hashed(app, client):
    register(client)
    h = q(app, "SELECT password_hash FROM users WHERE username='ada'")[0][0]
    assert "password123" not in h and len(h) > 40


def test_duplicate_username_rejected(app, client):
    register(client)
    r = register(client)
    assert b"already taken" in r.data
    assert q(app, "SELECT COUNT(*) FROM users")[0][0] == 1


def test_short_password_rejected(app, client):
    r = register(client, password="abc")
    assert b"at least 8 characters" in r.data
    assert q(app, "SELECT COUNT(*) FROM users")[0][0] == 0


def test_wrong_password_rejected(client):
    register(client)
    r = login(client, password="wrongpass")
    assert r.status_code == 200 and b"Incorrect username or password" in r.data


def test_account_locked_after_five_failures(client):
    register(client)
    for _ in range(5):
        login(client, password="wrongpass")
    r = login(client)                                   # correct password while locked
    assert b"temporarily locked" in r.data


def test_sql_injection_login_fails(client):
    register(client)
    r = login(client, username="' OR '1'='1", password="' OR '1'='1")
    assert b"Incorrect username or password" in r.data


def test_csrf_token_required(client):
    register(client)
    r = client.post("/login", data={"username": "ada", "password": "password123"})
    assert r.status_code == 400


def test_login_required_for_prediction(client):
    r = client.get("/predict")
    assert r.status_code == 302 and "/login" in r.headers["Location"]


# ---------------- farms and image upload
def test_add_farm(app, client):
    register(client); login(client)
    t = token(client, "/farms")
    client.post("/farms", data={"csrf": t, "farm_name": "Rumueme Plot", "lga": "Obio/Akpor", "state": "Rivers"})
    assert q(app, "SELECT farm_name FROM farms")[0][0] == "Rumueme Plot"


def test_upload_rejects_non_image_file(app, client):
    register(client); login(client)
    r = upload(client, data=io.BytesIO(b"this is not an image"), filename="fake.jpg")
    assert b"could not be read as an image" in r.data
    assert q(app, "SELECT COUNT(*) FROM predictions")[0][0] == 0


def test_upload_rejects_wrong_extension(client):
    register(client); login(client)
    r = upload(client, filename="leaf.gif")
    assert b"Only JPEG and PNG" in r.data


def test_upload_rejects_file_over_10mb(client):
    register(client); login(client)
    r = upload(client, data=io.BytesIO(b"0" * (11 * 1024 * 1024)), filename="big.jpg")
    assert r.status_code == 413


def test_valid_upload_creates_prediction(app, client, stub):
    register(client); login(client)
    stub.next = ("Healthy", 0.93)
    r = upload(client)
    assert r.status_code == 302 and "/result/" in r.headers["Location"]
    row = q(app, "SELECT * FROM predictions")[0]
    assert row["disease_class"] == "Healthy" and abs(row["confidence"] - 0.93) < 1e-9
    assert q(app, "SELECT COUNT(*) FROM leaf_images")[0][0] == 1
    page = client.get(r.headers["Location"]).data
    assert b"Healthy" in page and b"93.0%" in page


def test_cmd_high_confidence_raises_alert(app, client, stub):
    register(client); login(client)
    t = token(client, "/farms")
    client.post("/farms", data={"csrf": t, "farm_name": "Plot A", "lga": "Ikwerre", "state": "Rivers"})
    stub.next = ("CMD", 0.88)
    r = upload(client, farm_id="1")
    page = client.get(r.headers["Location"]).data
    assert b"Cassava Mosaic Disease" in page and b"Uproot and destroy" in page
    a = q(app, "SELECT * FROM alerts")
    assert len(a) == 1 and a[0]["farm_id"] == 1 and a[0]["status"] == "open"


def test_low_confidence_gives_retake_message_and_no_alert(app, client, stub):
    register(client); login(client)
    stub.next = ("CMD", 0.45)
    r = upload(client)
    page = client.get(r.headers["Location"]).data
    assert b"Uncertain result" in page and b"retake the photograph" in page
    assert q(app, "SELECT COUNT(*) FROM alerts")[0][0] == 0


def test_non_cmd_prediction_raises_no_alert(app, client, stub):
    register(client); login(client)
    stub.next = ("CBSD", 0.91)
    upload(client)
    assert q(app, "SELECT COUNT(*) FROM alerts")[0][0] == 0


def test_alert_level_rises_with_repeated_cmd_in_same_lga(app, client, stub):
    register(client); login(client)
    t = token(client, "/farms")
    client.post("/farms", data={"csrf": t, "farm_name": "Plot A", "lga": "Etche", "state": "Rivers"})
    stub.next = ("CMD", 0.9)
    for _ in range(3):
        upload(client, farm_id="1")
    levels = [r["alert_level"] for r in q(app, "SELECT alert_level FROM alerts ORDER BY alert_id")]
    assert levels == ["low", "low", "medium"]


def test_rate_limit_on_predictions(client, stub):
    register(client); login(client)
    codes = [upload(client).status_code for _ in range(21)]
    assert codes[:20].count(302) == 20 and codes[20] == 429


def test_unlinked_farm_of_another_user_is_refused(client):
    register(client); login(client)
    t = token(client, "/farms")
    client.post("/farms", data={"csrf": t, "farm_name": "Plot A", "lga": "Etche", "state": "Rivers"})
    client.get("/logout")
    register(client, username="bayo"); login(client, username="bayo")
    assert upload(client, farm_id="1").status_code == 403


# ---------------- access control
def test_history_shows_only_own_predictions(client, stub):
    register(client); login(client); stub.next = ("CGM", 0.8); upload(client)
    client.get("/logout")
    register(client, username="bayo"); login(client, username="bayo")
    page = client.get("/history").data
    assert b"have not diagnosed any leaves" in page


def test_other_user_cannot_view_result_or_image(client, stub):
    register(client); login(client); upload(client)
    client.get("/logout")
    register(client, username="bayo"); login(client, username="bayo")
    assert client.get("/result/1").status_code == 403
    assert client.get("/image/1").status_code == 403


def test_farmer_cannot_open_admin_or_review(client):
    register(client); login(client)
    assert client.get("/admin").status_code == 403
    assert client.get("/review").status_code == 403


def test_agent_review_records_confirmed_class(app, client, stub):
    register(client); login(client); stub.next = ("CGM", 0.7); upload(client); client.get("/logout")
    register(client, username="agent1"); make_role(app, "agent1", "agent"); login(client, username="agent1")
    t = token(client, "/review")
    client.post("/review/1", data={"csrf": t, "confirmed_class": "CMD"})
    row = q(app, "SELECT reviewed_by, confirmed_class FROM predictions")[0]
    assert row["confirmed_class"] == "CMD" and row["reviewed_by"] == 2


def test_admin_dashboard_and_resolve_alert(app, client, stub):
    register(client); login(client); stub.next = ("CMD", 0.95); upload(client); client.get("/logout")
    register(client, username="admin1"); make_role(app, "admin1", "admin"); login(client, username="admin1")
    page = client.get("/admin").data
    assert b"Open alerts" in page and b"Total predictions: <strong>1</strong>" in page
    t = token(client, "/admin")
    client.post("/admin/alerts/1/resolve", data={"csrf": t})
    assert q(app, "SELECT status FROM alerts")[0][0] == "resolved"


def test_admin_can_change_role(app, client):
    register(client); register(client, username="admin1"); make_role(app, "admin1", "admin")
    login(client, username="admin1")
    t = token(client, "/admin")
    client.post("/admin/users/1/role", data={"csrf": t, "role": "agent"})
    assert q(app, "SELECT role FROM users WHERE username='ada'")[0][0] == "agent"


def test_security_headers_present(client):
    r = client.get("/login")
    assert r.headers["X-Frame-Options"] == "DENY" and r.headers["X-Content-Type-Options"] == "nosniff"
    assert "default-src 'self'" in r.headers["Content-Security-Policy"]


def test_model_version_recorded(app, client):
    register(client); login(client); upload(client)
    m = q(app, "SELECT backbone, classifier FROM models")[0]
    assert m["backbone"] == "EfficientNet-B0" and m["classifier"] == "SVM"
