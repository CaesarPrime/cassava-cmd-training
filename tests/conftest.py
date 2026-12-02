import io
import os
import re
import sys

import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from advice import CLASS_INFO, LOW_CONFIDENCE_ADVICE  # noqa: E402
from app import create_app  # noqa: E402


class StubPredictor:
    """Stands in for the trained EfficientNet + SVM model so that the web application can be tested
    without TensorFlow. The class and confidence it returns are set by each test."""
    threshold = 0.6
    backbone, classifier, version, test_f1_score = "EfficientNet-B0", "SVM", "test", None

    def __init__(self):
        self.next = ("Healthy", 0.95)
        self.calls = 0

    def predict(self, path):
        self.calls += 1
        code, conf = self.next
        ok = conf >= self.threshold
        return {"class_code": code, "class_name": CLASS_INFO[code]["name"], "confidence": conf, "is_confident": ok,
                "probabilities": {code: conf}, "advice": CLASS_INFO[code]["advice"] if ok else LOW_CONFIDENCE_ADVICE}


@pytest.fixture
def stub():
    return StubPredictor()


@pytest.fixture
def app(tmp_path, stub):
    return create_app({"TESTING": True, "DATABASE": str(tmp_path / "test.sqlite3"),
                       "UPLOAD_DIR": str(tmp_path / "uploads"), "SECRET_KEY": "test"}, predictor=stub)


@pytest.fixture
def client(app):
    return app.test_client()


def token(client, url="/login"):
    html = client.get(url).get_data(as_text=True)
    return re.search(r'name="csrf" value="([0-9a-f]+)"', html).group(1)


def register(client, username="ada", password="password123", full_name="Ada Okoro"):
    t = token(client, "/register")
    return client.post("/register", data={"csrf": t, "full_name": full_name, "username": username,
                                          "password": password, "confirm": password, "phone_number": "0800"})


def login(client, username="ada", password="password123"):
    t = token(client, "/login")
    return client.post("/login", data={"csrf": t, "username": username, "password": password})


def jpeg_bytes(size=(800, 600), color=(60, 140, 60)):
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, "JPEG")
    b.seek(0)
    return b


def upload(client, data=None, filename="leaf.jpg", farm_id=""):
    t = token(client, "/predict")
    return client.post("/predict", data={"csrf": t, "farm_id": farm_id,
                                         "leaf_image": (data or jpeg_bytes(), filename)},
                       content_type="multipart/form-data")
