"""Unit tests of the PredictionModel class that do not need the trained model files."""
import json

import numpy as np
from PIL import Image

from predictor import PredictionModel


def make_model_dir(tmp_path, threshold=0.6):
    info = {"class_codes": ["CBB", "CBSD", "CGM", "CMD", "Healthy"], "confidence_threshold": threshold,
            "backbone": "EfficientNet-B0", "classifier": "SVM", "version": "t1", "test_macro_f1": None}
    (tmp_path / "model_info.json").write_text(json.dumps(info))
    return str(tmp_path)


class FakeExtractor:
    def predict(self, x, verbose=0):
        assert x.shape == (1, 224, 224, 3)
        return np.zeros((1, 1280), dtype=np.float32)


class FakeSVM:
    def __init__(self, proba): self.proba = np.array([proba])
    def predict_proba(self, X):
        assert X.shape == (1, 1280)
        return self.proba


def model_with(tmp_path, proba):
    m = PredictionModel(make_model_dir(tmp_path))
    m._extractor, m._svm = FakeExtractor(), FakeSVM(proba)
    return m


def leaf(tmp_path, size=(800, 600)):
    p = tmp_path / "leaf.jpg"
    Image.new("RGB", size, (50, 150, 40)).save(p, "JPEG")
    return str(p)


def test_preprocess_landscape_image(tmp_path):
    x = PredictionModel.preprocess(leaf(tmp_path, (800, 600)))
    assert x.shape == (224, 224, 3) and x.dtype == np.float32 and 0 <= x.min() and x.max() <= 255


def test_preprocess_small_portrait_png(tmp_path):
    p = tmp_path / "small.png"
    Image.new("RGBA", (150, 300), (10, 200, 10, 255)).save(p)
    assert PredictionModel.preprocess(str(p)).shape == (224, 224, 3)


def test_model_info_loaded(tmp_path):
    m = PredictionModel(make_model_dir(tmp_path, 0.6))
    assert m.threshold == 0.6 and m.class_codes[3] == "CMD"


def test_confident_cmd_prediction(tmp_path):
    r = model_with(tmp_path, [0.02, 0.03, 0.05, 0.85, 0.05]).predict(leaf(tmp_path))
    assert r["class_code"] == "CMD" and r["is_confident"] and "Uproot and destroy" in r["advice"]


def test_low_confidence_prediction(tmp_path):
    r = model_with(tmp_path, [0.10, 0.10, 0.25, 0.45, 0.10]).predict(leaf(tmp_path))
    assert r["class_code"] == "CMD" and not r["is_confident"] and "not sure" in r["advice"]


def test_threshold_boundary_is_confident(tmp_path):
    r = model_with(tmp_path, [0.1, 0.1, 0.1, 0.1, 0.6]).predict(leaf(tmp_path))
    assert r["class_code"] == "Healthy" and r["is_confident"]
