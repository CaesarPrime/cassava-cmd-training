"""PredictionModel class (class diagram, Figure 3.5): EfficientNet-B0 feature extractor + SVM classifier."""
import json
import os

import numpy as np
from PIL import Image

from advice import CLASS_INFO, LOW_CONFIDENCE_ADVICE

IMG_SIZE = 224


class PredictionModel:
    """Loads the trained model files produced by training/train_cassava_cmd.py and predicts one leaf image."""

    def __init__(self, model_dir, threshold=None):
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "model_info.json")) as f:
            self.info = json.load(f)
        self.class_codes = self.info["class_codes"]
        self.threshold = threshold if threshold is not None else self.info.get("confidence_threshold", 0.6)
        self.backbone = self.info.get("backbone", "EfficientNet-B0")
        self.classifier = self.info.get("classifier", "SVM")
        self.version = self.info.get("version", "1")
        self.test_f1_score = self.info.get("test_macro_f1")
        self._extractor = None
        self._svm = None

    # ---- loading (lazy, so the web server starts quickly) ----
    def load(self):
        if self._extractor is None:
            import joblib
            import tensorflow as tf
            self._extractor = tf.keras.models.load_model(
                os.path.join(self.model_dir, "effnet_feature_extractor.keras"))
            self._svm = joblib.load(os.path.join(self.model_dir, "svm_pipeline.joblib"))
        return self

    # ---- preprocessing: same as the evaluation pipeline used in training ----
    @staticmethod
    def preprocess(path):
        """Open an image, resize its shorter side to about 258 pixels and centre-crop 224 x 224.
        Returns a float32 array of shape (224, 224, 3) with values 0-255 (EfficientNet normalises internally)."""
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            scale = (IMG_SIZE * 1.15) / min(w, h)
            im = im.resize((max(IMG_SIZE, round(w * scale)), max(IMG_SIZE, round(h * scale))), Image.BILINEAR)
            w, h = im.size
            left, top = (w - IMG_SIZE) // 2, (h - IMG_SIZE) // 2
            im = im.crop((left, top, left + IMG_SIZE, top + IMG_SIZE))
            return np.asarray(im, dtype=np.float32)

    def extract_features(self, arr):
        """Pass the image through the fine-tuned EfficientNet-B0 and return the 1,280-value feature vector."""
        self.load()
        return self._extractor.predict(arr[None, ...], verbose=0)

    def classify(self, features):
        """Standardise (and PCA-transform) the features and classify them with the SVM.
        Returns the class probabilities (Platt scaling)."""
        self.load()
        return self._svm.predict_proba(features)[0]

    def predict(self, path):
        proba = np.asarray(self.classify(self.extract_features(self.preprocess(path))), dtype=float)
        idx = int(np.argmax(proba))
        code = self.class_codes[idx]
        confidence = float(proba[idx])
        confident = confidence >= self.threshold
        return {
            "class_code": code,
            "class_name": CLASS_INFO[code]["name"],
            "confidence": confidence,
            "is_confident": confident,
            "probabilities": {c: float(p) for c, p in zip(self.class_codes, proba)},
            "advice": CLASS_INFO[code]["advice"] if confident else LOW_CONFIDENCE_ADVICE,
        }
