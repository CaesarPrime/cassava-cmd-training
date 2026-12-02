"""Training and evaluation pipeline for GitHub Actions (CPU runners, 6-hour job limit).

Stages (each is one GitHub Actions job; see .github/workflows/train.yml):
    python pipeline.py data                          download, clean and split the dataset
    python pipeline.py finetune --arch efficientnetb0  fine-tune (resumable across several jobs)
    python pipeline.py finetune --arch resnet50 --phase2-epochs 10
    python pipeline.py extras                        ImageNet-only EfficientNet features + hand-crafted features
    python pipeline.py evaluate                      SVM grid search, baselines, metrics, figures, export

Every number written by this script is computed from the data. Nothing is invented.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd

SEED = 42
IMG = 224
BATCH = 32
CLASS_CODES = ["CBB", "CBSD", "CGM", "CMD", "Healthy"]
CMD_INDEX = 3
WORK = os.environ.get("WORK", os.path.abspath("work"))          # artifacts are read from / written to here
DATA = os.environ.get("DATA_DIR", os.path.abspath("cassava_data"))
START = time.time()
BUDGET_MIN = float(os.environ.get("TRAIN_BUDGET_MIN", "285"))     # stop training before the 6-hour job limit


def log(*a):
    print(f"[{(time.time() - START) / 60:6.1f} min]", *a, flush=True)


def save_json(obj, path):
    def to_py(o):
        if isinstance(o, dict): return {str(k): to_py(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [to_py(v) for v in o]
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, np.ndarray): return o.tolist()
        return o
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(to_py(obj), f, indent=2)


# ======================================================================= data
def download_dataset():
    """Download the Kaggle competition data and keep only train.csv and train_images/."""
    if os.path.exists(f"{DATA}/train.csv") and os.path.isdir(f"{DATA}/train_images"):
        return
    os.makedirs(DATA, exist_ok=True)
    zpath = f"{DATA}/cassava-leaf-disease-classification.zip"
    log("Downloading the dataset from Kaggle ...")
    subprocess.run(["kaggle", "competitions", "download", "-c", "cassava-leaf-disease-classification", "-p", DATA],
                   check=True)
    log("Extracting train.csv and train_images ...")
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():
            if m.startswith("train_images/") or m in ("train.csv", "label_num_to_disease_map.json"):
                z.extract(m, DATA)
    os.remove(zpath)
    log("Images extracted:", len(os.listdir(f"{DATA}/train_images")))


def stage_data(args):
    from PIL import Image
    from sklearn.model_selection import train_test_split
    download_dataset()
    df = pd.read_csv(f"{DATA}/train.csv")
    listed = len(df)
    ok, md5 = [], []
    for name in df["image_id"]:
        p = f"{DATA}/train_images/{name}"
        try:
            with Image.open(p) as im:
                im.verify()
            with open(p, "rb") as f:
                md5.append(hashlib.md5(f.read()).hexdigest())
            ok.append(True)
        except Exception:
            ok.append(False); md5.append(None)
    df["ok"], df["md5"] = ok, md5
    n_corrupt = int((~df["ok"]).sum())
    df = df[df["ok"]]
    n_dup = int(df.duplicated("md5").sum())
    df = df.drop_duplicates("md5").reset_index(drop=True)
    train, temp = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp["label"], random_state=SEED)
    split = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    os.makedirs(WORK, exist_ok=True)
    split[["image_id", "label", "split"]].to_csv(f"{WORK}/splits.csv", index=False)
    table = pd.crosstab(split["label"].map(dict(enumerate(CLASS_CODES))), split["split"])[["train", "val", "test"]]
    table["total"] = table.sum(axis=1); table.loc["Total"] = table.sum()
    table.to_csv(f"{WORK}/table_data_split.csv")
    report = {"listed": listed, "corrupt_removed": n_corrupt, "duplicates_removed": n_dup, "remaining": len(df),
              "class_counts_original": pd.read_csv(f"{DATA}/train.csv")["label"].map(dict(enumerate(CLASS_CODES)))
                                          .value_counts().to_dict()}
    save_json(report, f"{WORK}/data_report.json")
    log("Cleaning:", report); print(table)


def load_splits():
    s = pd.read_csv(f"{WORK}/splits.csv")
    s["path"] = DATA + "/train_images/" + s["image_id"]
    return s[s["split"] == "train"], s[s["split"] == "val"], s[s["split"] == "test"]


# ======================================================================= tf.data pipelines
def make_pipelines(arch):
    import tensorflow as tf
    AUTOTUNE = tf.data.AUTOTUNE
    if arch == "resnet50":
        # ResNet50 "caffe" preprocessing written out in plain TensorFlow: RGB -> BGR, subtract ImageNet means.
        # (keras.applications.resnet50.preprocess_input fails inside tf.data under Keras 3.)
        mean = tf.constant([103.939, 116.779, 123.68], tf.float32)
        post = lambda x: tf.cast(x, tf.float32)[..., ::-1] - mean
    else:
        post = lambda x: x          # Keras EfficientNet expects 0-255 and normalises internally

    def load(path):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        shape = tf.cast(tf.shape(img)[:2], tf.float32)
        scale = (IMG * 1.15) / tf.reduce_min(shape)
        return tf.image.resize(img, tf.cast(shape * scale, tf.int32))

    def eval_map(path, label):
        return post(tf.image.resize_with_crop_or_pad(load(path), IMG, IMG)), label

    def blur3(x):
        k = tf.ones((3, 3, 3, 1)) / 9.0
        return tf.nn.depthwise_conv2d(x[None], k, [1, 1, 1, 1], "SAME")[0]

    def train_map(path, label):
        img = load(path)
        frac = tf.sqrt(tf.random.uniform([], 0.70, 1.0))
        h = tf.cast(tf.cast(tf.shape(img)[0], tf.float32) * frac, tf.int32)
        w = tf.cast(tf.cast(tf.shape(img)[1], tf.float32) * frac, tf.int32)
        img = tf.image.random_crop(img, tf.stack([h, w, 3]))
        img = tf.image.resize(img, (IMG, IMG))
        img = tf.image.random_flip_left_right(img); img = tf.image.random_flip_up_down(img)
        x = img / 255.0
        x = tf.image.random_brightness(x, 0.2); x = tf.image.random_contrast(x, 0.8, 1.2)
        x = tf.image.random_saturation(x, 0.8, 1.2); x = tf.image.random_hue(x, 0.05)
        x = tf.cond(tf.random.uniform([]) < 0.2, lambda: blur3(x), lambda: x)
        x = tf.cond(tf.random.uniform([]) < 0.2,
                    lambda: x + tf.random.normal(tf.shape(x), 0.0, tf.random.uniform([], 0.0, 0.02)), lambda: x)
        return tf.clip_by_value(x, 0.0, 1.0) * 255.0, label

    rotate = tf.keras.layers.RandomRotation(30 / 360, fill_mode="reflect", seed=SEED)

    def make(frame, training):
        ds = tf.data.Dataset.from_tensor_slices((frame["path"].values, frame["label"].values.astype("int32")))
        if training:
            ds = ds.shuffle(len(frame), seed=SEED, reshuffle_each_iteration=True).map(train_map, AUTOTUNE).batch(BATCH)
            ds = ds.map(lambda x, y: (post(rotate(x, training=True)), y), AUTOTUNE)   # rotate, then model preprocessing
        else:
            ds = ds.map(eval_map, AUTOTUNE).batch(BATCH)
        return ds.prefetch(AUTOTUNE)

    make_train = lambda frame: make(frame, True)
    return make_train, (lambda frame: make(frame, False)), eval_map


# ======================================================================= fine-tuning (resumable)
def stage_finetune(args):
    import tensorflow as tf
    from sklearn.metrics import f1_score
    arch = args.arch
    out = f"{WORK}/{arch}"
    os.makedirs(out, exist_ok=True)
    state_path = f"{out}/state.json"
    state = json.load(open(state_path)) if os.path.exists(state_path) else {
        "phase": 1, "epochs_done_phase": 0, "best_f1": -1.0, "wait": 0, "finished": False,
        "history": {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": [], "val_macro_f1": []},
        "phase1_epochs": None, "train_minutes": 0.0}
    state.setdefault("stopped_by_time_limit", False)
    if state["finished"]:
        log(f"{arch}: already finished in an earlier job; nothing to do.")
        return
    download_dataset()
    train_df, val_df, test_df = load_splits()
    make_train, make_eval, _ = make_pipelines(arch)
    train_ds, val_ds = make_train(train_df), make_eval(val_df)
    y_train, y_val = train_df["label"].values, val_df["label"].values
    counts = np.bincount(y_train, minlength=5)
    class_weight = {c: float(len(y_train) / (5 * counts[c])) for c in range(5)}
    P1, P2 = args.phase1_epochs, args.phase2_epochs
    base_fn = {"efficientnetb0": tf.keras.applications.EfficientNetB0, "resnet50": tf.keras.applications.ResNet50}[arch]

    def build():
        tf.keras.utils.set_random_seed(SEED)
        inp = tf.keras.Input((IMG, IMG, 3))
        base = base_fn(include_top=False, weights="imagenet", input_shape=(IMG, IMG, 3))
        base.trainable = False
        x = base(inp, training=False)
        feat = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
        out_ = tf.keras.layers.Dense(5, activation="softmax", name="head")(tf.keras.layers.Dropout(0.3)(feat))
        return tf.keras.Model(inp, out_), base

    def set_phase2(model, base):
        base.trainable = True
        cut = int(len(base.layers) * 2 / 3)
        for i, layer in enumerate(base.layers):
            layer.trainable = i >= cut and not isinstance(layer, tf.keras.layers.BatchNormalization)
        lr = tf.keras.optimizers.schedules.CosineDecay(1e-5, P2 * len(train_ds))
        model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    model, base = build()
    if os.path.exists(f"{out}/current.weights.h5"):
        if state["phase"] == 2:
            set_phase2(model, base)
        else:
            model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.load_weights(f"{out}/current.weights.h5")
        if os.path.exists(f"{out}/optimizer.npz") and state["phase"] == 2:
            # restore the Adam state (moments and step count) so the cosine schedule continues correctly
            opt = model.optimizer
            opt.build(model.trainable_variables)
            saved = np.load(f"{out}/optimizer.npz")
            for v, k in zip(opt.variables, sorted(saved.files, key=lambda s: int(s[1:]))):
                if tuple(v.shape) == saved[k].shape:
                    v.assign(saved[k])
        log(f"{arch}: resumed in phase {state['phase']} after {state['epochs_done_phase']} epochs")
    else:
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    class Control(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__(); self.t_epoch = time.time(); self.paused = False
        def on_epoch_begin(self, epoch, logs=None):
            self.t_epoch = time.time()
        def on_epoch_end(self, epoch, logs=None):
            dur = time.time() - self.t_epoch
            state["train_minutes"] += dur / 60
            proba = self.model.predict(val_ds, verbose=0)
            pred = np.argmax(proba, axis=1)
            f1 = float(f1_score(y_val, pred, average="macro"))
            logs = dict(logs or {})
            logs["val_loss"] = float(-np.mean(np.log(np.clip(proba[np.arange(len(y_val)), y_val], 1e-7, 1.0))))
            logs["val_accuracy"] = float(np.mean(pred == y_val))
            for k in ("loss", "accuracy", "val_loss", "val_accuracy"):
                state["history"][k].append(float(logs[k]))
            state["history"]["val_macro_f1"].append(f1)
            state["epochs_done_phase"] += 1
            log(f"{arch} phase {state['phase']} epoch {state['epochs_done_phase']}: "
                f"acc {logs['accuracy']:.4f} val_acc {logs['val_accuracy']:.4f} val_macroF1 {f1:.4f} ({dur/60:.1f} min)")
            if f1 > state["best_f1"]:
                state["best_f1"], state["wait"] = f1, 0
                self.model.save_weights(f"{out}/best.weights.h5")
            else:
                state["wait"] += 1
            limit = P1 if state["phase"] == 1 else P2
            patience = P1 if state["phase"] == 1 else 5
            if state["wait"] >= patience or state["epochs_done_phase"] >= limit:
                self.model.stop_training = True
            elif (time.time() - START) / 60 + 1.15 * dur / 60 > BUDGET_MIN:
                self.paused = True; self.model.stop_training = True
            self.model.save_weights(f"{out}/current.weights.h5")
            if state["phase"] == 2:
                np.savez(f"{out}/optimizer.npz", **{f"v{i}": v.numpy() for i, v in enumerate(self.model.optimizer.variables)})
            save_json(state, state_path)

    while True:
        limit = P1 if state["phase"] == 1 else P2
        remaining = limit - state["epochs_done_phase"]
        ctl = Control()
        if remaining > 0 and not (state["wait"] >= (P1 if state["phase"] == 1 else 5)):
            model.fit(train_ds, epochs=remaining, class_weight=class_weight, callbacks=[ctl], verbose=2)
        if ctl.paused:
            if not args.final:
                log(f"{arch}: time budget reached; progress saved, the next job will continue.")
                return
            log(f"{arch}: last job of the chain reached its time budget; finishing with the best weights so far.")
            state["stopped_by_time_limit"] = True
            break
        if state["phase"] == 1:
            state["phase1_epochs"] = state["epochs_done_phase"]
            model.load_weights(f"{out}/best.weights.h5")          # best weights of phase 1
            state.update({"phase": 2, "epochs_done_phase": 0, "wait": 0})
            set_phase2(model, base)
            model.save_weights(f"{out}/current.weights.h5")
            if os.path.exists(f"{out}/optimizer.npz"): os.remove(f"{out}/optimizer.npz")
            save_json(state, state_path)
            if (time.time() - START) / 60 > BUDGET_MIN - 20:
                if not args.final:
                    log(f"{arch}: phase 1 done; phase 2 starts in the next job."); return
                state["stopped_by_time_limit"] = True
                break
            continue
        break

    # ---- finished: restore best weights, extract features, save outputs
    model.load_weights(f"{out}/best.weights.h5")
    extractor = tf.keras.Model(model.input, model.get_layer("gap").output)
    log(f"{arch}: extracting features ...")
    t0 = time.time()
    feats = {}
    for name, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        feats[f"F_{name}"] = extractor.predict(make_eval(frame), verbose=0)
        feats[f"y_{name}"] = frame["label"].values
    state["feature_extraction_minutes"] = (time.time() - t0) / 60
    feats["P_test_softmax"] = model.predict(make_eval(test_df), verbose=0)
    np.savez_compressed(f"{out}/features.npz", **feats)
    extractor.save(f"{out}/feature_extractor.keras")
    state["params_extractor"] = int(extractor.count_params())
    if arch == "efficientnetb0":       # 200 test images for measuring CPU inference time in the evaluate job
        _, _, eval_map = make_pipelines(arch)
        sample = np.stack([eval_map(p, 0)[0].numpy().astype(np.uint8) for p in test_df["path"].values[:200]])
        np.savez_compressed(f"{out}/timing_sample.npz", x=sample)
    for f in ("current.weights.h5", "optimizer.npz"):
        if os.path.exists(f"{out}/{f}"): os.remove(f"{out}/{f}")
    state["finished"] = True
    save_json(state, state_path)
    log(f"{arch}: finished. Best validation macro F1 = {state['best_f1']:.4f}")


# ======================================================================= extras
def stage_extras(args):
    import matplotlib.colors
    import tensorflow as tf
    from scipy import stats
    from skimage.feature import graycomatrix, graycoprops
    download_dataset()
    train_df, val_df, test_df = load_splits()
    _, make_eval, eval_map = make_pipelines("efficientnetb0")
    out = f"{WORK}/extras"; os.makedirs(out, exist_ok=True)
    inp = tf.keras.Input((IMG, IMG, 3))
    net = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet")
    imnet = tf.keras.Model(inp, tf.keras.layers.GlobalAveragePooling2D()(net(inp, training=False)))
    log("ImageNet-only EfficientNet features ...")
    np.savez_compressed(f"{out}/imagenet_features.npz",
                        F_train=imnet.predict(make_eval(train_df), verbose=0), y_train=train_df["label"].values,
                        F_test=imnet.predict(make_eval(test_df), verbose=0), y_test=test_df["label"].values)
    log("Hand-crafted colour and texture features ...")

    def handcrafted(frame):
        rows = []
        for p in frame["path"]:
            img = eval_map(p, 0)[0].numpy().astype(np.uint8)
            hsv = matplotlib.colors.rgb_to_hsv(img / 255.0)
            hist = np.concatenate([np.histogram(hsv[..., c], bins=32, range=(0, 1))[0] for c in range(3)]) / IMG ** 2
            flat = img.reshape(-1, 3).astype(float)
            mom = np.concatenate([flat.mean(0), flat.std(0), stats.skew(flat, axis=0)])
            gray = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.uint8)
            glcm = graycomatrix(gray // 4, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=64,
                                symmetric=True, normed=True)
            tex = np.concatenate([graycoprops(glcm, k).ravel() for k in
                                  ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")])
            rows.append(np.concatenate([hist, mom, tex]))
        return np.array(rows)
    np.savez_compressed(f"{out}/handcrafted_features.npz", F_train=handcrafted(train_df), y_train=train_df["label"].values,
                        F_test=handcrafted(test_df), y_test=test_df["label"].values)
    log("extras finished")


# ======================================================================= evaluate
def stage_evaluate(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import joblib
    from scipy import stats
    from sklearn.base import clone
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
                                 f1_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score, roc_curve)
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, label_binarize
    from sklearn.svm import SVC

    RES = f"{WORK}/results"; FIG = f"{RES}/figures"; MOD = f"{WORK}/models"
    for d in (RES, FIG, MOD): os.makedirs(d, exist_ok=True)
    SUB = int(os.environ.get("GRID_SUBSET", "4000"))
    eff = np.load(f"{WORK}/efficientnetb0/features.npz")
    F_train, F_val, F_test = eff["F_train"], eff["F_val"], eff["F_test"]
    y_train, y_val, y_test = eff["y_train"], eff["y_val"], eff["y_test"]
    P_soft = eff["P_test_softmax"]
    yb_train, yb_test = (y_train == CMD_INDEX).astype(int), (y_test == CMD_INDEX).astype(int)
    R = {"data": json.load(open(f"{WORK}/data_report.json")), "multiclass": {}, "binary": {}, "per_class": {},
         "mcnemar": {}, "bootstrap": {}}
    T = {}
    PREDS = {}

    def mc(y, pred, proba):
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
        return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
                "macro_precision": p, "macro_recall": r, "macro_f1": f, "weighted_f1": f1_score(y, pred, average="weighted"),
                "mcc": matthews_corrcoef(y, pred),
                "macro_auc": roc_auc_score(label_binarize(y, classes=range(5)), proba, average="macro", multi_class="ovr")}

    def bm(yb, pb, score):
        tn, fp, fn, tp = confusion_matrix(yb, pb, labels=[0, 1]).ravel()
        prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
        return {"accuracy": (tp + tn) / len(yb), "precision": prec, "recall": rec,
                "specificity": tn / (tn + fp) if tn + fp else 0.0, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                "mcc": matthews_corrcoef(yb, pb), "auc": roc_auc_score(yb, score),
                "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)}

    def fit_pipe(params, X, y):
        p = Pipeline([("scaler", StandardScaler()), ("pca", "passthrough"), ("svm", SVC(probability=True, random_state=SEED))])
        p.set_params(**{k: clone(v) if hasattr(v, "get_params") else v for k, v in params.items()})
        t = time.time(); p.fit(X, y); return p, time.time() - t

    def subset(y, n):
        if n >= len(y): return np.arange(len(y))
        idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=SEED)
        return idx

    def plot_cm(y, pred, path, title, labels=CLASS_CODES):
        cm = confusion_matrix(y, pred)
        fig, ax = plt.subplots(figsize=(5.4, 4.6))
        ax.imshow(cm, cmap="Greys")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title(title)
        fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
        return cm.tolist()

    # ---- 1. end-to-end EfficientNet-B0 (softmax)
    SOFT = "EfficientNet-B0 (softmax, end-to-end)"
    PREDS[SOFT] = P_soft.argmax(1)
    R["multiclass"][SOFT] = mc(y_test, PREDS[SOFT], P_soft)
    R["binary"][SOFT] = bm(yb_test, (PREDS[SOFT] == CMD_INDEX).astype(int), P_soft[:, CMD_INDEX])

    # ---- 2. proposed: grid search of Table 3.8 on a stratified subset, refit on all training features
    log("SVM grid search ...")
    C_VALUES = [float(c) for c in os.environ.get("GRID_C", "0.01,0.1,1,10,100,1000").split(",")]
    GAMMAS = ["scale"] + [float(g) for g in os.environ.get("GRID_GAMMA", "0.0001,0.001,0.01,0.1").split(",")]
    common = {"svm__class_weight": [None, "balanced"], "pca": ["passthrough", PCA(0.95, random_state=SEED)]}
    grid = [{"svm__kernel": ["linear"], "svm__C": C_VALUES, **common},
            {"svm__kernel": ["rbf"], "svm__C": C_VALUES, "svm__gamma": GAMMAS, **common}]
    t0 = time.time()
    idx = subset(y_train, SUB)
    gs = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("pca", "passthrough"), ("svm", SVC())]), grid,
                      scoring="f1_macro", cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1, verbose=1)
    gs.fit(F_train[idx], y_train[idx])
    T["svm_grid_search_minutes"] = (time.time() - t0) / 60
    best = {k: (str(v) if not isinstance(v, (int, float, str, type(None))) else v) for k, v in gs.best_params_.items()}
    R["svm_best_params"], R["svm_best_cv_macro_f1"], R["grid_subset_size"] = best, gs.best_score_, int(len(idx))
    pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]] \
        .sort_values("rank_test_score").head(20).to_csv(f"{RES}/table_svm_grid_top20.csv", index=False)
    log("best:", best, round(gs.best_score_, 4))

    svm_cw, t_cw = fit_pipe(gs.best_params_, F_train, y_train)
    from imblearn.over_sampling import SMOTE
    p_sm = dict(gs.best_params_); p_sm["svm__class_weight"] = None
    Xs, ys = SMOTE(random_state=SEED).fit_resample(F_train, y_train)
    svm_sm, t_sm = fit_pipe(p_sm, Xs, ys)
    f_cw = f1_score(y_val, svm_cw.predict(F_val), average="macro")
    f_sm = f1_score(y_val, svm_sm.predict(F_val), average="macro")
    R["imbalance_strategy_val_macro_f1"] = {"class_weight_or_grid_choice": f_cw, "smote": f_sm}
    use_cw = f_cw >= f_sm
    svm_final = svm_cw if use_cw else svm_sm
    R["imbalance_strategy_chosen"] = "class weighting / grid choice" if use_cw else "SMOTE"
    T["svm_final_fit_seconds"] = t_cw if use_cw else t_sm

    NAME = "EfficientNet-B0 + SVM (proposed)"
    P_svm = svm_final.predict_proba(F_test); PREDS[NAME] = P_svm.argmax(1)
    R["multiclass"][NAME] = mc(y_test, PREDS[NAME], P_svm)
    for nm, pr in ((NAME, PREDS[NAME]), (SOFT, PREDS[SOFT])):
        rep = classification_report(y_test, pr, target_names=CLASS_CODES, output_dict=True, zero_division=0)
        R["per_class"][nm] = {c: rep[c] for c in CLASS_CODES}
    R["confusion_matrix_proposed"] = plot_cm(y_test, PREDS[NAME], f"{FIG}/fig_confusion_matrix_proposed.png",
                                             "EfficientNet-B0 + SVM (test set)")
    plot_cm(y_test, PREDS[SOFT], f"{FIG}/fig_confusion_matrix_effnet_softmax.png", "EfficientNet-B0 softmax (test set)")

    svm_bin, _ = fit_pipe(gs.best_params_, F_train, yb_train)
    sb = svm_bin.predict_proba(F_test)[:, 1]
    R["binary"][NAME] = bm(yb_test, (sb >= 0.5).astype(int), sb)
    plot_cm(yb_test, (sb >= 0.5).astype(int), f"{FIG}/fig_confusion_matrix_binary.png", "CMD versus non-CMD (test set)",
            labels=["Non-CMD", "CMD"])
    fig, ax = plt.subplots(figsize=(5, 4.6))
    for score, lab, ls in ((sb, NAME, "-"), (P_soft[:, CMD_INDEX], SOFT, "--")):
        fpr, tpr, _ = roc_curve(yb_test, score)
        ax.plot(fpr, tpr, ls=ls, label=f"{lab} (AUC = {roc_auc_score(yb_test, score):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", ls=":"); ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)"); ax.set_title("ROC curve: CMD versus non-CMD")
    ax.legend(loc="lower right", fontsize=8); fig.tight_layout(); fig.savefig(f"{FIG}/fig_roc_binary.png", dpi=200); plt.close(fig)

    # ---- 3. other baselines
    small = [{"svm__kernel": ["rbf"], "svm__C": [1, 10, 100], "svm__gamma": ["scale"], "svm__class_weight": ["balanced"]},
             {"svm__kernel": ["linear"], "svm__C": [0.1, 1], "svm__class_weight": ["balanced"]}]

    def tuned_svm(X, y):
        g = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("pca", "passthrough"), ("svm", SVC())]), small,
                         scoring="f1_macro", cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
        i = subset(y, SUB); g.fit(X[i], y[i]); return fit_pipe(g.best_params_, X, y)[0]

    def add(name, model, X):
        proba = model.predict_proba(X); pred = proba.argmax(1); PREDS[name] = pred
        R["multiclass"][name] = mc(y_test, pred, proba)
        R["binary"][name] = bm(yb_test, (pred == CMD_INDEX).astype(int), proba[:, CMD_INDEX])

    log("baselines ...")
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED).fit(F_train, y_train)
    add("EfficientNet-B0 features + random forest", rf, F_test)
    knn = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())]),
                       {"knn__n_neighbors": [3, 5, 7, 9, 11]}, scoring="f1_macro", cv=5, n_jobs=-1).fit(F_train, y_train)
    add("EfficientNet-B0 features + k-nearest neighbours", knn.best_estimator_, F_test)
    for name, path in (("ImageNet EfficientNet-B0 features + SVM", f"{WORK}/extras/imagenet_features.npz"),
                       ("ResNet50 features + SVM", f"{WORK}/resnet50/features.npz"),
                       ("Hand-crafted colour and texture features + SVM", f"{WORK}/extras/handcrafted_features.npz")):
        if os.path.exists(path):
            d = np.load(path)
            add(name, tuned_svm(d["F_train"], d["y_train"]), d["F_test"])
        else:
            log("missing (skipped):", path)

    # ---- 4. significance, confidence intervals
    def mcnemar(a, b):
        ok_a, ok_b = a == y_test, b == y_test
        n01, n10 = int(np.sum(ok_a & ~ok_b)), int(np.sum(~ok_a & ok_b))
        if n01 + n10 == 0: return {"b": n01, "c": n10, "statistic": 0.0, "p_value": 1.0}
        if n01 + n10 < 25:
            return {"b": n01, "c": n10, "statistic": float(min(n01, n10)),
                    "p_value": float(stats.binomtest(n01, n01 + n10, 0.5).pvalue)}
        s = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
        return {"b": n01, "c": n10, "statistic": float(s), "p_value": float(stats.chi2.sf(s, 1))}
    for other in PREDS:
        if other != NAME: R["mcnemar"][f"{NAME} vs {other}"] = mcnemar(PREDS[NAME], PREDS[other])

    def boot(pred, n=1000):
        rng = np.random.default_rng(SEED); a, f, m = [], [], []
        for _ in range(n):
            i = rng.integers(0, len(y_test), len(y_test))
            a.append(accuracy_score(y_test[i], pred[i])); f.append(f1_score(y_test[i], pred[i], average="macro"))
            m.append(matthews_corrcoef(y_test[i], pred[i]))
        q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        return {"accuracy": q(a), "macro_f1": q(f), "mcc": q(m)}
    R["bootstrap"][NAME] = boot(PREDS[NAME]); R["bootstrap"][SOFT] = boot(PREDS[SOFT])

    # ---- 5. tables
    pct = lambda v: round(100 * v, 2)
    pd.DataFrame({k: {"Accuracy (%)": pct(v["accuracy"]), "Balanced accuracy (%)": pct(v["balanced_accuracy"]),
                      "Macro precision (%)": pct(v["macro_precision"]), "Macro recall (%)": pct(v["macro_recall"]),
                      "Macro F1 (%)": pct(v["macro_f1"]), "MCC": round(v["mcc"], 4), "Macro AUC": round(v["macro_auc"], 4)}
                  for k, v in R["multiclass"].items()}).T.to_csv(f"{RES}/table_multiclass_results.csv")
    pd.DataFrame({k: {"Accuracy (%)": pct(v["accuracy"]), "Precision (%)": pct(v["precision"]), "Recall (%)": pct(v["recall"]),
                      "Specificity (%)": pct(v["specificity"]), "F1 (%)": pct(v["f1"]), "MCC": round(v["mcc"], 4),
                      "AUC": round(v["auc"], 4)} for k, v in R["binary"].items()}).T.to_csv(f"{RES}/table_binary_results.csv")
    pd.DataFrame({c: {"Precision (%)": pct(R["per_class"][NAME][c]["precision"]), "Recall (%)": pct(R["per_class"][NAME][c]["recall"]),
                      "F1 (%)": pct(R["per_class"][NAME][c]["f1-score"]), "Support": int(R["per_class"][NAME][c]["support"])}
                  for c in CLASS_CODES}).T.to_csv(f"{RES}/table_per_class_proposed.csv")
    shutil.copy(f"{WORK}/table_data_split.csv", f"{RES}/table_data_split.csv")

    # ---- 6. training curves and efficiency
    for arch, title in (("efficientnetb0", "Fine-tuning of EfficientNet-B0"), ("resnet50", "Fine-tuning of ResNet50")):
        sp = f"{WORK}/{arch}/state.json"
        if not os.path.exists(sp): continue
        st = json.load(open(sp)); h = st["history"]; ep = np.arange(1, len(h["loss"]) + 1)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        ax[0].plot(ep, h["accuracy"], label="Training accuracy"); ax[0].plot(ep, h["val_accuracy"], label="Validation accuracy")
        ax[0].plot(ep, h["val_macro_f1"], ls="--", label="Validation macro F1")
        ax[1].plot(ep, h["loss"], label="Training loss"); ax[1].plot(ep, h["val_loss"], label="Validation loss")
        for a in ax:
            if st.get("phase1_epochs"): a.axvline(st["phase1_epochs"] + 0.5, color="grey", ls=":")
            a.set_xlabel("Epoch"); a.legend(); a.grid(alpha=0.3)
        ax[0].set_title("Accuracy and macro F1"); ax[1].set_title("Loss"); fig.suptitle(title)
        fig.tight_layout(); fig.savefig(f"{FIG}/fig_training_curves_{arch}.png", dpi=200); plt.close(fig)
        R[f"training_{arch}"] = {k: st.get(k) for k in ("phase1_epochs", "best_f1", "train_minutes",
                                                        "feature_extraction_minutes", "params_extractor",
                                                        "stopped_by_time_limit")}
        R[f"training_{arch}"]["total_epochs"] = len(h["loss"])
        R[f"training_{arch}"]["best_epoch"] = int(np.argmax(h["val_macro_f1"]) + 1)

    if os.environ.get("SKIP_TF"):          # used only by the local self-test
        save_json(R, f"{RES}/metrics.json"); log("evaluation finished (self-test, no TensorFlow)"); return
    import tensorflow as tf
    shutil.copy(f"{WORK}/efficientnetb0/feature_extractor.keras", f"{MOD}/effnet_feature_extractor.keras")
    joblib.dump(svm_final, f"{MOD}/svm_pipeline.joblib"); joblib.dump(svm_bin, f"{MOD}/svm_binary_pipeline.joblib")
    ext = tf.keras.models.load_model(f"{MOD}/effnet_feature_extractor.keras")
    xs = np.load(f"{WORK}/efficientnetb0/timing_sample.npz")["x"].astype("float32")
    ext.predict(xs[:2], verbose=0)
    t0 = time.time()
    for im in xs: svm_final.predict_proba(ext.predict(im[None], verbose=0))
    T["cpu_inference_ms_per_image"] = (time.time() - t0) / len(xs) * 1000
    size = lambda p: round(os.path.getsize(p) / 1e6, 2)
    R["efficiency"] = {**T, "extractor_file_mb": size(f"{MOD}/effnet_feature_extractor.keras"),
                       "svm_file_mb": size(f"{MOD}/svm_pipeline.joblib"),
                       "efficientnet_params": R.get("training_efficientnetb0", {}).get("params_extractor")}
    info = {"class_codes": CLASS_CODES, "cmd_index": CMD_INDEX, "confidence_threshold": 0.6, "image_size": IMG,
            "backbone": "EfficientNet-B0", "classifier": "SVM", "svm_params": best,
            "test_macro_f1": R["multiclass"][NAME]["macro_f1"], "version": time.strftime("%Y.%m.%d")}
    save_json(info, f"{MOD}/model_info.json")
    save_json(R, f"{RES}/metrics.json")
    log("evaluation finished")
    print(pd.read_csv(f"{RES}/table_multiclass_results.csv").to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "finetune", "extras", "evaluate"])
    ap.add_argument("--arch", default="efficientnetb0", choices=["efficientnetb0", "resnet50"])
    ap.add_argument("--phase1-epochs", type=int, default=5)
    ap.add_argument("--phase2-epochs", type=int, default=30)
    ap.add_argument("--final", action="store_true", help="last job of the chain: always finish")
    a = ap.parse_args()
    {"data": stage_data, "finetune": stage_finetune, "extras": stage_extras, "evaluate": stage_evaluate}[a.stage](a)
