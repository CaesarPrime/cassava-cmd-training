# %% [markdown]
# # Prediction of Cassava Mosaic Disease Using Machine Learning
# Training and evaluation pipeline (EfficientNet-B0 feature extractor + Support Vector Machine)
#
# Run this file in Google Colab with a GPU runtime (Runtime > Change runtime type > T4 GPU).
# Each "# %%" marks a cell. Running every cell from top to bottom produces:
#   results/metrics.json          all numbers needed for Section 4.7 of Chapter Four
#   results/*.csv                 the results tables
#   results/figures/*.png         training curves, confusion matrices, ROC curves
#   models/                       the trained model files used by the web application
#
# Nothing in this script invents results: every number is computed from the data.

# %% 1. Install extra packages and import libraries
# !pip -q install kaggle imbalanced-learn scikit-image

import os, json, time, hashlib, random, shutil, zipfile
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             f1_score, matthews_corrcoef, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)
import joblib

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

DATA_DIR = "/content/cassava"            # Kaggle dataset is extracted here
OUT = "/content/output"                  # everything produced is saved here
RES, FIG, MOD = f"{OUT}/results", f"{OUT}/results/figures", f"{OUT}/models"
for d in (RES, FIG, MOD): os.makedirs(d, exist_ok=True)

IMG_SIZE = 224
BATCH = 32
CLASS_CODES = ["CBB", "CBSD", "CGM", "CMD", "Healthy"]   # Kaggle label order 0..4
CMD_INDEX = 3
TIMINGS = {}
print("TensorFlow", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))

# %% 2. Download the Cassava Leaf Disease Classification dataset (Makerere University AI Lab, 2020)
# Before running: sign in to kaggle.com, open the competition page
# https://www.kaggle.com/competitions/cassava-leaf-disease-classification , click "Late Submission" /
# "I understand and accept" to accept the rules, then create an API token (Account > Create New Token)
# and upload the kaggle.json file when Colab asks for it.
if not os.path.exists(f"{DATA_DIR}/train.csv"):
    from google.colab import files  # noqa: E402  (Colab only)
    print("Upload kaggle.json"); files.upload()
    os.makedirs("/root/.kaggle", exist_ok=True)
    shutil.move("kaggle.json", "/root/.kaggle/kaggle.json"); os.chmod("/root/.kaggle/kaggle.json", 0o600)
    os.system("kaggle competitions download -c cassava-leaf-disease-classification -p /content")
    with zipfile.ZipFile("/content/cassava-leaf-disease-classification.zip") as z:
        for m in z.namelist():
            if m.startswith("train_images/") or m in ("train.csv", "label_num_to_disease_map.json"):
                z.extract(m, DATA_DIR)

df = pd.read_csv(f"{DATA_DIR}/train.csv")
df["path"] = DATA_DIR + "/train_images/" + df["image_id"]
print("Images listed:", len(df))
print(df["label"].value_counts().sort_index().rename(index=dict(enumerate(CLASS_CODES))))

# %% 3. Data cleaning: remove unreadable files and exact duplicates (MD5 hash)
def md5(p):
    with open(p, "rb") as f: return hashlib.md5(f.read()).hexdigest()

ok, hashes = [], []
for p in df["path"]:
    try:
        raw = tf.io.read_file(p); tf.io.decode_jpeg(raw)   # raises if corrupt
        ok.append(True); hashes.append(md5(p))
    except Exception:
        ok.append(False); hashes.append(None)
df["ok"], df["md5"] = ok, hashes
n_corrupt = int((~df["ok"]).sum())
df = df[df["ok"]]
n_dup = int(df.duplicated("md5").sum())
df = df.drop_duplicates("md5").reset_index(drop=True)
CLEANING = {"listed": int(len(df) + n_corrupt + n_dup), "corrupt_removed": n_corrupt,
            "duplicates_removed": n_dup, "remaining": int(len(df))}
print(CLEANING)

# %% 4. Stratified 70:15:15 split
train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED)
split_table = pd.DataFrame({
    "Training": train_df["label"].value_counts().sort_index(),
    "Validation": val_df["label"].value_counts().sort_index(),
    "Test": test_df["label"].value_counts().sort_index()}).rename(index=dict(enumerate(CLASS_CODES)))
split_table["Total"] = split_table.sum(axis=1); split_table.loc["Total"] = split_table.sum()
split_table.to_csv(f"{RES}/table_data_split.csv"); print(split_table)

# %% 5. tf.data pipelines: resize shorter side to 224, crop; augmentation for training only
AUTOTUNE = tf.data.AUTOTUNE

def load(path):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    shape = tf.cast(tf.shape(img)[:2], tf.float32)
    scale = (IMG_SIZE * 1.15) / tf.reduce_min(shape)          # resize shorter side to ~258
    img = tf.image.resize(img, tf.cast(shape * scale, tf.int32))
    return img                                                 # float32, 0..255

def eval_map(path, label):
    img = load(path)
    img = tf.image.resize_with_crop_or_pad(img, IMG_SIZE, IMG_SIZE)   # centre crop
    return img, label

def blur3(img):
    k = tf.ones((3, 3, 3, 1)) / 9.0
    return tf.nn.depthwise_conv2d(img[None], k, [1, 1, 1, 1], "SAME")[0]

def train_map(path, label):
    img = load(path)
    # random resized crop: 70-100 % of the area
    frac = tf.sqrt(tf.random.uniform([], 0.70, 1.0))
    h = tf.cast(tf.cast(tf.shape(img)[0], tf.float32) * frac, tf.int32)
    w = tf.cast(tf.cast(tf.shape(img)[1], tf.float32) * frac, tf.int32)
    img = tf.image.random_crop(img, tf.stack([h, w, 3]))
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img = tf.image.random_flip_left_right(img); img = tf.image.random_flip_up_down(img)
    x = img / 255.0
    x = tf.image.random_brightness(x, 0.2); x = tf.image.random_contrast(x, 0.8, 1.2)
    x = tf.image.random_saturation(x, 0.8, 1.2); x = tf.image.random_hue(x, 0.05)
    x = tf.cond(tf.random.uniform([]) < 0.2, lambda: blur3(x), lambda: x)
    x = tf.cond(tf.random.uniform([]) < 0.2,
                lambda: x + tf.random.normal(tf.shape(x), 0.0, tf.random.uniform([], 0.0, 0.02)), lambda: x)
    return tf.clip_by_value(x, 0.0, 1.0) * 255.0, label

rotate = tf.keras.layers.RandomRotation(30 / 360, fill_mode="reflect")   # +/- 30 degrees

def make_ds(frame, training):
    ds = tf.data.Dataset.from_tensor_slices((frame["path"].values, frame["label"].values))
    if training:
        ds = ds.shuffle(len(frame), seed=SEED).map(train_map, num_parallel_calls=AUTOTUNE).batch(BATCH)
        ds = ds.map(lambda x, y: (rotate(x, training=True), y), num_parallel_calls=AUTOTUNE)
    else:
        ds = ds.map(eval_map, num_parallel_calls=AUTOTUNE).batch(BATCH)
    return ds.prefetch(AUTOTUNE)

train_ds, val_ds, test_ds = make_ds(train_df, True), make_ds(val_df, False), make_ds(test_df, False)
train_eval_ds = make_ds(train_df, False)          # un-augmented, for feature extraction
y_train, y_val, y_test = train_df["label"].values, val_df["label"].values, test_df["label"].values

# class weights  w_c = N / (K * N_c)   (Equation 3.2)
counts = np.bincount(y_train, minlength=5)
CLASS_WEIGHT = {c: len(y_train) / (5 * counts[c]) for c in range(5)}
print("Class weights:", {CLASS_CODES[c]: round(w, 3) for c, w in CLASS_WEIGHT.items()})

# %% 6. Helper: macro-F1 early stopping on the validation set
class MacroF1Stopper(tf.keras.callbacks.Callback):
    def __init__(self, ds, y, patience=5):
        super().__init__(); self.ds, self.y, self.patience = ds, y, patience
        self.best, self.wait, self.best_w, self.history = -1, 0, None, []
    def on_epoch_end(self, epoch, logs=None):
        pred = np.argmax(self.model.predict(self.ds, verbose=0), axis=1)
        f1 = f1_score(self.y, pred, average="macro"); self.history.append(f1)
        print(f"  val macro-F1: {f1:.4f}")
        if f1 > self.best: self.best, self.wait, self.best_w = f1, 0, self.model.get_weights()
        else:
            self.wait += 1
            if self.wait >= self.patience: self.model.stop_training = True
    def on_train_end(self, logs=None):
        if self.best_w is not None: self.model.set_weights(self.best_w)

def build_and_finetune(name, base_fn, preprocess=None, phase1_epochs=5, phase2_epochs=30):
    """Two-phase fine-tuning described in Section 3.4.3 (feature extraction module)."""
    inp = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = preprocess(inp) if preprocess else inp
    base = base_fn(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False
    x = base(x, training=False)
    feat = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.3)(feat)
    out = tf.keras.layers.Dense(5, activation="softmax")(x)
    model = tf.keras.Model(inp, out, name=name)
    hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": [], "val_macro_f1": []}
    t0 = time.time()
    # Phase 1: train the new head only
    model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", ["accuracy"])
    cb1 = MacroF1Stopper(val_ds, y_val, patience=phase1_epochs)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=phase1_epochs, class_weight=CLASS_WEIGHT, callbacks=[cb1])
    # Phase 2: unfreeze roughly the last third of the base, keep BatchNorm frozen
    base.trainable = True
    cut = int(len(base.layers) * 2 / 3)
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= cut and not isinstance(layer, tf.keras.layers.BatchNormalization)
    steps = phase2_epochs * len(train_ds)
    lr = tf.keras.optimizers.schedules.CosineDecay(1e-5, steps)
    model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", ["accuracy"])
    cb2 = MacroF1Stopper(val_ds, y_val, patience=5)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=phase2_epochs, class_weight=CLASS_WEIGHT, callbacks=[cb2])
    for h in (h1, h2):
        for k in ("loss", "accuracy", "val_loss", "val_accuracy"): hist[k] += h.history[k]
    hist["val_macro_f1"] = cb1.history + cb2.history
    hist["phase1_epochs"] = len(h1.history["loss"])
    TIMINGS[f"{name}_finetune_minutes"] = round((time.time() - t0) / 60, 1)
    extractor = tf.keras.Model(model.input, model.get_layer("gap").output, name=f"{name}_extractor")
    return model, extractor, hist

# %% 7. Fine-tune EfficientNet-B0 (input pixels 0-255; normalisation is built into Keras EfficientNet)
effnet, effnet_extractor, effnet_hist = build_and_finetune("efficientnetb0", tf.keras.applications.EfficientNetB0)
json.dump(effnet_hist, open(f"{RES}/effnet_training_history.json", "w"))

def plot_history(h, path, title):
    ep = np.arange(1, len(h["loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, h["accuracy"], label="Training accuracy"); ax[0].plot(ep, h["val_accuracy"], label="Validation accuracy")
    ax[0].plot(ep, h["val_macro_f1"], label="Validation macro F1", ls="--")
    ax[1].plot(ep, h["loss"], label="Training loss"); ax[1].plot(ep, h["val_loss"], label="Validation loss")
    for a in ax:
        a.axvline(h["phase1_epochs"] + 0.5, color="grey", ls=":"); a.set_xlabel("Epoch"); a.legend(); a.grid(alpha=0.3)
    ax[0].set_title("Accuracy and macro F1"); ax[1].set_title("Loss"); fig.suptitle(title)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)

plot_history(effnet_hist, f"{FIG}/fig_training_curves_efficientnet.png", "Fine-tuning of EfficientNet-B0")

# %% 8. Extract 1,280-value deep feature vectors (global average pooling output)
def extract(extractor, ds):
    return extractor.predict(ds, verbose=1)

t0 = time.time()
F_train, F_val, F_test = extract(effnet_extractor, train_eval_ds), extract(effnet_extractor, val_ds), extract(effnet_extractor, test_ds)
TIMINGS["feature_extraction_minutes"] = round((time.time() - t0) / 60, 1)
np.savez_compressed(f"{OUT}/features_effnet_finetuned.npz", F_train=F_train, F_val=F_val, F_test=F_test,
                    y_train=y_train, y_val=y_val, y_test=y_test)
print("Feature shapes:", F_train.shape, F_val.shape, F_test.shape)

# %% 9. Metric helpers (Equations 3.5-3.10), McNemar's test and bootstrap confidence intervals
def multiclass_metrics(y, pred, proba):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_precision": p, "macro_recall": r, "macro_f1": f,
            "weighted_f1": f1_score(y, pred, average="weighted"), "mcc": matthews_corrcoef(y, pred),
            "macro_auc": roc_auc_score(label_binarize(y, classes=range(5)), proba, average="macro", multi_class="ovr")}

def binary_metrics(yb, predb, score):
    tn, fp, fn, tp = confusion_matrix(yb, predb, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": (tp + tn) / (tp + tn + fp + fn), "precision": prec, "recall": rec,
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "mcc": matthews_corrcoef(yb, predb), "auc": roc_auc_score(yb, score),
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)}

def mcnemar(y, pred_a, pred_b):
    a_ok, b_ok = pred_a == y, pred_b == y
    b, c = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    if b + c == 0: return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0}
    if b + c < 25:
        p = stats.binomtest(b, b + c, 0.5).pvalue; s = float(min(b, c))
    else:
        s = (abs(b - c) - 1) ** 2 / (b + c); p = stats.chi2.sf(s, 1)
    return {"b": b, "c": c, "statistic": float(s), "p_value": float(p)}

def bootstrap_ci(y, pred, n=1000):
    rng = np.random.default_rng(SEED); acc, f1, mcc = [], [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        acc.append(accuracy_score(y[i], pred[i])); f1.append(f1_score(y[i], pred[i], average="macro"))
        mcc.append(matthews_corrcoef(y[i], pred[i]))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"accuracy": q(acc), "macro_f1": q(f1), "mcc": q(mcc)}

def plot_cm(y, pred, path, title, labels=CLASS_CODES):
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Greys")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels); ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    return cm.tolist()

RESULTS = {"cleaning": CLEANING, "class_weights": {CLASS_CODES[c]: float(w) for c, w in CLASS_WEIGHT.items()},
           "multiclass": {}, "binary": {}, "per_class": {}, "mcnemar": {}, "bootstrap": {}, "efficiency": {}}
PREDS = {}

# %% 10. Baseline 1: end-to-end EfficientNet-B0 (softmax classifier)
P_soft = effnet.predict(test_ds, verbose=0)
PREDS["EfficientNet-B0 (softmax, end-to-end)"] = P_soft.argmax(1)
RESULTS["multiclass"]["EfficientNet-B0 (softmax, end-to-end)"] = multiclass_metrics(y_test, P_soft.argmax(1), P_soft)
RESULTS["binary"]["EfficientNet-B0 (softmax, end-to-end)"] = binary_metrics(
    (y_test == CMD_INDEX).astype(int), (P_soft.argmax(1) == CMD_INDEX).astype(int), P_soft[:, CMD_INDEX])

# %% 11. Proposed model: SVM on fine-tuned EfficientNet features, tuned by 5-fold grid search
# The search space is Table 3.8 of Chapter Three. To keep the search tractable on Colab, it is run on a
# stratified subset of 4,000 training feature vectors; the best setting is then refitted on all training data.
SUB = 4000
sub_idx, _ = train_test_split(np.arange(len(y_train)), train_size=SUB, stratify=y_train, random_state=SEED)
pipe = Pipeline([("scaler", StandardScaler()), ("pca", "passthrough"), ("svm", SVC())])
C_VALUES = [0.01, 0.1, 1, 10, 100, 1000]
grid = [
    {"svm__kernel": ["linear"], "svm__C": C_VALUES, "svm__class_weight": [None, "balanced"],
     "pca": ["passthrough", PCA(0.95, random_state=SEED)]},
    {"svm__kernel": ["rbf"], "svm__C": C_VALUES, "svm__gamma": ["scale", 1e-4, 1e-3, 1e-2, 1e-1],
     "svm__class_weight": [None, "balanced"], "pca": ["passthrough", PCA(0.95, random_state=SEED)]},
]
t0 = time.time()
gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1, verbose=1)
gs.fit(F_train[sub_idx], y_train[sub_idx])
TIMINGS["svm_grid_search_minutes"] = round((time.time() - t0) / 60, 1)
best = {k: (str(v) if not isinstance(v, (int, float, str, type(None))) else v) for k, v in gs.best_params_.items()}
RESULTS["svm_best_params"] = best; RESULTS["svm_best_cv_macro_f1"] = float(gs.best_score_)
pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]] \
  .sort_values("rank_test_score").head(20).to_csv(f"{RES}/table_svm_grid_top20.csv", index=False)
print("Best SVM settings:", best, "CV macro-F1:", round(gs.best_score_, 4))

def fit_svm(params, X, y):
    p = Pipeline([("scaler", StandardScaler()), ("pca", "passthrough"), ("svm", SVC(probability=True, random_state=SEED))])
    from sklearn.base import clone
    p.set_params(**{k: clone(v) if hasattr(v, "get_params") else v for k, v in params.items()})
    t = time.time(); p.fit(X, y); return p, time.time() - t

svm_cw, t_cw = fit_svm(gs.best_params_, F_train, y_train)

# Alternative imbalance strategy: SMOTE on the training features (Section 3.4.3), compared on the validation set
from imblearn.over_sampling import SMOTE
params_smote = dict(gs.best_params_); params_smote["svm__class_weight"] = None
Xs, ys = SMOTE(random_state=SEED).fit_resample(F_train, y_train)
svm_smote, t_sm = fit_svm(params_smote, Xs, ys)
f1_cw = f1_score(y_val, svm_cw.predict(F_val), average="macro")
f1_sm = f1_score(y_val, svm_smote.predict(F_val), average="macro")
RESULTS["imbalance_strategy_val_macro_f1"] = {"class_weight_or_grid_choice": float(f1_cw), "smote": float(f1_sm)}
svm_final = svm_cw if f1_cw >= f1_sm else svm_smote
RESULTS["imbalance_strategy_chosen"] = "class weighting / grid choice" if f1_cw >= f1_sm else "SMOTE"
TIMINGS["svm_final_fit_seconds"] = round(t_cw if f1_cw >= f1_sm else t_sm, 1)
print(RESULTS["imbalance_strategy_val_macro_f1"], "->", RESULTS["imbalance_strategy_chosen"])

P_svm = svm_final.predict_proba(F_test); pred_svm = P_svm.argmax(1)
NAME = "EfficientNet-B0 + SVM (proposed)"
PREDS[NAME] = pred_svm
RESULTS["multiclass"][NAME] = multiclass_metrics(y_test, pred_svm, P_svm)
rep = classification_report(y_test, pred_svm, target_names=CLASS_CODES, output_dict=True, zero_division=0)
RESULTS["per_class"][NAME] = {c: rep[c] for c in CLASS_CODES}
rep2 = classification_report(y_test, P_soft.argmax(1), target_names=CLASS_CODES, output_dict=True, zero_division=0)
RESULTS["per_class"]["EfficientNet-B0 (softmax, end-to-end)"] = {c: rep2[c] for c in CLASS_CODES}
RESULTS["confusion_matrix_proposed"] = plot_cm(y_test, pred_svm, f"{FIG}/fig_confusion_matrix_proposed.png",
                                               "EfficientNet-B0 + SVM (test set)")
plot_cm(y_test, P_soft.argmax(1), f"{FIG}/fig_confusion_matrix_effnet_softmax.png", "EfficientNet-B0 softmax (test set)")

# Binary task: CMD versus all other classes, SVM trained on binary labels with the same settings
yb_train, yb_test = (y_train == CMD_INDEX).astype(int), (y_test == CMD_INDEX).astype(int)
svm_bin, _ = fit_svm(gs.best_params_, F_train, yb_train)
sb = svm_bin.predict_proba(F_test)[:, 1]
RESULTS["binary"][NAME] = binary_metrics(yb_test, (sb >= 0.5).astype(int), sb)
plot_cm(yb_test, (sb >= 0.5).astype(int), f"{FIG}/fig_confusion_matrix_binary.png", "CMD versus non-CMD (test set)",
        labels=["Non-CMD", "CMD"])

# ROC curve of the binary task
fpr, tpr, _ = roc_curve(yb_test, sb); fpr2, tpr2, _ = roc_curve(yb_test, P_soft[:, CMD_INDEX])
fig, ax = plt.subplots(figsize=(4.8, 4.4))
ax.plot(fpr, tpr, label=f"EfficientNet-B0 + SVM (AUC = {RESULTS['binary'][NAME]['auc']:.3f})")
ax.plot(fpr2, tpr2, ls="--", label=f"EfficientNet-B0 softmax (AUC = {RESULTS['binary']['EfficientNet-B0 (softmax, end-to-end)']['auc']:.3f})")
ax.plot([0, 1], [0, 1], color="grey", ls=":"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curve: CMD versus non-CMD"); ax.legend(loc="lower right"); fig.tight_layout()
fig.savefig(f"{FIG}/fig_roc_binary.png", dpi=200); plt.close(fig)

# %% 12. Other baselines (Section 3.4.3, model evaluation module)
SMALL_GRID = [{"svm__kernel": ["rbf"], "svm__C": [1, 10, 100], "svm__gamma": ["scale"], "svm__class_weight": ["balanced"]},
              {"svm__kernel": ["linear"], "svm__C": [0.1, 1], "svm__class_weight": ["balanced"]}]

def tuned_svm(Xtr, ytr):
    g = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("pca", "passthrough"), ("svm", SVC())]), SMALL_GRID,
                     scoring="f1_macro", cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
    idx, _ = train_test_split(np.arange(len(ytr)), train_size=min(SUB, len(ytr) - 5), stratify=ytr, random_state=SEED)
    g.fit(Xtr[idx], ytr[idx]); m, _ = fit_svm(g.best_params_, Xtr, ytr); return m

def add_result(name, model, Xte):
    proba = model.predict_proba(Xte); pred = proba.argmax(1); PREDS[name] = pred
    RESULTS["multiclass"][name] = multiclass_metrics(y_test, pred, proba)
    RESULTS["binary"][name] = binary_metrics(yb_test, (pred == CMD_INDEX).astype(int), proba[:, CMD_INDEX])

# 12a ImageNet (not fine-tuned) EfficientNet-B0 features + SVM
inp = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
imnet = tf.keras.Model(inp, tf.keras.layers.GlobalAveragePooling2D()(
    tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet")(inp, training=False)))
G_train, G_test = extract(imnet, train_eval_ds), extract(imnet, test_ds)
add_result("ImageNet EfficientNet-B0 features + SVM", tuned_svm(G_train, y_train), G_test)

# 12b Random forest and k-nearest neighbours on the fine-tuned EfficientNet features
rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED).fit(F_train, y_train)
add_result("EfficientNet-B0 features + Random forest", rf, F_test)
knn_g = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())]),
                     {"knn__n_neighbors": [3, 5, 7, 9, 11]}, scoring="f1_macro", cv=5, n_jobs=-1).fit(F_train, y_train)
add_result("EfficientNet-B0 features + k-nearest neighbours", knn_g.best_estimator_, F_test)

# 12c Fine-tuned ResNet50 features + SVM (shorter second phase to save time)
resnet, resnet_extractor, resnet_hist = build_and_finetune(
    "resnet50", tf.keras.applications.ResNet50, preprocess=tf.keras.applications.resnet50.preprocess_input, phase2_epochs=10)
R_train, R_test = extract(resnet_extractor, train_eval_ds), extract(resnet_extractor, test_ds)
add_result("ResNet50 features + SVM", tuned_svm(R_train, y_train), R_test)

# 12d Hand-crafted colour and texture features + SVM
from skimage.feature import graycomatrix, graycoprops
def handcrafted(frame):
    rows = []
    for p in frame["path"]:
        img = eval_map(p, 0)[0].numpy().astype(np.uint8)
        hsv = tf.image.rgb_to_hsv(img / 255.0).numpy()
        hist = np.concatenate([np.histogram(hsv[..., c], bins=32, range=(0, 1))[0] for c in range(3)]) / (IMG_SIZE ** 2)
        mom = np.concatenate([img.reshape(-1, 3).mean(0), img.reshape(-1, 3).std(0), stats.skew(img.reshape(-1, 3), axis=0)])
        gray = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.uint8)
        glcm = graycomatrix(gray // 4, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=64, symmetric=True, normed=True)
        tex = np.concatenate([graycoprops(glcm, k).ravel() for k in
                              ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")])
        rows.append(np.concatenate([hist, mom, tex]))
    return np.array(rows)
H_train, H_test = handcrafted(train_df), handcrafted(test_df)
add_result("Hand-crafted colour and texture features + SVM", tuned_svm(H_train, y_train), H_test)

# %% 13. Statistical comparison, confidence intervals and results tables
for other in PREDS:
    if other != NAME: RESULTS["mcnemar"][f"{NAME} vs {other}"] = mcnemar(y_test, PREDS[NAME], PREDS[other])
RESULTS["bootstrap"][NAME] = bootstrap_ci(y_test, PREDS[NAME])
RESULTS["bootstrap"]["EfficientNet-B0 (softmax, end-to-end)"] = bootstrap_ci(y_test, PREDS["EfficientNet-B0 (softmax, end-to-end)"])

pct = lambda v: round(100 * v, 2)
mt = pd.DataFrame({k: {"Accuracy (%)": pct(v["accuracy"]), "Balanced accuracy (%)": pct(v["balanced_accuracy"]),
                       "Macro precision (%)": pct(v["macro_precision"]), "Macro recall (%)": pct(v["macro_recall"]),
                       "Macro F1 (%)": pct(v["macro_f1"]), "MCC": round(v["mcc"], 4), "Macro AUC": round(v["macro_auc"], 4)}
                   for k, v in RESULTS["multiclass"].items()}).T
mt.to_csv(f"{RES}/table_multiclass_results.csv"); print(mt)
bt = pd.DataFrame({k: {"Accuracy (%)": pct(v["accuracy"]), "Precision (%)": pct(v["precision"]), "Recall (%)": pct(v["recall"]),
                       "Specificity (%)": pct(v["specificity"]), "F1 (%)": pct(v["f1"]), "MCC": round(v["mcc"], 4),
                       "AUC": round(v["auc"], 4)} for k, v in RESULTS["binary"].items()}).T
bt.to_csv(f"{RES}/table_binary_results.csv"); print(bt)
pc = pd.DataFrame({c: {"Precision (%)": pct(RESULTS["per_class"][NAME][c]["precision"]),
                       "Recall (%)": pct(RESULTS["per_class"][NAME][c]["recall"]),
                       "F1 (%)": pct(RESULTS["per_class"][NAME][c]["f1-score"]),
                       "Support": int(RESULTS["per_class"][NAME][c]["support"])} for c in CLASS_CODES}).T
pc.to_csv(f"{RES}/table_per_class_proposed.csv"); print(pc)

# %% 14. Computational efficiency (CPU inference time per image)
effnet_extractor.save(f"{MOD}/effnet_feature_extractor.keras")
joblib.dump(svm_final, f"{MOD}/svm_pipeline.joblib")
size_mb = lambda p: round(os.path.getsize(p) / 1e6, 2)
with tf.device("/CPU:0"):
    imgs = [eval_map(p, 0)[0].numpy() for p in test_df["path"].values[:200]]
    effnet_extractor.predict(np.stack(imgs[:2]), verbose=0)         # warm-up
    t0 = time.time()
    for im in imgs: svm_final.predict_proba(effnet_extractor.predict(im[None], verbose=0))
    cpu_ms = (time.time() - t0) / len(imgs) * 1000
RESULTS["efficiency"] = {"efficientnet_params": int(effnet_extractor.count_params()),
                         "extractor_file_mb": size_mb(f"{MOD}/effnet_feature_extractor.keras"),
                         "svm_file_mb": size_mb(f"{MOD}/svm_pipeline.joblib"),
                         "cpu_inference_ms_per_image": round(cpu_ms, 1), "timings": TIMINGS}
print(RESULTS["efficiency"])

# %% 15. Optional: external test on the Divyanth et al. (2021) Mendeley dataset (CMD versus non-CMD)
# Download it from https://doi.org/10.17632/3832tx2cb2.1 , unzip to EXTERNAL_DIR, and edit the folder mapping below
# so that each folder name maps to 1 (CMD / cassava mosaic virus) or 0 (healthy / bacterial blight).
EXTERNAL_DIR = "/content/external"
FOLDER_TO_CMD = {"Cassava Mosaic Virus": 1, "Healthy": 0, "Cassava Bacterial Blight": 0}   # edit to match folder names
if os.path.isdir(EXTERNAL_DIR):
    paths, yb_ext = [], []
    for folder, lab in FOLDER_TO_CMD.items():
        d = os.path.join(EXTERNAL_DIR, folder)
        for f in os.listdir(d) if os.path.isdir(d) else []:
            if f.lower().endswith((".jpg", ".jpeg", ".png")): paths.append(os.path.join(d, f)); yb_ext.append(lab)
    if paths:
        ext_df = pd.DataFrame({"path": paths, "label": 0})
        E_feat = extract(effnet_extractor, make_ds(ext_df, False))
        s = svm_bin.predict_proba(E_feat)[:, 1]
        RESULTS["external_binary"] = binary_metrics(np.array(yb_ext), (s >= 0.5).astype(int), s)
        print("External test:", RESULTS["external_binary"])

# %% 16. Save everything and download
joblib.dump(svm_bin, f"{MOD}/svm_binary_pipeline.joblib")
info = {"class_codes": CLASS_CODES, "cmd_index": CMD_INDEX, "confidence_threshold": 0.6, "image_size": IMG_SIZE,
        "backbone": "EfficientNet-B0", "classifier": "SVM", "svm_params": best,
        "test_macro_f1": RESULTS["multiclass"][NAME]["macro_f1"], "version": time.strftime("%Y.%m.%d")}
json.dump(info, open(f"{MOD}/model_info.json", "w"), indent=2)

def to_py(o):
    if isinstance(o, dict): return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o
json.dump(to_py(RESULTS), open(f"{RES}/metrics.json", "w"), indent=2)
shutil.make_archive("/content/cassava_cmd_output", "zip", OUT)
print("Done. Download /content/cassava_cmd_output.zip (results + models).")
try:
    from google.colab import files
    files.download("/content/cassava_cmd_output.zip")
except Exception:
    pass
