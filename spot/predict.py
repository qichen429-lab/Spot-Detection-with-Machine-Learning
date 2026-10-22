import json

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences

SEQ_LEN = 200
SEED = 42

MODEL_PATH = "best_model.keras"
LEVEL = 10

with open(MODEL_PATH.replace(".keras", "_config.json")) as f:
    cfg = json.load(f)
threshold = float(cfg["threshold"])
label = cfg["label"]

train_level_max = int(cfg.get("level_max", LEVEL))

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print(
    f"model={MODEL_PATH}  arch={cfg.get('arch', '?')}  "
    f"threshold={threshold:.3f}  eval LEVEL<={LEVEL}  (train split used level_max={train_level_max})"
)

df = pd.read_csv("dataset/metadata.csv")
df = df[df.level <= train_level_max].reset_index(drop=True)
_, test_idx = train_test_split(
    np.arange(len(df)), test_size=0.2, random_state=SEED, stratify=df[label].values
)
df = df.iloc[test_idx].copy()
df = df[df.level <= LEVEL].reset_index(drop=True)

X = []
for name in df["name"]:
    lc = pd.read_csv(f"dataset/lightcurves/{name}.csv")
    flux = lc["flux_noisy"].values.astype(np.float32)
    flux = (flux / np.median(flux) - 1.0) * 1000.0
    flux = np.roll(flux, len(flux) // 2 - int(np.argmin(flux)))
    grad = np.gradient(flux).astype(np.float32)
    X.append(np.stack([flux, grad], axis=-1))

X = pad_sequences(X, maxlen=SEQ_LEN, padding="post", dtype="float32")
df["prob"] = model.predict(X, verbose=0).flatten()
df["pred"] = (df["prob"] >= threshold).astype(int)


def show(title, part):
    y_true = part[label].astype(int).values
    y_pred = part["pred"].values
    print(f"\n=== {title}  (n={len(part)}) ===")
    print(f"accuracy={accuracy_score(y_true, y_pred):.2%}")
    print(classification_report(y_true, y_pred))
    print(confusion_matrix(y_true, y_pred))


show(f"levels <= {LEVEL}", df)
show(f"level == {LEVEL}", df[df.level == LEVEL])
