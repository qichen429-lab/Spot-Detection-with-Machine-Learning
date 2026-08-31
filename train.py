#!/usr/bin/env python3
"""Train multi-scale CNN + TCN spot-crossing classifier.

  python train.py                 # -> best_model.keras + best_model_config.json
  python train.py --out my.keras  # custom output path
"""

from __future__ import annotations

import argparse
import json
import random

import numpy as np
import pandas as pd
import tensorflow as tf
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Activation,
    Add,
    BatchNormalization,
    Concatenate,
    Conv1D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    GlobalMaxPooling1D,
    Input,
    MaxPooling1D,
)
from tensorflow.keras.preprocessing.sequence import pad_sequences

SEQ_LEN = 200
LEVEL_MAX = 10
LABEL = "has_crossing"
BATCH_SIZE = 128
SEED = 42


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_model(path: str):
    return tf.keras.models.load_model(path, compile=False)


def build_model(seq_len: int = SEQ_LEN) -> Model:
    """Multi-scale CNN + residual dilated TCN (matches best_model.keras)."""
    x_in = Input(shape=(seq_len, 2))

    x = BatchNormalization()(Conv1D(48, 21, padding="same", activation="relu")(x_in))
    x = BatchNormalization()(Conv1D(48, 15, padding="same", activation="relu")(x))
    x = Dropout(0.1)(MaxPooling1D(2)(x))

    x = BatchNormalization()(Conv1D(96, 13, padding="same", activation="relu")(x))
    x = BatchNormalization()(Conv1D(96, 9, padding="same", activation="relu")(x))
    x = Dropout(0.1)(MaxPooling1D(2)(x))

    b1 = BatchNormalization()(Conv1D(64, 7, padding="same", activation="relu")(x))
    b2 = BatchNormalization()(Conv1D(64, 15, padding="same", activation="relu")(x))
    b3 = BatchNormalization()(Conv1D(64, 31, padding="same", activation="relu")(x))
    x = Concatenate()([b1, b2, b3])

    for dilation in [1, 2, 4, 8]:
        skip = BatchNormalization()(Conv1D(128, 1, padding="same")(x))
        h = BatchNormalization()(
            Conv1D(128, 9, padding="same", dilation_rate=dilation, activation="relu")(x)
        )
        h = BatchNormalization()(
            Conv1D(128, 9, padding="same", dilation_rate=dilation)(h)
        )
        x = Activation("relu")(Add()([h, skip]))

    x = Dropout(0.2)(MaxPooling1D(2)(x))

    h = Concatenate()([GlobalAveragePooling1D()(x), GlobalMaxPooling1D()(x)])
    h = Dropout(0.25)(Dense(128, activation="relu")(h))
    h = Dense(64, activation="relu")(h)
    out = Dense(1, activation="sigmoid")(h)
    return Model(x_in, out, name="multiscale_tcn")


def main(out: str = "best_model.keras") -> None:
    set_seeds()

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.set_visible_devices(gpus[0], "GPU")
        print(f"device: GPU / Apple Metal ({gpus[0].name})")
    else:
        print("device: CPU (no Metal GPU, use: conda activate tf-metal)")

    df = pd.read_csv("dataset/metadata.csv")
    df = df[df.level <= LEVEL_MAX]

    X, y, edge_w = [], [], []
    for _, row in df.iterrows():
        lc = pd.read_csv(f"dataset/lightcurves/{row['name']}.csv")
        flux = lc["flux_noisy"].values.astype(np.float32)
        flux = (flux / np.median(flux) - 1.0) * 1000.0
        flux = np.roll(flux, len(flux) // 2 - int(np.argmin(flux)))
        grad = np.gradient(flux).astype(np.float32)
        X.append(np.stack([flux, grad], axis=-1))
        y.append(int(row[LABEL]))
        edge_w.append(
            1.5 if row["level"] >= 4 or row.get("spot0_radius_deg", 0) >= 10 else 1.0
        )

    X = pad_sequences(X, maxlen=SEQ_LEN, padding="post", dtype="float32")
    y = np.array(y)
    edge_w = np.array(edge_w, dtype=np.float32)

    X, _, y, _, edge_w, _ = train_test_split(
        X, y, edge_w, test_size=0.2, random_state=SEED, stratify=y
    )
    X_tr, X_val, y_tr, y_val, w_tr, _ = train_test_split(
        X, y, edge_w, test_size=0.15, random_state=SEED, stratify=y
    )
    print(f"train={len(y_tr)}  val={len(y_val)}  levels=0~{LEVEL_MAX}")

    cw = class_weight.compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
    sample_w = np.array(
        [cw[l] * (2.0 if l == 1 else 1.0) * w_tr[i] for i, l in enumerate(y_tr)]
    )

    model = build_model()
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.BinaryFocalCrossentropy(
            apply_class_balancing=True, alpha=0.25, gamma=2.0
        ),
        metrics=["accuracy"],
    )
    model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        sample_weight=sample_w,
        epochs=50,
        batch_size=BATCH_SIZE,
        verbose=1,
        callbacks=[
            EarlyStopping("val_loss", patience=6, restore_best_weights=True),
            ReduceLROnPlateau("val_loss", factor=0.5, patience=3, min_lr=1e-5),
        ],
    )

    probs = model.predict(X_val, verbose=0).flatten()
    threshold, best_acc = 0.5, -1.0
    for t in np.linspace(0.02, 0.98, 97):
        acc = accuracy_score(y_val, (probs >= t).astype(int))
        if acc > best_acc:
            best_acc, threshold = acc, float(t)
    print(f"threshold = {threshold:.3f}  (val acc = {best_acc:.3f})")

    model.save(out)
    with open(out.replace(".keras", "_config.json"), "w") as f:
        json.dump(
            {
                "label": LABEL,
                "level_max": LEVEL_MAX,
                "threshold": threshold,
                "arch": "multiscale_tcn",
            },
            f,
            indent=2,
        )
    print(f"saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="best_model.keras", help="output model path")
    args = parser.parse_args()
    main(out=args.out)
