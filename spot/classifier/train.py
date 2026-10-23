#!/usr/bin/env python3
"""Train CNN + Transformer + LSTM spot-crossing classifier.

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
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Add,
    BatchNormalization,
    Conv1D,
    Dense,
    Dropout,
    Input,
    LayerNormalization,
    LSTM,
    MultiHeadAttention,
)
from tensorflow.keras.optimizers import AdamW

from spot_common import SEQ_LEN, SinusoidalPositionalEncoding, classifier_window

D_MODEL = 64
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


def transformer_block(x, dropout: float = 0.1):
    attn = MultiHeadAttention(num_heads=4, key_dim=D_MODEL // 4, dropout=dropout)(x, x)
    x = LayerNormalization()(Add()([x, Dropout(dropout)(attn)]))
    ff = Dense(D_MODEL * 2, activation="relu")(x)
    ff = Dense(D_MODEL)(Dropout(dropout)(ff))
    return LayerNormalization()(Add()([x, ff]))


def build_model(seq_len: int = SEQ_LEN) -> Model:
    x_in = Input(shape=(seq_len, 2))
    x = BatchNormalization()(Conv1D(D_MODEL, 9, padding="same", activation="relu")(x_in))
    x = BatchNormalization()(Conv1D(D_MODEL, 5, padding="same", activation="relu")(x))
    x = SinusoidalPositionalEncoding(D_MODEL)(x)
    x = transformer_block(x)
    x = transformer_block(x)
    x = LSTM(D_MODEL, dropout=0.1)(x)
    x = Dense(D_MODEL, activation="relu")(x)
    out = Dense(1, activation="sigmoid")(x)
    return Model(x_in, out, name="cnn_transformer_lstm")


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
        X.append(classifier_window(row["name"])[0])
        y.append(int(row[LABEL]))
        radius = row.get("spot0_radius_deg", 0)
        radius = 0.0 if pd.isna(radius) else float(radius)
        edge_w.append(1.5 if row["level"] >= 4 or radius >= 10 else 1.0)

    X = np.stack(X).astype(np.float32)
    y = np.array(y)
    edge_w = np.array(edge_w, dtype=np.float32)

    X, _, y, _, edge_w, _ = train_test_split(
        X, y, edge_w, test_size=0.2, random_state=SEED, stratify=y
    )
    X_tr, X_val, y_tr, y_val, w_tr, _ = train_test_split(
        X, y, edge_w, test_size=0.15, random_state=SEED, stratify=y
    )
    print(f"train={len(y_tr)}  val={len(y_val)}  levels=0~{LEVEL_MAX}")

    # Classes are nearly balanced. Keep only the hard-example weight.
    # Focal alpha would down-weight the positive class on top of that.
    sample_w = w_tr

    model = build_model()
    model.compile(
        optimizer=AdamW(learning_rate=3e-4, weight_decay=1e-4, clipnorm=1.0),
        loss=tf.keras.losses.BinaryFocalCrossentropy(
            apply_class_balancing=False, gamma=2.0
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
    threshold, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f1 = f1_score(y_val, (probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, threshold = f1, round(float(t), 3)
    chosen = (probs >= threshold).astype(int)
    print(
        f"threshold = {threshold:.3f}  "
        f"(val F1 = {best_f1:.3f}  "
        f"P = {precision_score(y_val, chosen, zero_division=0):.3f}  "
        f"R = {recall_score(y_val, chosen, zero_division=0):.3f})"
    )

    model.save(out)
    with open(out.replace(".keras", "_config.json"), "w") as f:
        json.dump(
            {
                "label": LABEL,
                "level_max": LEVEL_MAX,
                "threshold": threshold,
                "threshold_metric": "val_f1",
                "arch": "cnn_transformer_lstm",
                "preprocess": "transit_center_zscore",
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
