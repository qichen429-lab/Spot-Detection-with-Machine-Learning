"""Shared helpers for classifier eval / saliency / calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "best_model.keras"
CONFIG_PATH = ROOT / "best_model_config.json"
META_PATH = ROOT / "dataset" / "metadata.csv"
LC_DIR = ROOT / "dataset" / "lightcurves"
MASK_DIR = ROOT / "dataset" / "masks"

SEQ_LEN = 200
SEED = 42


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def load_classifier(path: Path = MODEL_PATH):
    return tf.keras.models.load_model(path, compile=False)


def preprocess_flux(flux: np.ndarray) -> tuple[np.ndarray, int]:
    """Median-norm, scale, roll deepest dip to centre. Returns (T,2) and roll shift."""
    x = flux.astype(np.float32)
    x = (x / np.median(x) - 1.0) * 1000.0
    shift = len(x) // 2 - int(np.argmin(x))
    x = np.roll(x, shift)
    return np.stack([x, np.gradient(x).astype(np.float32)], axis=-1), shift


def load_flux_mask(name: str) -> tuple[np.ndarray, np.ndarray]:
    lc = pd.read_csv(LC_DIR / f"{name}.csv")
    flux = lc["flux_noisy"].values.astype(np.float32)
    mask_path = MASK_DIR / f"{name}.npy"
    mask = np.load(mask_path).astype(bool) if mask_path.exists() else np.zeros(len(flux), bool)
    return flux, mask


def pad_batch(seqs: list[np.ndarray]) -> np.ndarray:
    return pad_sequences(seqs, maxlen=SEQ_LEN, padding="post", dtype="float32")


def test_dataframe(cfg: dict | None = None) -> pd.DataFrame:
    """Held-out 20% test split (same protocol as predict.py / export_error_examples)."""
    cfg = cfg or load_config()
    label = cfg["label"]
    level_max = int(cfg.get("level_max", 10))
    meta = pd.read_csv(META_PATH)
    meta = meta[meta.level <= level_max].reset_index(drop=True)
    _, test_idx = train_test_split(
        np.arange(len(meta)),
        test_size=0.2,
        random_state=SEED,
        stratify=meta[label].values,
    )
    return meta.iloc[test_idx].copy().reset_index(drop=True)


def train_val_test_indices(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce train.py splits: 80/20 then 85/15 of the 80%."""
    idx = np.arange(len(y))
    trainval, test = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)
    tr, val = train_test_split(
        trainval, test_size=0.15, random_state=SEED, stratify=y[trainval]
    )
    return tr, val, test


def predict_probs(model, names: list[str] | pd.Series) -> np.ndarray:
    X = []
    for name in names:
        flux, _ = load_flux_mask(name)
        x, _ = preprocess_flux(flux)
        X.append(x)
    X = pad_batch(X)
    return model.predict(X, verbose=0).flatten()


def score_with_preds(df: pd.DataFrame, model, cfg: dict) -> pd.DataFrame:
    out = df.copy()
    out["prob"] = predict_probs(model, out["name"])
    out["pred"] = (out["prob"] >= float(cfg["threshold"])).astype(int)
    out["y_true"] = out[cfg["label"]].astype(int)
    return out
