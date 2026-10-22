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


@tf.keras.utils.register_keras_serializable(package="spot")
class SinusoidalPositionalEncoding(tf.keras.layers.Layer):
    """Add fixed sinusoidal positions so attention can tell cycle order."""

    def __init__(self, depth: int, **kwargs):
        super().__init__(**kwargs)
        self.depth = int(depth)

    def call(self, x):
        length = tf.shape(x)[1]
        depth = self.depth
        pos = tf.cast(tf.range(length)[:, None], tf.float32)
        i = tf.range(depth)
        exponent = tf.cast(2 * (i // 2), tf.float32) / tf.cast(depth, tf.float32)
        angles = pos * tf.pow(10000.0, -exponent)[None, :]
        even = tf.equal(i % 2, 0)
        pe = tf.where(even[None, :], tf.sin(angles), tf.cos(angles))
        return x + pe

    def get_config(self):
        config = super().get_config()
        config.update({"depth": self.depth})
        return config


def load_classifier(path: Path = MODEL_PATH):
    return tf.keras.models.load_model(path, compile=False)


def _standardize_channels(feat: np.ndarray) -> np.ndarray:
    """Z-score each channel. A flat channel becomes zeros."""
    out = np.empty_like(feat, dtype=np.float32)
    for c in range(feat.shape[-1]):
        col = feat[:, c].astype(np.float32)
        sd = float(col.std())
        out[:, c] = 0.0 if sd < 1e-6 else (col - float(col.mean())) / sd
    return out


def transit_center_index(
    flux: np.ndarray, in_transit: np.ndarray | None = None
) -> int:
    """Midpoint of the planetary transit, or the deepest sample if unknown."""
    n = len(flux)
    if in_transit is not None:
        mask = np.asarray(in_transit).astype(bool).ravel()
        if mask.size == n and bool(mask.any()):
            idx = np.flatnonzero(mask)
            return int((int(idx[0]) + int(idx[-1])) // 2)
    return int(np.argmin(flux))


def active_preprocess(cfg: dict | None = None) -> str:
    """Which window the saved classifier was trained on."""
    cfg = load_config() if cfg is None else cfg
    return str(cfg.get("preprocess", "legacy_pad"))


def legacy_preprocess_flux(flux: np.ndarray) -> tuple[np.ndarray, int]:
    """79% model: median-norm, roll the deepest sample to centre. Length unchanged."""
    x = np.asarray(flux, dtype=np.float32)
    med = float(np.median(x))
    if not np.isfinite(med) or med == 0.0:
        med = 1.0
    x = (x / med - 1.0) * 1000.0
    shift = len(x) // 2 - int(np.argmin(x))
    x = np.roll(x, shift)
    return np.stack([x, np.gradient(x).astype(np.float32)], axis=-1), int(shift)


def aligned_preprocess_flux(
    flux: np.ndarray,
    in_transit: np.ndarray | None = None,
    seq_len: int = SEQ_LEN,
) -> tuple[np.ndarray, int]:
    """Centre the transit, crop to seq_len, then z-score each channel."""
    x = np.asarray(flux, dtype=np.float32)
    med = float(np.median(x))
    if not np.isfinite(med) or med == 0.0:
        med = 1.0
    x = (x / med - 1.0) * 1000.0
    shift = len(x) // 2 - transit_center_index(x, in_transit)
    x = np.roll(x, shift)
    feat = np.stack([x, np.gradient(x).astype(np.float32)], axis=-1)
    if feat.shape[0] >= seq_len:
        return _standardize_channels(center_window(feat, seq_len)), int(shift)
    return center_window(_standardize_channels(feat), seq_len), int(shift)


def preprocess_flux(
    flux: np.ndarray,
    in_transit: np.ndarray | None = None,
    seq_len: int = SEQ_LEN,
) -> tuple[np.ndarray, int]:
    """Window for the classifier named in best_model_config.json."""
    if active_preprocess() == "transit_center_zscore":
        return aligned_preprocess_flux(flux, in_transit, seq_len)
    return legacy_preprocess_flux(flux)


def classifier_window(name: str, seq_len: int = SEQ_LEN) -> tuple[np.ndarray, int]:
    """Load one synthetic light curve and build the classifier window."""
    lc = pd.read_csv(LC_DIR / f"{name}.csv")
    flux = lc["flux_noisy"].to_numpy()
    if active_preprocess() == "transit_center_zscore":
        in_transit = lc["in_transit"].to_numpy() if "in_transit" in lc.columns else None
        return aligned_preprocess_flux(flux, in_transit, seq_len)
    feat, shift = legacy_preprocess_flux(flux)
    window = pad_sequences([feat], maxlen=seq_len, padding="post", dtype="float32")[0]
    return window, int(shift)


def center_window(seq: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Crop/pad a (T, C) series so length == seq_len, keeping the centre.

    Kepler transit cuts are often >> SEQ_LEN. pad_sequences keeps one end and
    drops the rolled mid-transit — use this instead.
    """
    x = np.asarray(seq, dtype=np.float32)
    t = x.shape[0]
    if t == seq_len:
        return x
    if t > seq_len:
        start = (t - seq_len) // 2
        return x[start : start + seq_len]
    pad = seq_len - t
    left = pad // 2
    right = pad - left
    return np.pad(x, ((left, right), (0, 0)), mode="constant")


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
    if len(names) == 0:
        return np.zeros(0, dtype=np.float32)
    X = np.stack([classifier_window(name)[0] for name in names]).astype(np.float32)
    return model.predict(X, verbose=0).flatten()


def score_with_preds(df: pd.DataFrame, model, cfg: dict) -> pd.DataFrame:
    out = df.copy()
    out["prob"] = predict_probs(model, out["name"])
    out["pred"] = (out["prob"] >= float(cfg["threshold"])).astype(int)
    out["y_true"] = out[cfg["label"]].astype(int)
    return out
