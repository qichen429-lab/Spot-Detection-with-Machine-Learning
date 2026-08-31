"""Prepare light curves + mask labels for U-Net training."""

from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.sequence import pad_sequences

PROJECT = Path(__file__).resolve().parent.parent
DATASET = PROJECT / "dataset"
MASKS = DATASET / "masks"

MAX_LEN = 200
FLUX_SCALE = 1000


def roll_amount(flux):
    return len(flux) // 2 - int(np.argmin(flux))


def normalize_flux(flux):
    """Median-normalize, scale, roll deepest dip to center."""
    flux = np.asarray(flux, dtype=np.float32)
    flux = flux / np.median(flux) - 1.0
    flux = flux * FLUX_SCALE
    return np.roll(flux, roll_amount(flux))


def load_mask(name, dataset_dir=DATASET):
    """Load dedicated mask from dataset/masks/{name}.npy (source of truth)."""
    path = Path(dataset_dir) / "masks" / f"{name}.npy"
    return np.load(path).astype(np.float32)


def preprocess_series(flux, mask):
    """Normalize flux and roll mask by the same amount."""
    flux = np.asarray(flux, dtype=np.float32)
    mask = np.asarray(mask)
    flux = flux / np.median(flux) - 1.0
    flux = flux * FLUX_SCALE
    roll = roll_amount(flux)
    return np.roll(flux, roll), np.roll(mask, roll)


def load_segmentation_data(dataset_dir=DATASET, max_level=5):
    """Return X (flux + gradient), Y (0/1 mask), and metadata."""
    meta = pd.read_csv(dataset_dir / "metadata.csv")
    meta = meta[meta["level"] <= max_level].reset_index(drop=True)
    lc_dir = dataset_dir / "lightcurves"

    feat_list, mask_list = [], []
    for _, row in meta.iterrows():
        lc = pd.read_csv(lc_dir / f"{row['name']}.csv")
        mask = load_mask(row["name"], dataset_dir)
        flux, mask = preprocess_series(lc["flux_noisy"].values, mask)
        feat_list.append(np.stack([flux, np.gradient(flux)], axis=-1))
        mask_list.append((mask == 1).astype(np.float32))

    pad = dict(maxlen=MAX_LEN, padding="post", truncating="post", dtype="float32")
    x = pad_sequences(feat_list, **pad)
    y = pad_sequences(mask_list, **pad)[..., np.newaxis]
    return x, y, meta


if __name__ == "__main__":
    x, y, meta = load_segmentation_data()
    print(f"samples: {len(meta)}, X: {x.shape}, Y: {y.shape}")
