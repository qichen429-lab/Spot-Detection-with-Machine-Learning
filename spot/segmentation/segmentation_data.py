"""Prepare light curves + mask labels for U-Net training."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
DATASET = PROJECT / "dataset"
MASKS = DATASET / "masks"

MAX_LEN = 200
FLUX_SCALE = 1000
# Light Gaussian noise on flux channel (scaled units); domain-gap regularizer
NOISE_SIGMA = 0.15
# Random amplitude scale on train batches so U-Net sees Kepler-shallow depths
AMP_SCALE_RANGE = (0.15, 1.15)

sys.path.insert(0, str(PROJECT))
from spot_common import center_window  # noqa: E402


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


def center_window_1d(arr: np.ndarray, seq_len: int = MAX_LEN) -> np.ndarray:
    """Center crop/pad a 1D array to seq_len (for masks)."""
    x = np.asarray(arr, dtype=np.float32).ravel()
    t = x.size
    if t == seq_len:
        return x
    if t > seq_len:
        start = (t - seq_len) // 2
        return x[start : start + seq_len]
    pad = seq_len - t
    left = pad // 2
    return np.pad(x, (left, pad - left), mode="constant")


def residual_from_lc(lc: pd.DataFrame) -> np.ndarray:
    """Noisy flux minus a spotless transit (clean flux with the crossing removed)."""
    sig = lc["crossing_signal_ppm"].to_numpy(dtype=np.float64) / 1e6
    spotless = lc["flux_clean"].to_numpy(dtype=np.float64) - sig
    return (lc["flux_noisy"].to_numpy(dtype=np.float64) - spotless).astype(np.float32)


def preprocess_residual(resid, mask):
    """Scale residual and roll the labelled crossing to the centre."""
    resid = np.asarray(resid, dtype=np.float32) * FLUX_SCALE
    mask = np.asarray(mask)
    if np.asarray(mask).astype(bool).any():
        idx = np.flatnonzero(np.asarray(mask).astype(bool))
        roll = len(resid) // 2 - int((int(idx[0]) + int(idx[-1])) // 2)
    else:
        roll = len(resid) // 2 - int(np.argmax(resid))
    return np.roll(resid, roll), np.roll(mask, roll)


def load_residual_segmentation_data(dataset_dir=DATASET, max_level=5):
    """Like load_segmentation_data, but X is the spot residual, not the transit."""
    meta = pd.read_csv(dataset_dir / "metadata.csv")
    meta = meta[meta["level"] <= max_level].reset_index(drop=True)
    lc_dir = Path(dataset_dir) / "lightcurves"

    feat_list, mask_list = [], []
    for _, row in meta.iterrows():
        lc = pd.read_csv(lc_dir / f"{row['name']}.csv")
        mask = load_mask(row["name"], dataset_dir)
        resid, mask = preprocess_residual(residual_from_lc(lc), mask)
        feat = np.stack([resid, np.gradient(resid)], axis=-1).astype(np.float32)
        feat = center_window(feat, MAX_LEN)
        mask = center_window_1d((mask == 1).astype(np.float32), MAX_LEN)
        feat_list.append(feat)
        mask_list.append(mask)

    x = np.stack(feat_list, axis=0)
    y = np.stack(mask_list, axis=0)[..., np.newaxis]
    return x, y, meta


def load_segmentation_data(dataset_dir=DATASET, max_level=5):
    """Return X (flux + gradient), Y (0/1 mask), and metadata.

    Uses centre crop to MAX_LEN (same as Kepler inference), not post-truncation.
    """
    meta = pd.read_csv(dataset_dir / "metadata.csv")
    meta = meta[meta["level"] <= max_level].reset_index(drop=True)
    lc_dir = Path(dataset_dir) / "lightcurves"

    feat_list, mask_list = [], []
    for _, row in meta.iterrows():
        lc = pd.read_csv(lc_dir / f"{row['name']}.csv")
        mask = load_mask(row["name"], dataset_dir)
        flux, mask = preprocess_series(lc["flux_noisy"].values, mask)
        feat = np.stack([flux, np.gradient(flux)], axis=-1).astype(np.float32)
        feat = center_window(feat, MAX_LEN)
        mask = center_window_1d((mask == 1).astype(np.float32), MAX_LEN)
        feat_list.append(feat)
        mask_list.append(mask)

    x = np.stack(feat_list, axis=0)
    y = np.stack(mask_list, axis=0)[..., np.newaxis]
    return x, y, meta


try:
    from tensorflow.keras.utils import Sequence as _KerasSequence
except ImportError:  # pragma: no cover
    from keras.utils import Sequence as _KerasSequence


class FluxNoiseSequence(_KerasSequence):
    """Keras Sequence: noise + random amp scale on train batches (domain gap)."""

    def __init__(
        self,
        x,
        y,
        batch_size=32,
        noise_sigma=NOISE_SIGMA,
        amp_scale_range=AMP_SCALE_RANGE,
        shuffle=True,
        seed=42,
    ):
        super().__init__()
        self.x = np.asarray(x, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.float32)
        self.batch_size = batch_size
        self.noise_sigma = float(noise_sigma)
        self.amp_scale_range = (
            None
            if amp_scale_range is None
            else (float(amp_scale_range[0]), float(amp_scale_range[1]))
        )
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(self.x))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.x) / self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __getitem__(self, idx):
        start = idx * self.batch_size
        batch_idx = self.indices[start : start + self.batch_size]
        xb = self.x[batch_idx].copy()
        yb = self.y[batch_idx]
        if self.amp_scale_range is not None:
            lo, hi = self.amp_scale_range
            # log-uniform: cover Kepler-shallow (~0.2) and full synth depth
            scales = np.exp(
                self.rng.uniform(np.log(lo), np.log(hi), size=(xb.shape[0], 1))
            ).astype(np.float32)
            xb[..., 0] *= scales
        if self.noise_sigma > 0:
            xb[..., 0] += self.rng.normal(0.0, self.noise_sigma, size=xb[..., 0].shape).astype(
                np.float32
            )
        # refresh gradient after amp / noise
        xb[..., 1] = np.gradient(xb[..., 0], axis=-1)
        return xb, yb


if __name__ == "__main__":
    x, y, meta = load_segmentation_data()
    print(f"samples: {len(meta)}, X: {x.shape}, Y: {y.shape}")
