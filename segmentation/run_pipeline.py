"""Classify with best_model, then segment with U-Net. Run: python run_pipeline.py"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

from segmentation_data import (
    DATASET,
    MAX_LEN,
    PROJECT,
    load_mask,
    normalize_flux,
    preprocess_series,
)

MAX_LEVEL = 5
CLS_THRESHOLD = 0.5
SEG_THRESHOLD = 0.5
PAD = dict(maxlen=MAX_LEN, padding="post", truncating="post", dtype="float32")


def jaccard(true_mask, pred_prob, threshold=0.5):
    pred = pred_prob >= threshold
    true = true_mask >= 0.5
    hit = (true & pred).sum()
    total = (true | pred).sum()
    return float(hit / total) if total > 0 else 1.0


meta = pd.read_csv(DATASET / "metadata.csv")
meta = meta[meta["level"] <= MAX_LEVEL].reset_index(drop=True)
lc_dir = DATASET / "lightcurves"

x_cls, x_unet, y_mask = [], [], []
for _, row in meta.iterrows():
    lc = pd.read_csv(lc_dir / f"{row['name']}.csv")
    flux = lc["flux_noisy"].values.astype(np.float32)
    f = normalize_flux(flux)
    x_cls.append(np.stack([f, np.gradient(f)], axis=-1))
    f2, mask = preprocess_series(flux, load_mask(row["name"]))
    x_unet.append(np.stack([f2, np.gradient(f2)], axis=-1))
    y_mask.append((mask == 1).astype(np.float32))

x_cls = pad_sequences(x_cls, **PAD)
x_unet = pad_sequences(x_unet, **PAD)
y_mask = pad_sequences(y_mask, **PAD)[..., np.newaxis]

cls_model = tf.keras.models.load_model(PROJECT / "best_model.keras", compile=False)
unet_model = tf.keras.models.load_model(PROJECT / "unet_model.keras", compile=False)

prob = cls_model.predict(x_cls, verbose=0).flatten()
positive = prob >= CLS_THRESHOLD
print(f"Step 1: {positive.sum()} / {len(meta)} predicted has_crossing")

idx = np.where(positive)[0]
if len(idx) == 0:
    print("No samples for U-Net")
else:
    seg = unet_model.predict(x_unet[idx], verbose=0)
    scores = [jaccard(y_mask[i], seg[j], SEG_THRESHOLD) for j, i in enumerate(idx)]
    print(f"Step 2: U-Net on {len(idx)} samples, mean Jaccard = {np.mean(scores):.4f}")

    tp_idx = [i for i in idx if meta.iloc[i]["has_crossing"] == 1]
    if tp_idx:
        seg_tp = unet_model.predict(x_unet[tp_idx], verbose=0)
        tp_scores = [
            jaccard(y_mask[i], seg_tp[j], SEG_THRESHOLD)
            for j, i in enumerate(tp_idx)
        ]
        print(f"Jaccard on classifier TP with true crossing: {np.mean(tp_scores):.4f} (n={len(tp_idx)})")
