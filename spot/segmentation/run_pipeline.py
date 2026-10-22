"""Classify with best_model, then segment with U-Net. Run: python run_pipeline.py"""

import json
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

from segmentation_data import (
    DATASET,
    MAX_LEN,
    PROJECT,
    load_mask,
    preprocess_series,
)

sys.path.insert(0, str(PROJECT))
from spot_common import classifier_window  # noqa: E402
from spot_count import count_spots_batch

MAX_LEVEL = 5
_cfg_path = PROJECT / "best_model_config.json"
CLS_THRESHOLD = (
    float(json.loads(_cfg_path.read_text())["threshold"]) if _cfg_path.exists() else 0.5
)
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
    x_cls.append(classifier_window(row["name"])[0])
    f2, mask = preprocess_series(flux, load_mask(row["name"]))
    x_unet.append(np.stack([f2, np.gradient(f2)], axis=-1))
    y_mask.append((mask == 1).astype(np.float32))

x_cls = np.stack(x_cls).astype(np.float32)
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

    pred_masks = (seg[..., 0] if seg.ndim == 3 else seg) >= SEG_THRESHOLD
    n_spots = count_spots_batch(pred_masks, min_length=2, max_spots=4)
    print(
        f"Step 3: spot counts on classifier+  "
        f"total={int(n_spots.sum())}  mean/transit={n_spots.mean():.2f}  "
        f"with_spots={(n_spots > 0).mean():.1%}"
    )

    tp_idx = [i for i in idx if meta.iloc[i]["has_crossing"] == 1]
    if tp_idx:
        seg_tp = unet_model.predict(x_unet[tp_idx], verbose=0)
        tp_scores = [
            jaccard(y_mask[i], seg_tp[j], SEG_THRESHOLD)
            for j, i in enumerate(tp_idx)
        ]
        print(f"Jaccard on classifier TP with true crossing: {np.mean(tp_scores):.4f} (n={len(tp_idx)})")
        true_n = count_spots_batch(y_mask[tp_idx], min_length=2, max_spots=4)
        pred_n = count_spots_batch(
            (seg_tp[..., 0] if seg_tp.ndim == 3 else seg_tp) >= SEG_THRESHOLD,
            min_length=2,
            max_spots=4,
        )
        print(
            f"Spot count on TP: true_total={int(true_n.sum())}  "
            f"pred_total={int(pred_n.sum())}  "
            f"MAE={np.mean(np.abs(pred_n - true_n)):.2f}"
        )
