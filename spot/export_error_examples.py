#!/usr/bin/env python3
"""Export classifier FN/FP example plots per level to Desktop.

  python export_error_examples.py

Creates:
  ~/Desktop/spot_error_examples/
    level_00_errors.png   # 5–10 FN + 5–10 FP
    ...
    index.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences

ROOT = Path(__file__).resolve().parent
OUT = Path.home() / "Desktop" / "spot_error_examples"
MODEL_PATH = ROOT / "best_model.keras"
META_PATH = ROOT / "dataset" / "metadata.csv"
LC_DIR = ROOT / "dataset" / "lightcurves"
MASK_DIR = ROOT / "dataset" / "masks"

SEQ_LEN = 200
SEED = 42
N_EACH = 8  # 5–10 FN and FP per level
LEVELS = list(range(0, 12))


def load_flux_time_mask(name: str):
    lc = pd.read_csv(LC_DIR / f"{name}.csv")
    time = lc["time_days"].values
    flux = lc["flux_noisy"].values.astype(np.float32)
    mask_path = MASK_DIR / f"{name}.npy"
    mask = np.load(mask_path).astype(bool) if mask_path.exists() else np.zeros(len(flux), bool)
    return time, flux, mask


def preprocess(flux: np.ndarray) -> np.ndarray:
    x = flux.astype(np.float32)
    x = (x / np.median(x) - 1.0) * 1000.0
    x = np.roll(x, len(x) // 2 - int(np.argmin(x)))
    return np.stack([x, np.gradient(x).astype(np.float32)], axis=-1)


def pick_errors(part: pd.DataFrame, kind: str, n: int) -> pd.DataFrame:
    """FN: true=1 pred=0 (lowest prob). FP: true=0 pred=1 (highest prob)."""
    if kind == "fn":
        err = part[(part["y_true"] == 1) & (part["pred"] == 0)]
        err = err.sort_values("prob", ascending=True)
    else:
        err = part[(part["y_true"] == 0) & (part["pred"] == 1)]
        err = err.sort_values("prob", ascending=False)
    return err.head(n)


def plot_level(level: int, fn: pd.DataFrame, fp: pd.DataFrame, out_path: Path) -> None:
    n_fn, n_fp = len(fn), len(fp)
    n_cols = max(n_fn, n_fp, 1)
    fig, axes = plt.subplots(2, n_cols, figsize=(2.4 * n_cols, 5.2), squeeze=False)
    fig.suptitle(f"Level {level}  —  FN (top) / FP (bottom)", fontsize=12)

    for i in range(n_cols):
        for row, block, tag in ((0, fn, "FN"), (1, fp, "FP")):
            ax = axes[row][i]
            if i >= len(block):
                ax.axis("off")
                continue
            r = block.iloc[i]
            time, flux, mask = load_flux_time_mask(r["name"])
            ax.plot(time, flux, "k-", lw=0.8)
            if mask.any():
                ax.fill_between(
                    time, flux.min(), flux.max(), where=mask, color="orange", alpha=0.28
                )
            ax.set_title(
                f"{tag} {r['name']}\np={r['prob']:.2f}",
                fontsize=7,
            )
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.25)
            if i == 0:
                ax.set_ylabel("flux_noisy", fontsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    with open(MODEL_PATH.with_name(MODEL_PATH.stem + "_config.json")) as f:
        cfg = json.load(f)
    threshold = float(cfg["threshold"])
    label = cfg["label"]
    level_max = int(cfg.get("level_max", 10))

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print(f"model={MODEL_PATH.name}  threshold={threshold:.3f}  level_max={level_max}")

    meta = pd.read_csv(META_PATH)
    meta = meta[meta.level <= level_max].reset_index(drop=True)
    _, test_idx = train_test_split(
        np.arange(len(meta)),
        test_size=0.2,
        random_state=SEED,
        stratify=meta[label].values,
    )
    df = meta.iloc[test_idx].copy().reset_index(drop=True)

    X = [preprocess(pd.read_csv(LC_DIR / f"{n}.csv")["flux_noisy"].values) for n in df["name"]]
    X = pad_sequences(X, maxlen=SEQ_LEN, padding="post", dtype="float32")
    df["prob"] = model.predict(X, verbose=0).flatten()
    df["pred"] = (df["prob"] >= threshold).astype(int)
    df["y_true"] = df[label].astype(int)

    records = []
    for level in LEVELS:
        if level > level_max:
            continue
        part = df[df.level == level]
        if part.empty:
            print(f"L{level}: no test samples, skip")
            continue

        fn = pick_errors(part, "fn", N_EACH)
        fp = pick_errors(part, "fp", N_EACH)
        out_png = OUT / f"level_{level:02d}_errors.png"
        plot_level(level, fn, fp, out_png)

        n_fn_all = ((part.y_true == 1) & (part.pred == 0)).sum()
        n_fp_all = ((part.y_true == 0) & (part.pred == 1)).sum()
        print(
            f"L{level}: test={len(part)}  FN={n_fn_all} FP={n_fp_all}  "
            f"plotted FN={len(fn)} FP={len(fp)}  -> {out_png.name}"
        )

        for kind, block in (("FN", fn), ("FP", fp)):
            for _, r in block.iterrows():
                records.append(
                    {
                        "level": level,
                        "error": kind,
                        "name": r["name"],
                        "prob": float(r["prob"]),
                        "y_true": int(r["y_true"]),
                        "pred": int(r["pred"]),
                        "file": out_png.name,
                    }
                )

    index = pd.DataFrame(records)
    index_path = OUT / "index.csv"
    index.to_csv(index_path, index=False)
    print(f"\nsaved {len(list(OUT.glob('level_*.png')))} plots + {index_path}")
    print(f"folder: {OUT}")


if __name__ == "__main__":
    main()
