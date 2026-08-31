#!/usr/bin/env python3
"""Saliency maps for classifier false positives (1D light curves).

Computes ∂P(has_crossing)/∂input and overlays |grad| on the model input
(flux channel after the same preprocess the classifier sees).

  python saliency_fp.py
  python saliency_fp.py --n-per-level 6 --levels 4 6 8 10

Output: figures/saliency_fp/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

import spot_common as sc

OUT = sc.ROOT / "figures" / "saliency_fp"


def saliency_map(model, x: np.ndarray) -> np.ndarray:
    """|∂prob/∂x| max over channels. x shape (T, 2) -> (T,)."""
    xt = tf.convert_to_tensor(x[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(xt)
        prob = model(xt, training=False)[0, 0]
    grads = tape.gradient(prob, xt)[0]  # (T, 2)
    sal = tf.reduce_max(tf.abs(grads), axis=-1).numpy()
    # ignore zero-padded tail
    sal = np.where(np.any(np.abs(x) > 0, axis=-1), sal, 0.0)
    if sal.max() > 0:
        sal = sal / sal.max()
    return sal.astype(np.float32)


def model_input_and_mask(name: str) -> tuple[np.ndarray, np.ndarray, int]:
    flux, mask = sc.load_flux_mask(name)
    x, shift = sc.preprocess_flux(flux)
    mask_rolled = np.roll(mask, shift)
    # pad mask to SEQ_LEN to match padded input
    if len(mask_rolled) < sc.SEQ_LEN:
        mask_pad = np.zeros(sc.SEQ_LEN, dtype=bool)
        mask_pad[: len(mask_rolled)] = mask_rolled
    else:
        mask_pad = mask_rolled[: sc.SEQ_LEN]
    x_pad = pad_sequences([x], maxlen=sc.SEQ_LEN, padding="post", dtype="float32")[0]
    return x_pad, mask_pad, shift


def pick_fps(part: pd.DataFrame, n: int) -> pd.DataFrame:
    """Highest-confidence false positives."""
    fp = part[(part["y_true"] == 0) & (part["pred"] == 1)].sort_values(
        "prob", ascending=False
    )
    return fp.head(n)


def plot_fp_row(
    axes_row,
    name: str,
    prob: float,
    x: np.ndarray,
    mask: np.ndarray,
    sal: np.ndarray,
) -> None:
    t = np.arange(sc.SEQ_LEN)
    flux = x[:, 0]
    valid = np.any(np.abs(x) > 0, axis=-1)
    t_v, flux_v, sal_v, mask_v = t[valid], flux[valid], sal[valid], mask[valid]

    ax0, ax1 = axes_row
    ax0.plot(t_v, flux_v, "k-", lw=0.9)
    if mask_v.any():
        ax0.fill_between(
            t_v,
            flux_v.min(),
            flux_v.max(),
            where=mask_v,
            color="orange",
            alpha=0.3,
            label="true mask",
        )
    ax0.set_title(f"{name}  p={prob:.2f}", fontsize=8)
    ax0.tick_params(labelsize=6)
    ax0.grid(True, alpha=0.25)

    ax1.fill_between(t_v, 0, sal_v, color="crimson", alpha=0.55)
    ax1.plot(t_v, sal_v, color="darkred", lw=0.7)
    if mask_v.any():
        ax1.fill_between(
            t_v, 0, 1, where=mask_v, color="orange", alpha=0.2
        )
    ax1.set_ylim(0, 1.05)
    ax1.tick_params(labelsize=6)
    ax1.grid(True, alpha=0.25)


def plot_level(level: int, fps: pd.DataFrame, model, out_path: Path) -> None:
    n = max(len(fps), 1)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 4.6), squeeze=False)
    fig.suptitle(
        f"Level {level} — FP saliency  (top: model input flux; bottom: |∂p/∂x|)",
        fontsize=11,
    )

    for i in range(n):
        if i >= len(fps):
            axes[0][i].axis("off")
            axes[1][i].axis("off")
            continue
        r = fps.iloc[i]
        x, mask, _ = model_input_and_mask(r["name"])
        sal = saliency_map(model, x)
        plot_fp_row(axes[:, i], r["name"], float(r["prob"]), x, mask, sal)
        if i == 0:
            axes[0][i].set_ylabel("flux (ppm-ish)", fontsize=7)
            axes[1][i].set_ylabel("saliency", fontsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="FP saliency maps for spot classifier")
    parser.add_argument("--n-per-level", type=int, default=6)
    parser.add_argument(
        "--levels",
        type=int,
        nargs="*",
        default=None,
        help="levels to plot (default: all with FPs)",
    )
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = sc.load_config()
    model = sc.load_classifier()
    threshold = float(cfg["threshold"])
    level_max = int(cfg.get("level_max", 10))

    df = sc.score_with_preds(sc.test_dataframe(cfg), model, cfg)
    levels = args.levels if args.levels is not None else list(range(0, level_max + 1))

    records = []
    for level in levels:
        part = df[df.level == level]
        if part.empty:
            continue
        fps = pick_fps(part, args.n_per_level)
        n_fp = int(((part.y_true == 0) & (part.pred == 1)).sum())
        if fps.empty:
            print(f"L{level}: no FPs (test n={len(part)})")
            continue
        out_png = args.out / f"level_{level:02d}_fp_saliency.png"
        plot_level(level, fps, model, out_png)
        print(
            f"L{level}: test={len(part)} FP={n_fp}  "
            f"plotted={len(fps)}  -> {out_png.name}"
        )
        for _, r in fps.iterrows():
            records.append(
                {
                    "level": level,
                    "name": r["name"],
                    "prob": float(r["prob"]),
                    "threshold": threshold,
                    "file": out_png.name,
                }
            )

    index = pd.DataFrame(records)
    index_path = args.out / "index.csv"
    index.to_csv(index_path, index=False)
    print(f"\nsaved {len(list(args.out.glob('level_*.png')))} plots + {index_path}")
    print(f"folder: {args.out}")


if __name__ == "__main__":
    main()
