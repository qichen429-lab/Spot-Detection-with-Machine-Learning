#!/usr/bin/env python3
"""
Error analysis for segmentation/run_pipeline.py (classify → U-Net).

Step 1 plots: classification FN / FP on level==max_level samples.
Step 2 plots: worst U-Net Jaccard among samples the classifier kept (prob >= threshold).

Usage (from repo root):
  python segmentation/plot_pipeline_errors.py

Or from segmentation/:
  python plot_pipeline_errors.py
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.sequence import pad_sequences

SEG_DIR = Path(__file__).resolve().parent
ROOT = SEG_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SEG_DIR))

from segmentation_data import (  # noqa: E402
    DATASET,
    MAX_LEN,
    PROJECT,
    load_mask,
    normalize_flux,
    preprocess_series,
)

DEFAULT_OUT = ROOT / "figures" / "pipeline_errors"
PAD = dict(maxlen=MAX_LEN, padding="post", truncating="post", dtype="float32")


def scalar_snr(val) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if isinstance(val, list):
        return float(max(val)) if val else np.nan
    if isinstance(val, str) and val.strip():
        s = re.sub(r"np\.float64\(([^)]+)\)", r"\1", val.strip())
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)) and parsed:
                return float(max(parsed))
            if isinstance(parsed, (int, float)):
                return float(parsed)
        except (SyntaxError, ValueError):
            pass
    if isinstance(val, (int, float)):
        return float(val)
    return np.nan


def jaccard(true_mask: np.ndarray, pred_prob: np.ndarray, threshold: float = 0.5) -> float:
    pred = pred_prob >= threshold
    true = true_mask >= 0.5
    hit = (true & pred).sum()
    total = (true | pred).sum()
    return float(hit / total) if total > 0 else 1.0


def load_cls_threshold(config_path: Path) -> float:
    if not config_path.exists():
        return 0.5
    cfg = json.loads(config_path.read_text())
    return float(cfg.get("threshold", 0.5))


def build_arrays(meta: pd.DataFrame, lc_dir: Path):
    x_cls, x_unet, y_mask, raw_rows = [], [], [], []
    for _, row in meta.iterrows():
        lc = pd.read_csv(lc_dir / f"{row['name']}.csv")
        flux_raw = lc["flux_noisy"].values.astype(np.float32)
        mask_raw = load_mask(row["name"])

        f_cls = normalize_flux(flux_raw)
        x_cls.append(np.stack([f_cls, np.gradient(f_cls)], axis=-1))

        f_unet, mask_roll = preprocess_series(flux_raw, mask_raw)
        x_unet.append(np.stack([f_unet, np.gradient(f_unet)], axis=-1))
        y_mask.append((mask_roll == 1).astype(np.float32))
        raw_rows.append({"flux_raw": flux_raw, "mask_raw": mask_raw, "time": lc["time_days"].values})

    x_cls = pad_sequences(x_cls, **PAD)
    x_unet = pad_sequences(x_unet, **PAD)
    y_mask = pad_sequences(y_mask, **PAD)[..., np.newaxis]
    return x_cls, x_unet, y_mask, raw_rows


def run_pipeline(
    meta: pd.DataFrame,
    *,
    cls_model_path: Path,
    unet_model_path: Path,
    cls_threshold: float,
    seg_threshold: float,
) -> pd.DataFrame:
    lc_dir = DATASET / "lightcurves"
    x_cls, x_unet, y_mask, _ = build_arrays(meta, lc_dir)

    cls_model = tf.keras.models.load_model(cls_model_path, compile=False)
    unet_model = tf.keras.models.load_model(unet_model_path, compile=False)

    prob = cls_model.predict(x_cls, verbose=0).flatten()
    cls_pred = (prob >= cls_threshold).astype(int)
    seg_prob = np.full(len(meta), np.nan, dtype=np.float32)
    jacc = np.full(len(meta), np.nan, dtype=np.float32)

    positive_idx = np.where(cls_pred == 1)[0]
    if len(positive_idx) > 0:
        seg_out = unet_model.predict(x_unet[positive_idx], verbose=0)
        for j, i in enumerate(positive_idx):
            seg_prob[i] = float(seg_out[j].max())
            jacc[i] = jaccard(y_mask[i].squeeze(), seg_out[j].squeeze(), seg_threshold)

    out = meta.reset_index(drop=True).copy()
    out["y_true"] = out["has_crossing"].astype(int)
    out["cls_prob"] = prob
    out["cls_pred"] = cls_pred
    out["seg_ran"] = out.index.isin(positive_idx)
    out["seg_max_prob"] = seg_prob
    out["jaccard"] = jacc
    return out, x_unet, y_mask, unet_model


def plot_cls_panel(ax, row: pd.Series, lc_dir: Path) -> None:
    lc = pd.read_csv(lc_dir / f"{row['name']}.csv")
    time = lc["time_days"].values
    flux = lc["flux_noisy"].values
    ax.plot(time, flux, "k-", lw=0.9)
    mask = load_mask(row["name"])
    if mask.any():
        ax.fill_between(
            time,
            flux.min(),
            flux.max(),
            where=mask.astype(bool),
            color="orange",
            alpha=0.3,
        )
    snr = scalar_snr(row.get("approx_snr", np.nan))
    snr_txt = f"SNR={snr:.1f}" if not np.isnan(snr) else "SNR=n/a"
    ax.set_title(
        f"{row['name']}\nL{row['level']}  {snr_txt}  p={row['cls_prob']:.2f}",
        fontsize=8,
    )
    ax.set_xlabel("time (days)", fontsize=7)
    ax.set_ylabel("flux_noisy", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3)


def plot_seg_panel(ax, row: pd.Series, flux: np.ndarray, true_mask: np.ndarray, pred_mask: np.ndarray) -> None:
    t = np.arange(len(flux))
    ax.plot(t, flux, "k-", lw=0.9, label="flux")
    if true_mask.any():
        ax.fill_between(t, flux.min(), flux.max(), where=true_mask, color="orange", alpha=0.25, label="true")
    if pred_mask.any():
        ax.fill_between(t, flux.min(), flux.max(), where=pred_mask, color="royalblue", alpha=0.2, label="pred")
    snr = scalar_snr(row.get("approx_snr", np.nan))
    snr_txt = f"SNR={snr:.1f}" if not np.isnan(snr) else "SNR=n/a"
    ax.set_title(
        f"{row['name']}\nL{row['level']}  {snr_txt}  J={row['jaccard']:.2f}  p_cls={row['cls_prob']:.2f}",
        fontsize=8,
    )
    ax.set_xlabel("time index (preprocessed)", fontsize=7)
    ax.set_ylabel("flux", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3)


def plot_grid_cls(examples: pd.DataFrame, *, title: str, out_path: Path, lc_dir: Path, n_cols: int = 3) -> None:
    if examples.empty:
        print(f"  {title}: no samples, skip")
        return
    n = len(examples)
    n_cols = min(n_cols, n)
    n_rows = math.ceil(n / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
    fig.suptitle(title, fontsize=12)
    for i, ax in enumerate(np.atleast_1d(axes).flatten()):
        if i >= n:
            ax.axis("off")
            continue
        plot_cls_panel(ax, examples.iloc[i], lc_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_grid_seg(
    examples: pd.DataFrame,
    *,
    title: str,
    out_path: Path,
    x_unet: np.ndarray,
    y_mask: np.ndarray,
    unet_model,
    seg_threshold: float,
    meta_index: pd.Series,
    n_cols: int = 3,
) -> None:
    if examples.empty:
        print(f"  {title}: no samples, skip")
        return

    name_to_pos = {str(n): i for i, n in enumerate(meta_index.astype(str))}
    n = len(examples)
    n_cols = min(n_cols, n)
    n_rows = math.ceil(n / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
    fig.suptitle(title, fontsize=12)

    for plot_i, ax in enumerate(np.atleast_1d(axes).flatten()):
        if plot_i >= n:
            ax.axis("off")
            continue
        row = examples.iloc[plot_i]
        pos = name_to_pos[str(row["name"])]
        seg = unet_model.predict(x_unet[pos : pos + 1], verbose=0)[0].squeeze()
        flux = x_unet[pos][..., 0]
        true_m = y_mask[pos].squeeze() >= 0.5
        pred_m = seg >= seg_threshold
        plot_seg_panel(ax, row, flux, true_m, pred_m)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")


def print_summary(results: pd.DataFrame, *, cls_threshold: float, seg_threshold: float) -> None:
    cm = confusion_matrix(results.y_true, results.cls_pred)
    acc = (results.y_true == results.cls_pred).mean()
    print(f"\n[Pipeline step 1 — classify] level filter n={len(results)}  thr={cls_threshold:.3f}  acc={acc:.2%}")
    print(f"FN={cm[1, 0]}  FP={cm[0, 1]}  TP={cm[1, 1]}  TN={cm[0, 0]}")
    print(classification_report(results.y_true, results.cls_pred, digits=3))

    seg = results[results.seg_ran].copy()
    if seg.empty:
        print("\n[Pipeline step 2 — U-Net] no samples passed classifier")
        return
    print(
        f"\n[Pipeline step 2 — U-Net] ran on {len(seg)} samples  "
        f"mean Jaccard={seg.jaccard.mean():.4f}  (seg thr={seg_threshold:.2f})"
    )
    tp_seg = seg[seg.y_true == 1]
    fp_seg = seg[seg.y_true == 0]
    if len(tp_seg):
        print(f"  TP subset: n={len(tp_seg)}  mean J={tp_seg.jaccard.mean():.4f}")
    if len(fp_seg):
        print(f"  FP subset: n={len(fp_seg)}  mean J={fp_seg.jaccard.mean():.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Error plots for segmentation/run_pipeline.py")
    ap.add_argument("--max-level", type=int, default=5, help="Same as run_pipeline: level == N")
    ap.add_argument("--cls-threshold", type=float, default=None)
    ap.add_argument("--seg-threshold", type=float, default=0.5)
    ap.add_argument("--n-samples", type=int, default=6)
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--cls-model", type=Path, default=PROJECT / "best_model.keras")
    ap.add_argument("--unet-model", type=Path, default=PROJECT / "unet_model.keras")
    args = ap.parse_args()

    cls_threshold = args.cls_threshold
    if cls_threshold is None:
        cls_threshold = load_cls_threshold(PROJECT / "model_config.json")

    for path, hint in (
        (args.cls_model, "python train_model.py"),
        (args.unet_model, "python segmentation/train_unet.py"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing {path} — run: {hint}")

    meta = pd.read_csv(DATASET / "metadata.csv")
    meta = meta[meta["level"] == args.max_level].reset_index(drop=True)
    if meta.empty:
        raise ValueError(f"No samples with level == {args.max_level}")

    results, x_unet, y_mask, unet_model = run_pipeline(
        meta,
        cls_model_path=args.cls_model,
        unet_model_path=args.unet_model,
        cls_threshold=cls_threshold,
        seg_threshold=args.seg_threshold,
    )
    print_summary(results, cls_threshold=cls_threshold, seg_threshold=args.seg_threshold)

    args.outdir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.outdir / "pipeline_results.csv", index=False)
    print(f"Wrote {args.outdir / 'pipeline_results.csv'}")

    cls_fn = results[(results.y_true == 1) & (results.cls_pred == 0)].sort_values("cls_prob")
    cls_fp = results[(results.y_true == 0) & (results.cls_pred == 1)].sort_values("cls_prob", ascending=False)
    seg_bad = results[results.seg_ran & results.y_true.eq(1)].sort_values("jaccard")
    seg_fp = results[results.seg_ran & results.y_true.eq(0)].sort_values("jaccard")

    cls_fn.head(args.n_samples).to_csv(args.outdir / "cls_fn_top.csv", index=False)
    cls_fp.head(args.n_samples).to_csv(args.outdir / "cls_fp_top.csv", index=False)
    seg_bad.head(args.n_samples).to_csv(args.outdir / "seg_bad_top.csv", index=False)
    seg_fp.head(args.n_samples).to_csv(args.outdir / "seg_fp_top.csv", index=False)

    lc_dir = DATASET / "lightcurves"
    plot_grid_cls(
        cls_fn.head(args.n_samples),
        title=f"Step 1 FN — missed crossings (level={args.max_level})",
        out_path=args.outdir / "cls_fn.png",
        lc_dir=lc_dir,
    )
    plot_grid_cls(
        cls_fp.head(args.n_samples),
        title=f"Step 1 FP — false alarms (level={args.max_level})",
        out_path=args.outdir / "cls_fp.png",
        lc_dir=lc_dir,
    )
    plot_grid_seg(
        seg_bad.head(args.n_samples),
        title=f"Step 2 — worst U-Net Jaccard on true crossings (level={args.max_level})",
        out_path=args.outdir / "seg_bad.png",
        x_unet=x_unet,
        y_mask=y_mask,
        unet_model=unet_model,
        seg_threshold=args.seg_threshold,
        meta_index=results["name"],
    )
    plot_grid_seg(
        seg_fp.head(args.n_samples),
        title=f"Step 2 — U-Net on false alarms (level={args.max_level})",
        out_path=args.outdir / "seg_fp.png",
        x_unet=x_unet,
        y_mask=y_mask,
        unet_model=unet_model,
        seg_threshold=args.seg_threshold,
        meta_index=results["name"],
    )

    print(f"\ndone → {args.outdir.resolve()}/")


if __name__ == "__main__":
    main()
