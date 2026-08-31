#!/usr/bin/env python3
"""Probability calibration for the spot-crossing classifier.

Checks: when the model says ~80%, are ~80% of those actually crossings?

  python calibrate_probs.py
  python calibrate_probs.py --bins 15 --fit-temperature

Outputs under figures/calibration/:
  reliability_test.png       overall reliability diagram
  reliability_by_level.png   coarse level groups
  summary.json               ECE / MCE / Brier (+ optional T)
  preds_test.csv             name, level, y_true, prob, prob_cal (if T fitted)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss

import spot_common as sc

OUT = sc.ROOT / "figures" / "calibration"


def reliability_bins(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> dict[str, np.ndarray]:
    """Equal-width bins on [0, 1]."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(probs, edges[1:-1], right=False)
    conf = np.zeros(n_bins)
    acc = np.zeros(n_bins)
    counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        m = bin_ids == b
        counts[b] = int(m.sum())
        if counts[b] == 0:
            continue
        conf[b] = float(probs[m].mean())
        acc[b] = float(y_true[m].mean())
    return {"edges": edges, "conf": conf, "acc": acc, "counts": counts}


def ece_mce(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    bins = reliability_bins(y_true, probs, n_bins)
    n = len(y_true)
    ece = 0.0
    mce = 0.0
    for conf, acc, c in zip(bins["conf"], bins["acc"], bins["counts"]):
        if c == 0:
            continue
        gap = abs(acc - conf)
        ece += (c / n) * gap
        mce = max(mce, gap)
    return float(ece), float(mce)


def plot_reliability(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int,
    title: str,
    out_path: Path,
    probs_cal: np.ndarray | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    bins = reliability_bins(y_true, probs, n_bins)
    mask = bins["counts"] > 0
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax.plot(
        bins["conf"][mask],
        bins["acc"][mask],
        "o-",
        color="C0",
        label="raw",
        markersize=5,
    )
    # bar gap visualization
    for conf, acc, c in zip(bins["conf"], bins["acc"], bins["counts"]):
        if c == 0:
            continue
        ax.vlines(conf, min(conf, acc), max(conf, acc), color="C0", alpha=0.35, lw=2)

    if probs_cal is not None:
        b2 = reliability_bins(y_true, probs_cal, n_bins)
        m2 = b2["counts"] > 0
        ax.plot(
            b2["conf"][m2],
            b2["acc"][m2],
            "s-",
            color="C2",
            label="temperature-scaled",
            markersize=5,
        )

    ece, mce = ece_mce(y_true, probs, n_bins)
    subtitle = f"ECE={ece:.3f}  MCE={mce:.3f}  n={len(y_true)}"
    if probs_cal is not None:
        ece2, mce2 = ece_mce(y_true, probs_cal, n_bins)
        subtitle += f"  |  cal ECE={ece2:.3f} MCE={mce2:.3f}"

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("fraction of positives (has_crossing)")
    ax.set_title(f"{title}\n{subtitle}", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reliability_by_level(
    df: pd.DataFrame,
    n_bins: int,
    out_path: Path,
    prob_col: str = "prob",
) -> None:
    groups = [
        ("L0–3 (easy)", df[df.level <= 3]),
        ("L4–7", df[(df.level >= 4) & (df.level <= 7)]),
        ("L8–10 (hard)", df[df.level >= 8]),
        ("all", df),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, (title, part) in zip(axes, groups):
        if part.empty:
            ax.set_title(title)
            ax.axis("off")
            continue
        y = part["y_true"].values
        p = part[prob_col].values
        bins = reliability_bins(y, p, n_bins)
        m = bins["counts"] > 0
        ece, mce = ece_mce(y, p, n_bins)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.plot(bins["conf"][m], bins["acc"][m], "o-", markersize=4)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{title}\nn={len(part)} ECE={ece:.3f}", fontsize=9)
        ax.set_xlabel("confidence", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("accuracy in bin", fontsize=8)
    fig.suptitle("Reliability by difficulty", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-_logit(probs) / temperature))


def fit_temperature(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Minimize NLL of sigmoid(logit(p) / T) on a hold-out set."""

    def nll(t: float) -> float:
        t = max(float(t), 1e-3)
        p = apply_temperature(probs, t)
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return float(-(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)).mean())

    res = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def load_full_xy(cfg: dict) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """All rows level<=level_max with preprocessed X (for val temperature fit)."""
    label = cfg["label"]
    level_max = int(cfg.get("level_max", 10))
    meta = pd.read_csv(sc.META_PATH)
    meta = meta[meta.level <= level_max].reset_index(drop=True)
    X = []
    for name in meta["name"]:
        flux, _ = sc.load_flux_mask(name)
        x, _ = sc.preprocess_flux(flux)
        X.append(x)
    X = sc.pad_batch(X)
    y = meta[label].astype(int).values
    return X, y, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibration diagnostics for classifier")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument(
        "--fit-temperature",
        action="store_true",
        help="fit T on val split (train.py protocol), report calibrated ECE on test",
    )
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = sc.load_config()
    model = sc.load_classifier()
    threshold = float(cfg["threshold"])

    # --- test predictions (primary report) ---
    test_df = sc.score_with_preds(sc.test_dataframe(cfg), model, cfg)
    y_test = test_df["y_true"].values
    p_test = test_df["prob"].values

    ece, mce = ece_mce(y_test, p_test, args.bins)
    brier = float(brier_score_loss(y_test, p_test))

    summary: dict = {
        "n_test": int(len(test_df)),
        "threshold": threshold,
        "n_bins": args.bins,
        "ece": ece,
        "mce": mce,
        "brier": brier,
        "acc_at_threshold": float((test_df["pred"] == test_df["y_true"]).mean()),
        "mean_prob": float(p_test.mean()),
        "positive_rate": float(y_test.mean()),
    }

    # bin table for the "80% bucket" check
    bins = reliability_bins(y_test, p_test, args.bins)
    bin_rows = []
    for i, (lo, hi, conf, acc, c) in enumerate(
        zip(
            bins["edges"][:-1],
            bins["edges"][1:],
            bins["conf"],
            bins["acc"],
            bins["counts"],
        )
    ):
        bin_rows.append(
            {
                "bin": i,
                "lo": float(lo),
                "hi": float(hi),
                "n": int(c),
                "mean_prob": float(conf) if c else None,
                "frac_positive": float(acc) if c else None,
            }
        )
    summary["bins"] = bin_rows

    p_cal = None
    if args.fit_temperature:
        X_all, y_all, meta_all = load_full_xy(cfg)
        tr, val, te = sc.train_val_test_indices(y_all)
        # sanity: te should match test_df names
        p_val = model.predict(X_all[val], verbose=0).flatten()
        T = fit_temperature(y_all[val], p_val)
        p_cal = apply_temperature(p_test, T)
        ece_c, mce_c = ece_mce(y_test, p_cal, args.bins)
        summary["temperature"] = T
        summary["ece_calibrated"] = ece_c
        summary["mce_calibrated"] = mce_c
        summary["brier_calibrated"] = float(brier_score_loss(y_test, p_cal))
        test_df["prob_cal"] = p_cal
        print(f"temperature T={T:.3f}  (fitted on val n={len(val)})")
        print(f"test ECE {ece:.3f} -> {ece_c:.3f}")

    plot_reliability(
        y_test,
        p_test,
        args.bins,
        "Test reliability (has_crossing)",
        args.out / "reliability_test.png",
        probs_cal=p_cal,
    )
    plot_reliability_by_level(test_df, args.bins, args.out / "reliability_by_level.png")

    # per-level ECE table
    level_rows = []
    for level, part in test_df.groupby("level"):
        e, m = ece_mce(part["y_true"].values, part["prob"].values, args.bins)
        level_rows.append(
            {"level": int(level), "n": int(len(part)), "ece": e, "mce": m}
        )
    summary["ece_by_level"] = level_rows

    with open(args.out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    cols = ["name", "level", "y_true", "prob", "pred"]
    if "prob_cal" in test_df.columns:
        cols.append("prob_cal")
    test_df[cols].to_csv(args.out / "preds_test.csv", index=False)

    # highlight ~0.8 bucket for supervisor wording
    near80 = [b for b in bin_rows if b["lo"] <= 0.8 < b["hi"] or (0.7 <= b["lo"] and b["hi"] <= 0.9)]
    print(f"\ntest n={len(test_df)}  ECE={ece:.3f}  MCE={mce:.3f}  Brier={brier:.3f}")
    print("bins (mean_prob vs frac_positive):")
    for b in bin_rows:
        if b["n"] == 0:
            continue
        print(
            f"  [{b['lo']:.1f},{b['hi']:.1f})  n={b['n']:4d}  "
            f"p̄={b['mean_prob']:.2f}  acc={b['frac_positive']:.2f}"
        )
    if near80:
        b = next((x for x in bin_rows if x["lo"] <= 0.8 < x["hi"]), near80[0])
        if b["n"]:
            print(
                f"\n~80% check: bin [{b['lo']:.1f},{b['hi']:.1f}) "
                f"mean_prob={b['mean_prob']:.2f}  actual positive rate={b['frac_positive']:.2f}"
            )
    print(f"\nwrote {args.out / 'reliability_test.png'}")
    print(f"wrote {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
