#!/usr/bin/env python3
"""One figure per catalogue row, numbered 1..N in file order.

  /opt/miniconda3/envs/tf-metal/bin/python plot_k411_194.py

Blue span: this row's paper interval [t_in_cons, t_out_cons].
Orange span: U-Net regions on the same transit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from export_k411_intervals_xlsx import infer_planet, load_segments

ROOT = Path(__file__).resolve().parent
LETTERS = ("b", "c", "d")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--catalogue",
        type=Path,
        default=Path("/Users/keledemac/Downloads/k411_spot_times (1).csv"),
    )
    p.add_argument("--data-dir", type=Path, default=ROOT)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Users/keledemac/Desktop/k411_194"),
    )
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--suffix", default="", help="segment suffix, e.g. _bin5")
    p.add_argument("--model", type=Path, default=ROOT / "unet_synth_multi.keras")
    p.add_argument("--residual-input", action="store_true", default=True)
    p.add_argument("--no-residual-input", dest="residual_input", action="store_false")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cat = pd.read_csv(args.catalogue)
    unet = tf.keras.models.load_model(args.model, compile=False)
    segs = {}
    preds = {}
    for letter in LETTERS:
        seg = load_segments(args.data_dir, letter, suffix=args.suffix)
        segs[letter] = seg
        preds[letter] = {
            rec["index"]: rec
            for rec in infer_planet(
                seg, unet, residual_input=args.residual_input, resid_k=None
            )
        }

    for n, row in enumerate(cat.itertuples(index=False), start=1):
        letter = str(row.planet).strip().lower()[:1]
        seg = segs[letter]
        mids = np.asarray(seg["mid_time_bkjd"], dtype=np.float64)
        half = float(max(abs(seg["grid"][0]), abs(seg["grid"][-1])))
        j = int(np.argmin(np.abs(mids - float(row.t_spot))))
        in_seg = abs(mids[j] - float(row.t_spot)) <= half
        mid = float(mids[j]) if in_seg else float(row.t_spot)
        hours = np.asarray(seg["grid"], dtype=np.float64) * 24.0
        keep = np.abs(hours) <= args.hours

        fig, ax = plt.subplots(figsize=(8.2, 3.4))
        if in_seg:
            flux = np.asarray(seg["flux"][j], dtype=np.float64)
            ax.plot(hours[keep], flux[keep], color="black", lw=0.8, label="flux")
            ymin, ymax = np.nanpercentile(flux[keep], [1, 99])
        else:
            ymin, ymax = 0.997, 1.003
            ax.text(0.5, 0.5, "no segment", transform=ax.transAxes, ha="center")
        span = max(ymax - ymin, 1e-4)
        ax.set_ylim(ymin - 0.35 * span, ymax + 0.55 * span)

        x0 = (float(row.t_in_cons) - mid) * 24
        x1 = (float(row.t_out_cons) - mid) * 24
        ax.axvspan(x0, x1, color="tab:blue", alpha=0.28, label="paper")
        ax.plot((float(row.t_spot) - mid) * 24, ax.get_ylim()[0] + 0.08 * span, "v", color="tab:blue", ms=6)

        n_unet = 0
        if in_seg:
            for t0, t1, _p in preds[letter].get(j, {}).get("regions", []):
                ax.axvspan((t0 - mid) * 24, (t1 - mid) * 24, color="tab:orange", alpha=0.35, label="U-Net" if n_unet == 0 else None)
                n_unet += 1

        epoch = int(seg["epoch"][j]) if in_seg else int(row.epoch)
        ax.set_xlim(-args.hours, args.hours)
        ax.set_xlabel("Hours from mid-transit")
        ax.set_ylabel("Relative flux")
        ax.set_title(
            f"#{n:03d}  Kepler-411 {letter}  epoch {epoch}  "
            f"t_spot {float(row.t_spot):.5f}  U-Net {n_unet}"
        )
        ax.legend(frameon=False, loc="upper right")
        fig.tight_layout()
        fig.savefig(args.out_dir / f"{n:03d}.png", dpi=130)
        plt.close(fig)
        print(f"{n:03d} {letter} epoch {epoch} unet {n_unet}")

    print(f"wrote {len(cat)} figures -> {args.out_dir}")


if __name__ == "__main__":
    main()
