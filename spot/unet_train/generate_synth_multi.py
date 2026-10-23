#!/usr/bin/env python3
"""Synthetic residuals with all catalogue spots that share a transit.

No Kepler photometry. Does not overwrite synth198_windows.npz.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from spot_common import SEQ_LEN, center_window
from segmentation.segmentation_data import FLUX_SCALE, center_window_1d

ROOT = Path(__file__).resolve().parent
PLANETS = {
    "b": {"dur_h": 1.97, "depth": 0.024**2},
    "c": {"dur_h": 2.79, "depth": 0.042**2},
    "d": {"dur_h": 5.67, "depth": 0.040**2},
}
DT_MIN = 58.85 / 60.0
N = SEQ_LEN


def transit_flux(hours: np.ndarray, dur_h: float, depth: float) -> np.ndarray:
    half = 0.5 * dur_h
    x = np.clip(hours / max(half, 1e-6), -1.0, 1.0)
    inside = np.abs(hours) < half
    shape = 0.65 + 0.35 * np.sqrt(np.clip(1.0 - x * x, 0.0, 1.0))
    return 1.0 - depth * inside * shape


def spot_bump(hours: np.ndarray, t0_h: float, width_min: float, amp: float) -> np.ndarray:
    sig = max(width_min / 60.0 / 2.355, 1.5 / 60.0)
    return amp * np.exp(-0.5 * ((hours - t0_h) / sig) ** 2)


def pink_white(n: int, rng: np.random.Generator, sigma: float) -> np.ndarray:
    w = rng.normal(size=n)
    f = np.fft.rfft(w)
    fr = np.fft.rfftfreq(n)
    fr[0] = fr[1]
    f = f / np.sqrt(fr)
    p = np.fft.irfft(f, n)
    p = p / (np.std(p) + 1e-12)
    white = rng.normal(size=n)
    mix = 0.65 * p + 0.35 * white
    mix = mix / (np.std(mix) + 1e-12)
    return mix * sigma


def flatten_wiggle(hours: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    amp = float(rng.uniform(80.0, 400.0)) * 1e-6
    period = float(rng.uniform(0.8, 3.5))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    slope = float(rng.normal(0.0, 120.0)) * 1e-6
    return amp * np.sin(2.0 * np.pi * hours / period + phase) + slope * hours


def spots_from_rows(rows, hours: np.ndarray, rng: np.random.Generator):
    mid = float(np.mean([0.5 * (float(r.t_in_cons) + float(r.t_out_cons)) for r in rows]))
    bump = np.zeros_like(hours)
    mask = np.zeros(hours.size, np.float32)
    for r in rows:
        width = float(r.t_out_cons - r.t_in_cons) * 1440.0
        if not np.isfinite(width) or width <= 0:
            width = 12.7
        width *= float(rng.uniform(0.8, 1.25))
        t0 = (float(r.t_spot) - mid) * 24.0
        if not np.isfinite(t0):
            t0 = 0.0
        t0 += float(rng.normal(0.0, 0.025))
        deficit = float(r.flux_deficit) if np.isfinite(r.flux_deficit) else 0.35
        amp = max(abs(deficit), 0.08) * 3.5e-4
        amp *= float(rng.uniform(0.55, 1.6))
        bump += spot_bump(hours, t0, width, amp)
        half = 0.5 * (width / 60.0)
        mask = np.maximum(mask, (np.abs(hours - t0) <= half).astype(np.float32))
    if mask.any():
        return bump, mask
    k = int(np.argmin(np.abs(hours)))
    mask[max(0, k - 3) : k + 4] = 1.0
    return bump, mask


def one_curve(rows, rng: np.random.Generator, *, negative: bool) -> tuple[np.ndarray, np.ndarray]:
    letter = str(rows[0].planet).strip().lower()[:1]
    p = PLANETS[letter]
    hours = (np.arange(N) - N // 2) * (DT_MIN / 60.0)
    hours = hours + float(rng.normal(0.0, 0.04))
    depth = p["depth"] * float(rng.uniform(0.85, 1.15))
    noise = float(rng.uniform(220.0, 650.0)) * 1e-6
    spotless = transit_flux(hours, p["dur_h"], depth)
    if negative:
        bump, mask = np.zeros_like(hours), np.zeros(N, np.float32)
    else:
        bump, mask = spots_from_rows(rows, hours, rng)
    noisy = spotless + bump + pink_white(N, rng, noise) + flatten_wiggle(hours, rng)
    resid = (noisy - spotless) * FLUX_SCALE
    feat = np.stack([resid, np.gradient(resid)], axis=-1).astype(np.float32)
    return center_window(feat, SEQ_LEN), center_window_1d(mask, SEQ_LEN)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalogue", type=Path, default=Path("/Users/keledemac/Downloads/k411_spot_times (1).csv"))
    p.add_argument("--per-transit", type=int, default=50)
    p.add_argument("--per-spot", type=int, default=12)
    p.add_argument("--negatives", type=int, default=2500)
    p.add_argument("--out", type=Path, default=ROOT / "synth_multi_windows.npz")
    p.add_argument("--seed", type=int, default=2)
    args = p.parse_args()

    cat = pd.read_csv(args.catalogue)
    rng = np.random.default_rng(args.seed)
    groups = list(cat.groupby([cat.planet.str.strip().str.lower().str[0], cat.epoch], sort=False))
    xs, ys = [], []
    for _, g in groups:
        rows = list(g.itertuples(index=False))
        for _ in range(args.per_transit):
            x, y = one_curve(rows, rng, negative=False)
            xs.append(x)
            ys.append(y)
    for row in cat.itertuples(index=False):
        for _ in range(args.per_spot):
            x, y = one_curve([row], rng, negative=False)
            xs.append(x)
            ys.append(y)
    for _ in range(args.negatives):
        _, g = groups[int(rng.integers(0, len(groups)))]
        rows = list(g.itertuples(index=False))
        x, y = one_curve(rows, rng, negative=True)
        xs.append(x)
        ys.append(y)
    x = np.stack(xs).astype(np.float32)
    y = np.stack(ys).astype(np.float32)[..., np.newaxis]
    np.savez_compressed(args.out, x=x, y=y)
    print(f"saved {args.out}  X={x.shape}  pos={(y > 0.5).any(axis=(1, 2)).sum()}  multi-spot, no Kepler flux")


if __name__ == "__main__":
    main()
