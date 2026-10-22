#!/usr/bin/env python3
"""Download Kepler-411 short cadence and cut transit segments.

Run with the kepler411 env (it has lightkurve):

  /opt/miniconda3/envs/kepler411/bin/python build_k411_segments.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightkurve as lk
import numpy as np
from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
from astropy import units as u

ROOT = Path(__file__).resolve().parent
BKJD_OFFSET = 2454833.0
CADENCE = 58.85 / 86400
PAD = 3


def ephemeris() -> dict:
    table = NasaExoplanetArchive.query_criteria(
        table="pscomppars",
        select="pl_name,pl_orbper,pl_tranmid,pl_trandur,pl_ratror",
        where="hostname like 'Kepler-411'",
    )
    out = {}
    for row in table:
        if row["pl_name"] == "Kepler-411 e":
            continue
        out[row["pl_name"]] = dict(
            P=float(row["pl_orbper"].to_value(u.day)),
            T0=float(row["pl_tranmid"].to_value(u.day)) - BKJD_OFFSET,
            DUR=float(row["pl_trandur"].to_value(u.day)),
            RPRS=float(row["pl_ratror"]),
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT)
    p.add_argument("--only", default="", help="planet letter, e.g. c")
    p.add_argument("--no-flatten", action="store_true")
    p.add_argument("--bin-min", type=float, default=0.0, help="bin width in minutes; 0 keeps native cadence")
    p.add_argument("--suffix", default="", help="filename suffix, e.g. _bin5")
    args = p.parse_args()

    eph = ephemeris()
    for name, e in eph.items():
        print(
            f"{name}: P={e['P']:.6f} d  T0={e['T0']:.4f}  "
            f"dur={e['DUR']*24:.2f} h"
        )

    search = lk.search_lightcurve(
        "Kepler-411", mission="Kepler", author="Kepler", exptime=60
    )
    print(f"short-cadence products: {len(search)}")
    collection = search.download_all(quality_bitmask="default")

    if args.no_flatten:
        lc = collection.stitch().normalize().remove_nans()
    else:
        def detrend(x):
            mask = np.zeros(len(x), dtype=bool)
            for e in eph.values():
                mask |= x.create_transit_mask(
                    period=e["P"], transit_time=e["T0"], duration=e["DUR"]
                )
            return x.normalize().flatten(window_length=1501, mask=mask, break_tolerance=50)

        lc = collection.stitch(corrector_func=detrend).remove_nans()
    t = lc.time.value
    f = lc.flux.value
    print(f"residual scatter: {np.std(f)*1e6:.0f} ppm  n={len(t)}  flatten={not args.no_flatten}")

    for name, e in eph.items():
        letter = name.split()[-1]
        if args.only and letter != args.only:
            continue
        step = (args.bin_min / 1440.0) if args.bin_min > 0 else CADENCE
        cadence_s = args.bin_min * 60.0 if args.bin_min > 0 else 58.85
        grid = np.arange(-PAD * e["DUR"], PAD * e["DUR"], step)
        n_lo = int(np.floor((t.min() - e["T0"]) / e["P"]))
        n_hi = int(np.ceil((t.max() - e["T0"]) / e["P"]))
        epochs, stack = [], []
        for n in range(n_lo, n_hi + 1):
            tc = e["T0"] + n * e["P"]
            m = np.abs(t - tc) < PAD * e["DUR"]
            if m.sum() < 0.5 * grid.size:
                continue
            rel = t[m] - tc
            flux_n = f[m]
            if args.bin_min > 0:
                row = np.full(grid.size, np.nan)
                idx = np.floor((rel - grid[0]) / step + 1e-12).astype(int)
                good = (idx >= 0) & (idx < grid.size)
                for k in np.unique(idx[good]):
                    sel = good & (idx == k)
                    if sel.any():
                        row[k] = float(np.nanmedian(flux_n[sel]))
            else:
                row = np.interp(grid, rel, flux_n, left=np.nan, right=np.nan)
            if np.isfinite(row).mean() < 0.7:
                continue
            oot = np.abs(grid) >= 0.5 * e["DUR"]
            med = float(np.nanmedian(row[oot])) if oot.any() else float(np.nanmedian(row))
            if np.isfinite(med) and med != 0.0:
                row = row / med
            epochs.append(n)
            stack.append(row)
        epochs = np.array(epochs)
        seg = dict(
            grid=grid,
            flux=np.array(stack),
            epoch=epochs,
            mid_time_bkjd=e["T0"] + epochs * e["P"],
            mid_time_bjd=e["T0"] + epochs * e["P"] + BKJD_OFFSET,
            in_transit=np.abs(grid) < 0.5 * e["DUR"],
            planet=name,
            P=e["P"],
            DUR=e["DUR"],
            RPRS=e["RPRS"],
            cadence_s=cadence_s,
        )
        path = args.data_dir / f"kepler411_{letter}_segments{args.suffix}.npz"
        np.savez_compressed(path, **seg)
        print(f"saved {path.name}  {seg['flux'].shape}")


if __name__ == "__main__":
    main()
