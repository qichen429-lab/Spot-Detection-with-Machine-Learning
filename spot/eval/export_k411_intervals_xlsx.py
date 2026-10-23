#!/usr/bin/env python3
"""Write Kepler-411 actual vs U-Net spot intervals to a bordered Excel sheet.

  /opt/miniconda3/envs/tf-metal/bin/python export_k411_intervals_xlsx.py

Catalogue times are BKJD. Actual interval is [t_in_cons, t_out_cons].
U-Net intervals are contiguous samples with probability >= 0.5 (at least
2 cadences), from sliding 200-step windows (stride 40) max-merged on the
native cadence grid. A catalogue spot is HIT when the best IoU is >= 0.5.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from segmentation.spot_count import label_runs
from spot_common import SEQ_LEN, center_window

ROOT = Path(__file__).resolve().parent
KEPLER_BKJD = 2454833.0
PLANETS = ("b", "c", "d")
SEG_THRESHOLD = 0.5
MIN_SPOT_LEN = 1
STRIDE = 40
REGION_PAD_MIN = 0.0
MIN_REGION_MIN = 12.73
RESID_K = 2.0

THIN = Border(
    left=Side(style="thin", color="000000"),
    right=Side(style="thin", color="000000"),
    top=Side(style="thin", color="000000"),
    bottom=Side(style="thin", color="000000"),
)
HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
HEADER_FONT = Font(bold=True, color="FFFFFF")
ACTUAL_FILL = PatternFill("solid", fgColor="D6EAF8")
PRED_FILL = PatternFill("solid", fgColor="FDEBD0")
HIT_FILL = PatternFill("solid", fgColor="D5F5E3")
MISS_FILL = PatternFill("solid", fgColor="FADBD8")
WRAP = Alignment(vertical="center", wrap_text=True)


def fill_nan(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64).copy()
    if np.isnan(y).any():
        idx = np.arange(len(y))
        good = np.isfinite(y)
        if not good.any():
            return np.zeros_like(y)
        y[~good] = np.interp(idx[~good], idx[good], y[good])
    return y


def load_segments(data_dir: Path, letter: str, suffix: str = "") -> dict:
    path = data_dir / f"kepler411_{letter}_segments{suffix}.npz"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    z = np.load(path, allow_pickle=True)
    data = {k: z[k] for k in z.files}
    for key in ("planet", "P", "DUR", "RPRS", "cadence_s"):
        if key in data and getattr(data[key], "shape", None) == ():
            data[key] = data[key].item()
    return data


def slide_anchors(in_transit: np.ndarray, n: int, stride: int) -> list[int]:
    it = np.asarray(in_transit, dtype=bool).ravel()
    if it.size != n or not it.any():
        idx = np.arange(0, n, stride)
    else:
        idx = np.flatnonzero(it)
    if idx.size == 0:
        return [n // 2]
    anchors = list(range(int(idx[0]), int(idx[-1]) + 1, stride))
    last = int(idx[-1])
    if anchors[-1] != last:
        anchors.append(last)
    return anchors


def crop_index_map(n: int, shift: int, seq_len: int = SEQ_LEN) -> np.ndarray:
    orig = np.full(seq_len, -1, dtype=np.int64)
    if n >= seq_len:
        start = (n - seq_len) // 2
        orig[:] = (np.arange(start, start + seq_len) - shift) % n
    else:
        left = (seq_len - n) // 2
        orig[left : left + n] = (np.arange(n) - shift) % n
    return orig


def residual_window_at_anchor(resid: np.ndarray, anchor: int) -> tuple[np.ndarray, np.ndarray]:
    """Match residual U-Net training: residual * 1000, no transit median-norm."""
    y = fill_nan(resid) * 1000.0
    n = len(y)
    shift = n // 2 - int(anchor)
    rolled = np.roll(y, shift).astype(np.float32)
    feat = np.stack([rolled, np.gradient(rolled).astype(np.float32)], axis=-1)
    return center_window(feat, SEQ_LEN), crop_index_map(n, shift, SEQ_LEN)


def window_at_anchor(flux: np.ndarray, anchor: int) -> tuple[np.ndarray, np.ndarray]:
    y = fill_nan(flux)
    med = float(np.median(y))
    if not np.isfinite(med) or med == 0.0:
        med = 1.0
    scaled = (y / med - 1.0) * 1000.0
    n = len(scaled)
    shift = n // 2 - int(anchor)
    rolled = np.roll(scaled, shift).astype(np.float32)
    feat = np.stack([rolled, np.gradient(rolled).astype(np.float32)], axis=-1)
    return center_window(feat, SEQ_LEN), crop_index_map(n, shift, SEQ_LEN)


def merge_window_probs(n: int, pairs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    merged = np.zeros(n, dtype=np.float64)
    for prob, orig in pairs:
        valid = orig >= 0
        merged[orig[valid]] = np.maximum(merged[orig[valid]], prob[valid])
    return merged


def robust_sigma(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 1.0
    sig = float(np.median(np.abs(x - np.median(x))) * 1.4826)
    return sig if sig > 0 else 1.0


def resid_regions(
    resid: np.ndarray,
    times: np.ndarray,
    in_transit: np.ndarray,
    *,
    k: float = RESID_K,
    min_length: int = 2,
) -> list[tuple[float, float, float]]:
    it = np.asarray(in_transit, dtype=bool)
    oot = ~it
    sig = robust_sigma(resid[oot] if oot.any() else resid)
    mask = (resid > k * sig) & it
    labels, nlab = label_runs(mask)
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 58.85 / 86400.0
    out = []
    for i in range(1, nlab + 1):
        sel = np.flatnonzero(labels == i)
        if sel.size < min_length:
            continue
        out.append((float(times[sel[0]] - dt / 2), float(times[sel[-1]] + dt / 2), float(resid[sel].mean() / sig)))
    return out


def widen_to_minutes(
    regions: list[tuple[float, float, float]],
    min_minutes: float = MIN_REGION_MIN,
) -> list[tuple[float, float, float]]:
    out = []
    for a, b, p in regions:
        extra = max(0.0, min_minutes - (b - a) * 1440.0) / 2.0 / 1440.0
        out.append((a - extra, b + extra, p))
    return out


def merge_regions(regions: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    if not regions:
        return []
    ordered = sorted(regions)
    out = [list(ordered[0])]
    for a, b, p in ordered[1:]:
        if a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
            out[-1][2] = max(out[-1][2], p)
        else:
            out.append([a, b, p])
    return [tuple(x) for x in out]


def regions_from_prob(
    prob: np.ndarray,
    times: np.ndarray,
    threshold: float = SEG_THRESHOLD,
    min_length: int = MIN_SPOT_LEN,
) -> list[tuple[float, float, float]]:
    finite = np.isfinite(times)
    if finite.sum() < 2:
        return []
    dt = float(np.median(np.diff(np.sort(times[finite]))))
    dt = abs(dt) if dt != 0 else 58.85 / 86400.0
    mask = (prob >= threshold) & finite
    labels, nlab = label_runs(mask)
    regions = []
    for i in range(1, nlab + 1):
        sel = np.flatnonzero(labels == i)
        if sel.size < min_length:
            continue
        order = np.argsort(times[sel])
        t = times[sel][order]
        p = prob[sel][order]
        cuts = np.concatenate([[0], np.flatnonzero(np.diff(t) > 1.5 * dt) + 1, [len(t)]])
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a < min_length:
                continue
            regions.append((float(t[a] - dt / 2), float(t[b - 1] + dt / 2), float(p[a:b].mean())))
    return regions


def interval_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = (a1 - a0) + (b1 - b0) - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def fmt_span(t0: float, t1: float) -> str:
    return f"{t0:.5f} – {t1:.5f}"


def infer_planet(
    seg: dict,
    unet,
    *,
    threshold: float = SEG_THRESHOLD,
    min_length: int = MIN_SPOT_LEN,
    pad_min: float = REGION_PAD_MIN,
    resid_k: float = RESID_K,
    cover_transit: bool = False,
    residual_input: bool = False,
) -> list[dict]:
    n = len(seg["grid"])
    it = np.asarray(seg["in_transit"], dtype=bool)
    usable = []
    stack = []
    for i, flux in enumerate(seg["flux"]):
        y = np.asarray(flux, dtype=np.float64)
        if y.size == 0 or np.isnan(y).mean() > 0.1:
            stack.append(None)
            continue
        y = fill_nan(y)
        oot = ~it
        med = float(np.median(y[oot])) if oot.any() else float(np.median(y))
        if med != 0.0:
            y = y / med
        stack.append(y)
        usable.append(i)
    if not usable:
        return []
    tmpl = np.nanmedian(np.stack([stack[i] for i in usable]), axis=0)
    cad = float(seg.get("cadence_s", 58.85))
    stride = max(2, int(round(STRIDE * 58.85 / cad)))

    def windows_from(series_for_i, window_fn=window_at_anchor):
        fts, own, mp = [], [], []
        for i in usable:
            x = series_for_i(i)
            for window, orig in (
                window_fn(x, a) for a in slide_anchors(it, len(x), stride)
            ):
                fts.append(window)
                own.append(i)
                mp.append(orig)
        return fts, own, mp

    def run(fts, own, mp):
        out = unet.predict(np.stack(fts).astype(np.float32), verbose=0)
        if out.ndim == 3:
            out = out[..., 0]
        grouped: dict[int, list] = {}
        for j, i in enumerate(own):
            grouped.setdefault(i, []).append((out[j], mp[j]))
        return grouped

    if residual_input:
        grouped = run(
            *windows_from(lambda i: stack[i] - tmpl, residual_window_at_anchor)
        )
    else:
        grouped = run(*windows_from(lambda i: stack[i]))
    pad = float(pad_min) / 1440.0
    records = []
    for i in usable:
        times = float(seg["mid_time_bkjd"][i]) + np.asarray(seg["grid"], dtype=np.float64)
        merged = merge_window_probs(n, grouped.get(i, []))
        regions = [
            (a - pad, b + pad, p)
            for a, b, p in regions_from_prob(merged, times, threshold, min_length)
        ]
        if resid_k is not None:
            regions.extend(resid_regions(stack[i] - tmpl, times, it, k=resid_k))
        regions = widen_to_minutes(merge_regions(regions))
        if cover_transit and regions and it.any():
            regions = [(float(times[it][0]), float(times[it][-1]), max(p for *_, p in regions))]
        records.append(
            {
                "index": int(i),
                "epoch": int(seg["epoch"][i]),
                "mid_bkjd": float(seg["mid_time_bkjd"][i]),
                "times": times,
                "regions": regions,
            }
        )
    return records


def match_row(spot: pd.Series, records: list[dict]) -> dict:
    t0 = float(spot["t_in_cons"])
    t1 = float(spot["t_out_cons"])
    host = None
    for rec in records:
        if rec["times"][0] <= float(spot["t_spot"]) <= rec["times"][-1]:
            host = rec
            break
    regions = host["regions"] if host else []
    best_iou, best = 0.0, None
    for reg in regions:
        iou = interval_iou(t0, t1, reg[0], reg[1])
        if iou > best_iou:
            best_iou, best = iou, reg
    inside = any(r[0] <= float(spot["t_spot"]) <= r[1] for r in regions)
    return {
        "unet_spans_bkjd": "; ".join(fmt_span(a, b) for a, b, _ in regions) if regions else "",
        "unet_n": len(regions),
        "best_unet_start_bkjd": None if best is None else best[0],
        "best_unet_end_bkjd": None if best is None else best[1],
        "best_iou": best_iou,
        "t_spot_inside_unet": inside,
        "match": "HIT" if best_iou >= 0.5 else "MISS",
        "segment_epoch": None if host is None else host["epoch"],
        "mid_bkjd": None if host is None else host["mid_bkjd"],
    }


def paint(ws, header_fills: dict[int, PatternFill]) -> None:
    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(vertical="center", horizontal="center", wrap_text=True)
        cell.border = THIN
    ws.row_dimensions[1].height = 32
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, max_col=ws.max_column):
        for cell in row:
            cell.border = THIN
            cell.alignment = WRAP
            extra = header_fills.get(cell.column)
            if extra is not None and cell.value not in (None, ""):
                cell.fill = extra
        ws.row_dimensions[row[0].row].height = 18
    for col in range(1, ws.max_column + 1):
        letter = get_column_letter(col)
        width = 14
        for cell in ws[letter]:
            if cell.value is not None:
                width = max(width, min(42, len(str(cell.value)) + 2))
        ws.column_dimensions[letter].width = width
    ws.auto_filter.ref = ws.dimensions
    ws.freeze_panes = "A2"
    ws.sheet_view.showGridLines = False


def build_table(catalogue: Path, data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    cat = pd.read_csv(catalogue)
    by_letter = {}
    unet = tf.keras.models.load_model(ROOT / "unet_synth_multi.keras", compile=False)
    for letter in PLANETS:
        by_letter[letter] = infer_planet(
            load_segments(data_dir, letter),
            unet,
            residual_input=True,
            resid_k=None,
        )

    spot_rows = []
    region_rows = []
    for i, spot in cat.iterrows():
        letter = str(spot["planet"]).strip().lower()[:1]
        matched = match_row(spot, by_letter.get(letter, []))
        t0, t1 = float(spot["t_in_cons"]), float(spot["t_out_cons"])
        spot_rows.append(
            {
                "planet": letter,
                "catalogue_epoch": int(spot["epoch"]),
                "segment_epoch": matched["segment_epoch"],
                "mid_bkjd": matched["mid_bkjd"],
                "t_spot_bkjd": float(spot["t_spot"]),
                "actual_start_bkjd": t0,
                "actual_end_bkjd": t1,
                "actual_interval_bkjd": fmt_span(t0, t1),
                "actual_start_bjd": t0 + KEPLER_BKJD,
                "actual_end_bjd": t1 + KEPLER_BKJD,
                "unet_n": matched["unet_n"],
                "unet_intervals_bkjd": matched["unet_spans_bkjd"],
                "best_unet_start_bkjd": matched["best_unet_start_bkjd"],
                "best_unet_end_bkjd": matched["best_unet_end_bkjd"],
                "best_iou": round(matched["best_iou"], 3),
                "t_spot_inside_unet": matched["t_spot_inside_unet"],
                "match": matched["match"],
            }
        )
        for k, (a, b, pmean) in enumerate(
            next(
                (
                    rec["regions"]
                    for rec in by_letter.get(letter, [])
                    if matched["segment_epoch"] is not None and rec["epoch"] == matched["segment_epoch"]
                ),
                [],
            ),
            start=1,
        ):
            region_rows.append(
                {
                    "planet": letter,
                    "segment_epoch": matched["segment_epoch"],
                    "catalogue_spot_row": int(i) + 1,
                    "unet_region": k,
                    "unet_start_bkjd": a,
                    "unet_end_bkjd": b,
                    "unet_interval_bkjd": fmt_span(a, b),
                    "mean_prob": round(pmean, 3),
                }
            )
    return pd.DataFrame(spot_rows), pd.DataFrame(region_rows)


def write_xlsx(spots: pd.DataFrame, regions: pd.DataFrame, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        spots.to_excel(writer, sheet_name="actual_vs_unet", index=False)
        regions.to_excel(writer, sheet_name="unet_regions", index=False)
        book = writer.book
        ws = book["actual_vs_unet"]
        paint(ws, {})
        headers = {cell.value: cell.column for cell in ws[1]}
        actual_cols = {
            headers[name]
            for name in (
                "actual_start_bkjd",
                "actual_end_bkjd",
                "actual_interval_bkjd",
                "actual_start_bjd",
                "actual_end_bjd",
            )
        }
        pred_cols = {
            headers[name]
            for name in (
                "unet_n",
                "unet_intervals_bkjd",
                "best_unet_start_bkjd",
                "best_unet_end_bkjd",
                "best_iou",
            )
        }
        match_col = headers["match"]
        for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
            for cell in row:
                if cell.column in actual_cols:
                    cell.fill = ACTUAL_FILL
                elif cell.column in pred_cols:
                    cell.fill = PRED_FILL
                elif cell.column == match_col:
                    cell.fill = HIT_FILL if cell.value == "HIT" else MISS_FILL
        paint_regions = book["unet_regions"]
        paint(paint_regions, {})
        rh = {cell.value: cell.column for cell in paint_regions[1]}
        for row in paint_regions.iter_rows(min_row=2, max_row=paint_regions.max_row):
            for cell in row:
                if cell.column in {rh.get("unet_start_bkjd"), rh.get("unet_end_bkjd"), rh.get("unet_interval_bkjd")}:
                    cell.fill = PRED_FILL


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalogue", type=Path, default=Path("/Users/keledemac/Downloads/k411_spot_times.csv"))
    p.add_argument("--data-dir", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("/Users/keledemac/Desktop/k411_actual_vs_unet.xlsx"))
    args = p.parse_args()
    spots, regions = build_table(args.catalogue, args.data_dir)
    write_xlsx(spots, regions, args.out)
    print(f"spots={len(spots)}  unet_regions={len(regions)}  -> {args.out}")


if __name__ == "__main__":
    main()
