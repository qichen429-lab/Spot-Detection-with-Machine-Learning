"""Count starspots from 1D U-Net masks (contiguous True runs)."""

from __future__ import annotations

import numpy as np


def label_runs(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label contiguous True runs with 1..n. Returns (labels, n_runs)."""
    m = np.asarray(mask, dtype=bool).ravel()
    labels = np.zeros(m.size, dtype=np.int32)
    if m.size == 0 or not m.any():
        return labels, 0

    padded = np.concatenate([[False], m, [False]])
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    for i, (s, e) in enumerate(zip(starts, ends), start=1):
        labels[s:e] = i
    return labels, int(starts.size)


def count_spots(
    mask: np.ndarray,
    *,
    min_length: int = 2,
    max_spots: int | None = None,
) -> int:
    """Number of contiguous spot segments in a 1D mask."""
    labels, n = label_runs(mask)
    if n == 0:
        return 0
    keep = 0
    for i in range(1, n + 1):
        if int((labels == i).sum()) >= min_length:
            keep += 1
    if max_spots is not None:
        keep = min(keep, int(max_spots))
    return keep


def count_spots_batch(
    masks: np.ndarray,
    *,
    min_length: int = 2,
    max_spots: int | None = None,
) -> np.ndarray:
    """Count spots for a batch of masks, shape (N, T) or (N, T, 1)."""
    arr = np.asarray(masks)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return np.asarray(
        [count_spots(m, min_length=min_length, max_spots=max_spots) for m in arr],
        dtype=np.int32,
    )


def spot_run_lengths(mask: np.ndarray, *, min_length: int = 2) -> list[int]:
    """Lengths (timesteps) of each retained spot run."""
    labels, n = label_runs(mask)
    lengths = []
    for i in range(1, n + 1):
        L = int((labels == i).sum())
        if L >= min_length:
            lengths.append(L)
    return lengths
