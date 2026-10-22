# Dataset

Install under this folder:

```text
dataset/metadata.csv
dataset/lightcurves/lc_XXXXXX.csv
dataset/masks/lc_XXXXXX.npy
```

`metadata.name` must match the light-curve / mask filename (e.g. `lc_000046` → `lightcurves/lc_000046.csv` and `masks/lc_000046.npy`).

## `metadata.csv` (key columns)

| Column | Description |
|--------|-------------|
| `name` | Light-curve ID |
| `level` | Difficulty (higher = harder) |
| `has_crossing` | **Training label** (0/1) |
| `noise_ppm` | Noise level |
| `spot0_radius_deg` | Used for sample weights in `train.py` |

Other columns (`inc_star`, `P_rot`, spot geometry, crossing times, etc.) are documented in the CSV header.

## `lightcurves/lc_*.csv`

| Column | Description |
|--------|-------------|
| `time_days` | Time |
| `flux_noisy` | Noisy flux — **model input** |
| `flux_clean` | Clean flux (plots) |
| `crossing_signal_ppm` | Spot-crossing residual signal (ppm) |
| `mask` | Crossing mask (also available as dedicated `.npy`) |
| `in_transit` | 1 during planetary transit |

Length: **240** timesteps per light curve.

## `masks/lc_*.npy`

Dedicated ground-truth crossing mask (`uint8`, shape `(240,)`).  
**Use this for U-Net / Jaccard** — `segmentation_data.load_mask(name)` reads it.

## Notes

- Files here are **not** committed to Git.
- After copy, train from the **repository root**:
  - classifier: `python train.py`
  - U-Net: `python segmentation/train_unet.py`
