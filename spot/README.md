# Spot crossing detection

Two-stage pipeline on synthetic light curves:

1. **Classifier** (`train.py` / `predict.py`) — predict `has_crossing` from `flux_noisy` (+ gradient)
2. **U-Net** (`segmentation/`) — localize crossing segments; score with Jaccard

## Quick start

```bash
cd "/Users/keledemac/spot detect/spot"
conda activate tf-metal   # Apple Metal GPU
pip install -r requirements.txt
```

### Data

```text
dataset/metadata.csv
dataset/lightcurves/lc_*.csv
dataset/masks/lc_*.npy      ← dedicated crossing masks
```

See [dataset/README.md](dataset/README.md).

## Workflow

### 1. Train classifier

```bash
python train.py                 # -> best_model.keras + best_model_config.json
python predict.py               # evaluate on held-out 20% test split
python export_error_examples.py # FN/FP light-curve plots (Desktop)
```

### 2. Saliency (false positives) + probability calibration

```bash
python saliency_fp.py                    # FP saliency overlays -> figures/saliency_fp/
python calibrate_probs.py                # reliability + ECE -> figures/calibration/
python calibrate_probs.py --fit-temperature   # optional: val-fit T, report cal ECE
```

Saliency: gradient of `P(has_crossing)` w.r.t. the model input (1D), for high-confidence FPs.  
Calibration: when the model says ~80%, check whether ~80% of those are true crossings (reliability diagram + ECE).

### 3. Train U-Net + run pipeline

```bash
cd segmentation
python train_unet.py            # -> ../unet_model.keras
python run_pipeline.py          # classifier → U-Net → mean Jaccard
python plot_pipeline_errors.py  # FN/FP / bad-Jaccard plots
```

## Layout

```text
spot-detect/
├── train.py                      # classifier train (multi-scale CNN + TCN)
├── predict.py                    # classifier eval
├── spot_common.py                # shared load / preprocess / test split
├── saliency_fp.py                # FP saliency maps
├── calibrate_probs.py            # reliability diagram + ECE
├── best_model.keras              # trained classifier (local)
├── best_model_config.json
├── unet_model.keras              # trained U-Net (local)
├── figures/                      # saliency_fp/ + calibration/ (generated)
├── segmentation/
│   ├── segmentation_data.py      # load LC + masks/*.npy
│   ├── train_unet.py
│   ├── run_pipeline.py
│   └── plot_pipeline_errors.py
└── dataset/
    ├── metadata.csv
    ├── lightcurves/
    └── masks/
```

## Notes

- Test split: 20% stratified, `random_state=42`; validation is 15% of train.
- Preprocess: median-norm → ×1000 → roll deepest point to centre → pad/truncate to length 200.
- Masks for U-Net come from `dataset/masks/{name}.npy` (not the CSV `mask` column).
- Data and `.keras` files are gitignored.
