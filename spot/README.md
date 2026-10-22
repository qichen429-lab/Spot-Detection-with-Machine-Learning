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
```

### 2. Train U-Net + run pipeline

```bash
cd segmentation
python train_unet.py            # -> ../unet_model.keras
python run_pipeline.py          # classifier → U-Net → mean Jaccard
```

## Layout

```text
spot-detect/
├── train.py                      # classifier train (multi-scale CNN + TCN)
├── predict.py                    # classifier eval
├── spot_common.py                # shared load / preprocess / test split
├── best_model.keras              # trained classifier (local)
├── best_model_config.json
├── unet_model.keras              # trained U-Net (local)
├── segmentation/
│   ├── segmentation_data.py      # load LC + masks/*.npy
│   ├── train_unet.py
│   └── run_pipeline.py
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
