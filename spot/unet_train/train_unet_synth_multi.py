#!/usr/bin/env python3
"""Train U-Net on multi-spot catalogue synthetics. Does not overwrite unet_model.keras."""

from __future__ import annotations

import sys
from pathlib import Path

from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from segmentation_data import PROJECT, FluxNoiseSequence
from train_unet import build_unet

WINDOWS = PROJECT / "synth_multi_windows.npz"
MODEL_OUT = PROJECT / "unet_synth_multi.keras"
EPOCHS = 40
BATCH_SIZE = 32
SEED = 42


def main() -> None:
    import numpy as np

    z = np.load(WINDOWS)
    x, y = z["x"], z["y"]
    print(f"synth_multi {x.shape}  (no real Kepler flux)")
    x_tr, x_va, y_tr, y_va = train_test_split(x, y, test_size=0.15, random_state=SEED, shuffle=True)
    model = build_unet(n_channels=x.shape[-1])
    model.fit(
        FluxNoiseSequence(x_tr, y_tr, batch_size=BATCH_SIZE, shuffle=True, seed=SEED),
        validation_data=(x_va, y_va),
        epochs=EPOCHS,
        callbacks=[
            EarlyStopping(monitor="val_soft_jaccard_metric", mode="max", patience=8, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_soft_jaccard_metric", mode="max", factor=0.5, patience=3, min_lr=1e-5),
            ModelCheckpoint(str(MODEL_OUT), monitor="val_soft_jaccard_metric", mode="max", save_best_only=True),
        ],
    )
    model.save(MODEL_OUT)
    print(f"Saved {MODEL_OUT}")


if __name__ == "__main__":
    main()
