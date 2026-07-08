#!/usr/bin/env python3
"""Use a trained spot-crossing model to make predictions.

  python predict.py lc_000123           # predict one lightcurve by name
  python predict.py --all               # predict every lightcurve -> predictions.csv
  python predict.py --eval              # evaluate on the held-out test split

Loads best_model.keras + best_model_config.json (threshold, label) by default.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from train import load_model

SEQ_LEN = 200


def preprocess_lc(name: str) -> np.ndarray:
    """flux_noisy -> median-normalized, x1000, deepest point centered, + gradient."""
    lc = pd.read_csv(f"dataset/lightcurves/{name}.csv")
    flux = lc["flux_noisy"].values.astype(np.float32)
    flux = flux / np.median(flux) - 1.0
    flux = flux * 1000.0
    center = int(np.argmin(flux))
    flux = np.roll(flux, len(flux) // 2 - center)
    grad = np.gradient(flux).astype(np.float32)
    x = np.stack([flux, grad], axis=-1)
    if len(x) < SEQ_LEN:
        x = np.pad(x, ((0, SEQ_LEN - len(x)), (0, 0)))
    return x[:SEQ_LEN]


def load_config(model_path: str) -> dict:
    config_path = model_path.replace(".keras", "_config.json")
    if not os.path.exists(config_path):
        config_path = "model_config.json"
    with open(config_path) as f:
        return json.load(f)


def predict_names(model, names: list[str], threshold: float):
    X = np.stack([preprocess_lc(n) for n in names])
    prob = model.predict(X, verbose=0).flatten()
    pred = (prob >= threshold).astype(int)
    return prob, pred


def run_single(model, name: str, threshold: float) -> None:
    prob, pred = predict_names(model, [name], threshold)
    print(f"{name}: prob={prob[0]:.3f}  ->  {'crossing' if pred[0] else 'no crossing'} "
          f"(threshold={threshold:.3f})")


def run_all(model, threshold: str, label: str) -> None:
    df = pd.read_csv("dataset/metadata.csv")
    prob, pred = predict_names(model, df["name"].tolist(), threshold)
    out = pd.DataFrame({
        "name": df["name"],
        "level": df.get("level"),
        "y_true": df.get(label),
        "prob": prob,
        "y_pred": pred,
    })
    out.to_csv("predictions.csv", index=False)
    print(f"Wrote predictions.csv  ({len(out)} rows)")


def run_eval(model, threshold: float, label: str, level_max: int) -> None:
    df = pd.read_csv("dataset/metadata.csv")
    df = df[df.level <= level_max].reset_index(drop=True)
    y = df[label].astype(int).values
    _, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=42, stratify=y
    )
    names = df.loc[test_idx, "name"].tolist()
    y_test = y[test_idx]

    prob, y_pred = predict_names(model, names, threshold)
    cm = confusion_matrix(y_test, y_pred)
    print(f"threshold={threshold:.3f}  test_acc={accuracy_score(y_test, y_pred):.2%}")
    print(f"FN={cm[1,0]}  FP={cm[0,1]}  F1={f1_score(y_test, y_pred):.3f}")
    print(classification_report(y_test, y_pred))
    print(cm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", default=None, help="lightcurve name, e.g. lc_000123")
    parser.add_argument("--all", action="store_true", help="predict all -> predictions.csv")
    parser.add_argument("--eval", action="store_true", help="evaluate on test split")
    parser.add_argument("--model", default="best_model.keras", help="model path")
    args = parser.parse_args()

    cfg = load_config(args.model)
    threshold = float(cfg.get("threshold", 0.5))
    label = cfg.get("label", "has_crossing")
    level_max = int(cfg.get("level_max", 10))
    print(f"loaded {args.model}  kernels={cfg.get('kernels', '?')}  label={label}")

    model = load_model(args.model)

    if args.eval:
        run_eval(model, threshold, label, level_max)
    elif args.all:
        run_all(model, threshold, label)
    elif args.name:
        run_single(model, args.name, threshold)
    else:
        parser.error("give a lightcurve name, or use --all / --eval")
