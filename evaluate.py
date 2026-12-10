#!/usr/bin/env python3
"""Macro AUROC on the test split, one prediction pair per test patient (the patient's final visit).

    python evaluate.py --data data/bundle --pred-dir outputs

For every model folder in --pred-dir the predictions of all seeds (outputs/<model>/seed*/predictions.npy) are averaged.

Layers
    all        every labelled final-visit pair
    prev_neg   pairs whose target was negative at the previous visit
    prev_pos   pairs whose target was positive at the previous visit
Macro AUROC = unweighted mean of the per-target AUROCs over targets with at least one positive and one negative pair.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data import load_bundle

ORDER = ("locf", "lr", "lightgbm", "xgboost", "gcn", "gat")
NAMES = {"locf": "LOCF", "lr": "Logistic regression", "lightgbm": "LightGBM", "xgboost": "XGBoost",
         "gcn": "Graph convolutional fusion", "gat": "Temporal graph attention fusion"}


def evaluate(bundle, prob):
    s = bundle["samples"]
    rows = np.flatnonzero(s["split"].eq("test").to_numpy() & s["is_final_visit"].astype(bool).to_numpy())
    y, mask, prev = bundle["y"].astype(bool), bundle["mask"].astype(bool), bundle["prev_state"]
    layers = {"all": np.ones_like(mask), "prev_neg": prev == 0, "prev_pos": prev >= 1}
    macro, per_target = {}, []
    for name, layer in layers.items():
        aucs = []
        for j, block in enumerate(bundle["blocks"]):
            idx = rows[mask[rows, j] & layer[rows, j]]
            yy = y[idx, j]
            n_pos = int(yy.sum())
            auc = roc_auc_score(yy, prob[idx, j].astype(np.float64)) if 0 < n_pos < len(yy) else np.nan
            per_target.append({"layer": name, "target": block, "n_pos": n_pos, "n_neg": len(yy) - n_pos, "auroc": auc})
            if np.isfinite(auc):
                aucs.append(auc)
        macro[name] = (float(np.mean(aucs)), len(aucs))
    return macro, pd.DataFrame(per_target)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pred-dir", default="outputs")
    ap.add_argument("--save", default=None, help="optional prefix for CSV output (<prefix>_macro.csv, <prefix>_per_target.csv)")
    a = ap.parse_args()

    bundle = load_bundle(a.data)
    found = [m.name for m in Path(a.pred_dir).iterdir() if m.is_dir() and list(m.glob("seed*/predictions.npy"))]
    models = [m for m in ORDER if m in found] + sorted(m for m in found if m not in ORDER)
    rows, per = [], []
    for m in models:
        files = sorted(Path(a.pred_dir, m).glob("seed*/predictions.npy"))
        prob = np.mean(np.stack([np.load(f) for f in files]), axis=0)
        macro, table = evaluate(bundle, prob)
        rows.append({"model": NAMES.get(m, m), "n_seeds": len(files),
                     **{f"macro_auroc_{k}": round(v[0], 4) for k, v in macro.items()},
                     **{f"n_targets_{k}": v[1] for k, v in macro.items()}})
        per.append(table.assign(model=NAMES.get(m, m)))
    res = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res.to_string(index=False))
    if a.save:
        res.to_csv(f"{a.save}_macro.csv", index=False)
        pd.concat(per).to_csv(f"{a.save}_per_target.csv", index=False)


if __name__ == "__main__":
    main()
