#!/usr/bin/env python3
"""Train one model on the 'train' split and write its predictions for every sample.

    python train.py --model gat --seed 20260807 --data data/bundle --out outputs
    python train.py --model xgboost --seed 20260807 --data data/bundle --out outputs
    python train.py --model lr --data data/bundle --out outputs
    python train.py --model locf --data data/bundle --out outputs

Writes outputs/<model>/seed<seed>/{model.pt | model.joblib, predictions.npy, train_log.json}.
predictions.npy has shape (n_samples, n_targets), rows in the order of samples.csv.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.data import load_bundle, split_rows

GRAPH = ("gat", "gcn")
ALL = ("locf", "lr", "lightgbm", "xgboost", "gcn", "gat")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=ALL)
    ap.add_argument("--seed", type=int, default=0, help="ignored by lr and locf")
    ap.add_argument("--data", required=True, help="data bundle directory")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--device", default="cuda:0", help="graph models only")
    ap.add_argument("--threads", type=int, default=6, help="CPU threads for torch (graph models)")
    a = ap.parse_args()

    out = Path(a.out) / a.model / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.model in GRAPH:
        import torch
        from src.graph_train import train_graph
        torch.set_num_threads(a.threads)
        bundle = load_bundle(a.data, graphs=True)
        state, prob, record = train_graph(bundle, a.model, a.seed, torch.device(a.device))
        torch.save({"state_dict": state, "model": a.model, "seed": a.seed,
                    "vocab_sizes": bundle["meta"]["vocab_sizes"], "n_targets": len(bundle["blocks"])}, out / "model.pt")
    elif a.model == "locf":
        from src.tabular import predict_locf
        bundle = load_bundle(a.data)
        prob = predict_locf(bundle["last_observed"])
        record = {"model": "locf", "note": "rule, no training"}
    else:
        import joblib
        from src.tabular import fit_tabular, predict_tabular
        bundle = load_bundle(a.data, flat=True)
        train_rows = split_rows(bundle["samples"], "train")
        models = fit_tabular(a.model, bundle["flat"], bundle["y"], bundle["mask"], train_rows, a.seed)
        prob = predict_tabular(a.model, models, bundle["flat"])
        joblib.dump({"model": a.model, "seed": a.seed, "per_target": models}, out / "model.joblib")
        record = {"model": a.model, "seed": a.seed, "n_train_rows": int(len(train_rows)),
                  "constant_targets": [b for b, (w, _) in zip(bundle["blocks"], models) if w == "const"]}

    assert np.isfinite(prob).all()
    np.save(out / "predictions.npy", prob.astype(np.float32))
    record["seconds_total"] = round(time.time() - t0, 1)
    (out / "train_log.json").write_text(json.dumps(record, indent=1, default=float))
    print(f"done {a.model} seed {a.seed}: {out / 'predictions.npy'} ({record['seconds_total']}s)")


if __name__ == "__main__":
    main()
