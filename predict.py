#!/usr/bin/env python3
"""Inference with a trained model file (model.pt for graph models, model.joblib for tabular models).

    python predict.py --checkpoint outputs/gat/seed20260807/model.pt --data data/bundle --out pred_gat.npy
    python predict.py --checkpoint outputs/xgboost/seed20260807/model.joblib --data data/bundle --out pred_xgb.npy

The data bundle must use the same vocabulary / feature layout as the one the model was trained on.
"""
import argparse

import numpy as np

from src.data import load_bundle


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help=".npy file, (n_samples, n_targets) probabilities")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    if a.checkpoint.endswith(".pt"):
        import torch
        from src.graph_model import build_model, predict
        ck = torch.load(a.checkpoint, map_location="cpu")
        bundle = load_bundle(a.data, graphs=True)
        assert ck["vocab_sizes"] == bundle["meta"]["vocab_sizes"], "vocabulary differs from the training bundle"
        model = build_model(ck["model"], ck["vocab_sizes"], ck["n_targets"])
        model.load_state_dict(ck["state_dict"], strict=True)
        device = torch.device(a.device)
        prob = predict(model.to(device), bundle["graphs"], device)
    else:
        import joblib
        from src.tabular import predict_tabular
        ck = joblib.load(a.checkpoint)
        bundle = load_bundle(a.data, flat=True)
        prob = predict_tabular(ck["model"], ck["per_target"], bundle["flat"])
    np.save(a.out, prob.astype(np.float32))
    print(f"wrote {a.out} {prob.shape}")


if __name__ == "__main__":
    main()
