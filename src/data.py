"""Loading the prepared data bundle (see README, "Data format")."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

MODALITIES = ("health", "questionnaire", "pathology")


def load_bundle(data_dir, flat=False, graphs=False):
    """Read a data bundle directory.

    Returns a dict with
        samples        DataFrame (sample_index, patient_index, split, is_final_visit)
        y, mask        (n_samples, n_targets) float32; mask = 1 where the target is labelled
        prev_state     (n_samples, n_targets) int8, status at the previous visit (0 negative, >= 1 positive, < 0 unknown)
        last_observed  (n_samples, n_targets) int8, most recently assessed status (1 positive, 0 negative, -1 never)
        blocks         list of target names
        meta           dict (vocab_sizes, ...)
        flat           (n_samples, n_features) float64            if flat=True
        graphs         list of per-sample graph dicts             if graphs=True
    """
    d = Path(data_dir)
    lab = np.load(d / "labels.npz", allow_pickle=False)
    out = {
        "samples": pd.read_csv(d / "samples.csv"),
        "y": lab["y"].astype(np.float32),
        "mask": lab["mask"].astype(np.float32),
        "prev_state": lab["prev_state"],
        "last_observed": lab["last_observed"],
        "blocks": [str(b) for b in lab["blocks"]],
        "meta": json.loads((d / "meta.json").read_text()),
    }
    if flat:
        # Keep float64: the reported tree models were trained on float64 inputs (float32 changes LightGBM splits).
        out["flat"] = np.load(d / "flat_features.npy")
    if graphs:
        with open(d / "graphs.pkl", "rb") as h:
            out["graphs"] = pickle.load(h)
    return out


def split_rows(samples, name):
    """Row indices of one split ('train', 'validation' or 'test')."""
    return np.flatnonzero(samples["split"].eq(name).to_numpy())
