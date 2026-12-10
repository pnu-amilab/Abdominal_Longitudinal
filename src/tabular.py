"""Tabular baselines (one binary model per target pathology) and LOCF.

    xgboost   XGBoost (native API): 300 rounds, eta 0.05, depth 4, row / column subsample 0.8, L2 1.0,
              scale_pos_weight = #negative / #positive, hist trees
    lightgbm  LightGBM with the same budget: 300 trees, 15 leaves, depth 4, lr 0.05, subsample 0.8, colsample 0.8,
              L2 1.0, scale_pos_weight, min_child_samples 10
    lr        L2 logistic regression, C = 0.1, balanced class weights, standardised inputs
    locf      last observation carried forward: 0.95 if the most recently assessed status is positive, 0.05 if negative,
              0.1 if the target was never assessed (no training)

A target is fitted only when its labelled training rows number >= 30, contain >= 5 positives and at least one negative;
otherwise the model for that target is the constant training prevalence.
"""
import numpy as np

TABULAR = ("xgboost", "lightgbm", "lr")


def _fit_one(kind, X, y, seed, threads):
    if kind == "xgboost":
        import xgboost as xgb
        params = {"objective": "binary:logistic", "eta": 0.05, "max_depth": 4, "subsample": 0.8,
                  "colsample_bytree": 0.8, "lambda": 1.0,
                  "scale_pos_weight": float((len(y) - y.sum()) / max(y.sum(), 1e-9)),
                  "tree_method": "hist", "seed": int(seed), "nthread": threads}
        return xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=300)
    if kind == "lightgbm":
        from lightgbm import LGBMClassifier
        clf = LGBMClassifier(n_estimators=300, num_leaves=15, max_depth=4, learning_rate=0.05,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                             scale_pos_weight=float((len(y) - y.sum()) / max(y.sum(), 1)), min_child_samples=10,
                             random_state=seed, n_jobs=threads, verbose=-1)
        return clf.fit(np.nan_to_num(X), y)
    if kind == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        X = np.nan_to_num(X)
        scaler = StandardScaler().fit(X)
        clf = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(scaler.transform(X), y)
        return scaler, clf
    raise ValueError(kind)


def _predict_one(kind, model, X):
    if kind == "xgboost":
        import xgboost as xgb
        return model.predict(xgb.DMatrix(X))
    if kind == "lightgbm":
        return model.predict_proba(np.nan_to_num(X))[:, 1]
    if kind == "lr":
        scaler, clf = model
        return clf.predict_proba(scaler.transform(np.nan_to_num(X)))[:, 1]
    raise ValueError(kind)


def fit_tabular(kind, X, y, mask, train_rows, seed=0, threads=None):
    """Fit one model per target on the labelled training rows. Returns a list with, per target,
    ("const", prevalence) or ("model", fitted model)."""
    threads = {"xgboost": 6, "lightgbm": 8}.get(kind) if threads is None else threads
    models = []
    for j in range(y.shape[1]):
        rows = train_rows[mask[train_rows, j] > 0.5]
        yy = y[rows, j].astype(np.float64) if kind == "xgboost" else y[rows, j]
        if len(rows) < 30 or yy.sum() < 5 or yy.sum() == len(yy):
            models.append(("const", float(yy.mean()) if len(rows) else 0.5))
        else:
            models.append(("model", _fit_one(kind, X[rows], yy, seed, threads)))
    return models


def predict_tabular(kind, models, X):
    """Probabilities (n_samples, n_targets)."""
    prob = np.zeros((X.shape[0], len(models)), dtype=np.float32)
    for j, (what, m) in enumerate(models):
        prob[:, j] = m if what == "const" else _predict_one(kind, m, X)
    return prob


def predict_locf(last_observed):
    """last_observed: 1 positive, 0 negative, -1 never assessed."""
    return np.select([last_observed == 1, last_observed == 0], [0.95, 0.05], 0.1).astype(np.float32)
