from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from .statistics import STATISTIC_NAMES


def chronological_split(n: int, ratio: float) -> tuple[np.ndarray, np.ndarray]:
    cut = min(max(1, int(n * ratio)), n - 1)
    return np.arange(cut), np.arange(cut, n)


def fit_recovery_probes(features, targets, cfg: dict, seed: int) -> list[dict]:
    train, test = chronological_split(len(features), float(cfg["train_ratio"]))
    xs, ys = StandardScaler().fit(features[train]), StandardScaler().fit(targets[train])
    xtr, xte = xs.transform(features[train]), xs.transform(features[test])
    ytr, yte = ys.transform(targets[train]), ys.transform(targets[test])
    models = {
        "ridge": Ridge(alpha=float(cfg.get("ridge_alpha", 10.0))).fit(xtr, ytr),
        "extra_trees": ExtraTreesRegressor(n_estimators=int(cfg["trees"]), min_samples_leaf=int(cfg["min_samples_leaf"]), random_state=seed, n_jobs=-1).fit(xtr, ytr),
    }
    rows = []
    for probe, model in models.items():
        prediction = model.predict(xte)
        for index, statistic in enumerate(STATISTIC_NAMES):
            rows.append({"probe": probe, "statistic": statistic, "r2": float(r2_score(yte[:, index], prediction[:, index])), "mae_standardized": float(np.abs(yte[:, index] - prediction[:, index]).mean())})
    return rows
