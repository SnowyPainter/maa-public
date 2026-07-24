from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def combine_chronologically(positive: dict[str, np.ndarray], negative: dict[str, np.ndarray], key: str) -> np.ndarray:
    values = np.concatenate((positive[key], negative[key]))
    rows = np.concatenate((positive["row"], negative["row"]))
    labels = np.concatenate((np.ones(len(positive["row"]), dtype=np.int64), np.zeros(len(negative["row"]), dtype=np.int64)))
    order = np.lexsort((-labels, rows))
    return values[order]


def evaluate_auc(positive_logit: np.ndarray, negative_logit: np.ndarray) -> float:
    labels = np.concatenate((np.ones(len(positive_logit)), np.zeros(len(negative_logit))))
    logits = np.concatenate((positive_logit, negative_logit))
    return float(roc_auc_score(labels, logits))
