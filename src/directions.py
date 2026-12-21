"""Linear-direction helpers (numpy only).

Adapted from src/em_dynamics/directions.py in github.com/Joey-Ji/em-formation-dynamics
(MIT licence, Copyright (c) 2026 Junyi Ji). Functions are unchanged apart from small edits.

Activations are arrays of shape (n_examples, d_model) at one residual-stream layer.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def diff_of_means(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Direction = mean(pos) - mean(neg). pos = misaligned answers, neg = aligned answers."""
    return np.asarray(pos, dtype=np.float64).mean(axis=0) - np.asarray(neg, dtype=np.float64).mean(axis=0)


def unit(v: np.ndarray) -> np.ndarray:
    """Unit-normalise a vector; returns it unchanged if it has zero length."""
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(unit(a), unit(b)))


def project(acts: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Scalar projection of each activation onto the unit direction: (n, d) -> (n,)."""
    return np.asarray(acts, dtype=np.float64) @ unit(direction)


def direction_auroc(pos: np.ndarray, neg: np.ndarray, direction: np.ndarray) -> float:
    """How well the 1-D projection separates pos (label 1) from neg (label 0). 0.5 = chance."""
    p, n = project(pos, direction), project(neg, direction)
    labels = np.concatenate([np.ones(len(p)), np.zeros(len(n))])
    return float(roc_auc_score(labels, np.concatenate([p, n])))
