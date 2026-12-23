"""Measurements that are shared by the experiments on the theory."""

import numpy as np
import torch

from breeding import Site


class RecordingSite(Site):
    """Site that stores the lines and the scores of all trials."""

    def trial(s, G, b):
        v = super().trial(G, b)
        s.log.append((np.asarray(G, np.float32), v))
        return v


def correct_predictions(g, G, X, y):
    """Table with one row for each line and one column for each case, true for correct predictions."""
    return torch.cat([(g.logits(G[i : i + 16], X).argmax(2) == y) for i in range(0, len(G), 16)]).numpy()


def design(G):
    """Allele shares and founder shares of the lines."""
    return np.concatenate([G.reshape(len(G), -1) / np.sqrt(G.shape[1]), G.mean(1)], 1).astype(float)


def ridge_prediction(A, v, B):
    """Additive prediction for the rows of B from the training rows A with the accuracies v.

    The penalty is selected on one fifth of the training rows.
    """
    m = A.mean(0)
    A, B = A - m, B - m
    k = len(A) * 4 // 5
    best = None
    for l in np.logspace(-6, 1, 15) * (A**2).sum(1).mean():
        w = np.linalg.solve(A[:k] @ A[:k].T + l * np.eye(k), v[:k] - v[:k].mean())
        e = ((A[k:] @ (A[:k].T @ w) + v[:k].mean() - v[k:]) ** 2).mean()
        best = (e, l) if best is None or e < best[0] else best
    w = np.linalg.solve(A @ A.T + best[1] * np.eye(len(A)), v - v.mean())
    return B @ (A.T @ w) + v.mean()
