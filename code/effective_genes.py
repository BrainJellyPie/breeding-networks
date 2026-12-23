"""Alignment between the relationships of lines and their accuracies, from which the effective number of genes is computed.

Usage: python effective_genes.py"""

import json
import os

import numpy as np

from breeding import *
from families import *
from measurements import correct_predictions
from merging import founders

names = THEORY_DATASETS
out = []
for s in range(700, 703):
    for n in names:
        w = make_family(n, s)
        g = Genome(founders(w), w["arch"], seed=s)
        X, y = w["test"]
        X, y = X[:2000], y[:2000]
        r = np.random.default_rng(s)
        J, K = g.J, g.K
        val = lambda G: correct_predictions(g, G, X, y).mean(1)
        fa = val(g.founders_as_lines())
        P0 = np.tile(np.exp((fa - fa.max()) / (fa.std() / 2)), (J, 1))
        P0 /= P0.sum(1, keepdims=True)
        P0 = 0.9 * P0 + 0.1 / K
        G = draw_lines(P0, 1600, r)
        v = val(G)
        A = MixedModel(J, K).design(G)
        A -= A.mean(0)
        d = (A**2).sum(1).mean()
        z = v - v.mean()
        nn = len(G)
        off = ~np.eye(nn, dtype=bool)
        Kr = A @ A.T / d
        e = np.linalg.eigvalsh(A.T @ A)[::-1]
        out.append(
            dict(
                name=n,
                seed=s,
                align=float((Kr * np.outer(z, z))[off].mean() / v.var()),
                relationship_Me=float(1 / (Kr[off] ** 2).mean()),
                vg=float(v.var()),
                mean=float(v.mean()),
            )
        )
        json.dump(out, open(os.environ["PROJECT"] + "/results/effective_genes.json", "w"))
print("done", len(out))
