"""Crosses between client networks and breeding programs with the clients as founders."""

import numpy as np

from breeding import *
from measurements import *


def cross_clients(w, s):
    """Cross all pairs of clients and breed one network from the clients."""
    F = w["F"]
    g = Genome(F, w["arch"], seed=s)
    X, y = w["test"]
    X, y = X[:2000], y[:2000]
    r = np.random.default_rng(s)
    J, K = g.J, g.K
    val = lambda G: correct_predictions(g, G, X, y).mean(1)
    pa = val(g.founders_as_lines())
    U = np.full((J, K), 1 / K)
    G = draw_lines(U, 900, r)
    v = val(G)
    B = MixedModel(J, K)
    A = B.design(G)
    p = ridge_prediction(A[:720], v[:720], A[720:])
    add = 1 - ((p - v[720:]) ** 2).mean() / v[720:].var()
    f = [flat(q) for q in F]
    b = flat(w["base"])
    cross = []
    for a in range(K):
        for c in range(a + 1, K):
            H = np.eye(K, dtype=np.float32)[np.where(r.random((24, J)) < 0.5, a, c)]
            mid = np.zeros((1, J, K), np.float32)
            mid[:, :, [a, c]] = 0.5
            q = val(np.concatenate([H, mid]))
            cross.append(
                dict(
                    mid=float((pa[a] + pa[c]) / 2),
                    child=float(q[:24].mean()),
                    blend=float(q[24]),
                    dist=float((f[a] - f[c]).norm() / (0.5 * (f[a].norm() + f[c].norm()))),
                )
            )
    G = breed(Site(g, w["val"], 20000, s), seed=s)
    return dict(
        parents=pa.tolist(),
        offspring=float(v.mean()),
        offspring_sd=float(v.std()),
        add=float(add),
        cross=cross,
        bred=float(val(G[None])[0]),
        dist=float(np.mean([c["dist"] for c in cross])),
        from_base=float(np.mean([float((q - b).norm() / b.norm()) for q in f])),
    )
