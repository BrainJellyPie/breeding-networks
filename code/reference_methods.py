"""Further reference methods for the families of the main comparison: genetic merging with a founder trial, ten founders without statistics of the clients, trials with equal class probabilities, and training at the site with all labels.

Usage: python reference_methods.py PART OF"""

import json
import os
import sys
import time

import numpy as np
import torch

from evaluation import *
from families import *

part, of = int(sys.argv[1]), int(sys.argv[2])
f = f"{os.environ['PROJECT']}/results/reference/part_{part}.json"
os.makedirs(os.path.dirname(f), exist_ok=True)
R = json.load(open(f)) if os.path.exists(f) else []
done = {tuple(q["key"]) for q in R}
t0 = time.time()


def genetic_merging_with_founder_trial(site, seed, b=100, pop=20, mut=0.02):
    """Genetic merging that starts from a founder trial."""
    r = np.random.default_rng(seed)
    J, K = site.g.J, site.g.K
    z, y = founder_trial(site)
    P = np.tile(softmax(z), (J, 1))
    G = draw_lines(0.9 * P + 0.1 / K, pop, r, 1)
    stop = pop * b + int(0.1 * site.T)
    v = site.trial(G, b)
    while site.left >= stop:
        o = np.argsort(-v)[: max(pop // 4, 2)]
        A, B = G[r.choice(o, pop)], G[r.choice(o, pop)]
        N = np.where(r.random((pop, J, 1)) < 0.5, A, B).astype(np.float32)
        q = r.random((pop, J)) < mut
        N[q] = np.eye(K)[r.integers(0, K, q.sum())]
        w = site.trial(N, b)
        G = np.concatenate([G, N])
        v = np.concatenate([v, w])
        o = np.argsort(-v)[:pop]
        G, v = G[o], v[o]
    return final_trial(site, [site.g.founders_as_lines()[y.argmax()], G[0]])


class Balanced(Site):
    """Site that draws the class of every case with equal probability."""

    def trial(s, G, b):
        """Scores of the lines G on b shared random cases."""
        G = np.asarray(G, np.float32)
        s.used += len(G) * b
        assert s.used <= s.T
        c = np.bincount(s.y.numpy(), minlength=int(s.y.max()) + 1)
        p = 1 / c[s.y.numpy()]
        q = torch.as_tensor(s.rng.choice(len(s.y), b, p=p / p.sum()))
        X, y = s.X[q], s.y[q]
        with torch.no_grad():
            return np.concatenate(
                [
                    (forward(s.g.build(G[i : i + 64]), X, s.g.arch).argmax(2) == y).float().mean(1).numpy()
                    for i in range(0, len(G), 64)
                ]
            )


for i, (s, n) in enumerate((s, n) for s in range(100, 110) for n in TABULAR):
    if i % of != part or (n, s) in done:
        continue
    w = make_family(n, s)
    L = founders(w)
    a = w["arch"]
    g = Genome(L, a, seed=s)
    X, y = w["test"]
    yy = y.numpy()
    cls = np.unique(yy)

    def sc(P):
        h = P == yy
        return float(h.mean()), float(np.mean([h[yy == c].mean() for c in cls]))

    pr = lambda ws: predict(ws, X, a)[0].argmax(1).numpy()
    one = lambda G, gg=g: [q[0] for q in gg.build(np.asarray(G, np.float32)[None])]
    O = []

    def put(T, k, P):
        u = sc(P)
        O.append(dict(T=T, method=k, acc=u[0], balanced=u[1]))

    H = merged_candidates(w)
    L10 = L[: len(w["F"]) + 4]
    g10 = Genome(L10, a, seed=s)
    Xv, yv = w["val"]
    for T in (6000, 20000):
        put(T, "proposed", pr(one(breed(Site(g, w["val"], T, s), seed=s))))
        put(
            T,
            "mass selection",
            pr(one(BASELINES["mass selection"][0](Site(g, w["val"], T, s), seed=s, b=20))),
        )
        put(T, "RegMean", pr(select_candidate(H["RegMean"], w, T, s)))
        put(T, "best founder", pr(select_candidate(L, w, T, s)))
        put(
            T,
            "genetic merging, founder start",
            pr(one(genetic_merging_with_founder_trial(Site(g, w["val"], T, s), s))),
        )
        put(T, "proposed, founders from weights", pr(one(breed(Site(g10, w["val"], T, s), seed=s), g10)))
        put(T, "proposed, balanced cases", pr(one(breed(Balanced(g, w["val"], T, s), seed=s))))
    best = L[int(np.argmax([acc(q, Xv, yv, a) for q in L]))]
    put(0, "local fine-tuning", pr(train(best, Xv, yv, a, 15, seed=s)))
    put(0, "local training from the ancestor", pr(train(w["base"], Xv, yv, a, 15, seed=s)))
    h = lambda ws, Z: torch.relu(
        torch.relu(Z @ ws[0][:, :-1].T + ws[0][:, -1]) @ ws[1][:, :-1].T + ws[1][:, -1]
    )
    head = train([best[2]], h(best, Xv), yv, [a[2]], 15, seed=s)
    put(0, "local last layer", pr([best[0], best[1], head[0]]))
    R.append(dict(key=[n, s], R=O))
    json.dump(R, open(f + ".tmp", "w"))
    os.replace(f + ".tmp", f)
    print(
        n,
        s,
        {(q["method"][:22], q["T"]): round(100 * q["acc"], 1) for q in O if q["T"] in (0, 20000)},
        round(time.time() - t0),
        "s",
        flush=True,
    )
print("finished", flush=True)
