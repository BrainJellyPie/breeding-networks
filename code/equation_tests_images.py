"""Inheritance and accuracy of prediction for convolutional networks.

Usage: python equation_tests_images.py PART OF SEEDS"""

import json
import os
import sys
import time

import numpy as np

from breeding import *
from families import *
from measurements import *
from merging import founders

part, of, seeds = int(sys.argv[1]), int(sys.argv[2]), eval(sys.argv[3])
f = f"{os.environ['PROJECT']}/results/theory_images/part_{part}.json"
os.makedirs(os.path.dirname(f), exist_ok=True)
R = json.load(open(f)) if os.path.exists(f) else []
done = {(q["name"], q["seed"]) for q in R}
t0 = time.time()
for i, (s, n) in enumerate((s, n) for s in seeds for n in IMAGES):
    if i % of != part or (n, s) in done:
        continue
    w = make_family(n, s)
    L = founders(w)
    g = Genome(L, w["arch"], seed=s)
    X, y = w["test"]
    X, y = X[:1000], y[:1000]
    r = np.random.default_rng(s)
    J, K = g.J, g.K
    val = lambda G: correct_predictions(g, G, X, y).mean(1)
    fa = val(g.founders_as_lines())
    P0 = np.tile(np.exp((fa - fa.max()) / (fa.std() / 2)), (J, 1))
    P0 /= P0.sum(1, keepdims=True)
    P0 = 0.9 * P0 + 0.1 / K
    G = draw_lines(P0, 1600, r)
    Y = correct_predictions(g, G, X, y)
    v = Y.mean(1)
    pr = ridge_prediction(design(G[:1300]), v[:1300], design(G[1300:]))
    oos = float(1 - ((pr - v[1300:]) ** 2).mean() / v[1300:].var())
    q = Y.mean(0)
    s2 = float((Y - v[:, None] - q + v.mean()).var())
    vg = float(v.var())
    A = MixedModel(J, K).design(G)
    A -= A.mean(0)
    d = (A**2).sum(1).mean()
    z = v - v.mean()
    off = ~np.eye(len(G), dtype=bool)
    al = float((A @ A.T / d * np.outer(z, z))[off].mean() / v.var())
    share = float(np.clip(max(oos, 0.01) * (1 + 1 / (max(al, 0.0001) * 1300)), 0, 1))
    par = v[:1000]
    a, b = r.integers(0, 1000, 800), r.integers(0, 1000, 800)
    keep = a != b
    a, b = a[keep], b[keep]

    def pass_alleles(Gx):
        """Pass one allele of each gene to the offspring."""
        c = Gx.cumsum(2)
        return np.eye(K, dtype=np.float32)[(r.random((*Gx.shape[:2], 1)) > c).sum(2).clip(0, K - 1)]

    ch = val((pass_alleles(G[a]) + pass_alleles(G[b])) / 2)
    slope = float(np.polyfit((par[a] + par[b]) / 2, ch, 1)[0])
    acc = []
    G2, v2 = G[1000:1600], v[1000:1600]
    site = Site(g, (X, y), 10**9, s)
    for b in (5, 20, 80):
        for N in (30, 60, 120, 240, 480, 960):
            B = MixedModel(J, K)
            H = draw_lines(P0, N, r)
            for k in range(0, N, 10):
                B.add(H[k : k + 10], site.trial(H[k : k + 10], b), b)
            u = (G2 * B.solve()).sum((1, 2))
            c = np.corrcoef(u, v2)[0, 1] if u.std() > 0 else 0.0
            h2 = share * vg / (vg + s2 / b)
            x = N * 0.9 * h2 * al / share
            acc.append(dict(N=N, b=b, r=float(c), theory=float(np.sqrt(x / (1 + x) * share))))
    R.append(
        dict(
            name=n,
            seed=s,
            slope=slope,
            oos=oos,
            align=al,
            share=share,
            sd=vg**0.5,
            mean=float(v.mean()),
            best=float(fa.max()),
            accuracy=acc,
        )
    )
    json.dump(R, open(f, "w"))
    print(
        n,
        s,
        f"slope {slope:.2f} R2 {oos:.2f} share {share:.2f} genes {share / al:.0f} sd {100 * vg ** 0.5:.2f} mean {v.mean():.3f} best founder {fa.max():.3f} r {np.mean([q['r'] for q in acc]):.3f} forecast {np.mean([q['theory'] for q in acc]):.3f}",
        round(time.time() - t0),
        "s",
        flush=True,
    )
