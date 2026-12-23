"""Forecast of the accuracy of prediction and of the gain of one generation from scores alone.

Usage: python forecast_from_scores.py PART OF"""

import json
import os
import sys
import time

import numpy as np

from breeding import *
from families import *
from measurements import correct_predictions
from merging import founders

part, of = int(sys.argv[1]), int(sys.argv[2])
f = f"{os.environ['PROJECT']}/results/scores_only/part_{part}.json"
os.makedirs(os.path.dirname(f), exist_ok=True)
R = json.load(open(f)) if os.path.exists(f) else []
done = {(q["name"], q["seed"]) for q in R}
t0 = time.time()
m, b = 10, 20
names = THEORY_DATASETS
for i, (s, n) in enumerate((s, n) for s in range(700, 703) for n in names):
    if i % of != part or (n, s) in done:
        continue
    w = make_family(n, s)
    g = Genome(founders(w), w["arch"], seed=s)
    X, y = w["test"]
    X, y = X[:2000], y[:2000]
    r = np.random.default_rng(s + 50000)
    J, K = g.J, g.K
    val = lambda G: correct_predictions(g, G, X, y).mean(1)
    fa = val(g.founders_as_lines())
    P0 = np.tile(np.exp((fa - fa.max()) / (fa.std() / 2)), (J, 1))
    P0 /= P0.sum(1, keepdims=True)
    P0 = 0.9 * P0 + 0.1 / K
    H = draw_lines(P0, 960, r)
    site = Site(g, (X, y), 10**9, s + 50000)
    Y = np.array([site.trial(H[k : k + m], b) for k in range(0, 960, m)])
    G2 = draw_lines(P0, 600, r)
    v2 = val(G2)
    mu0 = v2.mean()
    tr = np.repeat(np.arange(96), m)
    for N in (240, 480, 960):
        B = MixedModel(J, K)
        [B.add(H[k * m : (k + 1) * m], Y[k], b) for k in range(N // m)]
        a = B.solve()
        kl = lambda Q: float((Q * np.log((Q + 1e-300) / (P0 + 1e-300))).sum())
        A = B.design(H[:N])
        A -= A.mean(0)
        d = (A**2).sum(1).mean()
        z = (Y[: N // m] - Y[: N // m].mean(1, keepdims=True)).ravel()
        vy = float((z**2).sum() / (N - N // m))
        off = tr[:N, None] != tr[None, :N]
        q = float((A @ A.T / d * np.outer(z, z))[off].mean() / (1 - 1 / m) ** 2 / vy)
        x = max(N * (1 - 1 / m) * q, 0.0)
        ra = float(np.sqrt(x / (1 + x)))
        sa = float(np.sqrt(B.va * d))
        u = (G2 * a).sum((1, 2))
        c = float(np.corrcoef(u, v2)[0, 1]) if u.std() > 0 else 0.0
        out = dict(name=n, seed=s, N=N, evaluations=N * b, r=c, sigma=float(v2.std()), r_add=ra, sigma_add=sa)
        for intensity in (1.0, 2.0):
            lo, hi = 0.0, 1000000.0
            for _ in range(80):
                h = (lo + hi) / 2
                lo, hi = (h, hi) if np.sqrt(4 * kl(selection_step(P0, a, h))) < intensity else (lo, h)
            Q = selection_step(P0, a, lo)
            inten = float(np.sqrt(4 * kl(Q)))
            out[f"i{intensity:.0f}"] = dict(
                i=inten,
                forecast=inten * ra * sa,
                measured_r_sigma=inten * c * float(v2.std()),
                model=float(((Q - P0) * a).sum()),
                real=float(val(draw_lines(Q, 600, r)).mean() - mu0),
            )
        R.append(out)
    json.dump(R, open(f + ".tmp", "w"), default=float)
    os.replace(f + ".tmp", f)
    print(
        n,
        s,
        [
            (
                q["N"],
                round(q["r"], 2),
                round(q["r_add"], 2),
                round(100 * q["i2"]["real"], 2),
                round(100 * q["i2"]["forecast"], 2),
                round(100 * q["i2"]["measured_r_sigma"], 2),
            )
            for q in R[-3:]
        ],
        round(time.time() - t0),
        "s",
        flush=True,
    )
print("finished", flush=True)
