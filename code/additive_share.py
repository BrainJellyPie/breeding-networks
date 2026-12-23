"""Additive share of the variance, parts of the gain of one selection step and agreement of predicted and measured accuracy for the 48 families of the theory experiments.

Usage: python additive_share.py PART OF"""

import json
import os
import sys
import time

import numpy as np

from breeding import *
from families import *
from measurements import RecordingSite, correct_predictions
from merging import founders

part, of = int(sys.argv[1]), int(sys.argv[2])
f = f"{os.environ['PROJECT']}/results/additive/part_{part}.json"
os.makedirs(os.path.dirname(f), exist_ok=True)
R = json.load(open(f)) if os.path.exists(f) else []
done = {(q["name"], q["seed"]) for q in R}
t0 = time.time()
names = THEORY_DATASETS


def ols(G, v):
    """Least-squares estimates of the allele effects."""
    A = G.reshape(len(G), -1).astype(float)
    m = A.mean(0)
    w = np.linalg.solve((A - m).T @ (A - m) + 1e-06 * len(A) * np.eye(A.shape[1]), (A - m).T @ (v - v.mean()))
    return w.reshape(G.shape[1:]), v.mean() - m @ w


for i, (s, n) in enumerate((s, n) for s in range(700, 703) for n in names):
    if i % of != part or (n, s) in done:
        continue
    w = make_family(n, s)
    g = Genome(founders(w), w["arch"], seed=s)
    X, y = w["test"]
    X, y = X[:2000], y[:2000]
    r = np.random.default_rng(s + 90000)
    J, K = g.J, g.K
    val = lambda G: correct_predictions(g, G, X, y).mean(1)
    fa = val(g.founders_as_lines())
    P0 = np.tile(np.exp((fa - fa.max()) / (fa.std() / 2)), (J, 1))
    P0 /= P0.sum(1, keepdims=True)
    P0 = 0.9 * P0 + 0.1 / K
    G = draw_lines(P0, 7000, r)
    v = val(G)
    te = slice(6000, 7000)
    out = dict(name=n, seed=s, sd=float(v.std()), founders_eff=float(1 / (P0[0] ** 2).sum()))
    for m in (1300, 2600, 6000):
        a, c = ols(G[:m], v[:m])
        p = (G[te] * a).sum((1, 2)) + c
        out[f"r2_{m}"] = float(1 - ((p - v[te]) ** 2).mean() / v[te].var())
    A = ols(G, v)[0]
    H = draw_lines(P0, 960, r)
    site = Site(g, (X, y), 10**9, s + 90000)
    B = MixedModel(J, K)
    [B.add(H[k : k + 10], site.trial(H[k : k + 10], 20), 20) for k in range(0, 960, 10)]
    a = B.solve()
    u = (G * a).sum((1, 2))
    rr = float(np.corrcoef(u, v)[0, 1])
    out.update(r=rr, slope_true_on_predicted=float(np.polyfit(u, v, 1)[0]))
    kl = lambda Q: float((Q * np.log((Q + 1e-300) / (P0 + 1e-300))).sum())
    base = float(v.mean())
    for intensity in (1.0, 2.0):
        lo, hi = 0.0, 1000000.0
        for _ in range(80):
            h = (lo + hi) / 2
            lo, hi = (h, hi) if np.sqrt(4 * kl(selection_step(P0, a, h))) < intensity else (lo, h)
        Q = selection_step(P0, a, lo)
        out[f"i{intensity:.0f}"] = dict(
            first=intensity * rr * float(v.std()),
            additive=float(((Q - P0) * A).sum()),
            real=float(val(draw_lines(Q, 1000, r)).mean() - base),
        )
    out["programs"] = []
    for T in (6000, 20000):
        log = []
        site = RecordingSite(g, (X, y), T, s + 90000)
        site.log = []
        breed(site, seed=s + 90000, log=log)
        D = site.log[: -max((T - int(T * 0.9)) // 60, 1)]
        nf = max(int(T * 0.2) // (K * 20), 1)
        per = (int(T * 0.9) - nf * K * 20) // 120
        tri = int(np.ceil(per / 10)) if per % 10 != 1 else per // 10
        prev = float(val(draw_lines(log[0]["P"], 250, r)).mean())
        for c, d in enumerate(log[1:]):
            BB = MixedModel(J, K)
            [BB.add(q[0], q[1], 20) for q in D[nf : nf + (c + 1) * tri]]
            a2 = BB.solve()
            dP = d["P"] - d["P0"]
            now = float(val(draw_lines(d["P"], 250, r)).mean())
            out["programs"].append(
                dict(
                    T=T,
                    cycle=c + 1,
                    real=now - prev,
                    own=float((dP * d["a"]).sum()),
                    own2=float((dP * a2).sum()),
                )
            )
            prev = now
    R.append(out)
    json.dump(R, open(f + ".tmp", "w"), default=float)
    os.replace(f + ".tmp", f)
    q = out["programs"]
    print(
        n,
        s,
        {k: round(v_, 3) for k, v_ in out.items() if isinstance(v_, float)},
        {k: round(100 * v_, 2) for k, v_ in out["i2"].items()},
        "predicted/realized",
        round(sum(z["own"] for z in q) / sum(z["real"] for z in q), 2),
        "without founder trial",
        round(sum(z["own2"] for z in q) / sum(z["real"] for z in q), 2),
        round(time.time() - t0),
        "s",
        flush=True,
    )
print("finished", flush=True)
