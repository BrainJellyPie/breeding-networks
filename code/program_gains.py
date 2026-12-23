"""Realized gains during breeding programs on the evaluation pool and on the test cases.

Usage: python program_gains.py PART OF"""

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
f = f"{os.environ['PROJECT']}/results/program_gains/part_{part}.json"
os.makedirs(os.path.dirname(f), exist_ok=True)
R = json.load(open(f)) if os.path.exists(f) else []
done = {(q["name"], q["seed"]) for q in R}
t0 = time.time()
names = THEORY_DATASETS
kl = lambda Q, P: float((Q * np.log((Q + 1e-300) / (P + 1e-300))).sum())


def left_out(J, K, old, new, folds=10):
    """Covariance between the scores of trials that were left out and values that were predicted without them."""
    base = MixedModel(J, K)
    [base.add(G, v, 20) for G, v in old]
    c = s = n = 0.0
    for k in range(min(folds, len(new))):
        B = MixedModel(J, K)
        B.S, B.t, B.yy, B.n = base.S.copy(), base.t.copy(), base.yy, base.n
        [B.add(G, v, 20) for i, (G, v) in enumerate(new) if i % folds != k]
        a = B.solve()
        for i, (G, v) in enumerate(new):
            if i % folds == k:
                u = (G * a).sum((1, 2))
                u = u - u.mean()
                c += u @ (v - v.mean())
                s += u @ u
                n += len(v) - 1
    return c / n, s / n


for i, (s, n) in enumerate((s, n) for s in range(700, 703) for n in names):
    if i % of != part or (n, s) in done:
        continue
    w = make_family(n, s)
    g = Genome(founders(w), w["arch"], seed=s)
    X, y = w["test"]
    Xv, yv = w["val"]
    r = np.random.default_rng(s + 40000)
    J, K = g.J, g.K
    rows = []
    end = []
    for T in (6000, 20000):
        log = []
        site = RecordingSite(g, (Xv, yv), T, s + 40000)
        site.log = []
        out = breed(site, seed=s + 40000, log=log)
        nl = (int(T * 0.9) - max(int(T * 0.2) // (K * 20), 1) * K * 20) // 120
        nf = max(int(T * 0.2) // (K * 20), 1)
        tri = len([q for q in range(0, nl - 1, 10) if len(range(q, min(q + 10, nl))) > 1])
        m = lambda G, A=X, b=y: float(correct_predictions(g, G, A, b).mean())
        G0 = draw_lines(log[0]["P"], 300, r)
        prev, pv = m(G0), m(G0, Xv, yv)
        for c, d in enumerate(log[1:]):
            new = site.log[nf + c * tri : nf + (c + 1) * tri]
            cu, su = left_out(J, K, site.log[: nf + c * tri], new)
            G1 = draw_lines(d["P"], 300, r)
            now, nv = m(G1), m(G1, Xv, yv)
            it = (4 * kl(d["P"], d["P0"])) ** 0.5
            rows.append(
                dict(
                    T=T,
                    cycle=c + 1,
                    i=it,
                    forecast=it * cu / (su**0.5 + 1e-12),
                    own=float(((d["P"] - d["P0"]) * d["a"]).sum()),
                    real=now - prev,
                    real_pool=nv - pv,
                )
            )
            prev, pv = now, nv
        fin = np.stack([g.founders_as_lines()[log[0]["y0"].argmax()], log[-1]["P"].astype(np.float32)])
        S = (log[-1]["P"] + 1e-12) ** 3
        S = (S / S.sum(1, keepdims=True)).astype(np.float32)
        C = np.concatenate([fin, S[None]])
        k = int(np.abs(C - out[None]).sum((1, 2)).argmin())
        end.append(dict(T=T, choice=k, acc=correct_predictions(g, C, X, y).mean(1).tolist(), pool_mean=prev))
    R.append(dict(name=n, seed=s, rows=rows, end=end))
    json.dump(R, open(f + ".tmp", "w"), default=float)
    os.replace(f + ".tmp", f)
    print(
        n,
        s,
        {
            T: (
                round(100 * sum(q["forecast"] for q in rows if q["T"] == T), 2),
                round(100 * sum(q["real"] for q in rows if q["T"] == T), 2),
                round(100 * sum(q["own"] for q in rows if q["T"] == T), 2),
            )
            for T in (6000, 20000)
        },
        round(time.time() - t0),
        flush=True,
    )
print("finished", flush=True)
