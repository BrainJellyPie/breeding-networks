"""Forecast of the gain from trials that are left out in turn for the programs of program_gains.py.

Usage: python program_forecast.py PART OF"""

import json
import os
import sys
import time

from breeding import *
from families import *
from measurements import RecordingSite
from merging import founders

part, of = int(sys.argv[1]), int(sys.argv[2])
f = f"{os.environ['PROJECT']}/results/program_forecast/part_{part}.json"
os.makedirs(os.path.dirname(f), exist_ok=True)
R = json.load(open(f)) if os.path.exists(f) else []
done = {(q["name"], q["seed"]) for q in R}
t0 = time.time()
names = THEORY_DATASETS


def left_out(J, K, old, new, P, folds=10, mix=0.05):
    """Covariance between the scores of trials that were left out and values that were predicted without them."""
    base = MixedModel(J, K)
    [base.add(G, v, 20) for G, v in old]
    Rm = (1 - mix) * P + mix / K
    c = n = 0.0
    for k in range(min(folds, len(new))):
        B = MixedModel(J, K)
        B.S, B.t, B.yy, B.n = base.S.copy(), base.t.copy(), base.yy, base.n
        [B.add(G, v, 20) for i, (G, v) in enumerate(new) if i % folds != k]
        a = B.solve()
        W = 2 * (selection_step(P, a, 1 / B.effect_sd(P)) - P) / Rm
        for i, (G, v) in enumerate(new):
            if i % folds == k:
                u = (G * W).sum((1, 2))
                c += (u - u.mean()) @ (v - v.mean())
                n += len(v) - 1
    return c / n


for i, (s, n) in enumerate((s, n) for s in range(700, 703) for n in names):
    if i % of != part or (n, s) in done:
        continue
    w = make_family(n, s)
    g = Genome(founders(w), w["arch"], seed=s)
    J, K = g.J, g.K
    rows = []
    for T in (6000, 20000):
        log = []
        site = RecordingSite(g, w["val"], T, s + 40000)
        site.log = []
        breed(site, seed=s + 40000, log=log)
        nf = max(int(T * 0.2) // (K * 20), 1)
        nl = (int(T * 0.9) - nf * K * 20) // 120
        tri = len([q for q in range(0, nl - 1, 10) if len(range(q, min(q + 10, nl))) > 1])
        for c, d in enumerate(log[1:]):
            rows.append(
                dict(
                    T=T,
                    cycle=c + 1,
                    linear=float(
                        left_out(
                            J,
                            K,
                            site.log[: nf + c * tri],
                            site.log[nf + c * tri : nf + (c + 1) * tri],
                            d["P0"],
                        )
                    ),
                    own=float(((d["P"] - d["P0"]) * d["a"]).sum()),
                )
            )
    R.append(dict(name=n, seed=s, rows=rows))
    json.dump(R, open(f + ".tmp", "w"), default=float)
    os.replace(f + ".tmp", f)
    print(n, s, round(time.time() - t0), flush=True)
print("finished", flush=True)
