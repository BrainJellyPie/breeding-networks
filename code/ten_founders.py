"""Comparison of search methods with the ten founders that require no statistics of the private inputs.

Usage: python ten_founders.py PART OF"""

import json
import os
import sys
import time

import numpy as np

import evaluation as C
from evaluation import *
from families import *
from merging import founders

part, of = int(sys.argv[1]), int(sys.argv[2])
f = f"{os.environ['PROJECT']}/results/ten_founders/part_{part}.json"
os.makedirs(os.path.dirname(f), exist_ok=True)
R = json.load(open(f)) if os.path.exists(f) else []
done = {tuple(q["key"]) for q in R}
t0 = time.time()
KEEP = (
    "mass selection",
    "forest-assisted evolution",
    "sep-CMA-ES, block level",
    "CMA-ES, founder start",
    "genetic merging",
)
for i, (s, n) in enumerate((s, n) for s in range(100, 110) for n in TABULAR):
    if i % of != part or (n, s) in done:
        continue
    w = make_family(n, s)
    L = founders(w)
    L = L[: len(w["F"]) + 4]
    a = w["arch"]
    g = Genome(L, a, seed=s)
    X, y = w["test"]
    test_accuracy = lambda G: float(
        (predict([q[0] for q in g.build(np.asarray(G, np.float32)[None])], X, a)[0].argmax(1) == y)
        .float()
        .mean()
    )
    O = []
    for T in (6000, 20000):
        O.append(
            dict(
                T=T,
                method="proposed",
                acc=test_accuracy(breed(Site(g, w["val"], T, s), seed=s, **C.TUNING_PARAMETERS)),
            )
        )
        for k in KEEP:
            fn, kw = C.BASELINES[k]
            O.append(dict(T=T, method=k, acc=test_accuracy(fn(Site(g, w["val"], T, s), seed=s, **kw))))
    R.append(dict(key=[n, s], R=O))
    json.dump(R, open(f + ".tmp", "w"))
    os.replace(f + ".tmp", f)
    print(n, s, [round(100 * q["acc"], 1) for q in O], round(time.time() - t0), flush=True)
print("finished", flush=True)
