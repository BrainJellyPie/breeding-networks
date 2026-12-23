"""Tests of the breeder's equation and of the formula for the accuracy of prediction on tabular datasets.

Usage: python equation_tests.py PART OF OUTPUT_FOLDER SEEDS DATASETS"""

import json
import os
import sys
import time

import numpy as np

from breeding import *
from families import *
from measurements import *
from merging import founders

part, of, out, seeds, names = (
    int(sys.argv[1]),
    int(sys.argv[2]),
    sys.argv[3],
    eval(sys.argv[4]),
    sys.argv[5].split(","),
)
t0 = time.time()
os.makedirs(out, exist_ok=True)
R = dict(genetics=[], family=[], accuracy=[], response=[], alloc=[], fit=[])
for i, (s, n) in enumerate((s, n) for s in seeds for n in names):
    if i % of != part:
        continue
    w = make_family(n, s)
    L = founders(w)
    g = Genome(L, w["arch"], seed=s)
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
    Y = correct_predictions(g, G, X, y)
    v = Y.mean(1)
    pr = ridge_prediction(design(G[:1300]), v[:1300], design(G[1300:]))
    add = 1 - ((pr - v[1300:]) ** 2).mean() / v[1300:].var()
    B1 = MixedModel(J, K)
    B1.add(G, v, 1)
    B1.solve()
    D1 = B1.design(G)
    D1 = D1 - D1.mean(0)
    ga = B1.va * (D1**2).sum(1).mean()
    share = float(ga / (ga + B1.q))
    q = Y.mean(0)
    s2 = float((Y - v[:, None] - q + v.mean()).var())
    vg = float(v.var())
    A = design(G[:800])
    A = A - A.mean(0)
    Kr = A @ A.T
    Kr /= np.diag(Kr).mean()
    Me = 1 / Kr[np.triu_indices(800, 1)].var()
    R["genetics"].append(
        dict(
            name=n,
            seed=s,
            add=share,
            add_oos=float(add),
            vg=vg,
            s2=s2,
            Me=float(Me),
            mean=float(v.mean()),
            founder_mean=float((P0.mean(0) * fa).sum()),
            best=float(fa.max()),
            J=J,
            K=K,
        )
    )
    R["fit"] += [dict(name=n, seed=s, pred=float(a), true=float(b)) for a, b in zip(pr, v[1300:])]
    par = v[:1000]
    a, b = r.integers(0, 1000, 800), r.integers(0, 1000, 800)
    keep = a != b
    a, b = a[keep], b[keep]

    def pass_alleles(Gx):
        """Pass one allele of each gene to the offspring."""
        c = Gx.cumsum(2)
        return np.eye(K, dtype=np.float32)[(r.random((*Gx.shape[:2], 1)) > c).sum(2).clip(0, K - 1)]

    ch = val((pass_alleles(G[a]) + pass_alleles(G[b])) / 2)
    R["family"] += [
        dict(name=n, seed=s, mid=float(m), child=float(c)) for m, c in zip((par[a] + par[b]) / 2, ch)
    ]
    G2, v2 = G[1000:1600], v[1000:1600]
    site = Site(g, (X, y), 10**9, s)
    for b in (5, 20, 80):
        for N in (30, 60, 120, 240, 480, 960):
            B = MixedModel(J, K)
            H = draw_lines(P0, N, r)
            for k in range(0, N, 10):
                B.add(H[k : k + 10], site.trial(H[k : k + 10], b), b)
            e = B.solve()
            c = np.corrcoef((G2 * e).sum((1, 2)), v2)[0, 1]
            va = share * vg
            h2 = va / (vg + s2 / b)
            Ne = N * 0.9
            R["accuracy"].append(
                dict(
                    name=n,
                    seed=s,
                    N=N,
                    b=b,
                    r=float(c),
                    r_theory=float(np.sqrt(Ne * h2 / (Ne * h2 + Me)) * np.sqrt(share)),
                    x=float(Ne * h2 / Me),
                )
            )
    for T in (6000, 20000):
        log = []
        site = Site(g, (X, y), T, s)
        breed(site, seed=s, log=log)
        r2 = np.random.default_rng(s + 5)

        def pop(P):
            return val(draw_lines(P, 200, r2)).mean()

        prev = pop(log[0]["P"])
        base = prev
        for c, d in enumerate(log[1:]):
            P, Q = d["P0"], d["P"]
            a = d["a"]
            ac = a - (a * P).sum(1, keepdims=True)
            now = pop(Q)
            D = float((Q * np.log((Q + 1e-300) / (P + 1e-300))).sum())
            Gs = draw_lines(P, 300, r2)
            tv = val(Gs)
            u = (Gs * a).sum((1, 2))
            rr = np.corrcoef(u, tv)[0, 1]
            ii = np.sqrt(2 * 2 * D)
            R["response"].append(
                dict(
                    name=n,
                    seed=s,
                    T=T,
                    cycle=c + 1,
                    model=float(((Q - P) * a).sum()),
                    pred=float(ii * rr * tv.std()),
                    real=float(now - prev),
                    D=D,
                    i=float(ii),
                    r=float(rr),
                    sg=float(tv.std()),
                    before=float(prev),
                    after=float(now),
                    start=float(base),
                    best=float(fa.max()),
                )
            )
            prev = now
    for b in (2, 5, 10, 20, 50, 100, 200):
        for T in (3000, 12000):
            N = T // b
            if N < 20:
                continue
            N = min(N, 3000)
            B = MixedModel(J, K)
            H = draw_lines(P0, N, r)
            for k in range(0, N, 10):
                if len(H[k : k + 10]) > 1:
                    B.add(H[k : k + 10], Site(g, (X, y), 10**9, s * 1000 + k + b).trial(H[k : k + 10], b), b)
            e = B.solve()
            va = share * vg
            h2 = va / (vg + s2 / b)
            R["alloc"].append(
                dict(
                    name=n,
                    seed=s,
                    T=T,
                    b=b,
                    N=N,
                    r=float(np.corrcoef((G2 * e).sum((1, 2)), v2)[0, 1]),
                    r_theory=float(np.sqrt(N * 0.9 * h2 / (N * 0.9 * h2 + Me)) * np.sqrt(share)),
                )
            )
    json.dump(R, open(f"{out}/part_{part}.json", "w"), default=float)
    print(
        n,
        s,
        "additive share",
        round(share, 3),
        round(add, 3),
        "Me",
        round(Me, 1),
        "s2",
        round(s2, 3),
        "sd",
        round(vg**0.5, 4),
        round(time.time() - t0),
        "s",
        flush=True,
    )
