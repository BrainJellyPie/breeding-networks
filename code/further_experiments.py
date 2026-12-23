"""Further experiments on the theory: reordering of internal units for networks without a common ancestor, breeder's equation for convolutional networks, and inheritance for adapters.

Usage: python further_experiments.py matching|response_images|adapters PART OF"""

import json
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment as lsa

from breeding import *
from families import *
from measurements import *
from merging import founders

stage, part, of = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
f = f"{os.environ['PROJECT']}/results/{stage}/part_{part}.json"
os.makedirs(os.path.dirname(f), exist_ok=True)
R = json.load(open(f)) if os.path.exists(f) else []
done = {(q["name"], q["seed"]) for q in R}
t0 = time.time()


def save(q):
    """Store the result of one family."""
    R.append(q)
    json.dump(R, open(f + ".tmp", "w"), default=float)
    os.replace(f + ".tmp", f)
    print(
        stage,
        q["name"],
        q["seed"],
        {
            k: round(v, 3) if isinstance(v, float) else v
            for k, v in q.items()
            if not isinstance(v, (list, dict))
        },
        round(time.time() - t0),
        "s",
        flush=True,
    )


def start(w, s, m):
    """Genome, cases and allele frequencies of the base population of one family."""
    g = Genome(founders(w), w["arch"], seed=s)
    X, y = w["test"]
    X, y = X[:m], y[:m]
    r = np.random.default_rng(s)
    val = lambda G: correct_predictions(g, G, X, y).mean(1)
    fa = val(g.founders_as_lines())
    P0 = np.tile(np.exp((fa - fa.max()) / (fa.std() / 2)), (g.J, 1))
    P0 /= P0.sum(1, keepdims=True)
    return g, X, y, r, val, fa, 0.9 * P0 + 0.1 / g.K


def paired(F, Xp, how):
    """Reorder the internal units of every network to match the first network, by activity or by weights."""
    act = lambda ws: (lambda a: (a, torch.relu(a @ ws[1][:, :-1].T + ws[1][:, -1])))(
        torch.relu(Xp @ ws[0][:, :-1].T + ws[0][:, -1])
    )
    out = [F[0]]
    A0 = act(F[0])
    z = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-06)
    for ws in F[1:]:
        ws = [q.clone() for q in ws]
        if how == "activity":
            for l in (0, 1):
                A = act(ws)[l]
                p = lsa(-(z(A0[l]).T @ z(A)).numpy())[1]
                ws[l] = ws[l][p]
                ws[l + 1] = torch.cat([ws[l + 1][:, :-1][:, p], ws[l + 1][:, -1:]], 1)
        else:
            for _ in range(20):
                for l in (1, 0):
                    C = F[0][l] @ ws[l].T + F[0][l + 1][:, :-1].T @ ws[l + 1][:, :-1]
                    p = lsa(-C.numpy())[1]
                    ws[l] = ws[l][p]
                    ws[l + 1] = torch.cat([ws[l + 1][:, :-1][:, p], ws[l + 1][:, -1:]], 1)
        out.append(ws)
    return out


if stage == "matching":
    from ancestor_crosses import cross_clients

    SWEEP_DATASETS = ["letter", "texture", "isolet", "har", "usps", "volkert"]
    for i, (s, n) in enumerate((s, n) for s in range(600, 604) for n in SWEEP_DATASETS):
        if i % of != part or (n, s) in done:
            continue
        w = make_family(n, s, ep=15, relatives=False)
        X, y = load(n)
        g = np.random.default_rng(s)
        p = g.permutation(len(y))[:12000]
        k = len(p)
        a = k // 4 + 800
        pb, tr = p[a : a + 200], p[a + 200 :]
        Xp = torch.tensor(
            np.clip((X[pb] - X[tr].mean(0)) / (X[tr].std(0) + 1e-06), -5, 5), dtype=torch.float32
        )
        q = dict(name=n, seed=s)
        for how in ("none", "activity", "weights"):
            v = cross_clients({**w, "F": w["F"] if how == "none" else paired(w["F"], Xp, how)}, s)
            q[how] = dict(
                offspring_difference=100 * float(np.mean([c["child"] - c["mid"] for c in v["cross"]])),
                gain=100 * (v["bred"] - max(v["parents"])),
                add=v["add"],
                best=max(v["parents"]),
                dist=v["dist"],
                blend=100 * float(np.mean([c["blend"] - c["mid"] for c in v["cross"]])),
            )
        save(
            {
                **q,
                **{
                    f"offspring_difference {h}": q[h]["offspring_difference"]
                    for h in ("none", "activity", "weights")
                },
                **{f"gain {h}": q[h]["gain"] for h in ("none", "activity", "weights")},
            }
        )
if stage == "response_images":
    for i, n in enumerate(IMAGES):
        s = 700
        if i % of != part or (n, s) in done:
            continue
        g, X, y, r, val, fa, P0 = start(make_family(n, s), s, 500)
        rows = []
        for T in (6000, 20000):
            log = []
            site = Site(g, (X, y), T, s)
            breed(site, seed=s, log=log)
            r2 = np.random.default_rng(s + 5)
            prev = val(draw_lines(log[0]["P"], 150, r2)).mean()
            for c, d in enumerate(log[1:]):
                P, Q = d["P0"], d["P"]
                now = val(draw_lines(Q, 150, r2)).mean()
                D = float((Q * np.log((Q + 1e-300) / (P + 1e-300))).sum())
                Gs = draw_lines(P, 200, r2)
                tv = val(Gs)
                rr = np.corrcoef((Gs * d["a"]).sum((1, 2)), tv)[0, 1]
                rows.append(
                    dict(
                        T=T,
                        cycle=c + 1,
                        pred=float(np.sqrt(4 * D) * rr * tv.std()),
                        real=float(now - prev),
                        r=float(rr),
                        sg=float(tv.std()),
                        i=float(np.sqrt(4 * D)),
                    )
                )
                prev = now
        save(
            dict(
                name=n,
                seed=s,
                rows=rows,
                corr=float(np.corrcoef([q["pred"] for q in rows], [q["real"] for q in rows])[0, 1]),
                ratio=sum(q["real"] for q in rows) / sum(q["pred"] for q in rows),
            )
        )
if stage == "adapters":
    import adapter_families as adapters_module

    adapters_module.install()
    for i, n in enumerate(("bloodmnist", "organcmnist", "dermamnist", "pathmnist")):
        s = 700
        if i % of != part or (n, s) in done:
            continue
        g, X, y, r, val, fa, P0 = start(adapters_module.make_adapter_family(n, s), s, 300)
        J, K = g.J, g.K
        G = draw_lines(P0, 1000, r)
        Y = correct_predictions(g, G, X, y)
        v = Y.mean(1)
        pr = ridge_prediction(design(G[:800]), v[:800], design(G[800:]))
        oos = float(1 - ((pr - v[800:]) ** 2).mean() / v[800:].var())
        q = Y.mean(0)
        s2 = float((Y - v[:, None] - q + v.mean()).var())
        vg = float(v.var())
        A = MixedModel(J, K).design(G)
        A -= A.mean(0)
        d = (A**2).sum(1).mean()
        z = v - v.mean()
        off = ~np.eye(len(G), dtype=bool)
        al = float((A @ A.T / d * np.outer(z, z))[off].mean() / v.var())
        share = float(np.clip(max(oos, 0.01) * (1 + 1 / (max(al, 0.0001) * 800)), 0, 1))
        a, b = r.integers(0, 1000, 420), r.integers(0, 1000, 420)
        keep = a != b
        a, b = a[keep], b[keep]

        def pass_alleles(Gx):
            """Pass one allele of each gene to the offspring."""
            c = Gx.cumsum(2)
            return np.eye(K, dtype=np.float32)[(r.random((*Gx.shape[:2], 1)) > c).sum(2).clip(0, K - 1)]

        ch = val((pass_alleles(G[a]) + pass_alleles(G[b])) / 2)
        mid = (v[a] + v[b]) / 2
        slope = float(np.polyfit(mid, ch, 1)[0])
        acc = []
        site = Site(g, (X, y), 10**9, s)
        for b_ in (5, 20):
            for N in (60, 240, 960):
                B = MixedModel(J, K)
                Gt = draw_lines(P0, N, r)
                for k in range(0, N, 10):
                    B.add(Gt[k : k + 10], site.trial(Gt[k : k + 10], b_), b_)
                u = (G[600:] * B.solve()).sum((1, 2))
                c = np.corrcoef(u, v[600:])[0, 1] if u.std() > 0 else 0.0
                h2 = share * vg / (vg + s2 / b_)
                x = N * 0.9 * h2 * al / share
                acc.append(dict(N=N, b=b_, r=float(c), theory=float(np.sqrt(x / (1 + x) * share))))
        save(
            dict(
                name=n,
                seed=s,
                slope=slope,
                oos=oos,
                align=al,
                share=share,
                sd=100 * vg**0.5,
                mean=float(v.mean()),
                best=float(fa.max()),
                offspring_difference=100 * float((ch - mid).mean()),
                accuracy=acc,
                measured=float(np.mean([q["r"] for q in acc])),
                forecast=float(np.mean([q["theory"] for q in acc])),
            )
        )
print("finished", stage, part, flush=True)
