"""Class offsets for the best founder and for the bred network, selected from scores with CMA-ES or with a mixed model and exponential selection.

Usage: python class_offsets.py tabular|images|adapter_tasks PART OF"""

import json
import os
import sys
import time

import cma

import evaluation as C
from evaluation import *
from families import *
from merging import founders


class Scores:
    """Scores of class offsets, computed from the outputs of one network on the evaluation pool."""

    def __init__(s, L, site, T):
        s.L, s.lab, s.rng, s.T, s.u = L, site.y.numpy(), site.rng, T, site.used

    def __call__(s, o, m):
        q = s.rng.integers(0, len(s.lab), m)
        s.u += len(o) * m
        assert s.u <= s.T
        return ((s.L[q][None] + np.asarray(o)[:, None]).argmax(2) == s.lab[q]).mean(1)


def last(sc, K, x):
    """Compare the selected offsets with zero offsets."""
    v = sc([np.zeros(K), x], (sc.T - sc.u) // 2)
    return np.zeros(K) if v[0] - 0.003 > v[1] else x


def by_cma(sc, K, seed, b, pop):
    """Selection of the offsets with CMA-ES."""
    es = cma.CMAEvolutionStrategy(np.zeros(K), 1.0, dict(seed=seed + 1, verbose=-9, popsize=pop))
    while sc.T - sc.u >= pop * b + int(0.05 * sc.T) and (not es.stop()):
        Q = es.ask()
        es.tell(Q, list(-sc(Q, b)))
    return last(sc, K, es.result.xfavorite)


def by_model(sc, K, seed, cycles=5, b=20, m=10, s0=1.0, tau=1.0):
    """Selection of the offsets with a mixed model and exponential selection."""
    rng = np.random.default_rng(seed + 77)
    mu, sd = np.zeros(K), np.full(K, s0)
    D = 2 * K
    S = np.zeros((D, D))
    t = np.zeros(D)
    yy = 0.0
    n = 0
    N = (sc.T - int(0.05 * sc.T) - sc.u) // (b * cycles)
    for c in range(cycles):
        O = mu + sd * rng.standard_normal((N, K))
        for i in range(0, N - 1, m):
            o = O[i : i + m]
            if len(o) < 2:
                continue
            v = sc(o, b)
            a = np.concatenate([o, o**2 / 2], 1)
            a = np.sqrt(b) * (a - a.mean(0))
            r = np.sqrt(b) * (v - v.mean())
            S += a.T @ a
            t += a.T @ r
            yy += r @ r
            n += len(v) - 1
        ev, V = np.linalg.eigh(S)
        u = V.T @ t
        mm = ev.sum() / n
        best = None
        for h in np.logspace(-5, 3, 33):
            d = 1 + h / mm * ev
            q = (yy - (u**2 * (h / mm) / d).sum()) / n
            l = -0.5 * (np.log(d).sum() + n * np.log(max(q, 1e-12)))
            best = (l, h, q) if best is None or l > best[0] else best
        if yy <= 0:
            continue
        _, h, q = best
        e = V @ (u * (h / mm) / (1 + h / mm * ev))
        eta = tau / np.sqrt(q * h / mm * ((sd**2).mean() * (1 + (mu**2).mean()) + (sd**4).mean() / 2))
        b1, b2 = e[:K], np.minimum(e[K:], 0)
        pr = 1 / sd**2 - eta * b2
        mu = (mu / sd**2 + eta * b1) / pr
        sd = np.maximum(1 / np.sqrt(pr), 0.25)
    return last(sc, K, mu - mu.mean())


if __name__ == "__main__":
    stage, part, of = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    f = f"{os.environ['PROJECT']}/results/offsets_{stage}/part_{part}.json"
    os.makedirs(os.path.dirname(f), exist_ok=True)
    R = json.load(open(f)) if os.path.exists(f) else []
    done = {tuple(q["key"]) for q in R}
    t0 = time.time()
    names, evaluation_numbers = dict(
        tabular=(TABULAR, (6000, 20000)),
        images=(IMAGES, (6000, 20000)),
        adapter_tasks=(("bloodmnist", "organcmnist", "dermamnist", "pathmnist"), (6000,)),
    )[stage]
    if stage == "adapter_tasks":
        import adapter_families as adapters_module

        adapters_module.install()
    for i, (n, s) in enumerate((n, s) for s in range(100, 110) for n in names):
        if i % of != part or (n, s) in done:
            continue
        w = adapters_module.make_adapter_family(n, s) if stage == "adapter_tasks" else make_family(n, s)
        L = founders(w)
        a = w["arch"]
        g = Genome(L, a, seed=s)
        X, y = w["test"]
        yy = y.numpy()
        Xv, yv = w["val"]
        O = []
        cls = np.unique(yy)
        out = lambda ws, Z: predict(ws, Z, a)[0].numpy()
        one = lambda G: [q[0] for q in g.build(np.asarray(G, np.float32)[None])]

        def put(T, k, P):
            h = P.argmax(1) == yy
            O.append(
                dict(
                    T=T,
                    method=k,
                    acc=float(h.mean()),
                    balanced=float(np.mean([h[yy == c].mean() for c in cls])),
                )
            )

        for T in evaluation_numbers:
            put(T, "proposed", out(one(breed(Site(g, w["val"], T, s), seed=s, **C.TUNING_PARAMETERS)), X))

            def both(name, ws, st):
                Lp, Lt = out(ws, Xv), out(ws, X)
                for k, fn in (
                    ("CMA-ES", lambda sc: by_cma(sc, Lp.shape[1], s, 50, 20)),
                    ("mixed model", lambda sc: by_model(sc, Lp.shape[1], s, 3)),
                ):
                    st.rng = np.random.default_rng(s + 555)
                    put(T, f"{name}, offsets by {k}", Lt + fn(Scores(Lp, st, T)))

            st = Site(g, w["val"], T, s)
            z, y0 = founder_trial(st)
            both("best founder", one(g.founders_as_lines()[y0.argmax()]), st)
            st = Site(g, w["val"], T - min(4000, T // 2), s)
            G = breed(st, seed=s, **C.TUNING_PARAMETERS)
            both("proposed", one(G), st)
        R.append(dict(key=[n, s], R=O))
        json.dump(R, open(f + ".tmp", "w"))
        os.replace(f + ".tmp", f)
        print(n, s, [round(100 * q["acc"], 1) for q in O], round(time.time() - t0), flush=True)
    print("finished", flush=True)
