"""Comparison of the breeding method with all baseline methods for one family of networks."""

import time

import numpy as np
import torch

from families import *
from merging import *
from searches import *

TUNING_PARAMETERS = dict(b=20, m=10, cycles=6, start=0.2, final=0.1, tau=1.0, tau0=2.0, mix=0.05)
BASELINES = {
    "random recombination": (random_recombination, {}),
    "genetic merging": (genetic_merging, dict(b=100)),
    "Mergenetic": (mergenetic, dict(b=50)),
    "mergekit-evolve": (mergekit_evolve, dict(b=50)),
    "CMA-ES merging": (cma_es, dict(b=50)),
    "CMA-ES, founder start": (cma_es, dict(b=50, warm=True)),
    "sep-CMA-ES, block level": (cma_es, dict(b=50, warm=True, level="block", diag=True)),
    "NGOpt": (ngopt, dict(b=50, name="NGOpt")),
    "Bayesian optimization": (bayesian_optimization, dict(b=100)),
    "evolution strategy": (evolution_strategy, dict(b=20, lr=1.0)),
    "mass selection": (mass_selection, dict(b=20)),
    "forest-assisted evolution": (forest_assisted_evolution, dict(b=50, pop=40)),
}
MERGING_RULES = [
    "best single client",
    "average",
    "FedAvg",
    "greedy soup",
    "task arithmetic",
    "TIES",
    "DARE",
    "Fisher merging",
    "RegMean",
    "best founder",
]


def select_candidate(L, w, T, seed):
    """Divide the evaluations equally among the candidates and select the candidate with the highest score."""
    if len(L) == 1:
        return L[0]
    g = Genome(L, w["arch"], J=len(w["arch"]))
    s = Site(g, w["val"], T, seed)
    return L[int(s.trial(g.founders_as_lines(), T // len(L)).argmax())]


def merged_candidates(w):
    """Candidate networks of all merging rules."""
    b, F, cl = w["base"], w["F"], w["cl"]
    return {
        "best single client": F,
        "average": [average(F)],
        "FedAvg": [fedavg(F, cl)],
        "task arithmetic": [task_arithmetic(b, F, q) for q in np.linspace(0.1, 1.2, 12)],
        "TIES": [ties(b, F, k, l) for k in (0.1, 0.2, 0.5) for l in (0.5, 1, 1.5, 2, 3)],
        "DARE": [dare(b, F, p, l) for p in (0.2, 0.5, 0.8) for l in (0.5, 1, 1.5, 2, 3)],
        "RegMean": [regmean(F, w["grams"], l) for l in (0.0001, 0.001, 0.01, 0.1)],
    }


def greedy_soup(w, T, seed):
    """Greedy soup (Wortsman et al., 2022)."""
    F = w["F"]
    g = Genome(F, w["arch"], J=len(w["arch"]))
    K = len(F)
    b = T // (2 * K)
    s = Site(g, w["val"], T, seed)
    v = s.trial(g.founders_as_lines(), b)
    o = np.argsort(-v)
    S = [o[0]]
    best = v.max()
    for i in o[1:]:
        G = np.zeros((1, g.J, K), np.float32)
        G[:, :, S + [i]] = 1 / (len(S) + 1)
        q = s.trial(G, b)[0]
        if q >= best:
            S.append(i)
            best = q
    return average([F[i] for i in S])


def compare(
    w, seed, evaluation_numbers=(6000, 20000), baselines=BASELINES, merging_rules=True, proposed=None, J=48
):
    """Test accuracy of all methods for the given numbers of evaluations."""
    L = founders(w)
    g = Genome(L, w["arch"], J=J, seed=seed)
    X, y = w["test"]
    test_accuracy = lambda ws: float((predict(ws, X, w["arch"])[0].argmax(1) == y).float().mean())
    one = lambda G: [q[0] for q in g.build(np.asarray(G, np.float32)[None])]
    R = []
    fa = (g.logits(g.founders_as_lines(), X).argmax(2) == y).float().mean(1).numpy()
    info = dict(founder_acc=fa.tolist(), n_clients=len(w["F"]), C=int(w["C"]), n_test=len(y))
    H = merged_candidates(w) if merging_rules else {}
    fis = L[-2]
    for T in evaluation_numbers:

        def put(k, a, t0):
            R.append(dict(T=T, method=k, acc=a, sec=time.time() - t0))

        for k, c in H.items():
            t = time.time()
            put(k, test_accuracy(select_candidate(c, w, T, seed)), t)
        if merging_rules:
            t = time.time()
            put("Fisher merging", test_accuracy(fis), t)
            t = time.time()
            put("greedy soup", test_accuracy(greedy_soup(w, T, seed)), t)
            t = time.time()
            put("best founder", test_accuracy(select_candidate(L, w, T, seed)), t)
        for k, (f, kw) in baselines.items():
            t = time.time()
            put(k, test_accuracy(one(f(Site(g, w["val"], T, seed), seed=seed, **kw))), t)
        for k, kw in (proposed or {"proposed": TUNING_PARAMETERS}).items():
            t = time.time()
            put(k, test_accuracy(one(breed(Site(g, w["val"], T, seed), seed=seed, **kw))), t)
    return R, info
