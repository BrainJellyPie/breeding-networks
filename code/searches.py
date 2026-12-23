"""Search methods that use scores: random recombination, genetic merging, Mergenetic, CMA-ES, mergekit-evolve, NGOpt, Bayesian optimization, mass selection, evolution strategy and forest-assisted evolution."""

import warnings

import numpy as np

from breeding import *

warnings.filterwarnings("ignore")

softmax = lambda A: (lambda E: E / E.sum(-1, keepdims=True))(np.exp(A - A.max(-1, keepdims=True)))


class Weights:
    """Convert a vector of search variables into mixing weights of the founders, one set for each layer or for each gene."""

    def __init__(s, g, level="layer", kind="softmax"):
        s.lay = g.layer if level == "layer" else np.arange(g.J)
        s.L = s.lay.max() + 1
        s.K = g.K
        s.kind = kind
        s.d = s.L * s.K

    def __call__(s, X):
        X = np.asarray(X, float).reshape(-1, s.L, s.K)
        if s.kind == "linear":
            W = X / np.where(np.abs(X.sum(-1, keepdims=True)) < 1e-06, 1e-06, X.sum(-1, keepdims=True))
            return W[:, s.lay].astype(np.float32)
        W = (
            softmax(X)
            if s.kind == "softmax"
            else np.clip(X, 0, 1) / np.maximum(np.clip(X, 0, 1).sum(-1, keepdims=True), 1e-09)
        )
        return W[:, s.lay].astype(np.float32)


def founder_trial(site, share=0.25, b=50, strength=2.0):
    """Trial of all founders and a starting point that favors founders with high scores."""
    F = site.g.founders_as_lines()
    reps = max(int(site.T * share) // (site.g.K * b), 1)
    y = np.mean([site.trial(F, b) for _ in range(reps)], 0)
    return (y - y.max()) / (np.sqrt(0.1 / (reps * b)) + y.std() / strength), y


def final_trial(site, C, keep_first=0.003):
    """Compare the final candidates with the remaining evaluations."""
    b = site.left // len(C)
    if b < 1:
        return C[-1]
    v = site.trial(np.stack(C), b)
    v[0] -= keep_first
    return C[int(v.argmax())]


def random_recombination(site, seed, b=100):
    """Random recombination."""
    G = draw_lines(np.full((site.g.J, site.g.K), 1 / site.g.K), site.T // b, np.random.default_rng(seed))
    return G[site.trial(G, b).argmax()]


def genetic_merging(site, seed, b=50, pop=20, mut=0.02):
    """Genetic merging with the genes of the breeding method (after MeGA)."""
    r = np.random.default_rng(seed)
    J, K = site.g.J, site.g.K
    G = draw_lines(np.full((J, K), 1 / K), pop, r, 1)
    m = min(K, pop)
    G[:m] = site.g.founders_as_lines()[:m]
    v = site.trial(G, b)
    while site.left >= pop * b:
        o = np.argsort(-v)[: max(pop // 4, 2)]
        A, B = G[r.choice(o, pop)], G[r.choice(o, pop)]
        N = np.where(r.random((pop, J, 1)) < 0.5, A, B).astype(np.float32)
        q = r.random((pop, J)) < mut
        N[q] = np.eye(K)[r.integers(0, K, q.sum())]
        w = site.trial(N, b)
        G = np.concatenate([G, N])
        v = np.concatenate([v, w])
        o = np.argsort(-v)[:pop]
        G, v = G[o], v[o]
    return G[0]


def mergenetic(site, seed, b=50, pop=32, level="layer"):
    """Genetic algorithm of Mergenetic with the operators of pymoo."""
    from pymoo.algorithms.soo.nonconvex.ga import GA
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    c = Weights(site.g, level, "unit")

    class P(Problem):

        def __init__(s):
            super().__init__(n_var=c.d, n_obj=1, xl=0.0, xu=1.0)

        def _evaluate(s, X, out, *a, **k):
            out["F"] = -site.trial(c(X), b)[:, None]

    R = minimize(P(), GA(pop_size=pop), ("n_iter", max(site.T // (pop * b), 1)), seed=seed + 1, verbose=False)
    return c(R.X)[0]


def cma_es(
    site, seed, b=50, pop=20, level="layer", kind="softmax", warm=False, sigma=1.0, diag=False, best="mean"
):
    """Evolutionary merging with CMA-ES."""
    import cma

    c = Weights(site.g, level, kind)
    x0 = np.zeros(c.d) if kind == "softmax" else np.full(c.d, 0.5 if kind == "unit" else 1 / c.K)
    C = []
    if warm:
        z, y = founder_trial(site)
        x0 = np.tile(z, c.L)
        C = [site.g.founders_as_lines()[y.argmax()]]
    o = dict(seed=seed + 1, verbose=-9, popsize=pop or 4 + int(3 * np.log(c.d)))
    pop = o["popsize"]
    o.update(dict(CMA_diagonal=True) if diag else {})
    o.update(dict(bounds=[0, 1]) if kind == "unit" else {})
    es = cma.CMAEvolutionStrategy(x0, sigma, o)
    stop = pop * b + (int(0.1 * site.T) if warm else 0)
    while site.left >= stop and (not es.stop()):
        Q = es.ask()
        es.tell(Q, list(-site.trial(c(Q), b)))
    m = c(es.result.xfavorite if best == "mean" else es.result.xbest)[0]
    return final_trial(site, C + [m]) if warm else m


def mergekit_evolve(site, seed, b=50):
    """Evolutionary search of mergekit with the published search space and step size."""
    return cma_es(site, seed, b, None, "layer", "linear", False, 1 / 6, False, "best")


def ngopt(site, seed, b=50, name="NGOpt", level="layer", workers=20):
    """NGOpt from Nevergrad."""
    import nevergrad as ng

    c = Weights(site.g, level)
    p = ng.p.Array(init=np.zeros(c.d))
    p.random_state.seed(seed)
    O = ng.optimizers.registry[name](parametrization=p, budget=site.T // b, num_workers=workers)
    while site.left >= workers * b:
        Q = [O.ask() for _ in range(workers)]
        v = site.trial(c([q.value for q in Q]), b)
        for q, f in zip(Q, v):
            O.tell(q, -float(f))
    return c(O.provide_recommendation().value)[0]


def bayesian_optimization(site, seed, b=100, level="layer", batch=10):
    """Bayesian optimization with Optuna."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    c = Weights(site.g, level, "unit")
    S = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=seed, multivariate=True, constant_liar=True, n_startup_trials=20
        ),
    )
    D = {f"x{i}": optuna.distributions.FloatDistribution(0.0, 1.0) for i in range(c.d)}
    while site.left >= batch * b:
        T = [S.ask(D) for _ in range(batch)]
        v = site.trial(c([[t.params[f"x{i}"] for i in range(c.d)] for t in T]), b)
        for t, f in zip(T, v):
            S.tell(t, float(f))
    return c([[S.best_params[f"x{i}"] for i in range(c.d)]])[0]


def mass_selection(site, seed, b=50, pop=20, rate=0.3, top=0.25, warm=True):
    """Mass selection (population-based incremental learning)."""
    r = np.random.default_rng(seed)
    J, K = site.g.J, site.g.K
    P = np.full((J, K), 1 / K)
    C = []
    if warm:
        z, y = founder_trial(site)
        P = np.tile(softmax(z), (J, 1))
        C = [site.g.founders_as_lines()[y.argmax()]]
    stop = pop * b + (int(0.1 * site.T) if warm else 0)
    while site.left >= stop:
        G = draw_lines(0.95 * P + 0.05 / K, pop, r)
        v = site.trial(G, b)
        P = (1 - rate) * P + rate * G[np.argsort(-v)[: max(int(top * pop), 1)]].mean(0)
    P = P.astype(np.float32)
    return final_trial(site, C + [P]) if C else P


def evolution_strategy(site, seed, b=50, pairs=10, sigma=0.5, lr=0.5, level="block", warm=True):
    """Evolution strategy with pairs of opposite random changes (Salimans et al., 2017)."""
    r = np.random.default_rng(seed)
    c = Weights(site.g, level)
    x = np.zeros(c.d)
    C = []
    if warm:
        z, y = founder_trial(site)
        x = np.tile(z, c.L)
        C = [site.g.founders_as_lines()[y.argmax()]]
    stop = 2 * pairs * b + (int(0.1 * site.T) if warm else 0)
    m = np.zeros(c.d)
    s = np.zeros(c.d)
    t = 0
    while site.left >= stop:
        E = r.normal(size=(pairs, c.d))
        v = site.trial(c(np.concatenate([x + sigma * E, x - sigma * E])), b)
        d = v[:pairs] - v[pairs:]
        g = d / (d.std() + 1e-09) @ E / pairs
        t += 1
        m = 0.9 * m + 0.1 * g
        s = 0.99 * s + 0.01 * g**2
        x = x + lr * (m / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.99**t)) + 1e-08) * 0.3
    P = c(x)[0]
    return final_trial(site, C + [P]) if C else P


def forest_assisted_evolution(site, seed, b=50, pop=20, cand=400, trees=60, warm=True):
    """Evolution with a random forest that predicts the scores of candidates (after MERGE)."""
    from sklearn.ensemble import RandomForestRegressor

    r = np.random.default_rng(seed)
    J, K = site.g.J, site.g.K
    z, y = founder_trial(site)
    P = np.tile(softmax(z), (J, 1))
    C0 = site.g.founders_as_lines()[y.argmax()]
    stop = pop * b + int(0.1 * site.T)
    G = draw_lines(0.9 * P + 0.1 / K, pop, r)
    X = [site.g.founders_as_lines()]
    Y = [y - y.max()]
    M = None
    while site.left >= stop:
        v = site.trial(G, b)
        base = M.predict(G.reshape(len(G), -1)).mean() if M is not None else float(softmax(z) @ (y - y.max()))
        X.append(G)
        Y.append(v - v.mean() + base)
        A = np.concatenate(X)
        M = RandomForestRegressor(
            trees, max_features=0.33, min_samples_leaf=3, random_state=seed, n_jobs=1
        ).fit(A.reshape(len(A), -1), np.concatenate(Y))
        f = M.predict(A.reshape(len(A), -1))
        o = np.argsort(-f)[: max(pop // 2, 4)]
        a, c = A[r.choice(o, cand)], A[r.choice(o, cand)]
        N = np.where(r.random((cand, J, 1)) < 0.5, a, c).astype(np.float32)
        q = r.random((cand, J)) < 0.03
        N[q] = np.eye(K)[r.integers(0, K, q.sum())]
        G = N[np.argsort(-M.predict(N.reshape(cand, -1)))[:pop]]
    return final_trial(site, [C0, A[o].mean(0).astype(np.float32), A[o[0]]]) if M is not None else C0
