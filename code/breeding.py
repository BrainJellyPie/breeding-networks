"""The breeding method: genome of a family of networks, the site that returns scores, the mixed model and the complete breeding program."""

import numpy as np
import torch

from networks import *


def layout(units, J=48):
    """Number of genes for each layer, as equal as possible and at most one for each output unit."""
    b = np.zeros(len(units), int)
    while b.sum() < min(J, sum(units)):
        free = [l for l in range(len(units)) if b[l] < units[l]]
        b[min(free, key=lambda l: b[l])] += 1
    return b


class Genome:
    """Genes (blocks of output units) and alleles (weights of the founders in the blocks) of a family."""

    def __init__(s, founders, arch, J=48, seed=0, blocks=None):
        s.arch = arch
        s.F = [torch.stack([f[l] for f in founders]) for l in range(len(founders[0]))]
        g = np.random.default_rng(seed)
        s.map = []
        j = 0
        u = [w.shape[0] for w in founders[0]]
        for l, b in enumerate(layout(u, J) if blocks is None else [min(blocks, q) for q in u]):
            s.map.append(torch.tensor(g.permutation(np.arange(u[l]) % b) + j))
            j += b
        s.J = j
        s.K = len(founders)
        s.layer = np.concatenate([[l] * len(np.unique(m)) for l, m in enumerate(s.map)])

    def build(s, G):
        """Weights of the networks for the lines G. Each line gives the share of every founder for every gene."""
        G = torch.as_tensor(np.asarray(G), dtype=torch.float32)
        return [torch.einsum("pok,koi->poi", G[:, m], f) for m, f in zip(s.map, s.F)]

    def logits(s, G, X, bs=512):
        """Outputs of the networks for the lines G."""
        return torch.cat([predict(s.build(G[i : i + 16]), X, s.arch, bs) for i in range(0, len(G), 16)])

    def founders_as_lines(s):
        """Lines that carry the alleles of one founder for all genes."""
        return np.eye(s.K, dtype=np.float32)[:, None].repeat(s.J, 1)


class Site:
    """The site evaluates lines on shared random cases and returns one score for each line. T is the maximum number of evaluations."""

    def __init__(s, gen, val, T, seed=0):
        s.g = gen
        s.X, s.y = val
        s.T = T
        s.used = 0
        s.rng = np.random.default_rng(seed + 7919)

    left = property(lambda s: s.T - s.used)

    def trial(s, G, b):
        """Scores of the lines G on b shared random cases."""
        G = np.asarray(G, np.float32)
        s.used += len(G) * b
        assert s.used <= s.T, "The maximum number of evaluations is exceeded."
        q = torch.as_tensor(s.rng.integers(0, len(s.y), b))
        X, y = s.X[q], s.y[q]
        with torch.no_grad():
            return np.concatenate(
                [
                    (forward(s.g.build(G[i : i + 64]), X, s.g.arch).argmax(2) == y).float().mean(1).numpy()
                    for i in range(0, len(G), 64)
                ]
            )


def draw_lines(P, n, rng, alleles_per_gene=2):
    """Draw n lines with independent alleles from the allele frequencies P."""
    J, K = P.shape
    c = P.cumsum(1)[None]
    return (
        sum(
            np.eye(K, dtype=np.float32)[(rng.random((n, J, 1)) > c).sum(2).clip(0, K - 1)]
            for _ in range(alleles_per_gene)
        )
        / alleles_per_gene
    )


class MixedModel:
    """Mixed model for the scores of all trials. The effect of an allele is the sum of the average quality of its founder and a local effect. The variance ratio is estimated by restricted maximum likelihood."""

    def __init__(s, J, K, share=1.0):
        s.J, s.K, s.share = J, K, share
        D = J * K + K
        s.S = np.zeros((D, D))
        s.t = np.zeros(D)
        s.yy = 0.0
        s.n = 0

    def design(s, G):
        G = np.asarray(G, float)
        return np.concatenate([G.reshape(len(G), -1) / np.sqrt(s.J), s.share * G.mean(1)], 1)

    def add(s, G, v, b):
        """Add the scores v of one trial with b cases for each line."""
        a = s.design(G)
        a = np.sqrt(b) * (a - a.mean(0))
        r = np.sqrt(b) * (v - v.mean())
        s.S += a.T @ a
        s.t += a.T @ r
        s.yy += r @ r
        s.n += len(v) - 1

    def solve(s, grid=np.logspace(-5, 3, 33)):
        """Estimated allele effects, one row for each gene."""
        ev, V = np.linalg.eigh(s.S)
        ok = ev > 1e-09 * ev[-1]
        ev, V = ev[ok], V[:, ok]
        u = V.T @ s.t
        m = ev.sum() / s.n
        best = None
        for h in grid:
            d = 1 + h / m * ev
            q = (s.yy - (u**2 * (h / m) / d).sum()) / s.n
            L = -0.5 * (np.log(d).sum() + s.n * np.log(max(q, 1e-12)))
            best = (L, h, q) if best is None or L > best[0] else best
        _, h, q = best
        e = V @ (u * (h / m) / (1 + h / m * ev))
        s.h, s.q, s.va = h, q, q * h / m
        J, K = s.J, s.K
        return e[: J * K].reshape(J, K) / np.sqrt(J) + s.share * e[J * K :][None] / J

    def effect_sd(s, P):
        """Standard deviation of the allele effects within a gene in the fitted model at the allele frequencies P."""
        return np.sqrt(s.va * (1 - (P**2).sum(1)).mean() * (1 / s.J + s.share**2 / s.J**2)) + 1e-12


def selection_step(P, a, step):
    """Exponential selection rule for the allele frequencies."""
    Q = np.exp(np.clip(step * (a - (a * P).sum(1, keepdims=True)), -8, 8)) * P
    return Q / Q.sum(1, keepdims=True)


def breed(
    site,
    b=20,
    m=10,
    cycles=6,
    start=0.2,
    final=0.1,
    alleles_per_gene=2,
    tau=1.0,
    tau0=2.0,
    share=1.0,
    mix=0.05,
    seed=0,
    blocks=True,
    fitted_scale=True,
    log=None,
):
    """Complete breeding program: founder trial, generations of recombination and selection, and final trial.

    b: cases per line; m: lines per trial; cycles: number of generations; start, final: shares of the evaluations for the founder trial and the final trial.
    """
    g = site.g
    J, K, T = g.J, g.K, site.T
    rng = np.random.default_rng(seed + 31)
    F = g.founders_as_lines()
    B = MixedModel(J, K, share)
    P = np.full((J, K), 1 / K)
    C = []
    if start:
        reps = max(int(T * start) // (K * b), 1)
        ys = []
        for q in [b] * reps if blocks else [reps * b]:
            v = site.trial(F, q)
            B.add(F, v, q)
            ys.append(v)
        y0 = np.mean(ys, 0)
        f = B.solve()[0] * J
        P = selection_step(P, np.tile(f, (J, 1)), tau0 / (f.std() + np.sqrt(0.1 / (reps * b))))
        C.append(F[y0.argmax()])
    if log is not None:
        log.append(dict(P=P.copy(), y0=y0 if start else None))
    n = (int(T * (1 - final)) - site.used) // (b * cycles)
    mm = m if blocks else n
    for c in range(cycles):
        G = draw_lines((1 - mix) * P + mix / K, n, rng, alleles_per_gene)
        vs = []
        for i in range(0, n - 1, mm):
            H = G[i : i + mm]
            if len(H) > 1:
                v = site.trial(H, b)
                B.add(H, v, b)
                vs.append(v)
        a = B.solve()
        sd = (
            B.effect_sd(P)
            if fitted_scale
            else np.sqrt((P * (a - (a * P).sum(1, keepdims=True)) ** 2).sum(1).mean()) + 1e-12
        )
        Q = selection_step(P, a, tau / sd)
        if log is not None:
            log.append(dict(a=a, P0=P.copy(), P=Q.copy(), G=G, y=np.concatenate(vs), h=B.h))
        P = Q
    S = (P + 1e-12) ** 3
    C = np.stack(C + [P, S / S.sum(1, keepdims=True)]).astype(np.float32)
    reps = max(site.left // (len(C) * b), 1) if blocks else 1
    q = b if blocks else site.left // len(C)
    v = np.mean([site.trial(C, q) for _ in range(reps)], 0)
    v[0] -= 0.003
    return C[v.argmax()]
