"""Merging rules for networks and the founders of a family."""

import numpy as np
import torch

from networks import *


def average(F):
    """Plain average."""
    return unflat(torch.stack([flat(f) for f in F]).mean(0), F[0])


def fedavg(F, cl):
    """Average weighted by the number of cases (McMahan et al., 2017)."""
    n = [len(c[1]) for c in cl]
    return unflat(sum(flat(f) * m for f, m in zip(F, n)) / sum(n), F[0])


def task_arithmetic(base, F, a):
    """Task arithmetic (Ilharco et al., 2023)."""
    b = flat(base)
    return unflat(b + a * sum(flat(f) - b for f in F), base)


def ties(base, F, keep=0.2, lam=1.0):
    """TIES (Yadav et al., 2023)."""
    b = flat(base)
    T = torch.stack([flat(f) - b for f in F])
    k = int(T.shape[1] * (1 - keep))
    T = T * (T.abs() >= T.abs().kthvalue(max(k, 1), 1).values[:, None])
    s = torch.sign(T.sum(0))
    M = (torch.sign(T) == s) & (T != 0)
    return unflat(b + lam * (T * M).sum(0) / M.sum(0).clamp(min=1), base)


def dare(base, F, p=0.5, lam=1.0, seed=0):
    """DARE (Yu et al., 2024)."""
    g = torch.Generator().manual_seed(seed)
    b = flat(base)
    T = torch.stack([flat(f) - b for f in F])
    return unflat(b + lam * (T * (torch.rand(T.shape, generator=g) > p) / (1 - p)).mean(0), base)


def fisher(F, cl, arch, nmax=500):
    """Fisher merging (Matena and Raffel, 2022)."""
    N = D = 0
    g = torch.Generator().manual_seed(0)
    for f, (X, y) in zip(F, cl):
        X = X[:nmax]
        G = 0
        for i in range(0, len(X), 10):
            ws = [w[None].clone().requires_grad_() for w in f]
            lo = forward(ws, X[i : i + 10], arch)[0]
            yy = torch.multinomial(torch.softmax(lo, 1).detach(), 1, generator=g)[:, 0]
            G = G + torch.cat(
                [
                    q.reshape(-1) ** 2
                    for q in torch.autograd.grad(
                        torch.nn.functional.cross_entropy(lo, yy, reduction="sum"), ws
                    )
                ]
            )
        G = G / len(X) + 1e-06
        N = N + G * flat(f)
        D = D + G
    return unflat(N / D, F[0])


def grams(F, cl, arch, nmax=2000):
    """Second moments of the inputs of every layer."""
    out = []
    for f, (X, _) in zip(F, cl):
        T = None
        for i in range(0, min(len(X), nmax), 256):
            g = []
            with torch.no_grad():
                forward([w[None] for w in f], X[i : min(i + 256, nmax)], arch, g)
            T = g if T is None else [a + b for a, b in zip(T, g)]
        out.append([t * (len(X) / min(len(X), nmax)) for t in T])
    return out


def regmean(F, A, lam=0.001):
    """Regression Mean (Jin et al., 2023)."""
    o = []
    for l in range(len(F[0])):
        S = sum(a[l] for a in A)
        R = sum(f[l] @ a[l] for f, a in zip(F, A))
        d = torch.diag(S).mean() * lam
        o.append(
            torch.linalg.solve(
                S + d * torch.eye(len(S)), (R + d * torch.stack([f[l] for f in F]).mean(0)).T
            ).T
        )
    return o


def founders(w):
    """Founders of a family: the client networks and six merges."""
    F, cl, base, arch = w["F"], w["cl"], w["base"], w["arch"]
    A = grams(F, cl, arch)
    w["grams"] = A
    return F + [
        average(F),
        fedavg(F, cl),
        ties(base, F),
        task_arithmetic(base, F, 0.4),
        fisher(F, cl, arch),
        regmean(F, A),
    ]
