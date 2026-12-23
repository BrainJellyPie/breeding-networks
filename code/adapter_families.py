"""Families of adapters of a vision transformer with published weights."""

import numpy as np
import torch

import networks
import vision_transformer
from networks import *

ARCH = [("pvt4", w, 0) for w in range(11)]
_old = networks.forward


def forward(ws, X, arch, grams=None):
    """Outputs of P networks for the same inputs, with shape (P, cases, classes)."""
    return vision_transformer.forward4(ws, X, grams) if arch[0][0] == "pvt4" else _old(ws, X, arch, grams)


def install():
    """Use the forward function of the transformer in all modules."""
    import sys

    networks.forward = forward
    for m in ("merging", "breeding", "families", "searches", "evaluation", "networks"):
        if m in sys.modules:
            setattr(sys.modules[m], "forward", forward)


_t = {}


def make_adapter_family(name, seed, K=6, alpha=0.3, shift=0.5, nv=800, public=200, ep=6, cap=6000):
    """Train the ancestor and the adapters of one family."""
    if name not in _t:
        _t[name] = torch.load(f"{vision_transformer.DATA}/tokens_{name}.pt", weights_only=True)
    d = _t[name]
    X, y = d["X"], d["y"].numpy()
    g = np.random.default_rng(seed)
    _, y = np.unique(y, return_inverse=True)
    C = y.max() + 1
    p = g.permutation(len(y))[:cap]
    n = len(p)
    yy = y[p]
    te = np.arange(n // 4)
    va = np.arange(n // 4, n // 4 + nv)
    pb = np.arange(n // 4 + nv, n // 4 + nv + public)
    tr = np.arange(n // 4 + nv + public, n)
    T = lambda i: (X[p[i]].float(), torch.tensor(yy[i]))
    W = g.dirichlet(np.full(K, alpha), C)
    cl = [[] for _ in range(K)]
    for c in range(C):
        i = tr[yy[tr] == c]
        cut = (W[c].cumsum() * len(i)).astype(int)
        for k, q in enumerate(np.split(i, cut[:-1])):
            cl[k].append(q)
    if shift:
        pi = g.dirichlet(np.full(C, shift)) + 0.01
        pr = lambda i: (lambda w: w / w.sum())(pi[yy[i]] / np.bincount(yy[i], minlength=C)[yy[i]])
        te = te[g.choice(len(te), len(te), p=pr(te))]
        va = va[g.choice(len(va), 2 * len(va), p=pr(va))]
    cl = [np.concatenate(c) for c in cl]
    cl = [c for c in cl if len(c) > 20]
    base = vision_transformer.adapt(vision_transformer.start(C, seed), *T(pb), 15, seed=seed, head_only=True)
    F = [vision_transformer.adapt(base, *T(c), ep, seed=seed + k) for k, c in enumerate(cl)]
    return dict(
        name=name, seed=seed, arch=ARCH, base=base, F=F, cl=[T(c) for c in cl], val=T(va), test=T(te), C=C
    )
