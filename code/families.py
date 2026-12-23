"""Families of dense and convolutional networks: public ancestor, private clients, evaluation pool and test cases of the site."""

import gzip
import json
import os

import numpy as np
import pandas as pd
import torch

from networks import *

DATA = os.environ["DATA_DIR"]
PMLB = "satimage pendigits letter optdigits mfeat_factors texture krkopt waveform_40 segmentation mfeat_karhunen mfeat_zernike mfeat_pixel mfeat_fourier".split()
OPENML = (
    "har isolet gas_drift usps japanese_vowels wall_robot volkert fabert artificial_chars gesture".split()
)
TABULAR = PMLB + ["fashion"] + OPENML
THEORY_DATASETS = "satimage pendigits letter optdigits texture krkopt segmentation mfeat_fourier fashion har isolet gas_drift usps volkert artificial_chars japanese_vowels".split()
IMAGES = ["bloodmnist", "organcmnist", "pathmnist", "dermamnist", "fashion_img", "cifar10_small"]
_c = {}


def load(name):
    """Load data by name."""
    if name in _c:
        return _c[name]
    if name in PMLB:
        d = pd.read_csv(f"{DATA}/{name}.tsv.gz", sep="\t")
        o = d.drop(columns="target").values.astype(np.float32), d.target.values
    elif name in OPENML or name == "cifar10_small":
        t = json.load(open(f"{DATA}/openml_targets.json"))[name]
        d = pd.read_parquet(f"{DATA}/{name}.pq")
        y = d[t].astype(str).values
        X = d.drop(columns=t).apply(pd.to_numeric).values.astype(np.float32)
        if name == "cifar10_small":
            X = X.reshape(-1, 3, 32, 32) / 255
        o = np.nan_to_num(X), y
    elif name in ("fashion", "fashion_img"):
        X = (
            np.frombuffer(gzip.open(f"{DATA}/fashion-t10k-x.gz").read(), np.uint8, offset=16)
            .reshape(-1, 784)
            .astype(np.float32)
            / 255
        )
        y = np.frombuffer(gzip.open(f"{DATA}/fashion-t10k-y.gz").read(), np.uint8, offset=8).astype(int)
        if name == "fashion_img":
            X = X.reshape(-1, 1, 28, 28)
        o = X, y
    else:
        z = np.load(f"{DATA}/{name}.npz")
        X = np.concatenate([z[f"{s}_images"][:20000] for s in ("train", "val", "test")])
        y = np.concatenate([z[f"{s}_labels"][:20000] for s in ("train", "val", "test")]).ravel()
        X = X[:, None] if X.ndim == 3 else X.transpose(0, 3, 1, 2)
        o = X.astype(np.float32) / 255, y
    _c[name] = o
    return o


def architecture(shape, C, h=128):
    """Layers of the dense network or of the convolutional network."""
    if len(shape) == 1:
        return [("fc", shape[0], h), ("fc", h, h), ("fc", h, C)]
    c, s, _ = shape
    q = s // 8
    return [
        ("conv", c, 16, 3, 2),
        ("conv", 16, 32, 3, 2),
        ("conv", 32, 64, 3, 2),
        ("fc", 64 * q * q, 96),
        ("fc", 96, C),
    ]


def make_family(
    name, seed, K=6, alpha=0.3, nv=800, shift=0.5, base_ep=10, ep=15, public=200, relatives=True, cap=12000
):
    """Train the ancestor and the clients of one family and prepare the evaluation pool and the test cases of the site."""
    X, y = load(name)
    g = np.random.default_rng(seed)
    _, y = np.unique(y, return_inverse=True)
    C = y.max() + 1
    p = g.permutation(len(y))[:cap]
    X, y = X[p], y[p]
    n = len(y)
    te = np.arange(n // 4)
    va = np.arange(n // 4, n // 4 + nv)
    pb = np.arange(n // 4 + nv, n // 4 + nv + public)
    tr = np.arange(n // 4 + nv + public, n)
    if X.ndim == 2:
        X = np.clip((X - X[tr].mean(0)) / (X[tr].std(0) + 1e-06), -5, 5)
    else:
        X = (X - X[tr].mean((0, 2, 3), keepdims=True)) / X[tr].std((0, 2, 3), keepdims=True)
    T = lambda i: (torch.tensor(X[i], dtype=torch.float32), torch.tensor(y[i]))
    W = g.dirichlet(np.full(K, alpha), C)
    cl = [[] for _ in range(K)]
    for c in range(C):
        i = tr[y[tr] == c]
        cut = (W[c].cumsum() * len(i)).astype(int)
        for k, q in enumerate(np.split(i, cut[:-1])):
            cl[k].append(q)
    if shift:
        pi = g.dirichlet(np.full(C, shift)) + 0.01
        pr = lambda i: (lambda w: w / w.sum())(pi[y[i]] / np.bincount(y[i], minlength=C)[y[i]])
        te = te[g.choice(len(te), len(te), p=pr(te))]
        va = va[g.choice(len(va), 2 * len(va), p=pr(va))]
    cl = [np.concatenate(c) for c in cl]
    cl = [c for c in cl if len(c) > 20]
    arch = architecture(X.shape[1:], C)
    base = train(init(arch, seed), *T(pb), arch, base_ep, seed=seed)
    start = (
        [base] * len(cl)
        if relatives
        else [
            train(init(arch, seed * 100 + 7 + k), *T(pb), arch, base_ep, seed=seed + k)
            for k in range(len(cl))
        ]
    )
    F = [train(s, *T(c), arch, ep, seed=seed + k) for k, (s, c) in enumerate(zip(start, cl))]
    return dict(
        name=name, seed=seed, arch=arch, base=base, F=F, cl=[T(c) for c in cl], val=T(va), test=T(te), C=C
    )
