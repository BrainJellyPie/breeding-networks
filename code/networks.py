"""Dense and convolutional networks as lists of weight matrices.

A layer is ("fc", inputs, outputs) or ("conv", inputs, outputs, kernel size, pooling). Each weight matrix has one row for each output unit, and the last column contains the biases.
"""

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)


def shapes(arch):
    return [(a[2], a[1] * (a[3] ** 2 if a[0] == "conv" else 1) + 1) for a in arch]


def forward(ws, X, arch, grams=None):
    """Outputs of P networks for the same inputs, with shape (P, cases, classes)."""
    P = ws[0].shape[0]
    n = len(X)
    H = None
    img = X.dim() == 4
    if img:
        H = X.repeat(1, P, 1, 1)
    for i, (w, a) in enumerate(zip(ws, arch)):
        last = i == len(ws) - 1
        if a[0] == "conv":
            k = a[3]
            if grams is not None:
                U = F.unfold(H, k, padding=k // 2).transpose(1, 2).reshape(-1, a[1] * k * k)
                U = torch.cat([U, torch.ones(len(U), 1)], 1)
                grams.append(U.T @ U)
            H = F.conv2d(
                H,
                w[:, :, :-1].reshape(P * a[2], a[1], k, k),
                w[:, :, -1].reshape(-1),
                padding=k // 2,
                groups=P,
            )
            H = torch.relu(H)
            if a[4] > 1:
                H = F.max_pool2d(H, a[4])
        else:
            if H is None:
                H = X.T.expand(P, -1, -1)
            elif H.dim() == 4:
                H = H.reshape(n, P, -1).permute(1, 2, 0)
            if grams is not None:
                U = torch.cat([H[0].T, torch.ones(n, 1)], 1)
                grams.append(U.T @ U)
            H = torch.baddbmm(w[:, :, -1:], w[:, :, :-1], H)
            if not last:
                H = torch.relu(H)
    return H.transpose(1, 2)


def init(arch, seed):
    g = torch.Generator().manual_seed(seed)
    return [
        torch.cat([torch.randn(o, i - 1, generator=g) * (2 / (i - 1)) ** 0.5, torch.zeros(o, 1)], 1)
        for o, i in shapes(arch)
    ]


def train(ws, X, y, arch, ep, lr=0.001, bs=128, seed=0, wd=0.0001):
    """Train a network with AdamW."""
    g = torch.Generator().manual_seed(seed)
    ws = [w.clone().requires_grad_() for w in ws]
    op = torch.optim.AdamW(ws, lr, weight_decay=wd)
    n = len(X)
    for e in range(ep):
        p = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            j = p[i : i + bs]
            op.zero_grad(set_to_none=True)
            F.cross_entropy(forward([w[None] for w in ws], X[j], arch)[0], y[j]).backward()
            op.step()
    return [w.detach() for w in ws]


def predict(ws, X, arch, bs=512):
    """Outputs of one or several networks for many inputs."""
    ws = [w if w.dim() == 3 else w[None] for w in ws]
    with torch.no_grad():
        return torch.cat([forward(ws, X[i : i + bs], arch) for i in range(0, len(X), bs)], 1)


def acc(ws, X, y, arch):
    return float((predict(ws, X, arch)[0].argmax(1) == y).float().mean())


def flat(ws):
    return torch.cat([w.reshape(-1) for w in ws])


def unflat(v, ws):
    o = []
    i = 0
    for w in ws:
        o.append(v[i : i + w.numel()].reshape(w.shape))
        i += w.numel()
    return o
