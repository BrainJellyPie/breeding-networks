"""PVTv2-B0 with adapters in the last stage. The output of the first three stages is computed once for each image.

Usage: python vision_transformer.py DATASET[,DATASET...]"""

import os

import numpy as np
import torch
import torch.nn.functional as F

DATA = os.environ["DATA_DIR"]
_sd = None
NAMES = [
    f"block4.{b}.{m}" for b in range(2) for m in ("attn.q", "attn.kv", "attn.proj", "mlp.fc1", "mlp.fc2")
]


def sd():
    """Published weights."""
    global _sd
    if _sd is None:
        _sd = torch.load(f"{DATA}/pvt_v2_b0_tensors.pth", map_location="cpu", weights_only=True)
    return _sd


def _ln(x, k):
    s = sd()
    return F.layer_norm(
        x,
        (x.shape[-1],),
        s[k + ".weight"],
        s[k + ".bias"],
        1e-06 if k.startswith(("block", "norm")) else 1e-05,
    )


def _lin(x, k):
    s = sd()
    return F.linear(x, s[k + ".weight"], s.get(k + ".bias"))


def trunk(X):
    """Output of the first three stages."""
    s = sd()
    heads = [1, 2, 5]
    sr = [8, 4, 2]
    for i in range(4):
        p = f"patch_embed{i + 1}"
        X = F.conv2d(
            X,
            s[p + ".proj.weight"],
            s[p + ".proj.bias"],
            stride=4 if i == 0 else 2,
            padding=3 if i == 0 else 1,
        )
        n, d, h, w = X.shape
        x = _ln(X.flatten(2).transpose(1, 2), p + ".norm")
        if i == 3:
            return x
        for b in range(2):
            k = f"block{i + 1}.{b}"
            y = _ln(x, k + ".norm1")
            q = _lin(y, k + ".attn.q").reshape(n, -1, heads[i], d // heads[i]).transpose(1, 2)
            z = (
                F.conv2d(
                    y.transpose(1, 2).reshape(n, d, h, w),
                    s[k + ".attn.sr.weight"],
                    s[k + ".attn.sr.bias"],
                    stride=sr[i],
                )
                .flatten(2)
                .transpose(1, 2)
            )
            kv = (
                _lin(_ln(z, k + ".attn.norm"), k + ".attn.kv")
                .reshape(n, -1, 2, heads[i], d // heads[i])
                .permute(2, 0, 3, 1, 4)
            )
            x = x + _lin(
                F.scaled_dot_product_attention(q, kv[0], kv[1]).transpose(1, 2).reshape(n, -1, d),
                k + ".attn.proj",
            )
            y = _lin(_ln(x, k + ".norm2"), k + ".mlp.fc1")
            m = y.shape[-1]
            y = (
                F.conv2d(
                    y.transpose(1, 2).reshape(n, m, h, w),
                    s[k + ".mlp.dwconv.dwconv.weight"],
                    s[k + ".mlp.dwconv.dwconv.bias"],
                    padding=1,
                    groups=m,
                )
                .flatten(2)
                .transpose(1, 2)
            )
            x = x + _lin(F.gelu(y), k + ".mlp.fc2")
        X = _ln(x, f"norm{i + 1}").transpose(1, 2).reshape(n, d, h, w)


def start(C, seed):
    """Weight matrices of the last stage and a new classifier."""
    s = sd()
    g = torch.Generator().manual_seed(seed)
    return [torch.cat([s[k + ".weight"], s[k + ".bias"][:, None]], 1) for k in NAMES] + [
        torch.cat([torch.randn(C, 256, generator=g) * 0.01, torch.zeros(C, 1)], 1)
    ]


def _bm(w, x, grams):
    if grams is not None:
        u = torch.cat([x[0], torch.ones(x.shape[1], 1)], 1)
        grams.append(u.T @ u)
    return torch.baddbmm(w[:, :, -1][:, None], x, w[:, :, :-1].transpose(1, 2))


def forward4(ws, X, grams=None):
    """Outputs of P adapted networks for stored features."""
    s = sd()
    P = ws[0].shape[0]
    n, t, d = X.shape
    h = int(t**0.5)
    x = X.reshape(1, n * t, d).expand(P, -1, -1)
    i = 0
    for b in range(2):
        k = f"block4.{b}"
        y = _ln(x, k + ".norm1")
        q = _bm(ws[i], y, grams).reshape(P * n, t, 8, d // 8).transpose(1, 2)
        kv = _bm(ws[i + 1], y, grams).reshape(P * n, t, 2, 8, d // 8).permute(2, 0, 3, 1, 4)
        x = x + _bm(
            ws[i + 2],
            F.scaled_dot_product_attention(q, kv[0], kv[1]).transpose(1, 2).reshape(P, n * t, d),
            grams,
        )
        y = _bm(ws[i + 3], _ln(x, k + ".norm2"), grams)
        m = y.shape[-1]
        y = (
            F.conv2d(
                y.reshape(P * n, t, m).transpose(1, 2).reshape(P * n, m, h, h),
                s[k + ".mlp.dwconv.dwconv.weight"],
                s[k + ".mlp.dwconv.dwconv.bias"],
                padding=1,
                groups=m,
            )
            .flatten(2)
            .transpose(1, 2)
            .reshape(P, n * t, m)
        )
        x = x + _bm(ws[i + 4], F.gelu(y), grams)
        i += 5
    return _bm(ws[10], _ln(x, "norm4").reshape(P, n, t, d).mean(2), grams)


def adapt(ws, X, y, ep, lr=0.002, r=4, bs=64, seed=0, head_only=False):
    """Train adapters and the classifier."""
    g = torch.Generator().manual_seed(seed)
    H = ws[-1].clone().requires_grad_()
    A = [(torch.randn(r, w.shape[1] - 1, generator=g) / r**0.5 * 0.1).requires_grad_() for w in ws[:-1]]
    B = [torch.zeros(w.shape[0], r, requires_grad=True) for w in ws[:-1]]
    op = torch.optim.AdamW([H] if head_only else [H, *A, *B], lr, weight_decay=0.0001)
    n = len(X)
    full = lambda: [
        w if head_only else torch.cat([w[:, :-1] + b @ a, w[:, -1:]], 1) for w, a, b in zip(ws[:-1], A, B)
    ] + [H]
    for e in range(ep):
        p = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            j = p[i : i + bs]
            op.zero_grad(set_to_none=True)
            F.cross_entropy(forward4([w[None] for w in full()], X[j])[0], y[j]).backward()
            op.step()
    return [w.detach() for w in full()]


if __name__ == "__main__":
    import sys
    import time

    from families import load

    torch.set_num_threads(1)
    mu = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    sg = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    for name in sys.argv[1].split(","):
        t = time.time()
        X, y = load(name)
        _, y = np.unique(y, return_inverse=True)
        p = np.random.default_rng(12345).permutation(len(y))[:9000]
        out = []
        with torch.no_grad():
            for i in range(0, len(p), 100):
                x = torch.tensor(X[p[i : i + 100]])
                x = x.expand(-1, 3, -1, -1) if x.shape[1] == 1 else x
                out.append(trunk((F.interpolate(x, size=112, mode="bilinear") - mu) / sg).half())
        torch.save(dict(X=torch.cat(out), y=torch.tensor(y[p])), f"{DATA}/tokens_{name}.pt")
        print(name, torch.cat(out).shape, round(time.time() - t), "s", flush=True)
