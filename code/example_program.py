"""One complete breeding program with all allele frequencies, allele effects, lines and scores.

Usage: python example_program.py DATASET SEED EVALUATIONS"""

import os
import sys

import numpy as np
import torch

from breeding import *
from families import *
from merging import *

name, s, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
w = make_family(name, s)
L = founders(w)
g = Genome(L, w["arch"], seed=s)
X, y = w["test"]
log = []
site = Site(g, w["val"], T, s)
G = breed(site, seed=s, log=log)
r = np.random.default_rng(1)


def table(G, X=X, y=y):
    """Table with one row for each line and one column for each case, true for correct predictions."""
    return torch.cat([g.logits(G[i : i + 16], X).argmax(2) == y for i in range(0, len(G), 16)]).numpy()


yy = y.numpy()
cls = lambda R: np.array(
    [[q[yy == c].mean() if (yy == c).any() else np.nan for c in range(w["C"])] for q in R]
)
Rf = table(g.founders_as_lines())
Rb = table(G[None])
sub = np.random.default_rng(0).permutation(len(y))[:1000]
pops = [table(draw_lines(d["P"], 120, r), X[sub], y[sub]).mean(1) for d in log]
truth = [table(d["G"][:150], X[sub], y[sub]).mean(1) for d in log[1:]]
np.savez_compressed(
    f"{os.environ['PROJECT']}/results/example_program_{name}.npz",
    P=np.stack([d["P"] for d in log]),
    a=np.stack([d["a"] for d in log[1:]]),
    G=np.stack([d["G"] for d in log[1:]]),
    score=np.stack(
        [
            (
                d["y"][: len(d["G"])]
                if len(d["y"]) == len(d["G"])
                else np.pad(d["y"], (0, len(d["G"]) - len(d["y"])), constant_values=np.nan)
            )
            for d in log[1:]
        ]
    ),
    truth=np.stack(truth),
    pops=np.stack(pops),
    final=G,
    layer=g.layer,
    founder_acc=Rf.mean(1),
    bred_acc=Rb.mean(),
    founder_cls=cls(Rf),
    bred_cls=cls(Rb),
    class_share=np.bincount(yy, minlength=w["C"]) / len(yy),
    n_clients=len(w["F"]),
    y0=log[0]["y0"],
    client_mix=np.stack([np.bincount(c[1].numpy(), minlength=w["C"]) for c in w["cl"]]),
)
print(name, s, "founders", Rf.mean(1).round(3), "bred", Rb.mean().round(4), "used", site.used)
