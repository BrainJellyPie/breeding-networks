"""Main comparisons on tabular datasets, image datasets and adapters, and the experiments on the number of evaluations, class proportions, number of clients, components and the common ancestor.

Usage: python run_experiments.py EXPERIMENT PART OF"""

import json
import os
import sys
import time

import evaluation as C
from evaluation import *
from families import IMAGES, TABULAR

stage, part, of = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
OUT = os.environ["PROJECT"] + "/results"
f = f"{OUT}/{stage}/part_{part}.json"
os.makedirs(os.path.dirname(f), exist_ok=True)
rows = json.load(open(f)) if os.path.exists(f) else []
done = {tuple(r["key"]) for r in rows}
t0 = time.time()
SWEEP_BASELINES = {
    k: C.BASELINES[k]
    for k in (
        "genetic merging",
        "mergekit-evolve",
        "CMA-ES merging",
        "CMA-ES, founder start",
        "mass selection",
        "forest-assisted evolution",
        "sep-CMA-ES, block level",
        "evolution strategy",
    )
}
SWEEP_DATASETS = ["letter", "texture", "isolet", "har", "usps", "volkert"]


def jobs():
    """Datasets, random seeds and conditions of the experiment."""
    sweep = [(n, s) for s in range(200, 205) for n in SWEEP_DATASETS]
    return {
        "tabular": [(n, s) for s in range(100, 110) for n in TABULAR],
        "images": [(n, s) for s in range(100, 110) for n in IMAGES],
        "adapter_tasks": [
            (n, s) for s in range(100, 110) for n in ("bloodmnist", "organcmnist", "dermamnist", "pathmnist")
        ],
        "evaluations": sweep,
        "shift": [
            (n, s, a) for s in range(300, 305) for a in (0, 5.0, 1.5, 0.5, 0.2, 0.08) for n in SWEEP_DATASETS
        ],
        "clients": [(n, s, k) for s in range(400, 405) for k in (2, 3, 6, 12, 24) for n in SWEEP_DATASETS],
        "ablation": [(n, s) for s in range(500, 505) for n in TABULAR],
        "ancestor": [
            (n, s, e)
            for s in range(600, 604)
            for e in (1, 3, 10, 30, 100, "no ancestor")
            for n in SWEEP_DATASETS
        ],
    }[stage]


def scale(T):
    """Factor for the number of cases per candidate at small numbers of evaluations."""
    return max(0.2, min(1.0, T / 6000))


for i, key in enumerate(jobs()):
    if i % of != part or tuple(key) in done:
        continue
    t = time.time()
    n, s = key[:2]
    info = {}
    if stage in ("tabular", "images"):
        R, info = compare(make_family(n, s), s)
    elif stage == "adapter_tasks":
        import adapter_families as adapters_module

        adapters_module.install()
        R, info = compare(adapters_module.make_adapter_family(n, s), s, evaluation_numbers=(6000,))
    elif stage == "evaluations":
        w = make_family(n, s)
        R = []
        for T in (1500, 3000, 6000, 12000, 24000, 48000):
            q = scale(T)
            scaled = {
                k: (f_, {**kw, "b": max(int(kw["b"] * q), 10)}) for k, (f_, kw) in SWEEP_BASELINES.items()
            }
            r, info = compare(
                w,
                s,
                evaluation_numbers=(T,),
                baselines=scaled,
                proposed={"proposed": {**C.TUNING_PARAMETERS, **(dict(b=10, cycles=3) if T < 3000 else {})}},
            )
            R += [
                x
                for x in r
                if x["method"]
                in (*SWEEP_BASELINES, "proposed", "best founder", "RegMean", "TIES", "task arithmetic")
            ]
    elif stage == "shift":
        R, info = compare(
            make_family(n, s, shift=key[2]), s, evaluation_numbers=(6000, 20000), baselines=SWEEP_BASELINES
        )
    elif stage == "clients":
        R, info = compare(
            make_family(n, s, K=key[2]), s, evaluation_numbers=(6000, 20000), baselines=SWEEP_BASELINES
        )
    elif stage == "ablation":
        w = make_family(n, s)
        V = {
            "proposed": {},
            "one trial per generation": dict(blocks=False, b=50),
            "one generation": dict(cycles=1),
            "other step size": dict(fitted_scale=False),
            "only local effects": dict(share=0.001),
            "one allele per gene": dict(alleles_per_gene=1),
            "no founder trial": dict(start=0),
        }
        V = {k: {**C.TUNING_PARAMETERS, **v} for k, v in V.items()}
        R, info = compare(
            w,
            s,
            baselines={
                "mass selection step": C.BASELINES["mass selection"],
                "best random line": C.BASELINES["random recombination"],
            },
            merging_rules=False,
            proposed=V,
        )
        J = len(w["arch"])
        R += [
            {**r, "method": "whole layers as genes"}
            for r in compare(
                w, s, baselines={}, merging_rules=False, proposed={"x": C.TUNING_PARAMETERS}, J=J
            )[0]
        ]
        full = C.founders
        for nm, cut in (
            ("only client founders", lambda w: full(w)[: len(w["F"])]),
            ("only merged founders", lambda w: full(w)[len(w["F"]) :]),
        ):
            C.founders = cut
            R += [
                {**r, "method": nm}
                for r in compare(
                    w, s, baselines={}, merging_rules=False, proposed={"x": C.TUNING_PARAMETERS}
                )[0]
            ]
        C.founders = full
    elif stage == "ancestor":
        from ancestor_crosses import cross_clients

        e = key[2]
        w = make_family(n, s, ep=15 if e == "no ancestor" else e, relatives=e != "no ancestor")
        info = cross_clients(w, s)
        R = []
    rows.append(dict(key=key, R=R, info=info, sec=time.time() - t))
    json.dump(rows, open(f + ".tmp", "w"))
    os.replace(f + ".tmp", f)
    print(stage, key, round(time.time() - t, 1), "s, total", round(time.time() - t0), flush=True)
print("finished", stage, part, flush=True)
