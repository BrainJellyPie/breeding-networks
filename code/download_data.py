"""Download the public datasets and the published weights of PVTv2-B0.

Usage: python download_data.py"""

import json
import os

import requests
import torch

from convert_weights import load
from families import PMLB

D = os.environ["DATA_DIR"]
os.makedirs(D, exist_ok=True)


def get(url, name):
    """Download a file once."""
    f = f"{D}/{name}"
    if not os.path.exists(f):
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        open(f, "wb").write(r.content)
        print(name, len(r.content))
    return f


for n in PMLB:
    get(
        f"https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{n}/{n}.tsv.gz",
        n + ".tsv.gz",
    )
for a, b in (("images-idx3", "x"), ("labels-idx1", "y")):
    get(
        f"https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-{a}-ubyte.gz",
        f"fashion-t10k-{b}.gz",
    )
meta = {}
for n, i in dict(
    har=1478,
    isolet=300,
    gas_drift=1476,
    usps=41082,
    japanese_vowels=375,
    wall_robot=1497,
    volkert=41166,
    fabert=41164,
    artificial_chars=1459,
    gesture=4538,
    cifar10_small=40926,
).items():
    j = requests.get(f"https://www.openml.org/api/v1/json/data/{i}", timeout=60).json()[
        "data_set_description"
    ]
    meta[n] = j["default_target_attribute"]
    get(
        (
            j.get("parquet_url") or f"https://data.openml.org/datasets/{i // 10000:04d}/{i}/dataset_{i}.pq"
        ).replace("http://", "https://"),
        n + ".pq",
    )
json.dump(meta, open(D + "/openml_targets.json", "w"))
for n in ("bloodmnist", "organcmnist", "dermamnist", "pathmnist"):
    get(f"https://zenodo.org/records/10519652/files/{n}.npz?download=1", n + ".npz")
torch.save(
    load(get("https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b0.pth", "pvt_v2_b0.pth")),
    D + "/pvt_v2_b0_tensors.pth",
)
