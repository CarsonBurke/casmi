"""Authenticated 41705 frozen priors in the training row and graph-gather order."""

import json
from pathlib import Path

import numpy as np

from casmi.eval.transfer import checked
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_rival_offset_20261212")
BANK = "1bcfbb2c4ac78d7f06f42e108ebffe65ddd1c2dab07e6cba24334c5c09fc046d"
AXIS = dict(
    owners="7b189896c8c0a7286a4a5cb4d349b11159ee144944139c03c263f212533273b0",
    target="c65e25d3de0fc1a1908e3cf79c8f13b2f51f3c7539d39ee52e8a123093c6dcdf",
    position="f1075772bffc897b780a8938d74bc8cbc7171aa87f240beff1ff67e241115533",
    price="c4ec06296d7ce592b3b2bdd8d2e6bae18254d53c83bdf24b2587da04dca7de75",
)


def identity(role, owners, target, position, price):
    x = dict(owners=sha(owners), target=sha(target), position=sha(position), price=sha(price))
    require(
        x == AXIS and len(role) == 72152 and np.array_equal(np.bincount(role), [57978, 7398, 6776]),
        "different 41705 axis",
    )
    return dict(**x, role=sha(role))


def load(pin, role, owners, target, position, price, arm="conditional"):
    """Return centered FP32 offsets. Zero on invalid positions, always use the existing mask."""
    d = json.loads(checked(ROOT / "release.json", pin).read_bytes())
    require(
        d["loader"] == digest(__file__)
        and d["bank"] == BANK
        and d["axis"] == identity(role, owners, target, position, price)
        and not d["promotion"]
        and arm in ("conditional", "constant", "source"),
        "wrong offset contract",
    )
    with np.load(checked(ROOT / "offsets.npz", d["payload"]), allow_pickle=False) as f:
        y = f[arm]
    require(
        y.dtype == np.float32
        and y.shape == position.shape
        and np.isfinite(y).all()
        and not y[position < 0].any()
        and (np.where(position >= 0, y, -np.inf).max(1) == 0).all(),
        "corrupt price",
    )
    return y
