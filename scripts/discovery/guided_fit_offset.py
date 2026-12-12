"""Issue reader offsets only on the signed intervention/owner/item axis."""

import json

import numpy as np

from casmi.eval.transfer import checked
from scripts.discovery import guided_fit_store as store
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = store.ROOT


def identity(role, owners, target, position, price):
    return dict(
        role=sha(role), owners=sha(owners), target=sha(target), position=sha(position), price=sha(price)
    )


def read(pin):
    from scripts.discovery import rival_offset_features as features

    d = json.loads(checked(ROOT / "prior.json", pin).read_bytes())
    require(
        d["loader"] == digest(__file__)
        and d["adapter"] == digest(store.__file__)
        and d["selection"] == digest(features.__file__)
        and d["training_only"]
        and not d["promotion"],
        "invalid prior",
    )
    store.receipt(d["bank"])
    return d


def load(pin, role, owners, target, position, price, arm="conditional"):
    d = read(pin)
    require(
        d["axis"] == identity(role, owners, target, position, price)
        and arm in ("conditional", "constant", "source"),
        "wrong pricing axis",
    )
    with np.load(checked(ROOT / "offsets.npz", d["payload"]), allow_pickle=False) as data:
        y = data[arm]
    require(
        y.shape == position.shape
        and y.dtype == np.float32
        and np.isfinite(y).all()
        and not y[position < 0].any()
        and (np.where(position >= 0, y, -np.inf).max(1) == 0).all(),
        "corrupt offset",
    )
    return y
