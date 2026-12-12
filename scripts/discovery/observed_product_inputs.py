"""Authenticate only the released competition placeholder. No development aliases."""

from __future__ import annotations

import json

import numpy as np

from scripts.discovery import observed_product_mount as mount
from scripts.discovery import observed_product_visible as visible
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.refit_model_data import digest


def receipt(pin):
    meta = json.loads(verified(visible.VISIBLE / "receipt.json", pin))
    require(
        meta["visible_only"]
        and meta["release"] == mount.LOCK
        and meta["publisher"] == digest(visible.__file__)
        and meta["installer"] == digest(mount.__file__)
        and meta["summary"]["owners"] == 400
        and meta["contract"]
        == dict(arm="like", compact=False, density="fixed", inverse="balanced", mode="absolute"),
        "different serving trial",
    )
    return meta


def file(doc, name):
    expected = doc["files"][name]
    path = visible.VISIBLE / name
    require(
        path.resolve() == path
        and path.stat().st_size == expected["bytes"]
        and digest(path) == expected["sha256"],
        "different serving inputs",
    )
    return path


def arrays(doc, name):
    with np.load(file(doc, name), allow_pickle=False) as archive:
        return dict(archive)
