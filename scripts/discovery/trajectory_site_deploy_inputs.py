"""Signed physical coordinates without opening observation or target tables."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import numpy as np

from casmi.compile_cache import grant
from scripts.discovery import (
    deployment_coordinates,
    deployment_menu,
    deployment_offsets,
    deployment_repeat,
    fit_routes_two,
    ion_bridge,
    ion_two_cut_reuse,
    observed_bridge_issue,
    observed_bridge_release,
    observed_physical_extend,
    observed_physical_products,
    observed_physical_resolve,
    observed_search_rank,
    observed_two_channel_issue,
    observed_two_channel_release,
    path_archive,
    rel_issue,
    rel_site_inputs,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery.refit_model_data import require

COORDINATES = ("whole", "cut_off", "cuts", "ring_off", "ring")


def _doc(root, pin):
    require(root.resolve() == root.absolute(), "aliased coordinate source")
    return json.loads(rel_issue._read(root / "receipt.json", pin, 65536))


def _columns(root, digests, spec, names):
    source = [path_archive.Column("chemistry", root / k, digests[k], *spec[k]) for k in names]
    return fit_routes_two._read(source, None, min(len(names), grant()))[0]


def supplement():
    pin = deployment_offsets.receipt(deployment_repeat.PATH)["binding"]["coordinates"]
    doc = _doc(deployment_coordinates.ROOT, pin)
    menu = doc["binding"]["menu"]
    require(doc["binding"] == deployment_coordinates.binding(menu), "different deployment geometry")
    order = _doc(deployment_menu.ROOT, menu)
    raw = rel_issue._read(deployment_menu.ROOT / "menu.npz", order["sha256"], 90 << 20)
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        sid, index = rel_site_inputs._partition(f["sid"])
    require(data.sha(sid) == doc["sid"] and data.sha(index) == doc["index"], "different deployment order")
    spec = deployment_coordinates.layout(len(sid), index.size, doc["stats"])
    arrays = _columns(deployment_coordinates.ROOT, doc["files"], spec, COORDINATES)
    return SimpleNamespace(sid=sid, **arrays)


def catalogue(role):
    """Only the signed drawing roster and boundary tensors. No spectral assignments."""
    sid, header = ion_two_cut_reuse._axis(role)
    root = ion_bridge.ROOT / role
    one = _doc(root, header["binding"]["bridge"])
    n = len(sid)
    require(one["sid"] == header["sid"] and one["binding"]["role"] == role, "crossed physical axis")
    fields = dict(whole=("u1", (n, 24)), cut_off=("<i4", (n + 1,)), cuts=("u1", (one["stats"]["cuts"], 24)))
    arrays = _columns(root, one["files"], fields, tuple(fields))
    spec = ion_two_cut_reuse.ion_two_cut_issue.layout(n, 0, header["stats"]["rows"], 0)
    arrays.update(_columns(ion_two_cut_reuse.k2.ROOT / role, header["files"], spec, ("ring_off", "ring")))
    return SimpleNamespace(sid=sid, **arrays)


def _additional(producer, pin):
    root = producer.ROOT / "inputs"
    doc = _doc(root, pin)
    raw = rel_issue._read(root / "drawing.npz", doc["drawing"]["sha256"], 256 << 20)
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        return SimpleNamespace(**{k: f[k] for k in ("sid", "sites", "whole", "cut_off", "cuts", "mask")})


def prior_raw(role):
    """Reconstruct the already signed physical dictionary without raw spectra."""
    root = observed_bridge_issue.ROOT / role
    prior = _doc(root, observed_bridge_release.PINS[role])
    fields = ("sid", "sites", "whole", "cut_off", "cuts", "mask")
    initial = {}
    for k in fields:
        path = root / (k + ".npy")
        require(not path.is_symlink() and data.digest(path) == prior["files"][k], "changed original geometry")
        initial[k] = np.load(path, mmap_mode="r", allow_pickle=False)
    first = SimpleNamespace(**initial)
    extra = _additional(observed_physical_extend, observed_physical_products.EXTENDED)
    novel = _additional(observed_physical_products, observed_physical_resolve.PIN)
    orders = observed_search_rank.ROOT
    seal = _doc(orders, observed_physical_products.PRODUCTS)["roles"][role]
    raw = rel_issue._read(orders / (role + ".npz"), seal["checksum"], seal["bytes"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        sid = np.unique(
            np.r_[
                np.int32(-1),
                f["sid"][[observed_search_rank.ARMS.index(k) for k in ("full", "products")]].ravel(),
            ]
        )
    x = observed_physical_extend.inventory(sid, (first, extra, novel))
    directory = observed_two_channel_issue.ROOT
    proof = _doc(directory, observed_two_channel_release.PIN)["reports"][role]
    want = proof["axes"]["products"]["physical"]
    require(all(data.sha(getattr(x, k)) == want[k] for k in fields), "crossed observation boundaries")
    spec = observed_two_channel_issue._layout(**proof["size"])
    arrays = _columns(directory / role, proof["files"], spec, ("ring_off", "ring"))
    return SimpleNamespace(sid=sid, whole=x.whole, cut_off=x.cut_off, cuts=x.cuts, **arrays)
