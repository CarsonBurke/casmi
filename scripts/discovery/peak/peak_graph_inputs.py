"""Authenticated physical axes and streamed staging for the listwise peak reader."""

import json
from dataclasses import dataclass

import numpy as np
import torch

from casmi.inverse import relational
from scripts.discovery import (
    fit_routes,
    fit_routes_bridge,
    fit_routes_target,
    fit_routes_two,
    path_device,
    peak_graph_marks,
    rel_ions,
    route_training,
)
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = peak_graph_marks.ROOT
PINS = dict(
    fit="60d222672c809ec0dca7cfb461a801bfb7d5c837ac8711977221f93bc007da5f",
    held="15311f5a69ae3c27c02337172e9974c150d62ecc35b00361e4081ca71e213a61",
)
upload = path_device._upload


@dataclass
class Table:
    codes: torch.Tensor
    index: torch.Tensor
    ions: torch.Tensor
    marks: torch.Tensor
    price: torch.Tensor

    def batch(self, rows):
        ix = self.index[rows]
        return self.ions[rows], self.codes[ix], self.marks[rows], self.price[rows], ix > 0


def proof(role):
    which = "fit" if role == "fit" else "held"
    path = ROOT / f"{which}.json"
    require(digest(path) == PINS[which], "changed marks")
    doc = json.loads(path.read_bytes())
    require(doc["fit"] == peak_graph_marks.FIT, "changed physical checkpoint")
    return doc["values"][role]


def marks(role, doc):
    path = ROOT / f"{role}.f16"
    require(path.resolve() == path.absolute() and digest(path) == doc["digest"], "changed marked paths")
    raw = np.memmap(path, mode="r", dtype="<f2", shape=tuple(doc["shape"]))
    result = torch.empty(raw.shape, dtype=torch.float16, device="cuda")
    for i in range(0, len(raw), 2048):
        result[i : i + 2048].copy_(upload(raw[i : i + 2048]))
    return result


def codes(sites):
    result = torch.empty((*sites.shape[:2], 4), dtype=torch.int16, device="cuda")
    for i in range(0, len(sites), 32768):
        result[i : i + 32768].copy_(relational.rooted(upload(sites[i : i + 32768])))
    return result


def fit_table():
    doc = proof("fit")
    upstream = doc["upstream"]
    k2, _ = fit_routes_two.manifest(upstream["paths"])
    first, spec = fit_routes_bridge._manifest(k2["binding"]["bridge"])
    require(first["binding"]["menu"] == k2["binding"]["menu"] == upstream["menu"], "changed graph roster")
    cols, _ = fit_routes_bridge._read(first, spec, {"axis", "sites"})
    ions = rel_ions.load_fit()
    sid = route_training.extras(upstream["menu"], ("sid",))["sid"]
    index = cols["physical"]
    require(
        np.array_equal(cols["sid"][index], sid)
        and np.array_equal(sid >= 0, index > 0)
        and (index > 0).any(1).all()
        and ions.valid.any(1).all()
        and np.array_equal(fit_routes.owners(), ions.owners)
        and ions.sha256 == first["binding"]["ions"],
        "FIT peaks or graph alignment",
    )
    sites = codes(cols.pop("unique"))
    tape = peak_graph_marks.reader_fit_gap.ROOT / "scores.npz"
    require(digest(tape) == peak_graph_marks.FIT_TAPE, "changed scalar FIT tape")
    with np.load(tape) as f:
        require(sha(f["physical"]) == doc["witness"], "physical witness drift")
        price = f["scalar"]
    y = fit_routes_target.load(upstream["target"])
    require(y.menu == upstream["menu"] and price.shape == sid.shape, "changed label or score axis")
    return Table(sites, upload(index), upload(ions.values), marks("fit", doc), upload(price)), y
