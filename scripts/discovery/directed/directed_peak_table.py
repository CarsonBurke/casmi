"""Stream sparse authenticated contact tapes into the physical drawing axis."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch

from scripts.discovery import (
    directed_peak_inputs,
    fit_routes_target,
    peak_graph_marks,
    rel_ions,
    route_training,
)
from scripts.discovery import peak_graph_inputs as anchor
from scripts.discovery.path_device import _upload as upload
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = directed_peak_inputs.ROOT
PINS = dict(
    fit="019e9a3247a1da26322aebac7d095a0ac23a43c826c892497898cbec715879ec",
    held="c1a20df67a31b8a18053f1c350e565722b1066ecbb9b97e51428097f1d14a1db",
)


def transfer(path, tensor, pin):
    require(path.stat().st_size == tensor.numel() and tensor.dtype == torch.int8, "wrong byte count")
    h = hashlib.sha256()
    with path.open("rb", buffering=0) as f:
        scratch = torch.empty(min(32 << 20, tensor.numel()), dtype=torch.int8, pin_memory=True)
        for chunk in tensor.flatten().split(scratch.numel()):
            buf = scratch[: chunk.numel()]
            view = buf.numpy()
            require(f.readinto(view) == chunk.numel(), "short tape")
            h.update(view)
            chunk.copy_(buf)
    require(h.hexdigest() == pin, "changed assignments")


@dataclass
class Table:
    inverse: torch.Tensor
    count: torch.Tensor
    offset: torch.Tensor
    state: torch.Tensor
    ions: torch.Tensor
    marks: torch.Tensor
    groups: torch.Tensor
    price: torch.Tensor

    def batch(self, rows):
        ix = self.inverse[rows]
        c = self.count.index_select(0, ix)
        live = c.flatten(1) > 0
        address = live.cumsum(1, dtype=torch.int32) + self.offset[ix, None]
        addr = address.masked_fill(~live, 0).flatten()
        words = self.state.index_select(0, addr).view(*c.shape, 16)
        return self.ions[rows], words.bfloat16().div_(127), c.float().mul_(1 / 16), self.marks[rows].float()


def load(role, doc, values, groups, price):
    key = "fit" if role == "fit" else "held"
    path = ROOT / f"{key}.json"
    require(digest(path) == PINS[key], "changed contact roster")
    info = json.loads(path.read_bytes())["values"][role]
    n, k = info["n"], info["states"]
    require(
        info["binding"] == doc.get("upstream", doc)
        and info["parent"] == anchor.PINS
        and n == len(values)
        and 0 < k < 2**31
        and price.shape == groups.shape == (n, 128),
        "wrong axes",
    )
    root = ROOT / role
    rows = np.fromfile(root / "order", dtype=np.int32)
    require(np.array_equal(np.sort(rows), np.arange(n)) and sha(rows) == info["order"], "row drift")
    code = torch.empty((n, 128, 96, 2), device="cuda", dtype=torch.int8)
    state = torch.empty((k + 1, 16), device="cuda", dtype=torch.int8)
    state[0].zero_()
    transfer(root / "count", code, info["count"])
    transfer(root / "state", state[1:], info["state"])
    marks = anchor.marks(role, doc)
    total = torch.empty(n, dtype=torch.int32, device="cuda")
    order = upload(rows)
    check = torch.zeros(3, dtype=torch.int64, device="cuda")
    for i in range(0, n, 1024):
        r = slice(i, i + 1024)
        c = code[r]
        live = c > 0
        total[r] = live.sum((1, 2, 3), dtype=torch.int32)
        a, b = live.any(3), marks[order[r]] > 0
        check += torch.stack(((c < 0).sum(), (b & ~a).sum(), (a & ~b).sum()))
    end = total.cumsum(0, dtype=torch.int32)
    errors = check.tolist()
    print(role, "negative, mark-only, contact-only", errors, flush=True)
    require(end[-1].item() == k and not any(errors[:2]), "bad address or unmatched marks")
    return Table(
        upload(np.argsort(rows).astype(np.int32)),
        code,
        end - total,
        state,
        upload(values),
        marks,
        upload(groups),
        upload(price),
    )


def fit_table():
    doc = anchor.proof("fit")
    upstream = doc["upstream"]
    ions = rel_ions.load_fit()
    m = route_training.extras(upstream["menu"], ("sid", "groups"))
    tape = peak_graph_marks.reader_fit_gap.ROOT / "scores.npz"
    require(digest(tape) == peak_graph_marks.FIT_TAPE, "changed scalar FIT tape")
    with np.load(tape) as f:
        require(sha(f["physical"]) == doc["witness"], "physical witness drift")
        price = f["scalar"]
    y = fit_routes_target.load(upstream["target"])
    require(
        y.menu == upstream["menu"]
        and np.array_equal(m["sid"] >= 0, m["groups"] >= 0)
        and ions.valid.any(1).all()
        and np.array_equal(anchor.fit_routes.owners(), ions.owners),
        "changed label or scan axis",
    )
    return load("fit", doc, ions.values, m["groups"], price.astype(np.float32)), y
