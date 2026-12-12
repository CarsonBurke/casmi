"""Native positions and compressed reaction evidence share a physical row axis."""

import numpy as np
import torch

from casmi.eval.transfer import checked
from scripts.discovery import poly_extract as extract
from scripts.discovery.refit_model_data import require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "bd5800a1ee5009282388102aa609d517b9162303f15999106b1d5d0c371a389c"
ROOT = extract.ROOT


def inputs():
    doc = read_receipt(ROOT / "receipt.json", PIN)
    require(
        doc["binding"] == extract.binding() and not doc["allow_evaluation"] and not doc["allow_promotion"],
        "feature source drift",
    )
    return doc["records"]


def tensor(name, pin, n):
    path = checked(ROOT / (name + ".npy"), pin)
    x = np.load(path, mmap_mode="c", allow_pickle=False)
    require(x.shape == (n, 32) and x.dtype == np.float16, "incorrect array")
    return torch.from_numpy(x).cuda()


class Pack:
    def __init__(self, role, records, table, pos):
        doc = records[role]
        require(sha(pos) == doc["pos"], "physical positions")
        self.table = table
        self.positions = torch.as_tensor(pos, device="cuda")
        live = self.positions.flatten() >= 0
        sizes = table.lengths(self.positions.flatten())
        require(
            torch.equal(live, sizes > 0) and sha(sizes[live].cpu().numpy()) == doc["lengths"],
            "lengths mismatch",
        )
        self.width = sizes.view_as(self.positions).amax(1)
        self.offset = (sizes.cumsum(0) - sizes).view_as(self.positions)
        self.key = (live.cumsum(0) - 1).clamp_min(0).view_as(self.positions)
        self.local = tensor(role + "_local", doc["local"], doc["atoms"])
        self.global_ = tensor(role + "_global", doc["global_"], doc["live"])
        self.grid = torch.arange(128, device="cuda")

    def lengths(self, rows):
        return self.width[rows]

    def gather(self, rows, width):
        g = self.table.gather(self.positions[rows].flatten(), width)
        loc = self.offset[rows].reshape(-1, 1) + self.grid[:width]
        x = self.local[torch.where(g.valid, loc, 0)]
        return g, x, self.global_[self.key[rows].flatten()]


def training():
    base = extract.base
    records = inputs()
    menu, y = base.menus.fit()
    rows = np.flatnonzero(y.train | y.validation)
    valid = y.validation[rows]
    pos = extract.poly_rivals.positions(menu, y)
    require(
        sha(rows) == records["fit"]["owner"]
        and sha(rows[valid]) == records["held"]["owner"]
        and sha((1 - extract.partition(y)[rows]).astype(np.int64)) == records["fit"]["choice"],
        "extraction axis",
    )
    table = base.graphs.load("fit", base.graphs.PINS["fit"], menu)
    train = Pack("fit", records, table, pos)
    held = Pack("held", records, table, pos[valid])
    target = rows * menu.valid.shape[1] + y.target[rows]
    hit = pos == target[:, None]
    require((hit.sum(1) == 1).all() and (pos >= 0).all(), "invalid menus")
    v = rows[valid]
    truth = y.target[v]
    price = menu.price[v]
    baseline = price[np.arange(len(v)), truth, None]
    earlier = (price > baseline) | ((price == baseline) & (np.arange(price.shape[1]) < truth[:, None]))
    forced = (earlier & menu.valid[v]).sum(1) >= 15
    require(forced.sum() == 477, "selection changed")
    return (
        train,
        held,
        torch.as_tensor(hit.argmax(1), device="cuda"),
        torch.as_tensor(np.flatnonzero(valid), device="cuda"),
        torch.as_tensor(np.flatnonzero(~valid), device="cuda"),
        torch.as_tensor(forced, device="cuda"),
    )
