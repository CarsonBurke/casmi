"""Attach K3 to an authenticated 41700 FIT menu without staging a second full CSR."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from numba import njit

from casmi.compile_cache import grant
from scripts.discovery import atom_three_store as base
from scripts.discovery import path_archive
from scripts.discovery import rival_mask_store as bank
from scripts.discovery.refit_model_data import require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_rival_three_20261212")
PIN = "cc361a323bccf8faf2b7b6f1ae8dd54194e4f82e064e9cf29a5c97c2792760a8"
BANK = "1bcfbb2c4ac78d7f06f42e108ebffe65ddd1c2dab07e6cba24334c5c09fc046d"


@njit(cache=True, nogil=True)
def _insert(raw, start, cuts, inserted, side):
    """Merge every insertion preceding an old row in this block, including coincident cuts."""
    a = np.searchsorted(cuts, start)
    b = np.searchsorted(cuts, start + len(raw))
    out = np.empty(len(raw) + inserted[b] - inserted[a], np.int32)
    i = j = 0
    for k in range(a, b):
        end = cuts[k] - start
        n = end - i
        out[j : j + n] = raw[i:end]
        i = end
        j += n
        n = inserted[k + 1] - inserted[k]
        out[j : j + n] = side[inserted[k] : inserted[k + 1]]
        j += n
    out[j:] = raw[i:]
    return start + inserted[a], out


class _Merge:
    """Process the extension before FIT. Only interleaved DB rows need scratch."""

    def __init__(self, tensor, cuts, inserted, total):
        self.tensor = tensor.view(torch.int32)
        self.cuts = cuts
        self.inserted = inserted
        self.total = total
        self.side = np.empty(inserted[-1], np.int32)
        self.extend = True
        self.cursor = 0

    def write(self, offset, block):
        require(self.cursor == offset and offset % 4 == len(block) % 4 == 0, "incorrect K3 block")
        self.cursor += len(block)
        start = offset // 4
        raw = block.view(np.int32)
        if self.extend:
            n = min(len(raw), max(0, len(self.side) - start))
            self.side[start : start + n] = raw[:n]
            start += n + self.total
            raw = raw[n:]
        else:
            start, raw = _insert(raw, start, self.cuts, self.inserted, self.side)
        if len(raw):
            self.tensor[start : start + len(raw)].copy_(torch.from_numpy(raw))

    def finish(self):
        # An insertion after the very last occupied base row belongs to no streamed block.
        a = np.searchsorted(self.cuts, self.total)
        added = self.side[self.inserted[a] :]
        if len(added):
            self.tensor[self.total + self.inserted[a] : self.total + len(self.side)].copy_(
                torch.from_numpy(added)
            )


def _base(key, doc, dtype, n):
    return path_archive.Column("fit", base.ROOT / "fit" / key, doc["files"][key], dtype, (n,))


def _axes(doc, original):
    stats = doc["stats"]
    n = stats["base"]
    old = _base("offsets", original, "<i4", n + 1).read()[0]
    mask = _base("active", original, "?", n).read()[0]
    new = bank.blind.io.load(ROOT / "index.npz", doc["files"]["index"])
    ids, off = new.ids, new.offsets
    split = stats["db"]
    require(
        len(ids) == split + stats["generated"]
        and len(off) == len(ids) + 1
        and ids[0] > 0
        and ids[split - 1] < n <= ids[split]
        and ids[-1] < stats["drawings"]
        and (np.diff(ids) > 0).all()
        and not mask[ids[:split]].any()
        and off[0] == 0
        and (np.diff(off) >= 0).all()
        and off[split] == stats["db_rows"]
        and off[-1] == stats["total"],
        "invalid extension",
    )
    offsets = np.zeros(stats["drawings"] + 1, np.int32)
    offsets[1 : n + 1] = np.diff(old)
    offsets[ids + 1] = np.diff(off)
    np.cumsum(offsets, out=offsets)
    active = np.zeros(stats["drawings"], bool)
    active[:n] = mask
    active[ids] = True
    require(
        active[0]
        and offsets[0] == offsets[1] == 0
        and offsets[-1] == stats["total"] + original["stats"]["total"],
        "CSR overflow",
    )
    return offsets, active, old[ids[:split]], off[: split + 1]


def attach(table, pin):
    """Mutate and return rival_mask_store.append(base, BANK). Invalid positions use −1."""
    doc = read_receipt(ROOT / "receipt.json", pin)
    require(
        pin == PIN
        and doc["bank"] == BANK
        and doc["base"] == base.PINS["fit"]
        and doc["fit_only"]
        and not doc["evaluation"]
        and not doc["promotion"],
        "foreign K3 bank",
    )
    original = base._proof("fit", doc["base"])
    stats = doc["stats"]
    graph = table.table
    device = graph.index.device
    require(
        graph.index.numel() == bank.N * bank.STRIDE
        and len(graph.atom_off) == stats["drawings"] + 1
        and stats["base"] == original["stats"]["drawings"]
        and sha(graph.index.cpu().numpy()) == stats["index"],
        "wrong rival drawing axis",
    )
    one, two, triangle = table.physical
    two.check(one.check(graph))
    offsets, active, cuts, inserted = _axes(doc, original)
    prior = original["stats"]["total"]

    def load(key):
        dtype, tdtype = ("<f4", torch.float32) if key == "mass" else ("<i4", torch.int32)
        result = torch.empty(int(offsets[-1]), device=device, dtype=tdtype)
        sink = _Merge(result, cuts, inserted, prior)
        extra = path_archive.Column("rival", ROOT / key, doc["files"][key], dtype, (stats["total"],))
        for col in (extra, _base(key, original, dtype, prior)):
            sink.cursor = 0
            col.read(lambda _: sink)
            require(sink.cursor == col.size, "missing K3 bytes")
            sink.extend = False
        sink.finish()
        return result

    with ThreadPoolExecutor(max_workers=min(2, grant())) as pool:
        mass, path = pool.map(load, ("mass", "path"))
    three = base.ThreeTable(
        torch.as_tensor(offsets, device=device), mass, path, torch.as_tensor(active, device=device)
    ).check(graph)
    table.physical = ((one, two, triangle), (three, graph, one.total))
    return table
