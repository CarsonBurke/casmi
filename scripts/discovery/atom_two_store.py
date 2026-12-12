"""K2 coordinates for a corresponding atom_bridge_store table.

For two different bridge indices i,j the i child side is kept iff
span[i]&127 <= span[j]&127 <= (span[i]>>7)&127. Bit 14 marks v as the
child (else u). Repeat exchanging i,j. Subtract both lost masses from total.

For drawing d read start,count = layout[d]. For each w in pairs[start:start+count]
take i=offsets[d]+(w&255), j=offsets[d]+((w>>8)&255). The arc prefix[i]-prefix[j]
keeps u[i],v[j] and loses v[i],u[j]. Its complement reverses both assignments.
All masses are bare neutral atom sums with attached H, before ion adjustments.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import torch

from casmi.compile_cache import grant
from scripts.discovery import atom_bridge_store as k1
from scripts.discovery import path_archive
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = k1.ROOT.parent / "discovery_atom_two_20261212"
PINS = dict(
    fit="b8a712a0d6a89a2a065eb5dfa7c363924bafae5af046e6fb481049433e03ccf6",
    history="a647b489f500e5d497a7eebd0d360f63d4aa1cc8d3076ebf6f4c0a479e405b16",
    prospective="cb11e7393ccb7fa878b5cbefd3e4cbf1422d0f111b2655d29ee0fbac8c4f735a",
    w1="a758469f230328c66b2d476d3d9c255ca251ab3c00b61f30a6c7ad488563629f",
)
DEPLOYMENT = "7b7ce96ecfec624f43b2fda1e8cfe9dae162db842eb40c6d0e305cbda4b7c746"


class TwoTable(NamedTuple):
    span: torch.Tensor
    offsets: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor
    prefix: torch.Tensor
    layout: torch.Tensor
    pairs: torch.Tensor

    def check(self, bridges):
        require(
            self.span.shape == bridges.u.shape
            and self.offsets.shape == bridges.offsets.shape
            and self.layout.shape == (len(bridges.total), 2)
            and all(x.is_contiguous() and x.device == bridges.u.device for x in self),
            "different K1/K2 axes",
        )
        return self


def _proof(role, pin, gpin, bpin):
    root = ROOT / role
    doc = read_receipt(root / "receipt.json", pin)
    bridge = k1._read(role, bpin, gpin)
    require(
        root.resolve() == root.absolute()
        and role == doc["role"]
        and doc["sources"]["graph"] == gpin
        and doc["sources"]["bridge"] == bpin
        and doc["sources"]["deployment_only"] == (role == "deployment")
        and doc["drawings"] == bridge["drawings"]
        and doc["bridges"] == bridge["bridges"]
        and doc["max_rows"] <= 256
        and set(doc["files"]) == set(TwoTable._fields),
        "different K2 geometry",
    )
    return doc


def _stage(parts, device):
    def stage(name):
        dtype, ttype, field = dict(
            span=("<i2", torch.int16, "bridges"),
            offsets=("<i4", torch.int32, "drawings"),
            u=("u1", torch.uint8, "rows"),
            v=("u1", torch.uint8, "rows"),
            prefix=("<f4", torch.float32, "rows"),
            layout=("<i4", torch.int32, "drawings"),
            pairs=("<i2", torch.int16, "addresses"),
        )[name]
        stride = 2 if name == "layout" else 1
        pad = int(name == "offsets")
        total = sum(d[field] for d in parts) * stride + pad
        x = torch.empty(total, dtype=ttype, device=device)
        start = prior = 0
        for doc in parts:
            role = doc["role"]
            size = doc[field] * stride + pad
            column = path_archive.Column(role, ROOT / role / name, doc["files"][name], dtype, (size,))
            chunk = x[start : start + size]

            def transfer(col, chunk=chunk):
                return k1._Sink(chunk)

            _, copy, _ = column.read(transfer)
            require(copy.cursor == column.size, "short K2 read")
            if name in ("offsets", "layout"):
                if prior:
                    chunk[::stride].add_(prior)
                    if chunk.is_cuda:
                        torch.cuda.current_stream(chunk.device).synchronize()
                prior += doc["rows" if pad else "addresses"]
            start += size - pad
        return name, x.view(-1, 2) if stride == 2 else x

    with ThreadPoolExecutor(max_workers=min(3, grant())) as pool:
        arrays = dict(pool.map(stage, ("prefix", "span", "u", "v", "layout", "pairs", "offsets")))
    table = TwoTable(**arrays)
    require(
        table.offsets[[0, 1, -1]].tolist() == [0, 0, len(table.u)]
        and table.layout[0, 1].item() == 0
        and len(table.u) == len(table.v) == len(table.prefix),
        "invalid K2 sentinel or extent",
    )
    return table


def load(role, pin, device="cuda"):
    require(role in PINS and pin == PINS[role], "invalid K2 role")
    return _stage([_proof(role, pin, k1.graphs.PINS[role], k1.PINS[role])], device)


def deployment(pin, device="cuda"):
    """Combined FIT and B4 axis for production training only."""
    from scripts.discovery import atom_deployment_release

    require(pin == DEPLOYMENT, "invalid K2 supplement")
    first = _proof("fit", PINS["fit"], k1.graphs.PINS["fit"], k1.PINS["fit"])
    tail = _proof("deployment", pin, atom_deployment_release.PIN, k1.DEPLOYMENT)
    return _stage([first, tail], device)
