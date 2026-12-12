"""Native endpoint masses for authenticated GraphTable._ids.

Each raw undirected bridge is stored once. mass[e, 0] belongs to u[e] and
mass[e, 1] belongs to v[e]. Native atom and attached-H masses, no H
transfer, electron, proton or adduct adjustments. Drawing 0 is padding.
The production supplement is only available via deployment().
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import torch

from casmi import chem
from casmi.compile_cache import grant
from scripts.discovery import atom_context_store as graphs
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_atom_bridge_20261212")
PINS = dict(
    fit="87ba7c632098329216806a5775c0876c4d4ddda9273cbe37fe125e4db79d66a2",
    history="d4e8efc2d88fe2ee85031c3721346799cb5fe2afea620dfd1e3116be19b07c76",
    prospective="ef21b10fade3fe9f58cb6fc84a881b1f6df82196488f50466e746d13a5bf1955",
    w1="78fd46103d7d8d99c5e29b9b97d2ebdf87c0a0292b5cd54b55b1e03492c46adc",
)
DEPLOYMENT = "09721c81c952b5ecd3c118b2f890b74bbc5b1953e6760cdf49cbcc696d41c66a"


class BridgeTable(NamedTuple):
    offsets: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor
    mass: torch.Tensor
    total: torch.Tensor

    def check(self, graph):
        """Before graph capture, ensure candidate IDs and bridge rows share a device and extent."""
        require(
            graph.atom_off.shape == self.offsets.shape
            and all(x.device == graph.index.device and x.is_contiguous() for x in self),
            "different bridge and drawing axes",
        )
        return self


class _Sink:
    def __init__(self, tensor):
        self.data = tensor.view(torch.uint8)
        self.cursor = 0

    def write(self, offset, block):
        require(offset == self.cursor, "misaligned bridge read")
        self.cursor += len(block)
        self.data[offset : self.cursor].copy_(torch.from_numpy(block), non_blocking=False)


def _read(role, pin, graph_pin):
    path = ROOT / role
    doc = read_receipt(path / "receipt.json", pin)
    if role == "deployment":
        from scripts.discovery.atom_menu_deployment import ROOT as extra

        count = read_receipt(extra / "receipt.json", graph_pin)["counts"]["atom_off"]
    else:
        count = read_receipt(graphs.ROOT / role / "receipt.json", graph_pin)["counts"]["atom_off"] - 1
    require(
        doc["drawings"] == count
        and sum(doc["hist"]) == count
        and sum(i * n for i, n in enumerate(doc["hist"])) == doc["bridges"]
        and path.resolve() == path.absolute()
        and doc["role"] == role
        and doc["graph"] == graph_pin
        and doc["masses"] == chem.ELEMENT_MASSES.tolist()
        and set(doc["files"]) == set(BridgeTable._fields),
        "different bridge geometry",
    )
    return doc


def _stage(parts, device):
    from scripts.discovery import path_archive

    def stage(name):
        dtype, tensor_type = dict(
            offsets=("<i4", torch.int32),
            u=("u1", torch.uint8),
            v=("u1", torch.uint8),
            mass=("<f4", torch.float32),
            total=("<f4", torch.float32),
        )[name]

        def length(doc):
            if name == "offsets":
                return doc["drawings"] + 1
            if name == "total":
                return doc["drawings"]
            return doc["bridges"] * (2 if name == "mass" else 1)

        total = sum(length(d) for d in parts) - (len(parts) - 1 if name == "offsets" else 0)
        x = torch.empty(total, dtype=tensor_type, device=device)
        start = prior = 0
        for doc in parts:
            role = doc["role"]
            size = length(doc)
            column = path_archive.Column(role, ROOT / role / name, doc["files"][name], dtype, (size,))
            chunk = x[start : start + size]

            def transfer(col, chunk=chunk):
                return _Sink(chunk)

            _, copy, _ = column.read(transfer)
            require(copy.cursor == column.size, "short bridge read")
            if name == "offsets":
                if prior:
                    chunk.add_(prior)
                    if chunk.is_cuda:
                        torch.cuda.current_stream(chunk.device).synchronize()
                prior += doc["bridges"]
                start += size - 1
            else:
                start += size
        return name, x.view(-1, 2) if name == "mass" else x

    with ThreadPoolExecutor(max_workers=min(3, grant())) as pool:
        arrays = dict(pool.map(stage, ("mass", "u", "v", "total", "offsets")))
    table = BridgeTable(**arrays)
    bounds = table.offsets[[0, 1, -1]].tolist()
    require(
        bounds == [0, 0, len(table.u)]
        and table.mass.shape == (len(table.v), 2)
        and table.total[0].item() == 0,
        "invalid bridge sentinel or extent",
    )
    return table


def load(role, pin, device="cuda"):
    require(role in PINS and pin == PINS[role], "invalid bridge role")
    return _stage([_read(role, pin, graphs.PINS[role])], device)


def deployment(pin, device="cuda"):
    """Combined FIT and B4 coordinates for production training only."""
    from scripts.discovery import atom_deployment_release

    require(pin == DEPLOYMENT and len(pin) == 64, "invalid supplement")
    first = _read("fit", PINS["fit"], graphs.PINS["fit"])
    tail = _read("deployment", pin, atom_deployment_release.PIN)
    require(tail["prior"]["deployment_only"], "changed supplement policy")
    return _stage([first, tail], device)
