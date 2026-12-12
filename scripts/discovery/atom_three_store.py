"""Signed exact three-boundary CSR on existing native drawing IDs.

Each path stores three 9-bit directed bonds ordered by ascending native bond
ordinal. For t=0,1,2, c=(path>>(9*t))&511, edge=(c&255), retain v if c&256,
retain u otherwise. Read u and v from graph.bond[graph.bond_off[id]+edge].
Bits 27 and 28 together count distinct lost components (1, 2 or 3).
mass is a bare neutral FP32 atom sum including attached H, sorted ascending
within each drawing. Equal masses retain all oriented paths.

Use prefix(role,menu) for exact answer-free menu addresses, including
'incumbent' h1 and np500. Calls for either panel share the 'literal' table.
active[d] indicates that native drawing d was selected at least once on
that axis, or d=0 (the empty padding graph). Use the signed addresses for
slot-level restrictions. Even a selected real graph may have no K3 product.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import torch

from casmi.compile_cache import grant
from scripts.discovery import atom_bridge_store as bridge
from scripts.discovery import path_archive
from scripts.discovery.refit_model_data import require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = bridge.ROOT.parent / "discovery_atom_three_20261212"
PLAN = "a8f5fb3339de8fbaf6529f5e1a8fdc0e1895893dde757b997329e6549a1ebbfc"
PINS = {
    "fit": "81185fb4b57e2b8e6787d1d3a0ee71c3619d2759248492adbc61a2ef0eb9be5d",
    "history": "1ec942d632a10bf6bb86657a81fe79010360f0b5d548505c2f54b001dfc97e82",
    "literal": "1cb3e26deaded7f49c1c48a05c6bc19eaf44717a98948f54f50b5e95291dd944",
    "prospective": "d94b696b3baa770fc3749127d96fe5b67add55cda8fc87bba8e696173ff06929",
    "w1": "f7592ec7c35f17c81c9e46dc71ae261a1d96b0d8abbc832c925a94fbd05f0779",
}


def _proof(role, pin):
    require(role in PINS and PINS[role] == pin, "invalid K3 pin")
    root = ROOT / role
    doc = read_receipt(root / "receipt.json", pin)
    plan = read_receipt(ROOT / "plan.json", PLAN)
    require(
        root.resolve() == root.absolute()
        and doc["binding"]["plan"] == PLAN
        and role == doc["role"]
        and doc["stats"] == plan["records"][role]
        and (role == "literal" or plan["binding"]["graph"][role] == bridge.graphs.PINS[role])
        and set(doc["files"]) == set(ThreeTable._fields)
        and not doc["allow_evaluation"]
        and not doc["allow_promotion"],
        "wrong K3 geometry",
    )
    return doc


def prefix(role, menu=None):
    """Exact [n,15] absolute positions, -1 for padding. Slice after validation."""
    from scripts.discovery import atom_contest_data as contest

    if role in ("h1", "np500"):
        from scripts.discovery import atom_literal_council as local

        pos = local.incumbent(role).positions
        key = "literal"
    else:
        require(
            role in ("fit", "history", "prospective", "w1") and menu.role == role, "different prefix role"
        )
        key = role
        if role == "fit":
            pos = np.where(
                menu.valid[:, :15],
                np.arange(len(menu.owners), dtype=np.int64)[:, None] * 128 + np.arange(15),
                -1,
            )
        else:
            pos, _ = contest.axes(menu)
    stats = _proof(key, PINS[key])["stats"]
    require(sha(pos) == stats["axis"][role], "changed signed K3 offer addresses")
    return pos


class ThreeTable(NamedTuple):
    offsets: torch.Tensor
    mass: torch.Tensor
    path: torch.Tensor
    active: torch.Tensor

    def check(self, graph, positions=None):
        require(
            self.offsets.shape == graph.atom_off.shape == graph.bond_off.shape
            and len(self.active) + 1 == len(self.offsets)
            and self.mass.shape == self.path.shape
            and all(x.device == graph.index.device and x.is_contiguous() for x in self),
            "wrong native graph axis",
        )
        if positions is not None:
            ids = graph._ids(torch.as_tensor(positions, device=graph.index.device).reshape(-1))
            require(bool(self.active[ids].all().item()), "unsupported K3 drawing")
        return self


def load(role, pin, device="cuda"):
    doc = _proof(role, pin)
    rows = doc["stats"]["total"]
    n = doc["stats"]["drawings"]

    def stage(k):
        dtype, ttype, size = dict(
            offsets=("<i4", torch.int32, n + 1),
            mass=("<f4", torch.float32, rows),
            path=("<i4", torch.int32, rows),
            active=("?", torch.bool, n),
        )[k]
        x = torch.empty(size, dtype=ttype, device=device)
        col = path_archive.Column(role, ROOT / role / k, doc["files"][k], dtype, (size,))
        _, copy, _ = col.read(lambda _: bridge._Sink(x))
        require(copy.cursor == col.size, "short K3 column")
        return k, x

    with ThreadPoolExecutor(max_workers=min(3, grant())) as pool:
        table = ThreeTable(**dict(pool.map(stage, ("mass", "path", "offsets", "active"))))
    require(table.offsets[[0, 1, -1]].tolist() == [0, 0, rows] and table.active[0].item(), "bad K3 sentinel")
    return table
