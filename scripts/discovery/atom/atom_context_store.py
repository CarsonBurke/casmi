"""Authenticated native graph state aligned to physical menu positions.

No element, charge or hydrogen saturation beyond the drawn store. Atom features:
casmi.chem.ELEMENTS index (masses in ELEMENT_MASSES), degree capped at 6,
attached H, formal charge + 16, aromatic, ring count capped at 3, minimum
ring size capped at 9 or 0 outside rings, hybridization (other, sp, sp2, sp3,
sp3d or sp3d2), total valence capped at 6. Each undirected edge appears once,
in native orientation. Bond code = order (single 1, double 2, triple 3,
aromatic 4) + 4 * conjugated + 8 * ring. Padded atoms have valid=False and
zero features. Padded edges have both endpoints and code zero.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch

from casmi.compile_cache import grant
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_atom_context_20261212")
PINS = dict(
    w1="7e34dd677004a86b3bf5f6ef819f983c267138b814701b458f565b098b49eb4d",
    fit="760d97eba042349dc1367c77d94d2b4933040edb147634586c570ca1135d7c47",
    history="b120e869248f0e3d5e76f69b8a40b60ec7182e0965893bf8435f60c245c358c6",
    prospective="5009d596a9c5b50474366143ed6ed3b485e2cb1df5e07c4d1a5ede0c07f38949",
)
ATOM_SIZES = (16, 7, 16, 32, 2, 4, 10, 5, 7)
SHIFT = (0, 4, 7, 11, 16, 17, 19, 23, 26)
MASK = (15, 7, 15, 31, 1, 3, 15, 7, 7)


class GraphBatch(NamedTuple):
    atom: torch.Tensor
    valid: torch.Tensor
    src: torch.Tensor
    dst: torch.Tensor
    bond: torch.Tensor

    def mask_atoms(self, mask):
        """Erase all nine atom fields together. For elemental supervision also
        suppress global formula, molecule mass and any derived atom features.
        The graph still reveals connectivity and bond order by design.
        """
        return self._replace(atom=self.atom.masked_fill(mask[..., None], 0))


@dataclass
class GraphTable:
    index: torch.Tensor
    atom_off: torch.Tensor
    bond_off: torch.Tensor
    atom: torch.Tensor
    bond: torch.Tensor

    def __post_init__(self):
        self.shift = torch.tensor(SHIFT, dtype=torch.int32, device=self.index.device)
        self.mask = torch.tensor(MASK, dtype=torch.int32, device=self.index.device)

    def _ids(self, positions):
        if positions.ndim != 1 or positions.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected flat integer menu positions")
        # −1 is the only extra padding sentinel. index_select rejects other negatives.
        return torch.where(
            positions == -1, 0, self.index.index_select(0, torch.where(positions == -1, 0, positions))
        )

    def lengths(self, positions):
        ids = self._ids(positions)
        return self.atom_off[ids + 1] - self.atom_off[ids]

    def gather(self, positions, L):
        """Map flattened menu positions (−1 padding) to [N,L,9] atoms and [N,2L] edges."""
        if L <= 0:
            raise ValueError("empty graph bucket")
        ids = self._ids(positions)
        start = self.atom_off[ids]
        count = self.atom_off[ids + 1] - start
        torch._assert_async((count <= L).all(), "atom bucket overflow")
        # Every stored graph is validated to have at most two edges per atom.
        edge_start = self.bond_off[ids]
        edge_count = self.bond_off[ids + 1] - edge_start
        j = torch.arange(2 * L, device=positions.device, dtype=torch.int32)
        valid = j[:L] < count[:, None]
        present = j < edge_count[:, None]
        a = torch.where(valid, self.atom[torch.where(valid, start[:, None] + j[:L], 0)], 0)
        b = torch.where(present, self.bond[torch.where(present, edge_start[:, None] + j, 0)], 0)
        return GraphBatch((a[..., None] >> self.shift) & self.mask, valid, b & 255, (b >> 8) & 255, b >> 16)


def load(role, pin, menu, device="cuda"):
    """Hash and transfer immutable columns in one bounded, authenticated pass."""
    from scripts.discovery import path_archive, path_device

    require(role in PINS and role == menu.role and pin == PINS[role], "wrong graph release")
    root = ROOT / role
    doc = read_receipt(root / "receipt.json", pin)
    fields = ("index", "atom_off", "bond_off", "atom", "bond")
    require(
        root.resolve() == root.absolute()
        and doc["schema"] == 1
        and doc["menu"] == menu.identity()
        and doc["shape"] == list(menu.sid.shape)
        and tuple(doc["widths"]) == ATOM_SIZES
        and tuple(doc["shifts"]) == SHIFT
        and doc["counts"]["index"] == menu.sid.size
        and set(doc["files"]) == set(fields),
        "different graph or physical axes",
    )

    def stage(k):
        c = path_archive.Column(role, root / k, doc["files"][k], "<i4", (doc["counts"][k],))
        _, copy, _ = c.read(lambda c: path_device._Bytes(c.size, device))
        require(copy.cursor == c.size, "short graph transfer")
        return k, copy.data.view(torch.int32)

    with ThreadPoolExecutor(max_workers=min(3, grant())) as pool:
        result = dict(pool.map(stage, sorted(fields, key=lambda k: -doc["counts"][k])))
    return GraphTable(**result)
