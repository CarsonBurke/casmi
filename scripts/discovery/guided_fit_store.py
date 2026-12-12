"""FIT-only guided offers. Indices, truth and omission controls are never model features."""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi.eval.transfer import checked
from scripts.discovery import rival_mask_store as original
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_guided_fit_20261212")
N = original.N
WIDTH = original.WIDTH
OUTSIDE = WIDTH
STRIDE = original.STRIDE
geometry = original.geometry
blind = original.blind
io = blind.io
SHIFTS = ("CH2", "O", "H2", "-H2", "CH2O", "C2H2O")


def addresses(intervention, n):
    db, _ = original.addresses(intervention, n)
    return db, db[:, :1] * 8 + np.arange(8, dtype=np.int8)


@dataclass(frozen=True, slots=True, eq=False)
class Bank(original.Bank):
    _equation: np.ndarray
    _similarity: np.ndarray
    _witness: np.ndarray
    _evidence: np.ndarray
    _combined: np.ndarray

    def _active(self, intervention):
        db, h = addresses(intervention, len(self.owners))
        return db, h, original.resolve(self._classes, self._native, db, h)

    def view(self, intervention=0):
        v = original.Bank.view(self, intervention)
        # Every proposal is guided by the leading visible listed structure.
        return replace(v, parent=np.where(v.valid & ~v.listed, 0, -1).astype(np.int8))

    def provenance(self, intervention=0):
        """Eight generated slots. Parent class = 2*shift + neighbor rank in this query alone."""
        _, h, use = self._active(intervention)
        rows = np.arange(len(h))[:, None]
        eq = self._equation[rows, h]
        return SimpleNamespace(
            valid=use,
            parent=np.where(use, eq, -1),
            shift=np.where(use, eq // 2, -1),
            neighbor=np.where(use, eq % 2, -1),
            similarity=np.where(use, self._similarity[rows, h], 0.0),
            consensus=np.where(use, self._witness[rows, h], 0),
            evidence=np.where(use[:, :, None], self._evidence[rows, h], 0.0),
            score=np.where(use, self._combined[rows, h], 0.0),
        )


def receipt(pin):
    d = json.loads(checked(ROOT / "release.json", pin).read_bytes())
    require(
        d["adapter"] == digest(__file__)
        and d["inherited"] == digest(original.__file__)
        and d["base"] == geometry.binding()
        and d["menu"] == blind.MENU
        and d["fit_only"]
        and not d["promotion"]
        and not d["evaluation"],
        "changed guided release",
    )
    return d


def load(pin):
    return Bank(**vars(io.load(ROOT / "bank.npz", receipt(pin)["bank"])))


def local(pin, device):
    import torch

    from scripts.discovery import rival_mask_physical as physical

    doc = receipt(pin)

    def values(name):
        x = io.load(ROOT / f"{name}.npz", doc[name])
        return {k: torch.as_tensor(v, device=device) for k, v in vars(x).items()}

    source = io.load(ROOT / "render.npz", doc["render_payload"])
    ix = io.load(ROOT / "graphs.npz", doc["graphs"]).index
    g = {k: torch.as_tensor(v, device=device) for k, v in vars(physical.table(source, ix)).items()}
    g["index"] = g["index"].flatten()
    tail = geometry.graphs.GraphTable(**g)
    first = geometry.one.BridgeTable(**values("bridges")).check(tail)
    second = geometry.two.TwoTable(**values("pairs")).check(first)
    require(
        tail.index.numel() == N * 16 and len(tail.atom_off) == doc["drawings"] + 2, "different drawing axis"
    )
    return tail, first, second


def append(base, pin):
    from scripts.discovery.rotation_grade_issue import read_receipt

    native = read_receipt(geometry.graphs.ROOT / "fit" / "receipt.json", geometry.graphs.PINS["fit"])
    require(
        isinstance(base, geometry.segment.Inputs)
        and all(len(getattr(base.table, k)) == n for k, n in native["counts"].items()),
        "unextended FIT required",
    )
    return geometry._join(base, *local(pin, base.table.index.device))
