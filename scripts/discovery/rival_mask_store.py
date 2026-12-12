"""FIT-only blind interventions. Keep gather addresses and labels out of learned inputs."""

import json
from dataclasses import dataclass

import numpy as np

from casmi.eval.transfer import checked
from scripts.discovery import atom_sibling_store as geometry
from scripts.discovery import rival_mask as blind
from scripts.discovery.refit_model_data import digest, require

ROOT = blind.ROOT
N = 70902
STRIDE = 144
WIDTH = 23
OUTSIDE = WIDTH
K = 4


@dataclass(frozen=True, slots=True, eq=False)
class View:
    position: np.ndarray
    valid: np.ndarray
    native: np.ndarray
    groups: np.ndarray
    parent: np.ndarray
    listed: np.ndarray
    db_score: np.ndarray


def addresses(intervention, n):
    k = np.asarray(intervention)
    require(
        k.dtype.kind in "iu" and k.shape in ((), (n,)) and (k >= 0).all() and (k <= 15).all(),
        "invalid deletion",
    )
    db = blind.plan(15)[np.broadcast_to(k, (n,))]
    h = (db[:, :2, None] * K + np.arange(K, dtype=np.int8)).reshape(n, 8)
    return db, h


def resolve(classes, native, db, h):
    """Prefer active DB, then highest native H, tie by compact visible parent and site."""
    i = np.arange(len(classes))[:, None]
    group = classes[i, h + 16]
    available = group != 0
    for j in range(15):
        available &= group != classes[i, db[:, j : j + 1]]
    cost = native[i, h + 16]
    for j in range(8):
        same = group == group[:, j : j + 1]
        better = (cost[:, j : j + 1] > cost) | ((cost[:, j : j + 1] == cost) & (j < np.arange(8)))
        available &= ~(same & better)
    return available


@dataclass(frozen=True, slots=True, eq=False)
class Bank:
    owners: np.ndarray
    _classes: np.ndarray
    _native: np.ndarray
    _groups: np.ndarray
    _price: np.ndarray
    _truth: np.ndarray
    original: np.ndarray
    family: np.ndarray
    folds: np.ndarray
    indexed: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    held: np.ndarray

    def _active(self, intervention):
        db, h = addresses(intervention, len(self.owners))
        use = resolve(self._classes, self._native, db, h)
        return db, h, use

    def view(self, intervention=0):
        db, h, use = self._active(intervention)
        i = np.arange(len(db))[:, None]
        local = np.column_stack((db, h + 16))
        listed = np.broadcast_to(np.arange(WIDTH) < 15, local.shape).copy()
        valid = listed.copy()
        valid[:, 15:] = use
        native = np.where(valid, self._native[i, local], 0.0)
        groups = np.where(valid, self._groups[i, local], -1)
        parent = np.full(valid.shape, -1, np.int8)
        parent[:, 15:] = np.where(use, np.arange(8) // K, -1)
        price = np.zeros(valid.shape, np.float64)
        price[:, :15] = self._price[i, db]
        position = np.where(valid, i * STRIDE + np.column_stack((db, h.astype(np.int64) + 128)), 0)
        return View(position, valid, native, groups, parent, listed, price)

    def target(self, intervention=0):
        db, h, use = self._active(intervention)
        i = np.arange(len(db))[:, None]
        match = np.column_stack((self._truth[i, db], self._truth[i, h + 16] & use))
        require((match.sum(1) <= 1).all(), "multiple payable answers")
        return np.where(match.any(1), match.argmax(1), OUTSIDE)


def receipt(pin):
    doc = json.loads(checked(ROOT / "release.json", pin).read_bytes())
    require(
        doc["adapter"] == digest(__file__)
        and doc["menu"] == blind.MENU
        and doc["base"] == geometry.binding()
        and doc["fit_only"]
        and not doc["promotion"]
        and not doc["evaluation"],
        "changed rival release",
    )
    return doc


def load(pin):
    x = blind.io.load(ROOT / "bank.npz", receipt(pin)["bank"])
    return Bank(**vars(x))


def local(pin, device):
    import torch

    doc = receipt(pin)

    def values(name):
        x = blind.io.load(ROOT / f"{name}.npz", doc[name])
        return {k: torch.as_tensor(v, device=device) for k, v in vars(x).items()}

    from scripts.discovery import rival_mask_physical as physical

    source = physical.render.read(doc["render"], "render")
    ix = blind.io.load(ROOT / "graphs.npz", doc["graphs"]).index
    g = {k: torch.as_tensor(v, device=device) for k, v in vars(physical.table(source, ix)).items()}
    g["index"] = g["index"].flatten()
    tail = geometry.graphs.GraphTable(**g)
    first = geometry.one.BridgeTable(**values("bridges")).check(tail)
    second = geometry.two.TwoTable(**values("pairs")).check(first)
    require(tail.index.numel() == N * 16 and len(tail.atom_off) == doc["drawings"] + 2, "changed extent")
    return tail, first, second


def append(base, pin):
    """Return segment.Inputs with physical [70902,144] slots. 140:144 are reserved."""
    from scripts.discovery.rotation_grade_issue import read_receipt

    native = read_receipt(geometry.graphs.ROOT / "fit" / "receipt.json", geometry.graphs.PINS["fit"])
    require(
        isinstance(base, geometry.segment.Inputs)
        and all(len(getattr(base.table, k)) == n for k, n in native["counts"].items()),
        "expected unextended FIT",
    )
    return geometry._join(base, *local(pin, base.table.index.device))
