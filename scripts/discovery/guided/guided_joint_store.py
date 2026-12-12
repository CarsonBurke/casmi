"""Immutable FIT-only K128+H8+guided8 positions on a 160-slot physical stride."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from casmi.eval.transfer import checked
from scripts.discovery import guided_fit_store as guided
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_guided_joint_20261212")
H = "1bcfbb2c4ac78d7f06f42e108ebffe65ddd1c2dab07e6cba24334c5c09fc046d"
G = "290c79681591da0b7216b650db72cbbef2cff6b7a55cf7404dcc8f44e3575524"
WIDTH = 144
STRIDE = 160
OUTSIDE = WIDTH
N = guided.N


@dataclass(frozen=True, slots=True, eq=False)
class View:
    position: np.ndarray
    valid: np.ndarray
    target: np.ndarray


@njit(cache=True, nogil=True)
def resolve(k, count, classes, tie, truth, original, write):
    """Compare only the live generated rows; the removed DB row never blocks an alias."""
    pos = np.full((len(k), WIDTH if write else 0), -1, np.int64)
    result = np.full(len(k), OUTSIDE, np.int64)
    source = np.empty(16, np.int32)
    for i in range(len(k)):
        removed = int(k[i]) - 1
        start = i * STRIDE
        if write:
            c = 0
            for j in range(count[i]):
                if j != removed:
                    pos[i, c] = start + j
                    c += 1
        hit = int(original[i])
        if hit < 128 and hit != removed:
            result[i] = hit - int(0 <= removed < hit)
        leader = int(removed == 0)
        second = 1 + int(0 <= removed <= 1)
        for j in range(8):
            source[j] = (leader if j < 4 else second) * 4 + j % 4
            source[8 + j] = 12 + leader * 8 + j
        for j in range(16):
            r = source[j]
            token = classes[i, r]
            if token == 0 or (token <= 128 and token != k[i]):
                continue
            accept = True
            for a in range(16):
                s = source[a]
                if token == classes[i, s] and tie[i, s] < tie[i, r]:
                    accept = False
                    break
            if accept:
                if write:
                    pos[i, 128 + j] = start + (128 + r if r < 12 else 144 + r - 12)
                if truth[i, r]:
                    if result[i] != OUTSIDE:
                        raise ValueError("multiple payable slot identities")
                    result[i] = 128 + j
    return pos, result


@dataclass(frozen=True, slots=True, eq=False)
class Bank:
    owners: np.ndarray
    family: np.ndarray
    folds: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    held: np.ndarray
    original: np.ndarray
    indexed: np.ndarray
    _count: np.ndarray
    _classes: np.ndarray
    _tie: np.ndarray
    _truth: np.ndarray

    def _run(self, intervention, write):
        k = np.asarray(intervention)
        n = len(self.owners)
        require(
            k.dtype.kind in "iu" and k.shape in ((), (n,)) and (k >= 0).all() and (k <= 15).all(),
            "invalid deletion",
        )
        return resolve(
            np.ascontiguousarray(np.broadcast_to(k, (n,)), dtype=np.int64),
            self._count,
            self._classes,
            self._tie,
            self._truth,
            self.original,
            write,
        )

    def view(self, intervention=0):
        """Use 0 for intact or 1..15 for the one-based DB rank to remove, scalar or [N]."""
        position, target = self._run(intervention, True)
        return View(position, position >= 0, target)

    def target(self, intervention=0):
        return self._run(intervention, False)[1]


def receipt(pin):
    d = json.loads(checked(ROOT / "release.json", pin).read_bytes())
    require(
        d["adapter"] == digest(__file__)
        and d["H"] == H
        and d["G"] == G
        and d["menu"] == guided.blind.MENU
        and d["fit_only"]
        and not d["promotion"]
        and d["stride"] == STRIDE
        and d["width"] == WIDTH,
        "wrong joint bank",
    )
    return d


def load(pin):
    d = receipt(pin)
    x = guided.io.load(ROOT / "bank.npz", d["bank"])
    bank = Bank(**vars(x))
    require(
        len(bank.owners) == N
        and bank._tie.shape == bank._classes.shape == bank._truth.shape == (N, 28)
        and (bank._count >= 16).all()
        and (bank._count <= 128).all(),
        "changed axes",
    )
    for value in vars(x).values():
        value.flags.writeable = False
    return bank
