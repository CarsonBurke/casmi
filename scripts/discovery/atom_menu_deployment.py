"""Post-menu supplemental training only, with forced positives kept out of the original 128."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi import chem
from scripts.discovery import deployment_inputs as custody
from scripts.discovery import deployment_menu as orders
from scripts.discovery import deployment_menu_labels as witnesses
from scripts.discovery import deployment_menu_projection as projection
from scripts.discovery import deployment_targets as targets
from scripts.discovery.refit_model_data import require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_atom_deployment_20261212")
MEASURED = "be6359094405c27af3418b9dc54881430590cbd4d17a34b97422ad6c486497a3"
SIGN = "3898c4e9ddc0e241fdeca49c138c2194c6cfcabca330391c217b43c6be8f51d9"
INPUTS = "537801742aa0c43e7aea4a4d9d1b735f70703cd53a203ad37dca4b76c9de8fc8"
ORDER = "aa8197f345cb8ff3d6c4d142c5d3a51ba0090b3d161f625d1cf1996498b231fe"
TARGETS = "b143c1223e6e217a28cec086bf37caf85cc748e160a88e736b658747cae40be1"
LABELS = "7522721a812608a513394f6606baf2b119f746a66817619d2ce428ef3c451ed8"
POLICY = dict(**custody.ROLE, post_menu=True, allow_inference=False)
N = 70662


@dataclass(frozen=True, slots=True, eq=False)
class Menu:
    owners: np.ndarray
    sid: np.ndarray
    groups: np.ndarray
    valid: np.ndarray
    price: np.ndarray
    role = custody.ROLE["role"]

    @property
    def native(self):
        return self.price

    def identity(self):
        return dict(
            role=self.role,
            owners=sha(self.owners),
            sid=sha(self.sid),
            groups=sha(self.groups),
            price=sha(self.price),
        )


@dataclass(frozen=True, slots=True, eq=False)
class Labels:
    target: np.ndarray
    family: np.ndarray
    indexed: np.ndarray
    forced: np.ndarray
    has_rival: np.ndarray
    n_free: np.ndarray


def append(original, labels, truth):
    """Use a catalogue drawing wherever witnessed. Absent key uses its literal drawn cache row."""
    n, k = original.sid.shape
    forced = labels.target == k
    source = np.where(labels.indexed, truth.sid, truth.graph)
    require(
        np.array_equal(original.owners, truth.owners)
        and np.array_equal(original.owners, labels.owners)
        and np.array_equal(np.diff(truth.alias_offsets), labels.indexed)
        and np.array_equal(truth.alias_sid, truth.sid[labels.indexed])
        and np.array_equal(labels.indexed, truth.sid >= 0)
        and np.all((source >= 0) & (source < 2**31))
        and np.all((labels.target >= 0) & (labels.target <= k)),
        "inconsistent drawing, aliases or role",
    )
    sid = np.column_stack((original.sid, np.where(forced, source, -1).astype(np.int32)))
    valid = sid >= 0
    require(
        np.array_equal(sid[np.arange(n), labels.target], source)
        and ((sid == source[:, None]).sum(1) == 1).all(),
        "wrong or repeated training positive",
    )
    price = np.column_stack((original.scores, np.zeros(n, np.float32)))
    _, group = np.unique(truth.formula, axis=0, return_inverse=True)
    groups = np.where(valid, group.astype(np.int32)[:, None], -1)
    menu = Menu(original.owners, sid, groups, valid, price)
    y = Labels(
        labels.target,
        truth.component,
        labels.indexed,
        forced,
        valid.sum(1) > 1,
        truth.formula[:, chem.ELEMENT_INDEX["N"]] == 0,
    )
    return menu, y


def sources():
    """Authenticate ordering before opening 39783. Skip the unused 435 MB ion table."""
    release = read_receipt(custody.ROOT / "receipt.json", MEASURED)
    axis = read_receipt(projection.ROOT / "receipt.json", INPUTS)
    require(
        release["policy"] == custody.ROLE
        and release["polarity"] == SIGN
        and release["geometry"] == [N, 383119, 65575616]
        and axis["binding"] == projection.binding(MEASURED)
        and axis["owners"] == N,
        "unrecognized measurement release",
    )
    owners = np.arange(N, dtype=np.uint32) + custody.OFFSET
    require(sha(owners) == axis["files"]["owners"], "wrong B4 order")
    original = orders.open_ordered(ORDER, SimpleNamespace(owners=owners, sha256=INPUTS))
    labels = witnesses.load(LABELS, ORDER, proposals=original)
    truth = targets.load()
    require(
        truth.menu == labels.menu == ORDER
        and truth.sha256 == TARGETS
        and truth.measurements == MEASURED
        and read_receipt(witnesses.ROOT / "receipt.json", LABELS)["binding"]["truth"] == TARGETS
        and sha(truth.formula) == release["files"]["formula"]
        and sha(truth.owner_offsets) == release["files"]["owner_offsets"],
        "unbound supplement targets",
    )
    return original, labels, truth


def load():
    """The 129th column is never a measured offer. Its price is a zero sentinel."""
    menu, y = append(*sources())
    require(
        menu.sid.shape == (N, 129)
        and menu.valid[:, :128].sum() == 8520990
        and y.forced.sum() == 7394
        and (y.forced & y.indexed).sum() == 3551
        and y.has_rival.sum() == 70490
        and y.n_free.sum() == 3112
        and np.unique(y.family).size == 68491,
        "unexpected B4 assignment census",
    )
    return menu, y


def graphs(menu, device="cuda", *, fit):
    """Combined 141,564 × 129 graph addresses, FIT first with a zero padding column."""
    from scripts.discovery.atom_deployment_release import PIN

    from scripts.discovery import atom_deployment_graphs as extra

    return extra.load(menu, fit, device, PIN)
