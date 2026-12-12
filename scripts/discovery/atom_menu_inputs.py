"""Physical slots only. FIT supervision is separate, development answers live in atom_menu_grade."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.eval.transfer import checked
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import require, sha

MENU = "076c1962467efb9d15576b1e217f63fabde3974637fc2c976b2b00d8e7f135ba"
TARGET = "e1318749f12aba56675e38067a2a32d94372f51f361aca1f921d6102261511c8"
PRIOR = "be2f63c1046e335e3da2950f639764d0052966ac79ccc204379a0bda34e0278a"
AUDIT = "aec76cf3ea40c3e624a8c8827d85ee4f7cc1596515c35dcbee73e7bf250fefb6"
CATALOGUE = "2a656a7a19485fbac23e72c71177e235badf04a8ae493cd78f0b5e525a380a9f"
PACK = "ace69f8325d6d0025a529e6c731e2b63ce90f63701b2c559b65c821ff4227157"
ROOT = Path("data/tmp/discovery_atom_menu_20261212")
ROLES = ("history", "prospective", "w1")


@dataclass(frozen=True, slots=True, eq=False)
class Menu:
    """Zero-based catalogue rows, or local literal drawing rows on W1. Padding is −1."""

    role: str
    owners: np.ndarray
    sid: np.ndarray
    groups: np.ndarray
    valid: np.ndarray
    price: np.ndarray | None
    native: np.ndarray | None

    def __post_init__(self):
        require(
            self.role in ("fit", *ROLES)
            and self.sid.shape == self.groups.shape == self.valid.shape
            and self.owners.shape == (len(self.sid),)
            and np.array_equal(self.valid, self.sid >= 0)
            and np.array_equal(self.valid, self.groups >= 0)
            and (self.sid[~self.valid] == -1).all()
            and (self.groups[~self.valid] == -1).all(),
            "mixed menu axes",
        )
        for field in (self.price, self.native):
            if self.role == "w1":
                require(field is None, "no historical score as input")
            else:
                require(
                    field is not None
                    and field.dtype == np.float32
                    and field.shape == self.valid.shape
                    and np.isfinite(field).all()
                    and not field[~self.valid].any(),
                    "invalid prior",
                )

    def identity(self):
        return dict(role=self.role, owners=sha(self.owners), sid=sha(self.sid), groups=sha(self.groups))


@dataclass(frozen=True, slots=True, eq=False)
class Labels:
    target: np.ndarray
    family: np.ndarray
    folds: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    held: np.ndarray


def partition(labels, valid):
    """Same complete-family validation as peak_graph_fit.split, keeping all absent owners."""
    family = labels.family.astype(np.uint64)
    held = ((family * np.uint64(0x9E3779B97F4A7C15)) >> 60) == 0
    target = labels.target.astype(np.int64)
    require(((target >= 0) & (target <= valid.shape[1])).all(), "unrecognized label")
    target[target == valid.shape[1]] = -1
    live = target >= 0
    require(valid[live, target[live]].all(), "answer on padding")
    return Labels(target, labels.family, labels.folds, live & ~held, live & held, held)


def fit():
    from scripts.discovery import fit_routes_menu, fit_routes_target

    m = fit_routes_menu.load(MENU)
    y = fit_routes_target.load(TARGET)
    # 41148 verified the complete 39613 training chain. Check the actual bytes it authenticated.
    audit = ROOT.parent / "discovery_physical_list_calibration_20261212/training.json"
    ref = json.loads(checked(audit, AUDIT).read_bytes())
    prior = ROOT.parent / "discovery_fit_prior_honest_20261212/fit.json"
    contract = json.loads(checked(prior, PRIOR).read_bytes())["contract"]
    proposal = json.loads(checked(fit_routes_menu.ROOT / "receipt.json", MENU).read_bytes())["binding"][
        "proposal"
    ]
    require(
        y.menu == ref["binding"]["menu"] == MENU
        and ref["binding"]["target"] == TARGET
        and proposal["prior"] == ref["binding"]["prior"] == PRIOR
        and proposal["roles"] == ["fit"]
        and proposal["donor_only"]
        and proposal["search"] == ref["binding"]["structure"] == contract["oof"]
        and proposal["products"] == ref["binding"]["products"]
        and sha(y.folds) == contract["folds"]
        and sha(m.owners) == ref["owner"]
        and sha(m.sid) == ref["sid"]
        and sha(m.groups) == ref["groups"]
        and sha(m.offsets.joint) == ref["prior"],
        "wrong FIT exposure",
    )
    for i, route in enumerate(contract["roles"], 1):
        donor = (2, 1, 4, 3)[i - 1]
        require(
            route["receiver"] == i
            and route["donor"] == donor
            and set(route["teacher"]) == {0, i, donor}
            and sha(m.owners[y.folds == donor]) == route["owners"]
            and sha(y.family[y.folds == donor]) == route["family"],
            "receiver in donor fit",
        )
    labels = partition(y, m.valid)
    require(
        len(contract["roles"]) == 4
        and len(np.unique(y.family)) == sum(len(np.unique(y.family[y.folds == i])) for i in range(1, 5))
        and labels.train.sum() == 61952
        and labels.validation.sum() == 4008
        and m.valid.sum() == 9075427,
        "changed family or slot counts",
    )
    return Menu("fit", m.owners, m.sid, m.groups, m.valid, m.scores.astype(np.float32), m.native), labels


def products():
    """Load only the five inference fields from the 40823 authenticated 40569/70 restoration."""
    ref = json.loads(checked(archive.ROOT / "catalogue.json", CATALOGUE).read_bytes())
    require(ref["control"] == archive.CONTROL and not ref["promotion"], "changed product release")
    out = {}
    for role, n in zip(ROLES[:2], (845, 1438), strict=True):
        report = ref["reports"][role]
        path = checked(archive.ROOT / role / "catalogue.npz", report["payload"])
        with np.load(path, allow_pickle=False) as z:
            owners, sid = z["owners"], z["sid"]
            require(
                sid.shape == (n, 128)
                and sha(owners) == report["owners"]
                and (sid >= 0).sum() == report["slots"],
                "wrong product support",
            )
            out[role] = Menu(
                role, owners, sid, z["groups"], sid >= 0, z["base"].astype(np.float32), z["native"]
            )
    return out


def addresses(owner, n):
    """Stable literal order per query, including noncontiguous archive rows."""
    count = np.bincount(owner, minlength=n)
    require(len(count) == n and count.max() > 0, "incomplete W1 axis")
    column = np.empty(len(owner), np.int32)
    column[np.argsort(owner, kind="stable")] = np.arange(len(owner)) - np.repeat(
        count.cumsum() - count, count
    )
    return column, (n, int(count.max()))


def literal(columns):
    import polars as pl

    from scripts.discovery import retrieval_v13 as drawings

    owners, slots, names, index = drawings.axes()
    ref = json.loads(checked(drawings.PACK / "receipt.json", PACK).read_bytes())
    require(drawings.binding(owners, slots, names, index) == ref["binding"], "changed W1 axes")
    source = drawings.archive
    rows = (
        pl.scan_parquet(checked(source.ROOT / "v13_slates.parquet", source.SLATES))
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(slots["qid"].unique().implode()))
        .select("qid", "ik14", *columns)
        .collect()
    )
    require(rows.select("qid", "ik14").equals(slots.select("qid", "ik14")), "W1 address mismatch")
    owner = slots["owner"].to_numpy()
    column, shape = addresses(owner, len(owners))
    return owners, rows, index, (owner, column), shape


def w1():
    owners, rows, index, loc, shape = literal(("formula",))
    sid = np.full(shape, -1, np.int32)
    groups = np.full(shape, -1, np.int32)
    sid[loc] = index
    require(rows["formula"].null_count() == 0 and (rows["formula"] != "").all(), "missing W1 formula")
    groups[loc] = rows["formula"].rank("dense").to_numpy() - 1
    require((sid >= 0).sum() == 421417, "lost W1 slots")
    return Menu("w1", owners, sid, groups, sid >= 0, None, None)
