"""Verify closed transport custody. No observation-release or grading API."""

from __future__ import annotations

import json
from io import BytesIO

import numpy as np

from casmi import usage
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_seal as seal
from scripts.discovery.prospective_frame import require

PIN = "af974e0ca928507525ab5c2236cf1e16651207c56d64f41654ebc815a7cea56b"


def closed(root, pin):
    require(pin == PIN and root.resolve() == root.absolute() and root.is_dir(), "unrecognized design")
    paths = set(root.rglob("*"))
    require(
        paths == {root / "design.json", root / "private", root / "private" / "allocation.npz"}
        and not any(p.is_symlink() or p.is_file() and p.stat().st_nlink != 1 for p in paths)
        and (root / "private").stat().st_mode & 0o077 == 0,
        "unexpected custody artifact",
    )
    record = json.loads(custody.bound(root / "design.json", pin))
    require(
        record["schema"] == "casmi.transport.sealed.v1"
        and record["allow_promotion"] is False
        and record["allow_release"] is False
        and record["registered_comparisons"] == []
        and record["provenance"] == seal.sources(),
        "different protocol",
    )
    return record


def verify():
    record = closed(seal.OUT, PIN)
    secret = custody.bound(seal.ENTROPY, record["entropy_commitment"])
    require(
        seal.ENTROPY.stat().st_mode & 0o077 == 0 and seal.ENTROPY.stat().st_nlink == 1, "unprotected nonce"
    )
    data, physical = seal.preflight()
    expected = seal.allocation(data, secret)
    with np.load(
        BytesIO(custody.bound(seal.OUT / "private" / "allocation.npz", record["selection"])),
        allow_pickle=False,
    ) as store:
        require(
            set(store.files) == set(expected)
            and all(store[k].dtype == v.dtype and np.array_equal(store[k], v) for k, v in expected.items()),
            "changed assignment",
        )
    summary = seal.report(data, physical, expected)
    require(all(record[k] == v for k, v in summary.items()), "different summary")
    a = expected["cohort"]
    owner = physical["group"]
    study = np.flatnonzero(a[owner] == 0)
    repeat = np.flatnonzero(a[owner] == 1)
    require(
        not np.intersect1d(physical["raw"][study], physical["raw"][repeat]).size, "duplicate physical scan"
    )
    units, unit_arm = np.unique(data["unit"][a >= 0], return_index=True)
    active = np.flatnonzero(a >= 0)
    by_unit = a[active[unit_arm]]
    donors = physical["donor_unit"]
    denom = len(owner)
    allowed = ~physical["cross_donor_veto"]
    sides = np.r_[
        by_unit[np.searchsorted(units, data["unit"][owner])], by_unit[np.searchsorted(units, donors)]
    ]
    kept = np.r_[np.ones(denom, bool), allowed]
    seal.checks.check_identity(sides[kept], physical["roots"][kept], np.empty(0, np.int64))
    return dict(
        commitment=PIN,
        study_scans=len(study),
        repeat_scans=len(repeat),
        donor_veto=int((~allowed).sum()),
        cohorts_closed=True,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        print(verify())
    print(usage.process(), scope.report())
