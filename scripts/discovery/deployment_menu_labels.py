"""Attach training-only targets and report inventory losses after menu publication."""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass

import numpy as np

from casmi import chem, usage
from scripts.discovery import (
    deployment_menu as menu,
)
from scripts.discovery import (
    deployment_menu_input as source,
)
from scripts.discovery import (
    deployment_menu_projection as projection,
)
from scripts.discovery import (
    observed_issue_rank as rank,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery import (
    rel_issue,
    rel_issue_release,
    rel_reader_grade,
)
from scripts.discovery.refit_model_data import require

ROOT = source.ROOT / "labels"
FIELDS = dict(target=np.int64, indexed=bool, fixed=bool, rotation=bool, reader=bool)


@dataclass(frozen=True, slots=True, eq=False)
class Labels:
    owners: np.ndarray
    target: np.ndarray
    indexed: np.ndarray
    fixed: np.ndarray
    rotation: np.ndarray
    reader: np.ndarray
    sha256: str
    menu: str

    @property
    def reached(self):
        return self.target < source.DEPTH


def reconcile(sid, group, truth, grid, skeleton, *, resolve=rank.witnesses):
    """Check the visible inventory and resolve any other same-skeleton prefix by exact identity."""
    n, width = sid.shape
    target = truth.sid.copy()
    for canonical, other in source.branch.ALIASES:
        target[target == other] = canonical
    present = target >= 0
    require(
        group.shape == target.shape == truth.skeleton.shape == truth.keys.shape == (n,)
        and target.dtype == np.int32
        and np.all(target >= -1)
        and np.all(target < len(skeleton))
        and np.all((group >= -1) & (group < len(grid.reps)))
        and np.all(truth.keys != b"")
        and np.all(group[present] >= 0)
        and np.array_equal(skeleton[target[present]], truth.skeleton[present]),
        "wrong key or skeleton correspondence",
    )
    starts = grid.off[group[present]]
    require(
        np.all((target[present] >= starts) & (target[present] < starts + grid.reps[group[present]])),
        "representative outside supplied composition",
    )
    matches = (sid == target[:, None]) & present[:, None]
    require(np.all(matches.sum(axis=1) <= 1), "duplicate offered answer")
    collisions = 0
    for i in range(0, n, 2048):
        block = sid[i : i + 2048]
        same = skeleton[np.maximum(block, 0)] == truth.skeleton[i : i + len(block), None]
        a, b = np.nonzero(same & (block >= 0) & ~matches[i : i + len(block)])
        if len(a):
            rows, ix = np.unique(block[a, b], return_inverse=True)
            require(np.all(resolve(rows)[ix] != truth.keys[i + a]), "unregistered alternative target")
            collisions += len(a)
    position = np.where(matches.any(axis=1), matches.argmax(axis=1), width).astype(np.int64)
    return position, present, collisions


def contacts(truth, fit):
    """Account for candidate-negative exposure through every registered physical alias."""
    first, rest = rel_reader_grade.rotation_rows(fit)
    ids, off = truth.alias_sid, truth.alias_offsets
    require(
        off.shape == (len(truth.owners) + 1,)
        and off[0] == 0
        and np.all(np.diff(off) >= 0)
        and off[-1] == len(ids)
        and (ids >= 0).all(),
        "wrong alias axis",
    )
    owners = np.repeat(np.arange(len(truth.owners)), np.diff(off))
    require(
        np.all(
            (truth.sid < 0)
            | np.bincount(owners[ids == truth.sid[owners]], minlength=len(truth.owners)).astype(bool)
        ),
        "alias ledger misses the answer",
    )

    def any_contact(table):
        flags = rel_reader_grade.contacts(ids, table) > 0
        return np.bincount(owners[flags], minlength=len(truth.owners)).astype(bool)

    fixed = any_contact(first)
    return dict(fixed=fixed, rotation=fixed | any_contact(rest), reader=any_contact(np.sort(fit.sid.ravel())))


def report(proposals, formula, truth, arrays):
    n = len(truth.sid)
    indexed, target = arrays["indexed"], arrays["target"]
    hit = target < source.DEPTH
    c, nitrogen, oxygen = (formula[:, chem.ELEMENTS.index(k)] for k in ("C", "N", "O"))
    organic = c > 0
    natural = organic & (truth.np_score > 0)
    no_n = nitrogen == 0
    aliases = np.diff(truth.alias_offsets)
    count = proposals.valid.sum(1)
    strata = dict(
        all=np.ones(n, bool),
        organic=organic,
        no_n=no_n,
        oxygen_rich=oxygen >= 4,
        no_n_oxygen_rich=no_n & (oxygen >= 4),
        positive_np=natural,
        positive_np_no_n=natural & no_n,
        unknown_np=np.isnan(truth.np_score),
        alternative_drawing=indexed & (truth.graph != truth.sid),
        no_negative_contact=~arrays["rotation"] & ~arrays["reader"],
    )
    outcomes = dict(
        owners=strata["all"],
        available=count > 0,
        rival=count > 1,
        indexed=indexed,
        absent_catalogue=aliases == 0,
        other_formula_only=(aliases > 0) & ~indexed,
        multiple_representatives=aliases > 1,
        alternative_drawing=strata["alternative_drawing"],
        retained=hit,
        pruned=indexed & ~hit,
        retained_with_rivals=hit & (count > 1),
        top=target == 0,
        below_ten=hit & (target >= 10),
        fixed=arrays["fixed"],
        rotation=arrays["rotation"],
        reader=arrays["reader"],
    )
    return {
        group: {name: int(np.count_nonzero(member & mask)) for name, mask in outcomes.items()}
        for group, member in strata.items()
    }


def binding(pin, truth, owners):
    require(isinstance(truth, str) and len(truth) == 64, "missing authority")
    return dict(
        **source.POLICY,
        schema="casmi.deployment.labels.v1",
        menu=pin,
        owners=data.sha(owners),
        truth=truth,
        fit=rel_issue_release.FIT,
        issuer=data.digest(__file__),
        modules={m.__name__: data.digest(m.__file__) for m in (menu, projection, rank, rel_reader_grade)},
    )


def publish(pin, expected, scope):
    doc = json.loads(rel_issue._read(menu.ROOT / "receipt.json", pin, 65536))
    x = projection.load(doc["binding"]["observations"], scores=False)
    proposals = menu.open_ordered(pin, x)
    measured = json.loads(rel_issue._read(projection.ROOT / "receipt.json", x.sha256, 65536))["binding"][
        "measured"
    ]
    # Import the privileged join only after reading the authenticated selected set.
    from scripts.discovery import deployment_inputs, deployment_targets

    truth = deployment_targets.load()
    require(
        truth.sha256 == expected
        and truth.measurements == measured
        and truth.menu == pin
        and np.array_equal(truth.owners, proposals.owners),
        "changed deployment assignments",
    )
    proof = binding(pin, truth.sha256, proposals.owners)
    source_receipt = json.loads(deployment_inputs.read(deployment_inputs.ROOT / "receipt.json", measured))
    formula = truth.formula
    grid = source.observed_search.catalogue()
    require(
        data.sha(formula) == source_receipt["files"]["formula"]
        and np.array_equal(source.lookup(formula, grid), x.group),
        "changed formula axis",
    )
    for name, digest in rank.KEY_TABLES.items():
        require(
            rank.catalogue.sha(rank.catalogue.ISO / f"{name}.npy") == digest, "changed candidate key table"
        )
    pos, indexed, collisions = reconcile(proposals.sid, x.group, truth, grid, rank.catalogue._read("skel"))
    fit = rel_issue.load_fit()
    existing = np.unique(fit.sid)
    incoming = np.unique(proposals.sid)
    at = np.searchsorted(existing, incoming).clip(max=len(existing) - 1)
    shared = int(np.count_nonzero((existing[at] == incoming) & (incoming >= 0)))
    footprint = dict(
        distinct=int((incoming >= 0).sum()), shared=shared, novel=int((incoming >= 0).sum()) - shared
    )
    print("Drawings", footprint, flush=True)
    arrays = dict(target=pos, indexed=indexed, **contacts(truth, fit))
    counts = report(proposals, formula, truth, arrays)
    require(binding(pin, truth.sha256, proposals.owners) == proof, "changed producer")
    print(
        "Labels",
        rank.publish(
            ROOT, proof, arrays, dict(counts=counts, collisions=collisions, drawings=footprint), scope
        ),
        counts,
        flush=True,
    )


def load(label_pin, menu_pin, *, proposals=None):
    if proposals is None:
        proposals, _ = menu.load(menu_pin)
    require(proposals.sha256 == menu_pin and proposals.role == source.ROLE, "wrong physical order")
    doc = json.loads(rel_issue._read(ROOT / "receipt.json", label_pin, 65536))
    require(
        doc["binding"] == binding(menu_pin, doc["binding"]["truth"], proposals.owners),
        "wrong menu label correspondence",
    )
    n = len(proposals.owners)
    blob = rel_issue._read(ROOT / "menu.npz", doc["sha256"], n * 12 + 65536)
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        require(set(f.files) == set(FIELDS), "unexpected training columns")
        arrays = {k: f[k] for k in FIELDS}
    for name, x in arrays.items():
        require(x.dtype == FIELDS[name] and x.shape == (n,), "wrong training axes")
        x.flags.writeable = False
    result = Labels(owners=proposals.owners, sha256=label_pin, menu=menu_pin, **arrays)
    i = np.flatnonzero(result.reached)
    require(
        (result.target >= 0).all()
        and (result.target <= source.DEPTH).all()
        and result.indexed[i].all()
        and np.all(proposals.sid[i, result.target[i]] >= 0)
        and np.all(~result.fixed | result.rotation),
        "impossible training targets",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--menu", required=True)
    parser.add_argument("--assignments", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        publish(args.menu, args.assignments, scope)
    print(usage.process(), scope.report(), flush=True)
