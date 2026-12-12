"""One complete production donor axis with direct-only, formula-local catalogue rotations."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import chem, usage
from scripts.discovery import (
    deployment_inverse_labels,
    deployment_menu_input,
    deployment_menu_projection,
    deployment_targets,
    fit_projection,
    observed_bank,
    observed_bank_release,
    rel_bank,
    rotation_plan,
    rotation_support,
)
from scripts.discovery import isomer_support_issue as first
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_deployment_inverse_20261212/bank")
LABELS = "015b6bfad620997460f2600c5a778eadcaa69859c64576c79b7fcdaec19b9812"
INPUTS = "537801742aa0c43e7aea4a4d9d1b735f70703cd53a203ad37dca4b76c9de8fc8"
N = 141_564
TYPES = dict(
    owners="<u4",
    groups="<i8",
    weight="<f4",
    off="<i8",
    logical="<i4",
    family="<i4",
    log_weight="<f4",
    maps="<i4",
)


def balance(formula):
    n, o = (formula[:, chem.ELEMENTS.index(k)] for k in ("N", "O"))
    cell = 2 * (n == 0).astype(np.int32) + (o >= 4)
    sizes = np.bincount(cell, minlength=4)
    w = 1 / np.sqrt(sizes[cell])
    return (w / w.mean()).astype(np.float32), sizes


def draws(formula, group, start, native, target, logical, aliases):
    """Target addresses are raw physical IDs, including -1 for every absent assignment."""
    require(
        len(formula) == len(start) == len(native) == len(logical)
        and np.array_equal(np.unique(group), np.arange(len(formula)))
        and len(target) == len(group)
        and np.all(native >= 0)
        and np.all(target >= -1),
        "invalid support",
    )
    local = target - start[group]
    hit = target >= 0
    require(
        np.all((local[hit] >= 0) & (local[hit] < native[group[hit]]))
        and len(np.unique(target[hit])) == int(hit.sum()),
        "foreign or repeated positive",
    )
    prefix = np.r_[np.int64(0), native.cumsum()]
    exclude = [prefix[group[hit]] + local[hit]]
    for primary, alias in aliases:
        mask = np.flatnonzero((start <= alias) & (start + native > alias))
        require(not np.any(target == alias) and len(mask) <= 1, "uncanonicalized alias")
        if len(mask):
            j = int(mask[0])
            require(start[j] <= primary < start[j] + native[j], "cross-formula alias")
            exclude.append(np.asarray([prefix[j] + alias - start[j]]))
    holes = np.sort(np.concatenate(exclude))
    require(np.all(np.diff(holes) > 0), "duplicate exclusions")
    lottery = SimpleNamespace(formula=formula, **first.sample(formula, start, native, holes))
    order, extra = rotation_plan.sample(lottery, holes)
    address, tail = rotation_support.address_maps(lottery, order)
    physical = np.r_[lottery.address, extra].astype(np.int32)
    del extra, order
    families = np.r_[np.repeat(np.arange(len(start), dtype=np.int32), np.diff(lottery.off)), tail]
    permutation = np.argsort(physical, kind="stable")
    physical = physical[permutation]
    family = families[permutation]
    del families, tail
    offsets = (logical - start).astype(np.int32)
    rows = physical + offsets[family]
    require(
        len(rows) < 2**31
        and np.all(np.diff(physical) > 0)
        and np.all(np.diff(rows) > 0)
        and np.all((rows >= 0) & (rows < observed_bank.ROWS))
        and not np.isin(target[hit], physical).any(),
        "conflicting negatives",
    )
    reverse = np.empty(len(rows) + 1, np.int32)
    reverse[permutation] = np.arange(len(rows), dtype=np.int32)
    reverse[-1] = len(rows)
    details = dict(
        direct=int(hit.sum()),
        alias_exclusions=int(len(holes) - hit.sum()),
        all_slots=int(native.sum()),
        empty_formula=int(np.count_nonzero(native[group] == 0)),
        no_negatives=int(np.count_nonzero(lottery.population[group] == 0)),
        draws=int(np.sum(np.diff(lottery.off)[group])) * rotation_plan.EPOCHS,
        physical=data.sha(physical),
    )
    return dict(
        groups=group,
        off=lottery.off,
        log_weight=lottery.log_weight,
        maps=reverse[address],
        logical=rows,
        family=family,
    ), details


def contract():
    return dict(
        **deployment_menu_input.POLICY,
        schema="casmi.deployment.inverse-draw.v1",
        allow_inference=False,
        policies=["uniform", "sqrt-inverse-cell-frequency"],
        fit=fit_projection.RECEIPT_SHA,
        catalogue=rel_bank.RECEIPT_SHA,
        answers=rel_bank.ANSWER_SHA,
        supplement=INPUTS,
        labels=LABELS,
        physical=observed_bank_release.SHA,
        epochs=rotation_plan.EPOCHS,
        k=first.K,
        code=data.digest(__file__),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                fit_projection,
                rel_bank,
                first,
                rotation_plan,
                rotation_support,
                deployment_inverse_labels,
                deployment_menu_input,
                deployment_menu_projection,
                deployment_targets,
                deployment_menu_input.branch,
                observed_bank,
                observed_bank.codec,
            )
        },
    )


def axis():
    bank, _ = rel_bank.open_bank()
    entries = rel_bank.answers(bank)
    fit = fit_projection.load()
    fit_width = int(np.diff(fit.spectra.indptr).max())
    require(
        np.array_equal(bank.owners, fit.spectra.owners)
        and np.array_equal(fit.groups, data.formula_ids(bank.formula[bank.group])),
        "changed direct training assignments",
    )
    del fit
    x = deployment_menu_projection.load(INPUTS)
    truth = deployment_targets.load()
    deployment_inverse_labels.load(LABELS, truth.owners)
    source = json.loads(fit_projection._read(deployment_menu_projection.ROOT / "receipt.json", INPUTS))
    owners = np.r_[bank.owners, truth.owners]
    require(
        source["binding"]["measured"] == truth.measurements
        and np.array_equal(truth.owners, x.owners)
        and len(owners) == N
        and np.all(owners[1:] > owners[:-1]),
        "misaligned deployment ownership",
    )
    formula = np.vstack((bank.formula[bank.group], truth.formula))
    unique, group = np.unique(formula, axis=0, return_inverse=True)
    group = group.ravel()
    grid = deployment_menu_input.observed_search.catalogue()
    gid = deployment_menu_input.lookup(unique, grid)
    start = np.where(gid < 0, 0, grid.off[gid])
    count = np.where(gid < 0, 0, grid.reps[gid]).astype(np.int64)
    raw = grid.reps.cumsum(dtype=np.int64)
    base = np.where(gid < 0, 0, raw[gid] - count)
    require(
        raw[-1] == observed_bank.ROWS
        and np.array_equal(gid[group[len(entries) :]], x.group)
        and np.array_equal(start[group[: len(entries)]], bank.rep_start[bank.group])
        and np.array_equal(count[group[: len(entries)]], np.diff(bank.off)[bank.group]),
        "physical mismatch",
    )
    target = np.r_[
        np.where(entries < 0, -1, entries + (bank.rep_start - bank.off[:-1])[bank.group]), truth.sid
    ]
    for canonical, alias in deployment_menu_input.branch.ALIASES:
        target[target == alias] = canonical
    width = [fit_width, int(np.diff(x.indptr).max())]
    del x
    weights, counts = balance(formula)
    arrays, stats = draws(unique, group, start, count, target, base, deployment_menu_input.branch.ALIASES)
    arrays.update(owners=owners, weight=weights)
    index = observed_bank.index(observed_bank.ROOT, observed_bank_release.SHA)
    touched = np.unique(arrays["logical"] // observed_bank.TILE)
    stats.update(
        cells=counts.tolist(),
        weights=list(map(float, (1 / np.sqrt(counts)) / (np.sqrt(counts).sum() / len(owners)))),
        first=data.sha(formula),
        witnesses=data.sha(target),
        widths=width,
        source_tiles=len(touched),
        read=int(np.diff(index.off)[touched].sum()),
    )
    return arrays, stats


def publish(scope):
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    proof = contract()
    arrays, stats = axis()
    require(proof == contract() and arrays.keys() == TYPES.keys(), "producer changed")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "bank"
        stage.mkdir()
        files = {}
        for k, a in arrays.items():
            require(a.dtype == TYPES[k], "wrong dtype")
            path = stage / k
            a.tofile(path)
            path.chmod(0o400)
            files[k] = data.sha(a)
            require(files[k] == data.digest(path), "bad schedule write")
        receipt = dict(
            binding=proof,
            files=files,
            formulas=len(arrays["log_weight"]),
            slots=len(arrays["logical"]),
            steps=int(arrays["off"][-1]),
            stats=stats,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print(data.digest(ROOT / "receipt.json"), receipt, flush=True)


def receipt(pin):
    doc = json.loads(fit_projection._read(ROOT / "receipt.json", pin))
    require(
        doc["binding"] == contract()
        and doc["files"].keys() == TYPES.keys()
        and {f.name for f in ROOT.iterdir()} == {"receipt.json", *TYPES},
        "changed donor release",
    )
    return doc


def load(pin):
    doc = receipt(pin)
    n, f = doc["slots"], doc["formulas"]
    sizes = dict(
        owners=N,
        groups=N,
        weight=N,
        off=f + 1,
        family=n,
        logical=n,
        maps=(rotation_plan.EPOCHS, doc["steps"] + 1),
        log_weight=f,
    )
    arrays = {}
    for key, dtype in TYPES.items():
        size = int(np.prod(sizes[key])) * np.dtype(dtype).itemsize
        raw = fit_projection._read(ROOT / key, doc["files"][key], size)
        arrays[key] = np.frombuffer(raw, dtype).reshape(sizes[key])
    return SimpleNamespace(**arrays)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
