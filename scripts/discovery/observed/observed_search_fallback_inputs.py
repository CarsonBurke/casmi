"""Compact reader inputs for previously unusable measurements. No labels."""

from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import usage
from casmi.inverse import observed_search as search
from scripts.discovery import (
    observed_bank,
    observed_bank_release,
    observed_sites,
)
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_chemistry as arms
from scripts.discovery import observed_search_fallback as fallback
from scripts.discovery import observed_search_inventory as inventory
from scripts.discovery import observed_search_release as release
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_composition_fallback_20261212")
ROLE = "prospective"
TREATMENTS = ("intact", "partition")


def slice_routes(routes, indices):
    n = len(routes.unknown)
    require(
        len(indices) > 0 and (np.diff(indices) > 0).all() and indices[0] >= 0 and indices[-1] < n,
        "bad owner selection",
    )
    remap = np.full(n, -1, np.int32)
    remap[indices] = np.arange(len(indices))
    owner = remap[routes.owner]
    eligible = owner >= 0
    new = {}
    for f in fields(routes):
        if f.name == "owner":
            new[f.name] = owner[eligible]
        elif f.name == "unknown":
            new[f.name] = routes.unknown[indices]
        else:
            new[f.name] = getattr(routes, f.name)[eligible]
    sub = search.Routes(**new)
    sub.check(len(indices))
    return sub, eligible


def compact():
    expanded = arms.load(ROLE, "all", inventory.PIN)
    raw, old = arms.raw_query(ROLE)
    selected = np.flatnonzero(old.observed == 0)
    require(
        np.array_equal(old.ids, expanded.ids)
        and (expanded.counts[selected] == old.unsupported[selected]).all()
        and not np.isin(old.routes.owner, selected).any(),
        "changed unsupported eligibility",
    )
    ids = old.ids[selected]
    rows, mask = slice_routes(expanded.routes, selected)
    inc = release.adjustments(ROLE, expanded.routes, scope="all")["products"][mask]
    names = arms.vocabularies(raw)
    batch = arms.acquisitions(raw.filter(pl.col("molecule_id").is_in(ids.tolist())), ids, names["all"])
    observed = expanded.counts[selected]
    require(np.array_equal(np.diff(batch.owner_offsets), observed), "incomplete measurement group")
    intact, partition, ions = fallback.projections(batch, names["monomer"])
    panel = obs.Projection(
        ids, observed, np.zeros_like(observed), partition, obs.arrays_as_ions(ions), rows, old.banned
    )
    panel.validate()
    replace(panel, sparse=intact).validate()
    counts = {batch._vocab[k]: int((batch.adduct_id == k).sum()) for k in np.unique(batch.adduct_id)}
    return (
        panel,
        intact,
        inc,
        selected,
        dict(
            owners=len(old.ids),
            roster=data.sha(old.ids),
            scans=int(observed.sum()),
            peaks=len(batch.mz),
            fallbacks=len(selected),
            counts=counts,
            incidence=len(rows.owner),
            visible=int(rows.visible.sum()),
            usable=int(np.count_nonzero(~rows.unknown)),
        ),
    )


def bank(panel):
    return observed_bank.from_search(panel, obs.catalogue(), pin=observed_bank_release.SHA, sequential=False)


def proof():
    return dict(
        schema="casmi.discovery.charge-partition.inputs.v1",
        scope=ROLE,
        source=arms.PINS[ROLE],
        inventory=inventory.PIN,
        products=release.PIN,
        fingerprint=observed_bank_release.SHA,
        grid=obs.PINS,
        treatments=list(TREATMENTS),
        modules={
            m.__name__: data.digest(m.__file__)
            for m in (fallback, fallback.fe, fallback.rel, fallback.chem, obs, arms, observed_bank, release)
        },
        issuer=data.digest(__file__),
        allow_promotion=False,
    )


def path(target, pin):
    directory = ROOT / target
    doc = directory / "receipt.json"
    require(
        not directory.is_symlink() and not doc.is_symlink() and data.digest(doc) == pin,
        "invalid release receipt",
    )
    d = json.loads(doc.read_bytes())
    x = directory / "arrays.npz"
    require(not x.is_symlink() and data.digest(x) == d["sha256"], "changed observations")
    return d, x


def write(target, arrays, document, scope):
    directory = ROOT / target
    require(not directory.exists() and not directory.is_symlink(), "duplicate release")
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / target
        stage.mkdir()
        out = stage / "arrays.npz"
        np.savez(out, **arrays)
        doc = dict(
            **document,
            sha256=data.digest(out),
            bytes=out.stat().st_size,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(directory)
    print(
        target, data.digest(directory / "receipt.json"), doc["bytes"], doc["usage"], doc["scope"], flush=True
    )


def load(pin):
    d, x = path("inputs", pin)
    require(d["proof"] == proof(), "different input configuration")
    with np.load(x, allow_pickle=False) as f:
        panel = obs.Projection(
            f["ids"],
            f["observed"],
            f["unsupported"],
            (f["indptr"], f["indices"], f["values"]),
            obs.arrays_as_ions(f["ions"]),
            search.Routes(**{k: f[k] for k in arms.FIELDS}),
            f["banned"],
        ).validate()
        intact = (f["rawptr"], f["rawidx"], f["rawval"])
        replace(panel, sparse=intact).validate()
        selected, inc = f["selected"], f["products"]
    table = bank(panel)
    require(
        d["bank"] == table.sha256
        and selected.shape == panel.ids.shape
        and inc.shape == panel.routes.owner.shape
        and np.isfinite(inc).all(),
        "changed physical layout",
    )
    return table, intact, inc, selected


def main(scope):
    binding = proof()
    panel, intact, inc, selected, report = compact()
    table = bank(panel)
    idx = np.unique(table.bits.row // observed_bank.TILE)
    touched = int(np.diff(table.bits.index.off)[idx].sum())
    report.update(
        distinct=len(table.sid),
        packed_blocks=len(idx),
        packed_bytes=touched,
        graph_blocks=len(np.unique(table.sid // observed_sites.TILE)),
        matrix_bytes=table.bits.shape[0] * table.bits.shape[1],
        tokens=list(map(int, (len(intact[1]), len(panel.sparse[1])))),
    )
    print(report, flush=True)
    arrays = dict(
        **panel.arrays(),
        rawptr=intact[0],
        rawidx=intact[1],
        rawval=intact[2],
        selected=selected,
        products=inc,
    )
    require(binding == proof(), "producer changed")
    write("inputs", arrays, dict(proof=binding, report=report, bank=table.sha256), scope)


if __name__ == "__main__":
    with usage.Scope() as job:
        main(job)
