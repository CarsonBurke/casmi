"""Bind every complete candidate set to one native acquisition exactly once."""

from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import chem, usage
from scripts.discovery import external_prior as base
from scripts.discovery import external_prior_issue as prior
from scripts.discovery import multiplex_inputs as view
from scripts.discovery import multiplex_masks as masks
from scripts.discovery import panel_capacity_cohort as family
from scripts.discovery import refit_model_data, refit_spectra_features, rel_ions_encode
from scripts.discovery.prospective_frame import require, sha


def census():
    folder = masks.ROOT
    checked = masks.source.file
    proof = json.loads(checked(folder / "receipt.json", view.APPROVAL).read_text())
    require(proof["scope"] == masks.policy(), "unknown admissible acquisition set")
    positions = pl.read_parquet(checked(folder / "positions.parquet", proof["rows"])).sort("event", "mol_id")
    for path in (base.LIB / "meta.parquet", base.LIB / "adducts.txt", base.panel_spectra.STRUCTURES):
        checked(path, base.PINS[path])
    require(positions["verified"].all(), "unresolved source label")
    return positions


def observations(positions):
    meta = (
        pl.scan_parquet(base.LIB / "meta.parquet")
        .with_row_index("scan")
        .filter(pl.col("scan").is_in(positions["scan"].implode()))
        .collect()
    )
    require(
        len(meta) == len(positions)
        and meta["high_res"].all()
        and np.array_equal(
            meta.sort("scan")["mol_id"].to_numpy(), positions.sort("scan")["mol_id"].to_numpy()
        ),
        "misaligned native spectrum",
    )
    events = np.unique(positions["event"].to_numpy())
    records = meta.filter(pl.col("scan").is_in(pl.Series(events).implode())).sort("scan")
    require(np.array_equal(records["scan"].to_numpy(), events), "missing event source")
    raw, span = prior.observations(records)
    selected = replace(
        raw,
        owner_offsets=np.arange(len(raw) + 1, dtype=np.int64),
        mol_id=np.arange(len(raw), dtype=np.uint32),
    )
    require(len(selected) == len(events), "duplicated recording")
    return selected, span


def bind(positions, ordered, bits, formula):
    recorded, ids = np.unique(positions["event"].to_numpy(), return_inverse=True)
    owners, labels = np.unique(positions["mol_id"].to_numpy(), return_inverse=True)
    event = np.empty(len(ordered), np.int64)
    ix = np.searchsorted(recorded, ordered)
    require(np.array_equal(recorded[ix], ordered) and len(np.unique(ix)) == len(ix), "missing acquired tuple")
    event[ix] = np.arange(len(event))
    idx = event[ids]
    perm = np.argsort(idx, kind="stable")
    off = np.r_[np.int64(0), np.bincount(idx).cumsum(dtype=np.int64)]
    assigned = labels[perm]
    components = np.unique(positions["group"].to_numpy()[perm], return_inverse=True)[1]
    require(
        view._functional(assigned, components) and view._functional(idx[perm], components),
        "split custody component",
    )
    owner_component = np.empty(len(owners), np.int64)
    owner_component[assigned] = components
    composition = refit_model_data.formula_ids(formula)
    # Equality of owner_component includes hard aliases and heavy skeleton.
    # Also connect exact formula and all .65 neighbours within this cohort.
    packed = np.ascontiguousarray(bits[:, :256]).view(np.uint64)
    closed, work = family.connected(owner_component, composition + 1, packed)
    require(view._functional(idx[perm], closed[assigned]), "misaligned component")
    anchors = off[:-1]
    group = np.unique(closed[assigned[anchors]], return_inverse=True)[1]
    return (assigned, off, components[anchors], group, view.balanced(group)), work


def publish(scope):
    root = view.ROOT
    require(not root.exists(), "transfer diagnostic already signed")
    definition = view.scope()
    positions = census()
    owners = np.unique(positions["mol_id"].to_numpy())
    bits, formula = prior.targets(owners)
    batch, span = observations(positions)
    labels, work = bind(positions, batch.scan, bits, formula)
    ions = rel_ions_encode.encode(batch)
    x = view.Inputs(*refit_spectra_features.encode(batch), ions.values, bits, formula, *labels).validate()
    first = formula[x.first]
    no_n = first[:, chem.ELEMENTS.index("N")] == 0
    stats = dict(
        folds=np.bincount(x.fold).tolist(),
        components=len(np.unique(x.units)),
        largest=int(np.bincount(x.units).max()),
        no_n=int(no_n.sum()),
        no_n_ge4o=int((no_n & (first[:, chem.ELEMENTS.index("O")] >= 4)).sum()),
        formulas=len(np.unique(first, axis=0)),
        counts=np.bincount(x.fold, weights=x.width).tolist(),
        grouped_labels=int((x.width > 1).sum()),
        peaks=len(batch.mz),
        captured=float(ions.values[:, :, 3].sum(1).mean()),
    )
    for i in range(view.FOLDS):
        x.sets(i)
    with TemporaryDirectory(dir=root.parent) as d:
        p = Path(d).relative_to(Path.cwd()) / "output"
        p.mkdir()
        path = p / "acquisitions.npz"
        np.savez(path, **{f.name: getattr(x, f.name) for f in fields(x)})
        require(view.scope() == definition, "changed source")
        doc = dict(
            scope=definition,
            stats=stats,
            closure=work,
            data=sha(path),
            size=path.stat().st_size,
            physical_batch=batch.digest(),
            coordinates=span,
            ordered=base.digest(batch.scan),
            owner_axis=base.digest(owners),
            process=usage.process(),
            cost=scope.report(),
            modules={
                m.__name__: sha(m.__file__) for m in (prior, rel_ions_encode, refit_spectra_features, family)
            },
        )
        (p / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        pin = sha(p / "receipt.json")
        view._open(p, pin)
        p.rename(root)
    print(pin, stats, usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(scope.report())
