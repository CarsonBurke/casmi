"""Custodian for the signed independent training-only observations."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.inverse import fingerprint
from scripts.discovery import (
    external_prior as base,
)
from scripts.discovery import (
    external_prior_copy as guard,
)
from scripts.discovery import (
    external_prior_family as family,
)
from scripts.discovery import (
    external_prior_inputs as reader,
)
from scripts.discovery import (
    panel_spectra,
    refit_model_data,
    refit_spectra_features,
    rel_ions_encode,
)
from scripts.discovery import (
    refit_structure_build as structures,
)
from scripts.discovery.prospective_frame import require, sha

CONTROL = Path("data/tmp/discovery_prospective_capacity_20261212/supplemental")


def checked(root, pin):
    path = root / "receipt.json"
    require(path.resolve() == path.absolute() and sha(path) == pin, "wrong custody receipt")
    doc = json.loads(path.read_text())
    path = root / "veto.npy"
    require(path.resolve() == path.absolute() and sha(path) == doc["veto"], "wrong custody veto")
    ban = np.load(path, allow_pickle=False)
    require(ban.shape == (base.SIZE - base.PREFIX,) and ban.dtype == bool, "invalid veto")
    return doc, ban


def approved():
    groups, fit, _ = guard.load_family()
    copy, absent = checked(guard.ROOT, reader.COPY)
    control, ban = checked(CONTROL, reader.CONTROL)
    require(
        copy["inputs"] == guard.manifest()
        and control["upstream"] == reader.COPY
        and not control["allow_promotion"]
        and not control["allow_evaluation"]
        and ban[(groups < 0) | absent | fit].all(),
        "changed supplemental control",
    )
    admitted = ~ban
    require(not np.isin(groups[ban], groups[admitted]).any(), "split independent family")
    clean = family.clean(base.roster())
    rows = clean.filter(pl.Series(admitted[clean["mol_id"].to_numpy() - base.PREFIX]))
    selected = rows.rename({"scan_id": "scan"}).sort("scan")
    owners = np.unique(selected["mol_id"].to_numpy())
    _, local = np.unique(groups[owners - base.PREFIX], return_inverse=True)
    require(
        len(selected) == reader.SCANS
        and len(owners) == reader.N
        and len(np.unique(local)) == reader.FAMILIES,
        "incomplete assignment",
    )
    return selected, owners, local.astype(np.int32)


def observations(selected):
    names = tuple((base.LIB / "adducts.txt").read_text().splitlines())
    require(
        selected["adduct_id"].min() >= 0
        and selected["adduct_id"].max() < len(names)
        and pl.Series(names).gather(selected["adduct_id"]).equals(selected["adduct"]),
        "invalid adduct",
    )
    pins = {**guard.physical.PHYSICAL, "ce": family.ancestry.PINS[base.LIB / "ce.npy"]}
    x = guard.physical._arrays(base.LIB, pins)
    require(len(x.mz) == len(x.intensity) and x.ce.shape == (base.N, 6), "invalid peak geometry")
    starts, proof = panel_spectra._coordinates(selected, x.peak_off, len(x.mz))
    frame = selected.with_columns(pl.Series("start", starts)).sort("mol_id", "scan")
    columns = {k: frame[k].to_numpy() for k in panel_spectra.COLUMNS}
    owner = columns["mol_id"]
    offsets = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1], True])
    lengths = frame["n_peaks"].to_numpy()
    peak_off = np.r_[np.int64(0), np.cumsum(lengths, dtype=np.int64)]
    pos = np.repeat(frame["start"].to_numpy() - peak_off[:-1], lengths)
    pos += np.arange(len(pos))
    return panel_spectra.TrainingBatch(
        **columns,
        owner_offsets=offsets,
        ce=x.ce[columns["scan"]],
        peak_off=peak_off,
        mz=x.mz[pos],
        intensity=x.intensity[pos],
        _vocab=names,
    ), proof


def targets(owners):
    table = (
        pl.scan_parquet(panel_spectra.STRUCTURES)
        .filter(pl.col("mol_id").is_in(pl.Series(owners).implode()))
        .select("mol_id", "smiles", "formula")
        .collect()
        .sort("mol_id")
    )
    require(
        np.array_equal(table["mol_id"].to_numpy(), owners) and table["smiles"].n_unique() == len(owners),
        "missing or repeated drawing",
    )
    names = table["smiles"]
    formula = structures._formula(table["formula"])
    bits = np.empty((len(table), 1152), np.uint8)
    structures._packed(names, chem.morgan_cache(), bits[:, :256], False)
    structures._packed(names, fingerprint.fp_cache(), bits[:, 256:], True)
    return bits, formula


def issue(scope):
    root = reader.ROOT
    require(not root.exists() and not root.is_symlink(), "supplement already issued")
    header = reader.schema()
    rows, owners, groups = approved()
    batch, spans = observations(rows)
    ions = rel_ions_encode.encode(batch)
    require(np.array_equal(ions.owners, owners), "different owners")
    ptr, idx, val = refit_spectra_features.encode(batch)
    bits, formula = targets(owners)
    composed = refit_model_data.formula_ids(formula)
    output = dict(
        owners=owners,
        scan=batch.scan,
        owner_offsets=batch.owner_offsets,
        indptr=ptr,
        indices=idx,
        values=val,
        bits=bits,
        formula=formula,
        groups=composed,
        ions=ions.values,
        family=groups,
    )
    layout = reader.layouts(reader.N, reader.SCANS, len(idx))
    ncol = chem.ELEMENTS.index("N")
    ocol = chem.ELEMENTS.index("O")
    stats = dict(
        formulas=len(np.unique(composed)),
        peer=int((np.bincount(composed)[composed] > 1).sum()),
        no_n=int((formula[:, ncol] == 0).sum()),
        no_n_ge4o=int(((formula[:, ncol] == 0) & (formula[:, ocol] >= 4)).sum()),
    )
    require(reader.schema() == header, "changed producer")
    with TemporaryDirectory(dir=root.parent) as d:
        p = Path(d).relative_to(Path.cwd()) / "out"
        p.mkdir()
        files = {}
        for name, v in output.items():
            dtype, shape = layout[name]
            require(v.dtype == np.dtype(dtype) and v.shape == shape, "unexpected " + name + " array")
            v.tofile(p / name)
            files[name] = sha(p / name)
        doc = dict(
            scope=header,
            files=files,
            stats=stats,
            nnz=len(idx),
            spans=spans,
            acquisitions=batch.digest(),
            code={
                m.__name__: sha(m.__file__)
                for m in (panel_spectra, rel_ions_encode, refit_spectra_features, structures)
            },
            process=usage.process(),
            cost=scope.report(),
        )
        (p / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        pin = sha(p / "receipt.json")
        reader._open(p, pin)
        p.rename(root)
    print(pin, stats, usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
    print(scope.report())
