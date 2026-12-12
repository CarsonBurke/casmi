"""Publish the signed TRAIN-only structure targets from two existing CSR caches."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import cache, chem, usage
from casmi.inverse import fingerprint
from scripts.discovery import panel_allowlist as allowed
from scripts.discovery import panel_nested, panel_spectra
from scripts.discovery import refit_structure as release
from scripts.discovery.refit_structure import _check, _sha


def _literals():
    owners = np.unique(allowed.Allowlist().pairs[:, 1])
    _check(
        panel_spectra.observed_sources()["structures_sha256"] == allowed.STRUCTURES_SHA,
        "wrong TRAIN structures",
    )
    table = (
        pl.scan_parquet(panel_spectra.STRUCTURES)
        .filter(pl.col("mol_id").is_in(pl.Series(owners).implode()))
        .select("mol_id", "smiles", "formula")
        .collect()
        .sort("mol_id")
    )
    _check(
        np.array_equal(owners, table["mol_id"].to_numpy())
        and not any(table.null_count().row(0))
        and table["smiles"].n_unique() == len(owners),
        "not one literal per TRAIN owner",
    )
    names = table["smiles"]
    strings = names.to_numpy().astype("S")
    _check(strings.dtype == np.dtype("S157"), "TRAIN literal width changed")
    return owners, names, _sha(strings), _formula(table["formula"])


def _formula(formulas):
    labels, ix = np.unique(formulas.to_numpy(), return_inverse=True)
    vectors = np.empty((len(labels), len(chem.ELEMENTS)), dtype="<i2")
    for i, text in enumerate(labels):
        counts = chem.parse_formula(text)
        _check(
            counts
            and set(counts) <= set(chem.ELEMENTS)
            and not ("+" in text or "-" in text)
            and min(counts.values()) > 0
            and max(counts.values()) <= 32767,
            "invalid neutral formula",
        )
        vectors[i] = chem.formula_vector(counts)
    return vectors[ix.ravel()]


def _packed(names, source, target, counts):
    """Read sparse rows in store order. Check sorted unique and complete support."""
    found = names.to_frame("smiles").join(
        source.found(names), on="smiles", how="left", validate="1:1", maintain_order="left"
    )
    _check(len(found) == len(names) and found["row"].null_count() == 0, "incomplete fingerprint store")
    rows = found["row"].to_numpy().astype(np.int64)
    idx, val, off = source.arrays()
    _check(
        (val is not None) == counts
        and (rows >= 0).all()
        and (rows + 1 < len(off)).all()
        and idx.dtype == np.uint16
        and (not counts or len(val) == len(idx)),
        "invalid fingerprint CSR",
    )
    order = np.argsort(rows)
    width = target.shape[1] * 8
    total = 0
    for v in (idx, val, off):
        if v is not None:
            cache.random_access(v)
    try:
        for start in range(0, len(rows), 1024):
            take = order[start : start + 1024]
            q = rows[take]
            lo, hi = off[q], off[q + 1]
            n = (hi - lo).astype(np.int64)
            _check(
                (lo >= 0).all() and (hi <= len(idx)).all() and (n > 0).all() and (n <= width).all(),
                "empty or invalid CSR row",
            )
            slot = np.repeat(np.arange(len(q)), n)
            pos = np.arange(len(slot)) + (lo - (np.cumsum(n) - n))[slot]
            features = idx[pos]
            _check(
                (features < width).all()
                and ((features[1:] > features[:-1]) | (slot[1:] != slot[:-1])).all()
                and (not counts or (val[pos] > 0).all()),
                "invalid sparse fingerprint",
            )
            on = np.zeros((len(q), width), bool)
            on[slot, features] = True
            packed = np.packbits(on, axis=1, bitorder="big")
            if counts:
                _check(packed[:, :512].any(1).all(), "missing radius-three target")
            else:
                _check(
                    np.array_equal(chem.pack_morgan(idx, off, q).view(np.uint8), packed),
                    "Morgan packing differs",
                )
            target[take] = packed
            total += len(features)
            cache.release_random()
    finally:
        cache.release_random()
    return total


def _collisions(formula, bits):
    """Refine only the surviving equality classes. No pair matrix."""
    groups = [range(len(bits))]
    result = {}
    started = 0
    for name, values in zip(
        ("formula", *release.CHANNELS),
        (formula, bits[:, :256], bits[:, 256:768], bits[:, 768:1024], bits[:, 1024:]),
        strict=True,
    ):
        remaining = []
        for group in groups:
            exact = defaultdict(list)
            for i in group:
                exact[values[i].tobytes()].append(i)
            remaining.extend(rows for rows in exact.values() if len(rows) > 1)
        groups = remaining
        result[name] = dict(
            groups=len(groups),
            owners=sum(map(len, groups)),
            pairs=sum(len(g) * (len(g) - 1) // 2 for g in groups),
        )
        if not started:
            result[name]["distinct"] = len(bits) - result[name]["owners"] + len(groups)
            started = 1
    return result


def _routes():
    plan = panel_nested.Plan()
    _check(plan.sha256 == release.PLAN, "changed 37883 nested plan")
    result = []
    for teacher in plan.teachers:
        rows = plan.fit_rows(teacher)
        result.append(dict(teacher=list(teacher), pairs=_sha(rows), owners=_sha(np.unique(rows[:, 1]))))
    return result


def _save(root, owners, smiles_sha, formula, bits, routes, stats):
    files = {}
    for name, array in zip(release.FILES, (bits, formula), strict=True):
        array.tofile(root / name)
        files[name] = _sha(array)
    meta = dict(
        contract=release._contract(),
        producer=_sha(Path(__file__).read_bytes()),
        files=files,
        owner_sha256=_sha(owners),
        smiles_sha256=smiles_sha,
        routes=routes,
        stats=stats,
    )
    raw = (json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    (root / "receipt.json").write_bytes(raw)
    return _sha(raw)


def publish():
    root = release.ROOT
    _check(not root.exists() and not root.is_symlink(), "already published")
    _check(
        (
            chem.MORGAN_RADIUS,
            chem.MORGAN_BITS,
            fingerprint.FP_MORGAN_RADIUS,
            fingerprint.FP_MORGAN,
            fingerprint.FP_PAIR,
            fingerprint.FP_TORSION,
        )
        == (2, 2048, 3, 4096, 2048, 1024),
        "fingerprint law changed",
    )
    routes = _routes()
    owners, names, smiles_sha, formula = _literals()
    bits = np.empty((len(owners), release.WIDTH), np.uint8)
    r2 = _packed(names, chem.morgan_cache(), bits[:, :256], False)
    wide = _packed(names, fingerprint.fp_cache(), bits[:, 256:], True)
    _check(r2 == 4166657 and wide == 21368590, "coverage changed")
    stats = dict(r2=r2, wide=wide, ties=_collisions(formula, bits))
    with TemporaryDirectory(dir=root.parent, prefix=".refit-structure-") as tmp:
        path = Path(tmp).relative_to(Path.cwd())
        sha = _save(path, owners, smiles_sha, formula, bits, routes, stats)
        view, _ = release._open(path, sha)
        _check(
            np.array_equal(view.owners, owners)
            and np.array_equal(view.formula, formula)
            and np.array_equal(view.bits, bits),
            "issued TRAIN targets differ",
        )
        path.rename(root)
    return dict(sha=sha, stats=stats)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = publish()
    print(json.dumps(result), usage.process(), scope.report())
