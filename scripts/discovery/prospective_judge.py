"""Answer-side authentication after raw search has issued a full, fixed owner axis.

This module is for a custodian grading development predictions. It must not
be imported by the predictor. The opaque owner order is part of the draw.
"""

from __future__ import annotations

import json
from io import BytesIO

import numpy as np
import polars as pl

from scripts.discovery import prospective
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_export as issuer
from scripts.discovery.prospective_frame import require, sha

PIN = "8e63cdd28de8edad1666bf800fb717a62c3a34cceef095080dbf177b5e6176c2"
PROOF = "6f6026a65a02574a1d48b906ae0e4ce6dd39596ab36974ac5dbb4e399271977b"
LABELS = ["mol_id", "metric_key", "formula", "mass", "n_heavy"]


def validate_axis(ids, raw, scans, owners):
    ids = np.asarray(ids)
    require(
        ids.ndim == 1
        and ids.dtype.kind in "UO"
        and np.array_equal(ids, owners["molecule_id"].to_numpy())
        and len(ids) == owners["molecule_id"].n_unique() == owners["family"].n_unique()
        and len(ids) == owners["metric_key"].n_unique() == owners["mol_id"].n_unique()
        and (owners["n_scans"] > 0).all(),
        "changed query roster",
    )
    group = scans["group"].to_numpy()
    require(
        len(scans) == len(raw) == scans["row"].n_unique() == raw["spectrum_id"].n_unique()
        and np.array_equal(group, np.repeat(np.arange(len(ids)), owners["n_scans"].to_numpy()))
        and np.array_equal(ids[group], raw["molecule_id"].to_numpy())
        and scans["spectrum_id"].equals(raw["spectrum_id"]),
        "changed scan assignment",
    )


def verify_sources(scans, owners):
    # Re-establish the draw from physical IDs, without consulting any search outcome.
    rows, origin = custody.frame(rehash=False)
    roster = issuer.roles()
    index = roster["acquisition_index"]
    first, chosen, group = issuer.choose(rows[index], origin[index], roster["owner"], roster["family"])
    owner = roster["owner"][first]
    require(
        np.array_equal(rows[index[chosen]], scans["row"].to_numpy())
        and np.array_equal(group, scans["group"].to_numpy())
        and np.array_equal(owner, owners["mol_id"].to_numpy())
        and np.array_equal(np.array(custody.NAMES)[origin[index[first]]], owners["source"].to_numpy())
        and roster["eligible"][owner].all()
        and all(
            np.array_equal(roster[name][owner], owners[name].to_numpy())
            for name in ("family", "np_score", "historical", "historical_family")
        ),
        "source assignment mismatch",
    )
    for path in (custody.STRUCTURES, custody.CORRECTED):
        require(sha(path) == custody.PINS[path], "changed label source")
    columns = ["mol_id", "key", "formula", "mass", "n_heavy"]
    base = pl.read_parquet(custody.STRUCTURES, columns=columns)
    metric = pl.read_parquet(custody.CORRECTED, columns=["mol_id", "key", "metric_key"])
    expected = (
        owners.select("mol_id")
        .join(base, on="mol_id", validate="1:1", maintain_order="left")
        .join(metric, on=["mol_id", "key"], validate="1:1", maintain_order="left")
        .select(LABELS)
    )
    require(
        expected.equals(owners.select(LABELS)) and not any(expected.null_count().row(0)),
        "answer mismatch",
    )


def private(pin):
    root = issuer.JUDGE
    require(
        pin == PIN
        and not root.is_symlink()
        and {p.name for p in root.iterdir()} == {"owners.parquet", "rows.parquet", "answers.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "unexpected private release",
    )
    doc = json.loads(custody.bound(root / "answers.json", PROOF))
    require(
        doc["schema"] == "casmi.raw.answers.v1"
        and doc["panel"] == pin
        and doc["roles"] == issuer.ROLES
        and tuple(doc["quotas"]) == issuer.QUOTAS
        and doc["allow_promotion"] is False,
        "wrong private release",
    )
    owners = pl.read_parquet(BytesIO(custody.bound(root / "owners.parquet", doc["owners"])))
    scans = pl.read_parquet(BytesIO(custody.bound(root / "rows.parquet", doc["rows"])))
    return owners, scans


def attach(ids, pin):
    """Return owner labels in exact issuance order. A missing, extra or shifted ID is an error."""
    path = prospective.load(pin)
    raw = pl.read_parquet(path, columns=["molecule_id", "spectrum_id"])
    owners, scans = private(pin)
    validate_axis(ids, raw, scans, owners)
    verify_sources(scans, owners)
    return owners
