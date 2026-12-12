"""Issue TRAIN labels only after independent owner, scan, metric and graph checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import MetricKeys
from casmi.eval.transfer import checked
from casmi.structure.graph import OK, graph_cache
from scripts.discovery import panel_allowlist as allowed
from scripts.discovery import panel_capacity_cohort as source
from scripts.discovery import panel_inner as inner
from scripts.discovery import panel_spectra as spectra
from scripts.discovery import panel_targets as targets
from scripts.discovery.panel_targets import _require


def _source(a):
    """Materialize only the positive IDs and physical scans bound by the TRAIN allowlist."""
    route = json.loads(checked(source.ROUTE / "manifest.json", source.MANIFEST).read_bytes())

    def read(name):
        return pl.scan_parquet(checked(source.ROUTE / name, route["outputs"][name]["sha256"]))

    roster = pl.Series(a.owners)
    drawings = (
        pl.scan_parquet(checked(spectra.STRUCTURES, allowed.STRUCTURES_SHA))
        .filter(pl.col("mol_id").is_in(roster.implode()))
        .select("mol_id", "smiles")
        .collect()
        .sort("mol_id")
    )
    keys = (
        read("keys.parquet")
        .filter(pl.col("qid").is_in(roster.cast(pl.Int64).implode()))
        .select("qid", "metric_key")
        .collect()
        .sort("qid")
    )
    scans = (
        read("routes.parquet")
        .filter(pl.col("scan").is_in(pl.Series(a.pairs[:, 0]).cast(pl.Int64).implode()))
        .select("scan", "mol_id", "metric_key")
        .collect()
        .sort("scan")
    )
    for frame, name in ((drawings, "mol_id"), (keys, "qid")):
        _require(
            np.array_equal(frame[name].to_numpy(), a.owners),
            f"incomplete or duplicate {name} axis ({len(frame)}/{len(a.owners)})",
        )
    _require(
        np.array_equal(scans.select("scan", "mol_id").to_numpy(), a.pairs),
        f"wrong physical routes ({len(scans)}/{len(a.pairs)})",
    )
    metric = keys["metric_key"]
    _require(metric.str.contains(r"^[A-Z]{14}$").fill_null(False).all(), "malformed metric key")
    by_scan = metric.gather(np.searchsorted(a.owners, a.pairs[:, 1]))
    wrong = int((scans["metric_key"] != by_scan).fill_null(True).sum())
    _require(wrong == 0, f"{wrong} conflicting scan keys")
    names = drawings["smiles"]
    width = np.dtype(targets.LAYOUT["smiles"]).itemsize
    _require(
        names.str.contains(r"^[!-~]+$").fill_null(False).all() and names.str.len_bytes().max() <= width,
        "missing, invalid or truncated drawing",
    )
    return names, metric


def _cached(names, keys):
    graph = graph_cache()
    _require(graph.root.name == targets.GRAPH, "wrong drawn graph store")

    def match(frame, column):
        return names.to_frame().join(frame, on="smiles", how="left", validate="1:1", maintain_order="left")[
            column
        ]

    cached = match(MetricKeys().held(names), "key")
    rows = match(graph.found(names), "row")
    missing = rows.null_count()
    # A missing row never becomes an index into the last drawing.
    found = rows.drop_nulls().to_numpy()
    status = graph.columns()["status"]
    _require(np.all(found >= 0) and np.all(found < len(status)), "invalid graph row")
    failures = dict(
        missing_metric=cached.null_count(),
        different_metric=int((cached.cast(pl.String) != keys).sum()),
        missing_graph=missing,
        unsupported_graph=int(np.count_nonzero(status[found] != OK)),
    )
    _require(not any(failures.values()), f"failed target coverage {failures}")
    return found.astype("<i8", copy=False)


def build():
    a = inner._allocation()
    names, keys = _source(a)
    rows = _cached(names, keys)
    columns = dict(
        owners=a.owners,
        keys=keys.to_numpy().astype("S14"),
        smiles=names.to_numpy().astype(targets.LAYOUT["smiles"]),
        rows=rows,
        family=a.family.astype("<u4"),
        fold=a.fold,
    )
    targets._validate(columns, a.owners)
    buf = BytesIO()
    np.savez_compressed(buf, **columns)
    payload = buf.getvalue()
    return payload, targets._receipt(payload)


def _pending():
    return targets.ROOT.with_name(targets.ROOT.name + "_pending")


def prepare():
    """Produce an untrusted staging directory. The loader cannot open this release yet."""
    pending = _pending()
    _require(not targets.ROOT.exists() and not pending.exists(), "existing target package")
    payload, proof = build()
    digest = hashlib.sha256(proof).hexdigest()
    pending.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=pending.parent) as tmp:
        root = Path(tmp)
        (root / "targets.npz").write_bytes(payload)
        (root / "receipt.json").write_bytes(proof)
        root.rename(pending)
    print(proof.decode())
    print(f"receipt {digest}, {len(payload) + len(proof)} bytes")
    return digest


def publish():
    """Recheck the independently pinned release and atomically expose the exact checked bytes."""
    _require(not targets.ROOT.exists(), "existing target package")
    pending = _pending()
    targets._read(pending)
    pending.rename(targets.ROOT)
    print(f"published {targets.ROOT} {targets.RECEIPT_SHA}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "publish"))
    args = parser.parse_args()
    (prepare if args.command == "prepare" else publish)()
    print(usage.process())
