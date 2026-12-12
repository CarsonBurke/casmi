"""Fit fixed, source-held logistic models on certified physical records only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import natural_incidence as ni
from scripts.discovery.lineage_core import check
from scripts.discovery.natural_incidence_census import EPOCH

CENSUS = "98fd7665609da958ffeb3cef4a8f88970fe8141fb13b5378ebf8265392c391e5"


def physical(table, meta_sha):
    scans = table.select("mol_id", "rows").explode("rows", empty_as_null=False)
    rows = scans["rows"].to_numpy().astype(np.int64)
    check(np.unique(rows).size == len(rows), "repeated scan")
    source = Path("data/corpus/spectra_store/meta.parquet")
    meta = pl.read_parquet(checked(source, meta_sha), columns=["mol_id", "precursor_mz", "adduct"])[rows]
    check(meta["mol_id"].equals(scans["mol_id"]), "different owners")
    digests = {}

    def read(name):
        path = EPOCH / "packed_spectra" / (name + ".npy")
        digests[name] = receipt.file_digest(path)
        return np.load(path, mmap_mode="r")

    pmz = read("precursor_mz")[rows]
    check(read("kept")[rows].all() and np.array_equal(pmz, meta["precursor_mz"]), "packed scan mismatch")
    raw = ni.Physical(
        rows,
        pmz,
        meta["adduct"],
        read("off"),
        read("mz"),
        read("w"),
        np.r_[0, table["rows"].list.len().to_numpy().cumsum(dtype=np.int64)],
    )
    return raw, digests


def fit_scope(x, table, scope):
    allowed = np.ones(len(table), bool)
    if scope != "all":
        allowed &= ~table["gnps"].to_numpy()
    if scope == "outside_both":
        allowed &= ~table["enveda"].to_numpy()
    check(not table["ambiguous"].any() and scope in ni.SCOPES, "invalid fit scope")
    y = table["missing"].to_numpy()[allowed]
    rows = x[allowed]
    return {
        "n": int(len(y)),
        "positive": int(y.sum()),
        "fits": {a: ni.effects(rows[:, :k], y) for a, k in ni.ARMS.items()},
    }


def main(root, digest):
    scope = usage.Scope()
    check(not (root / "fit.json").exists(), "already fitted")
    plan = json.loads(checked(root / "census.json", digest).read_bytes())
    check(
        plan["script"] == receipt.file_digest(Path(__file__).with_name("natural_incidence_census.py")),
        "changed census",
    )
    table = pl.read_parquet(checked(root / "eligible.parquet", plan["eligibility"]["sha256"]))
    accepted = table.filter(~pl.col("ambiguous"))
    data, digests = physical(accepted, plan["meta"])
    x = ni.transform(ni.catalogue(), data)
    models = {scope: fit_scope(x, accepted, scope) for scope in ni.SCOPES}
    packet = {
        "features": list(ni.FEATURES),
        "models": models,
        "inventory": ni.INVENTORY,
        "physical_code": receipt.file_digest(Path(ni.__file__)),
    }
    dest = root / "reporter.json"
    check(not dest.exists(), "existing coefficient packet")
    receipt.write(dest, packet)
    report = {
        "census": digest,
        "inputs": digests,
        "n_scans": len(data.rows),
        "code": receipt.file_digest(Path(__file__)),
        "packet": receipt.file_digest(dest),
        "matrix": receipt.frame_digest(pl.DataFrame(x, schema=ni.FEATURES)),
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(root / "fit.json", report)
    print({k: (v["positive"], v["n"]) for k, v in models.items()}, report["process"], report["packet"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=ni.ROOT)
    cli.add_argument("--census", default=CENSUS)
    args = cli.parse_args()
    main(args.root, args.census)
