"""Custodian metadata for independent post-corpus measurements. No model reads here."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.cache import CACHE, ValueStore
from casmi.inverse import fingerprint
from scripts.discovery import panel_allowlist, panel_spectra
from scripts.discovery import prospective_custody as c
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_external_prior_20261212")
LIB = panel_spectra.LIBRARY
V4 = Path("data/cache/forward_v6_libopen2_epoch_v2")
COVER = Path("data/tmp/discovery_prospective_cover_20261212.npy")
BLOCK = Path("data/tmp/discovery_prospective_library_cover_20261212.npy")
PREFIX = c.N
SIZE = 413901
ROW = 2184776
N = 2579713
PINS = {
    COVER: "518cb14ddd0901c30a54f9efbb67a2b404866cb63672ecddccd1c57e9fedf7b4",
    BLOCK: "7ebaa3e973ac62241dffe2da38fa42eef7f1abce7fc06df40167aa02d24fa111",
    panel_spectra.STRUCTURES: panel_allowlist.STRUCTURES_SHA,
    LIB.parent / "library.json": "9b74bbb03b19028b93c98ddd7fe3fe2f356009c81a5ee769c9f848f4dface193",
    LIB / "meta.parquet": panel_spectra.LIBRARY_META,
    LIB / "adducts.txt": panel_spectra.ADDUCTS_SHA,
    V4 / "scan_meta.parquet": "0bcdc3adac2a56300980ddc63fda84879ffccad49ed9ad7886603acba775b652",
    V4 / "build_report.json": "3cf5acceb0b7f271c56ec2d80873cf59e54ceeea17464e0ad915e074090a3258",
    **{p: c.PINS[p] for p in (c.H2, c.PRETRAIN, c.HISTORICAL, c.SCAFFOLDS)},
}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def verify():
    for path, pin in PINS.items():
        require(path.resolve() == path.absolute() and sha(path) == pin, f"changed physical namespace {path}")
    source = json.loads((LIB.parent / "library.json").read_text())
    require(source["first_new_mol_id"] == PREFIX and source["first_added_row"] == ROW, "changed boundary")
    report = json.loads((V4 / "build_report.json").read_text())
    require(
        all(report[k] == 0 for k in ("v4_leak_check", "h2_mask_leak_check", "h2_alias_closure_leak_check")),
        "unapproved measurement inventory",
    )
    require(report["totals"]["scans"] == 1766222, "wrong clean scan roster")


def owners():
    all_owners = pl.read_parquet(
        panel_spectra.STRUCTURES,
        columns=["mol_id", "key", "train_ik14s", "smiles", "formula", "charge", "mass"],
    ).sort("mol_id")
    require(np.array_equal(all_owners["mol_id"].to_numpy(), np.arange(SIZE)), "owner source order")
    require(
        all_owners["key"].n_unique() == SIZE and not all_owners["smiles"].null_count(),
        "duplicate physical key",
    )
    return all_owners


def blocked():
    block = np.load(BLOCK, allow_pickle=False)
    fresh = np.load(COVER, allow_pickle=False)
    quarantine = np.load(c.H2, allow_pickle=False)
    past = np.load(c.HISTORICAL, allow_pickle=False)
    prior = pl.read_parquet(c.PRETRAIN, columns=["mol_id"])["mol_id"].to_numpy()
    require(
        block.dtype == fresh.dtype == quarantine.dtype == bool
        and block.shape == quarantine.shape == (SIZE,)
        and fresh.shape == (PREFIX,)
        and block.sum() == 279049
        and fresh.sum() == 46546,
        "wrong opaque masks",
    )
    require(
        block[:PREFIX][fresh].all() and block[prior].all() and block[quarantine].all(), "open embargo contact"
    )
    block[past] = True
    return block


def roster():
    # Require BOTH a clean metadata identity and physical alignment on source rows.
    meta = (
        pl.scan_parquet(LIB / "meta.parquet")
        .with_row_index("scan_id")
        .filter(pl.col("scan_id") >= ROW, pl.col("mol_id") >= PREFIX)
        .collect()
    )
    clean = (
        pl.scan_parquet(V4 / "scan_meta.parquet")
        .filter(pl.col("scan_id") >= ROW, pl.col("mol_id") >= PREFIX)
        .collect()
    )
    measured = meta.join(
        clean.drop("mass"),
        on=["scan_id", "mol_id", "lib", "domain", "adduct"],
        validate="1:1",
        how="inner",
        maintain_order="left",
    )
    require(
        len(clean) == len(measured) == measured["scan_id"].n_unique()
        and measured["high_res"].all()
        and measured["scan_id"].max() < N
        and measured["mol_id"].max() < SIZE,
        "misaligned clean measurements",
    )
    return measured


def scaffolds(names):
    existing = pl.read_parquet(c.SCAFFOLDS).sort("mol_id")
    require(np.array_equal(existing["mol_id"].to_numpy(), np.arange(PREFIX)), "incomplete corpus scaffold")
    source = ValueStore(
        CACHE / "murcko_stereo_free_v1", {"parsed_scaffold": pl.String, "parsed_hill": pl.String}
    )
    first = source.get(names[PREFIX:]).select("smiles", scaffold="parsed_scaffold")
    missing = names[PREFIX:].to_frame().join(first, on="smiles", how="anti")
    second = ValueStore(CACHE / "murcko_scaffolds_stereo_free", {"scaffold": pl.String}).get(
        missing["smiles"]
    )
    joined = (
        names[PREFIX:]
        .to_frame()
        .join(pl.concat([first, second]), on="smiles", validate="m:1", how="left", maintain_order="left")
    )
    return pl.concat([existing["scaffold"], joined["scaffold"]])


def profile():
    verify()
    st = owners()
    ban = blocked()
    clean = roster()
    admitted = np.zeros(SIZE, bool)
    admitted[clean["mol_id"].to_numpy()] = True
    candidate = admitted & ~ban
    print(
        "Roster",
        int(admitted.sum()),
        len(clean),
        "unblocked",
        int(candidate.sum()),
        "prefix veto",
        int(ban[:PREFIX].sum()),
        flush=True,
    )
    skel, morgan, prior = c.present(st)
    names = st["smiles"]
    fields = {
        "skeleton": skel > 0,
        "morgan": morgan,
        "np": np.isfinite(prior),
        "np_positive": prior > 0,
        "heavy": st["mass"].to_numpy() >= 550,
        "neutral": st["charge"].to_numpy() == 0,
        "fp": names.is_in(fingerprint.fp_cache().found(names)["smiles"].implode()).to_numpy(),
        "metric": chem._held_keys(names) != b"",
        "scaffold": scaffolds(names).is_not_null().to_numpy(),
    }
    print(
        "Support",
        {
            k: list(map(int, (v[:PREFIX].sum(), v[PREFIX:].sum(), v[candidate].sum())))
            for k, v in fields.items()
        },
        flush=True,
    )
    print("Cost", usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        profile()
    print(scope.report())
