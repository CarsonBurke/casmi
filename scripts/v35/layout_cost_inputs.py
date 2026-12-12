"""Registered structural inputs only. No answers, fitted scores or eligibility flags."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from scripts.v34 import slate_inputs as grid
from scripts.v34 import slate_physics_domains as domains
from scripts.v34.slate_physics import receipt, require
from scripts.v35 import slates

VISIBLE = Path("data/tmp/v8_release_20261129/kaggle_commit_out/writer/answers.parquet")
V8 = "5dc573532e01b8754c0401388932a3e3ea233e848f7ee5fd3e45db50648d8b22"
TEST = Path("data/raw/competition/test.parquet")
TEST_SHA = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
PACKAGE = Path("data/tmp/v34_raw_reader_20261211/package")
READER = "817be55c76e376667b01df75fb602bbbf364e9bcbf7ad3c794018fc1de5d67f1"


def blind_subset(df, k=41):
    """Address by public key hash. Record order, labels and scores play no role."""
    hashes = [
        hashlib.sha256(f"{i}/{key}".encode()).digest() for i, key in df.select("qid", "ik14").iter_rows()
    ]
    return (
        df.with_columns(token=pl.Series(hashes))
        .sort("qid", "token")
        .group_by("qid", maintain_order=True)
        .head(k)
        .drop("token")
    )


def visible_drawings():
    df = pl.read_parquet(grid.checked(VISIBLE, V8), columns=["qid", "ik14", "smiles"])
    require(
        df.height == 200000
        and not df.select("qid", "ik14").is_duplicated().any()
        and np.array_equal(np.bincount(df["qid"]), np.full(400, 500)),
        "unexpected visible roster",
    )
    return blind_subset(df)


def fill():
    from casmi.compile_cache import grant
    from casmi.molstore import mol_cache
    from casmi.usage import process

    tab = visible_drawings()
    names = tab["smiles"].unique(maintain_order=True)
    cache = mol_cache()
    unseen = len(names) - len(cache.found(names))
    pos = cache.rows(names, workers=min(3, grant()), chunk=128, commit_rows=2048)
    status = cache.columns()["status"][pos]
    print(
        dict(unique=len(names), added=unseen, status=np.bincount(status).tolist(), ordered=grid_slots(tab)),
        process(),
    )


def grid_slots(tab):
    return hashlib.sha256(
        "\n".join(f"{q}/{s}" for q, s in tab.select("qid", "ik14").iter_rows()).encode()
    ).hexdigest()


def visible(cache):
    from scripts.v33.physical_grid import peak_ordinals
    from scripts.v34 import raw_reader

    package = json.loads(grid.checked(PACKAGE / "manifest.json", READER).read_bytes())
    cfg = json.loads(
        grid.checked(PACKAGE / "assets/config.json", package["files"]["assets/config.json"]).read_bytes()
    )
    raw = pl.read_parquet(grid.checked(TEST, TEST_SHA), columns=raw_reader.OBSERVATIONS)
    require(raw.height == 1213 and raw["molecule_id"].n_unique() == 400, "changed release inputs")
    sp, groups, owners = raw_reader.RawReader.pack(SimpleNamespace(adducts=cfg["adducts"]), raw)
    require(len(groups) == 400 and all(len(g) for g in groups), "unscoreable visible group")
    # test_set.convert assigns archive qids in alphabetic molecule_id order.
    scan_owner = np.empty(len(sp.kept), np.int64)
    for qid, key in enumerate(sorted(owners)):
        scan_owner[groups[owners[key]]] = qid
    tab = visible_drawings()
    covered = tab.join(cache.found(tab["smiles"].unique()), on="smiles", how="left", maintain_order="left")
    require(not covered["row"].null_count(), "uncached visible drawing")
    order = grid.schedule(tab["qid"].to_numpy(), covered["row"].to_numpy(), scan_owner, 400)
    require(len(order["rows"]) == len(sp.kept) * 41, "repeated visible drawing")
    ion_off, _ = peak_ordinals(sp, np.arange(len(sp.kept)))
    return dict(
        ids=order["scan_ids"],
        rows=order["rows"],
        owner=scan_owner,
        peaks=np.diff(sp.off),
        ions=np.diff(ion_off),
        proof=grid_slots(tab),
    )


def direct():
    meta = receipt(grid.ROOT, slates.PROJECTION)
    old = receipt(grid.TRANSFER, grid.TRANSFER_SHA)
    physical = receipt(domains.ROOT, slates.PHYSICS)

    def array(name):
        file = name + ".npy"
        return np.load(grid.checked(grid.ROOT / file, meta["files"][file]), allow_pickle=False)

    ids, rows, off = map(array, ("scan_ids", "rows", "off"))
    start = slates.boundaries(ids, rows, off)
    peaks = np.diff(np.load(grid.checked(grid.TRANSFER / "spectra/off.npy", old["files"]["spectra/off.npy"])))
    require(
        len(rows) == 84107 and off[-1] == 3245385 and len(peaks) == len(start) - 1 == 2053,
        "wrong development geometry",
    )
    return dict(
        ids=ids,
        rows=rows,
        owner=array("scan_owner"),
        peaks=peaks,
        ions=np.diff(off)[start[:-1]],
        fresh=array("reuse") < 0,
        corrected=np.asarray(physical["domain_id"])[ids] != 0,
    )


def local():
    """The earlier published local component-zero roster, never a fresh reserve."""
    from scripts.v34 import nomination
    from scripts.v34 import nomination_hold_grid as held
    from scripts.v34.nomination_hold_issue import GRID_SHA

    meta = receipt(held.ROOT, GRID_SHA)
    _, d = held.plan()
    require(
        meta["identity"]["role"] == "local_component_zero"
        and meta["identity"]["axes"] == {k: held.digest(v) for k, v in d.items()},
        "local assignment drift",
    )
    peaks = np.load(nomination.SPECTRA / "off.npy", mmap_mode="r")
    idx = d["scans"]
    lengths = peaks[idx + 1] - peaks[idx]
    return dict(
        ids=d["owner"],
        rows=d["rows"][d["candidate"]],
        owner=np.arange(len(idx)),
        peaks=lengths,
        ions=np.diff(d["ion_off"])[d["start"][:-1]],
    )


if __name__ == "__main__":
    from casmi.usage import Scope

    with Scope() as usage:
        fill()
    print(usage.report())
