"""Census only CC0 /data tabular metadata from MultiMS2 without using any spectra."""

import hashlib
import json
import re
from collections import defaultdict

import polars as pl
import requests

from casmi import usage
from casmi.data.hmdb import NIST_ORIGIN, VENDOR
from scripts.discovery import reference_supply_local as prior
from scripts.discovery.refit_model_data import digest, require

old = prior.old
ROOT = prior.ROOT
COMMIT = "9219d19d8ef370a1ef0eadf0594b7dfe5e2bf83a"
ENDPOINT = f"https://raw.githubusercontent.com/zamboni-lab/MultiMS2/{COMMIT}/data/"
SIZES = (6721617, 6845037, 6633902, 6532803, 2529228)
PIN = "608ac7ce51cea8ca399c1b593b3ed5de6d3ea2fb5d748118016967f0f6d7b958"


def collect():
    counts = defaultdict(int)
    entries = set()
    receipts = []
    with requests.Session() as session:
        for j, size in enumerate(SIZES, 1):
            for fraction in range(1, 12, 2):
                lo = size * fraction // 12 - 75000
                hi = lo + 150000
                url = ENDPOINT + f"MULTIMS2-PARTITION-{j}.tsv"
                with session.get(
                    url,
                    headers={"Range": f"bytes={lo}-{hi - 1}", "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=8,
                ) as r:
                    require(
                        r.status_code == 206 and r.headers["Content-Range"] == f"bytes {lo}-{hi - 1}/{size}",
                        "unbounded source",
                    )
                    block = r.raw.read(150001)
                require(len(block) == 150000, "transport")
                receipts.append([j, lo, hashlib.sha256(block).hexdigest()])
                for line in block.split(b"\n")[1:-1]:
                    text = line.decode().rstrip("\r")
                    fields = text.split("\t")
                    counts["records"] += 1
                    if NIST_ORIGIN.search(text) or VENDOR.search(text):
                        counts["origin_veto"] += 1
                        continue
                    if (
                        len(fields) != 29
                        or fields[5:7] != ["qTof", "DI-ESI"]
                        or fields[21:23] != ["1", "NZamboni"]
                    ):
                        counts["source_veto"] += 1
                        continue
                    key = fields[11]
                    if not re.fullmatch("[A-Z]{14}-[A-Z]{10}-[A-Z]", key):
                        counts["key_veto"] += 1
                        continue
                    if fields[14] not in ("CID", "EAD"):
                        counts["mode_veto"] += 1
                        continue
                    counts[fields[14]] += 1
                    entries.add((key[:14], fields[14], fields[20], fields[15]))
            print(j, dict(counts), flush=True)
    require(entries, "no certified rows")
    return dict(counts=dict(counts), receipts=receipts), pl.DataFrame(
        sorted(entries), schema=["key", "mode", "adduct", "energy"], orient="row"
    )


def scope():
    info = json.loads(old.checked(ROOT / "local.json", PIN).read_bytes())
    roster = old.io.load(ROOT / "local.npz", info["payload"])
    flags = pl.Series(roster.union.astype("U14").tolist())
    library = "data/library_open_v2/"
    names = pl.read_parquet(library + "structures.parquet", columns=["key", "mol_id", "train_ik14s"])
    ids = (
        pl.concat(
            [
                names.select("mol_id", "key"),
                names.select("mol_id", pl.col("train_ik14s").alias("key")).explode(
                    "key", empty_as_null=False
                ),
            ]
        )
        .drop_nulls()
        .unique()
    )
    return roster.owners, flags, ids, library


def grade(pairs):
    owners, flags, ids, library = scope()
    sample = pairs["key"].unique().implode()
    subset = ids.filter(pl.col("key").is_in(sample))
    measured = (
        pl.scan_parquet(library + "spectra_store/meta.parquet")
        .filter(pl.col("mol_id").is_in(subset["mol_id"].unique().implode()) & pl.col("high_res"))
        .select("mol_id", "adduct", "domain")
        .collect()
        .join(subset, on="mol_id")
    )
    known = ids["key"].unique().implode()
    d = old.audit.align(owners)
    unmasked = d.filter(pl.col("v13_cls").is_in(["C1", "C2"]))
    require(unmasked.height == 607, "changed scope")
    supports = {}
    for name, rows in dict(
        all=pairs,
        cid=pairs.filter(pl.col("mode") == "CID"),
        proton=pairs.filter((pl.col("mode") == "CID") & pl.col("adduct").is_in(["[M+H]+", "[M-H]-"])),
    ).items():
        keys = rows["key"].unique()
        absent = keys.filter(~keys.is_in(known))
        hits = unmasked.filter(pl.col("truth_key").is_in(keys.implode()))
        new = hits.filter(pl.col("truth_key").is_in(absent.implode()))
        same = (
            rows.select("key", "adduct")
            .unique()
            .join(measured.select("key", "adduct").unique(), on=["key", "adduct"], how="semi")
        )
        supports[name] = dict(
            keys=len(keys),
            outside=len(absent),
            local_np=int(keys.is_in(flags.implode()).sum()),
            outside_np=int(absent.is_in(flags.implode()).sum()),
            same_carrier=same["key"].n_unique(),
            repeated=rows.group_by("key", "adduct").len().filter(pl.col("len") >= 2)["key"].n_unique(),
            hits=hits.height,
            extra=new.height,
            np_hits=hits.filter(pl.col("pool") == "np").height,
            np_extra=new.filter(pl.col("pool") == "np").height,
        )
    return dict(
        support=supports, domains=measured.group_by("domain").agg(keys=pl.col("key").n_unique()).to_dicts()
    )


if __name__ == "__main__":
    with usage.Scope() as scope_stat:
        report, pairs = collect()
        observed = grade(pairs)
        print(observed, flush=True)
    old.io.publish(
        ROOT / "qtof.json",
        scope_stat,
        program=digest(__file__),
        archive=PIN,
        commit=COMMIT,
        **report,
        **observed,
    )
