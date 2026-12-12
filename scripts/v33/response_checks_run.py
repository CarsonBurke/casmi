"""Audit the published 16,850-pair training-only acquisition split. Judge use only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import config, set_num_threads

from casmi import receipt, usage
from casmi.cache import CACHE, ValueStore, random_access, release_random
from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.molstore import mol_cache
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery.lineage import CORPUS, SCAFFOLDS, SCAFFOLDS_SHA, cached_bits
from scripts.v33 import response_checks as rc
from scripts.v33.ion_pairs import EPOCH, OUT, SPECTRA

DEST = Path("data/tmp/v33_response_checks_20261211")
LIBRARY = Path("data/library_open_v2")
PAIR = "d19115161bcf6e4a6e9412f05d05921033d2988aa66939632a6b66995ef95adb"
MANIFEST = "6310865d6be7985119e646845733890dc006486130706c52ae696e1b6a95b979"
RAW = "8bec3d6eac5f5ec668704ca444650f800c0a04df7717e2a5ca5cbd04e887e8cd"
SMILES = "9e194dab95839da17b5dd011f35d22fc2cf996489b19d719cf7b31c77e0a5ca5"
V34 = Path("data/tmp/v34_response_20261211")
PROJECTION = "cd481f515c62838fc2a66f3a9595e22c702eff4921e944a355501e788f38ddf2"


def aligned(left, right, key):
    match = left.join(right, on=key, how="left", validate="m:1", maintain_order="left")
    for name in set(left.columns).intersection(right.columns) - {key}:
        require(match[name].equals(match[name + "_right"]), "inconsistent " + name)
        match = match.drop(name + "_right")
    return match


def load():
    manifest = json.loads(checked(OUT / "pairs.json", MANIFEST).read_bytes())
    pairs = pl.read_parquet(checked(OUT / "pairs.parquet", PAIR))
    require(manifest["sha256"] == PAIR and len(pairs) == 16850, "changed cohort")
    source = json.loads(checked(V34 / "receipt.json", PROJECTION).read_bytes())
    require(source["pairs"] == PAIR, "wrong response cohort")
    off = np.load(checked(V34 / "off.npy", source["files"]["off.npy"]))
    owners = rc.endpoints(pairs)
    require(len(off) == len(owners) + 1 and off[0] == 0 and off[-1] == source["peaks"], "wrong projection")
    require(np.array_equal(pairs["fold"], [int(s, 16) % 5 for s in pairs["component"]]), "wrong fold")
    require((pairs["owner_x"] < pairs["owner_y"]).all(), "owner orientation")
    require(not (np.diff(pairs["similarity"].to_numpy()) > 0).any(), "order drift")
    meta = EPOCH / "scan_meta.parquet"
    structure = LIBRARY / "structures.parquet"
    for f in (meta, structure):
        checked(f, manifest["input_hashes"][str(f)])
    sel = owners["scan_id"].implode()
    scans = pl.scan_parquet(meta).filter(pl.col("scan_id").is_in(sel)).collect()
    names = pl.scan_parquet(structure).filter(pl.col("mol_id").is_in(owners["mol_id"].implode())).collect()
    original = (
        pl.scan_parquet(checked(LIBRARY / "spectra_store/meta.parquet", RAW), row_index_name="scan_id")
        .filter(pl.col("scan_id").is_in(sel))
        .collect()
    )
    require(len(owners) == len(scans) == len(names) == len(original), "changed selected rows")
    rows = aligned(aligned(aligned(owners, scans, "scan_id"), original, "scan_id"), names, "mol_id")
    require(not rc.shared_aliases(rows), "alias collision")
    require(not rows["lib"].str.contains("multiplex").any(), "multiplex scan")
    require(rows["high_res"].all(), "unexpected resolution")
    require(rows["adduct"][::2].equals(rows["adduct"][1::2]), "unmatched adduct")
    resolved = aligned(rows.select("row", "smiles"), mol_cache().found(rows["smiles"]), "smiles")
    require(resolved["row"].null_count() == 0, "unregistered molecule")
    return pairs, rows, np.diff(off)


def scaffolds(smiles):
    # Exact spelling only, using the same resources as the prospective panel.
    corpus = (
        pl.scan_parquet(checked(Path("data") / CORPUS, SMILES))
        .filter(pl.col("smiles").is_in(smiles.implode()))
        .select("mol_id", "key", "smiles")
        .collect()
    )
    prior = corpus.join(
        pl.read_parquet(checked(Path("data") / SCAFFOLDS, SCAFFOLDS_SHA)),
        on=["mol_id", "key"],
        validate="1:1",
    ).select("smiles", "scaffold")
    stack = [prior]
    for name, fields in (
        ("murcko_stereo_free_v1", {"parsed_scaffold": pl.String, "parsed_hill": pl.String}),
        ("murcko_scaffolds_stereo_free", {"scaffold": pl.String}),
    ):
        data = ValueStore(CACHE / name, fields).get(smiles)
        stack.append(data.select("smiles", pl.col(next(iter(fields))).alias("scaffold")))
    found = pl.concat(stack).drop_nulls().unique()
    require(found["smiles"].is_unique().all(), "scaffolds disagree")
    return aligned(smiles.to_frame(), found, "smiles")["scaffold"]


def chemistry(rows, held):
    names = rows["smiles"]
    store = DigestStore()
    store.check()
    position = aligned(names.to_frame(), graph_cache().found(names), "smiles")["row"]
    valid = position.is_not_null().to_numpy() & (position.fill_null(0).to_numpy() < len(store))
    loc = position.fill_null(0).to_numpy()[valid]
    flags, summary = {}, {}
    endpoint = np.repeat(held, 2)
    for name in ("skeleton", "identity"):
        values = np.zeros(len(names), np.uint64)
        values[valid] = getattr(store, name)[loc]
        flags[name + "_overlap"] = rc.seen_in_fit(values, held)
        flags[name + "_missing"] = (values[endpoint].reshape(-1, 2) == 0).any(1)
        summary[name + "_unresolved"] = int((values == 0).sum())
        summary[name + "_equal_within_pair"] = int(((values[::2] != 0) & (values[::2] == values[1::2])).sum())
    flags["graph_overlap"] = flags["skeleton_overlap"] | flags["identity_overlap"]
    cached = MetricKeys().held(names).rename({"key": "cached_key"})
    truth = aligned(names.to_frame(), cached, "smiles")["cached_key"]
    summary["unresolved_key"] = truth.null_count()
    changed = truth != rows["key"].cast(pl.Binary)
    summary["key_mismatch"] = int(changed.sum())
    core = scaffolds(names)
    summary["unresolved_scaffolds"] = core.null_count()
    known = np.asarray(core.fill_null("").to_list())
    flags["scaffold_missing"] = core.is_null().to_numpy()[endpoint].reshape(-1, 2).any(1)
    flags["shared_scaffold"] = rc.seen_in_fit(known, held, unknown="")
    return flags, summary


def physical(rows, held):
    ids = rows["scan_id"].to_numpy()
    sp = PackedSpectra.load(SPECTRA)
    flags = {"unmatched_raw_energy": ~rc.verify_acquisition(rows, sp)[held]}
    for key in ("adduct_id", "domain_id", "lib_id", "precursor_mz"):
        require(np.array_equal(getattr(sp, key)[ids], rows[key].to_numpy()), "incorrect packed " + key)
    raw = LIBRARY / "spectra_store"

    def load(name):
        col = np.load(raw / (name + ".npy"), mmap_mode="r")
        random_access(col)
        return col

    require(np.array_equal(sp.ce[ids], load("ce")[ids], equal_nan=True), "raw energy changed")
    index = load("peak_off")
    start, end = index[ids], index[ids + 1]
    offsets = np.r_[0, np.cumsum(end - start, dtype=np.int64)]
    require(np.array_equal(np.diff(offsets), rows["n_peaks"].to_numpy()), "lost raw peaks")

    def gather(key):
        values = np.asarray(load(key))
        return np.concatenate([values[a:b] for a, b in zip(start, end, strict=True)])

    mz, y = gather("mz"), gather("intensity")
    release_random()
    signatures = []
    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
        h = hashlib.blake2b(mz[a:b], digest_size=16)
        h.update(y[a:b])
        signatures.append(h.digest())
    flags["exact_spectrum"] = rc.seen_in_fit(np.array(signatures, "S16"), held, b"")
    pmz = sp.precursor_mz[ids]
    flags["acquisition_copy"], flags["partner_copy"] = rc.copies(
        pmz, sp.charge[ids] < 0, mz, y, offsets, held
    )
    flags["same_precursor"] = (pmz[::2] == pmz[1::2])[held]
    return flags


def main():
    scope = usage.Scope()
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    require(not DEST.exists(), "audit already exists")
    pairs, rows, lengths = load()
    held = pairs["fold"].to_numpy() == 0
    near = pairs["similarity"].to_numpy()[held] >= 0.5
    require(held.sum() == 3204 and near.sum() == 261, "wrong local population")
    print("roster ok", usage.process(), flush=True)
    scores = rc.transfer(cached_bits(rows["smiles"]), held, pairs["similarity"].to_numpy())
    print("homologues", rc.rates(scores, near), usage.process(), flush=True)
    flags, summary = chemistry(rows, held)
    print("chemistry", summary, {k: int(v.sum()) for k, v in flags.items()}, usage.process(), flush=True)
    flags.update(physical(rows, held))
    regions = {
        "all": np.ones(len(near), bool),
        "near": near,
        "near_tims": near & (pairs["domain"].to_numpy()[held] == "timstof"),
    }
    report = {}
    for key, mask in regions.items():
        selected = np.flatnonzero(held)[mask]
        order = {
            name: rc.by_order(rows[name].to_numpy(), selected)
            for name in ("scan_id", "row", "ppm", "precursor_mz", "n_peaks", "n_spectra")
        }
        order["visible_length"] = rc.by_order(lengths, selected)
        report[key] = dict(
            transfer=rc.rates(scores, mask),
            flags={k: int(v[mask].sum()) for k, v in flags.items()},
            order=order,
        )
        print(key, report[key])
    DEST.mkdir()
    mask = (
        pairs.filter(held)
        .select("s", "t", "row_x", "row_y")
        .with_columns(
            pl.Series("tx", scores[:, 0]),
            pl.Series("ty", scores[:, 1]),
            pl.Series("t_pair", scores[:, 2]),
            *(pl.Series(k, v) for k, v in flags.items()),
        )
    )
    mask.write_parquet(DEST / "held.parquet")
    result = {
        "input": MANIFEST,
        "pairs": PAIR,
        "projection": PROJECTION,
        "raw_metadata": RAW,
        "summary": summary,
        "groups": report,
        "held": receipt.file_digest(DEST / "held.parquet"),
        "sources": [receipt.file_digest(Path(p)) for p in (__file__, rc.__file__)],
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(DEST / "report.json", result)
    print(receipt.file_digest(DEST / "report.json"), result["held"], result["process"], result["usage"])


if __name__ == "__main__":
    main()
