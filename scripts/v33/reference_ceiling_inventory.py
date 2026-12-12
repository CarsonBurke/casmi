"""Identity-only audit of staged reference rows and the Arm A development templates.

Exact-key candidates are inspected to count availability only. A reference hidden
by the replay may never be used by the transfer score.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import random_access
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.retrieval import reflib_v2 as ref
from scripts.discovery.prepare_blind import REF, REF_PINS
from scripts.v33 import response_source as source
from scripts.v33.masked_policy import population
from scripts.v33.masked_replay import INPUTS, PINS

DATA = Path("data")
ROOT = DATA / "tmp/v33_reference_ceiling_20261211"
STORE = DATA / "library_open_v2/spectra_store"
RAW = "8bec3d6eac5f5ec668704ca444650f800c0a04df7717e2a5ca5cbd04e887e8cd"
REPEATS = "8ef08215e585a6d157782ebe9994a3505c6fd74ed1a5b629fc9ff93468c00503"


def library():
    for col, expected in REF_PINS.items():
        checked(REF / f"{col}.npy", expected)
    lib = ref.Reflib(REF)
    require(lib.n_spec == 1328084 and len(lib.mk_id) == 285275, "changed library")
    return lib


def inputs():
    from casmi.v32.input import load_test_bags

    raw = load_test_bags(checked(INPUTS / "test.parquet", PINS["test_sha256"]))
    spec = json.loads(checked(INPUTS / "references.json", PINS["exclusions_sha256"]).read_bytes())
    require(len(raw) == 845 and [q.molecule_id for q in raw] == spec["roster"], "wrong input")
    blocked = np.array(spec["global_rows"], dtype=np.int64)
    require(len(blocked) == 6274 and (np.diff(blocked) > 0).all(), "wrong mask")
    return raw, blocked


def owner_rows(panel):
    owners = [int(uid.split(":")[1]) for uid in panel["uid"]]
    keys = dict(pl.read_parquet(DATA / "splits/queries.parquet", columns=["mol_id", "spectra"]).iter_rows())
    originals = [keys[owner] for owner in owners]
    ids = pl.Series("scan", np.concatenate(originals), dtype=pl.UInt32)
    require(len(ids) == ids.n_unique() == 2053, "unexpected original scans")
    columns = ["scan", "lib", "domain", "adduct", "n_peaks", "precursor_mz"]
    rows = []
    for path in [DATA / "corpus/spectra_store/meta.parquet", checked(STORE / "meta.parquet", RAW)]:
        rows.append(
            pl.scan_parquet(path, row_index_name="scan")
            .filter(pl.col("scan").is_in(ids.implode()))
            .select(*columns)
            .sort("scan")
            .collect()
        )
    require(len(rows[0]) == len(ids) and rows[0].equals(rows[1]), "incompatible provenance spaces")
    labels = dict(rows[0].select("scan", "lib").iter_rows())
    return originals, [{labels[r] for r in scans} for scans in originals]


def independent(lib, rows, excluded_libs):
    return np.asarray([lib.lib_names[lib.spec_lib[r]] not in excluded_libs for r in rows], dtype=bool)


def exact_rows(lib, key):
    return np.concatenate([lib.spectra_of(key, neg) for neg in [False, True]])


def available(lib, key, q, source_libs, own_ids, *, blocked=None):
    """Count increasingly strict subsets. Potential references never enter the query scorer."""
    rows = exact_rows(lib, key)
    own = np.isin(lib.spec_orig_row[rows], own_ids)
    extra = rows[~own]
    # Per-question copy policy for Arm A. Check against *all* acquired scans.
    keep = ~ref.is_query_copy_mask(lib, q, extra) if blocked is None else ~blocked[extra]
    valid = extra[keep]
    aligned = valid[np.isin(lib.is_neg[valid], q.neg)]
    cross = aligned[independent(lib, aligned, source_libs)]
    return dict(
        staged=bool(len(rows)),
        own=bool(own.any()),
        extra=bool(len(extra)),
        extra_polar=bool(np.isin(lib.is_neg[extra], q.neg).any()),
        between_libraries=bool(independent(lib, extra, source_libs).any()),
        remaining=bool(len(valid)),
        polarity=bool(len(aligned)),
        independent=bool(len(cross)),
        window=bool(len(cross) and _window(lib, q, cross).any()),
    )


def _window(lib, q, rows):
    same_mode = q.neg[:, None] == lib.is_neg[rows]
    match = np.abs(q.pmz[:, None] - lib.precursor_mz[rows]) <= q.pmz[:, None] * ref.TOL_PPM * 1e-6
    return np.any(same_mode & match, axis=0)


def grade_inventory(lib):
    from casmi.v32.retrieval import bag_to_reflib_scans

    raw, blocked = inputs()
    hidden = np.zeros(lib.n_spec, bool)
    hidden[blocked] = True
    panel = population(DATA)
    require(panel["id"].to_list() == [bag.molecule_id for bag in raw], "wrong arrival order")
    own, labs = owner_rows(panel)
    acquired = np.isin(lib.spec_orig_row, np.concatenate(own))
    require(hidden[acquired].all(), "exposed original acquisition")
    table = {}
    for bag, key, group, rows, pools in zip(
        raw, panel["truth_key"], panel["v13_cls"], own, labs, strict=True
    ):
        q = ref.prepare(bag_to_reflib_scans(bag))
        record = available(lib, key, q, pools, rows, blocked=hidden)
        require(group == "C1" or not record["remaining"], "unmasked truth key")
        table.setdefault(group, Counter()).update(n=1, **record)
    return dict(orig_rows=int(acquired.sum()), census=table)


def staged_alternatives(lib):
    """How many of the original .9422 disjoint-energy choices are in the staged array?"""
    rows = pl.read_parquet(checked(source.OUT / "replicates.parquet", REPEATS))
    pairs = pl.read_parquet(checked(source.PAIRS, source.PAIR_SHA))
    target = source.roles(pairs).target
    require(target[rows["pair"].to_numpy()].all(), "wrong alternate role")
    result = {}
    for label, part in (("all", rows), ("near", rows.filter(pl.col("similarity") >= 0.5))):
        for arm in ("energy", "external", "single"):
            view = part.filter((pl.col("arm") == arm) & ~pl.col("copy"))
            matched = np.isin(view["alternate"].to_numpy(), lib.spec_orig_row)
            values = view["margin"].to_numpy()
            successes = np.where(np.abs(values) <= 1e-8, 0.5, (values > 0).astype(float))
            both = matched if arm == "single" else np.repeat(matched.reshape(-1, 2).all(1), 2)
            result[label + "_" + arm] = dict(
                pairs=view["pair"].n_unique(),
                endpoints=len(matched),
                present=int(matched.sum()),
                complete=view.filter(both)["pair"].n_unique(),
                single=float(successes[both].mean()) if both.any() else None,
            )
    return result


def physical_scans():
    """Resolve signed development scan IDs back to the original measurements."""
    arrays = []
    for key in ("peak_off", "mz", "intensity"):
        a = np.load(STORE / (key + ".npy"), mmap_mode="r")
        random_access(a)
        arrays.append(a)
    arrays.append(
        pl.read_parquet(STORE / "meta.parquet", columns=["precursor_mz"])["precursor_mz"].to_numpy()
    )
    return arrays


def as_scan(arrays, j, neg):
    off, mz, intensity, pmz = arrays
    sl = slice(off[j], off[j + 1])
    return ref.Scan(mz[sl], intensity[sl], float(pmz[j]), bool(neg))


def raw_and_clean(scans):
    from casmi.v32.input import sanitize_scan

    raw, clean = [], []
    for q in scans:
        row = dict(
            ms2_mzs=q.mz.tolist(),
            ms2_normalized_intensities=q.intensity.tolist(),
            precursor_mz=q.precursor_mz,
            adduct="[M-H]-" if q.is_neg else "[M+H]+",
        )
        x = sanitize_scan(row)
        raw.append(ref.Scan(x.raw_mzs, x.raw_ints, q.precursor_mz, q.is_neg))
        clean.append(ref.Scan(x.clean_mzs, x.clean_ints, q.precursor_mz, q.is_neg))
    return raw, clean


def forced(matches, flags):
    pos = 0
    for group in matches:
        if flags[pos : pos + len(group)].all():
            return True
        pos += len(group)
    return False


def retained_exact(lib, key, templates, sketches):
    """Match the actual compact templates to their exact physical reference payloads."""
    rows = exact_rows(lib, key)
    offset, mz, intensity = sketches
    found = []
    for ts in templates:
        indices = rows[lib.precursor_mz[rows] == ts["precursor_mz"]]
        match = []
        for j in indices:
            sl = slice(offset[j], offset[j + 1])
            if np.array_equal(mz[sl], ts["mz"]) and np.array_equal(intensity[sl], ts["intensity"]):
                match.append(j)
        if match:
            found.append(np.array(match, np.int64))
    return found


def development(lib):
    import torch

    from scripts.v33.blind_split import SLATES
    from scripts.v33.verify_blind_split import ARM_A_SHA256, _check_hash, _check_shards

    # Check only the dedicated development shards. No other fold files, ranks or model outputs.
    root = DATA / "tmp/v33_blind_20261211"
    split = json.loads(checked(root / "manifest.json", ARM_A_SHA256).read_bytes())
    shards = sorted((root / "dev").glob("*.pt"))
    _check_shards(shards, split["dev_sha256"], "development")
    expected = [i for i in split["retained_owners"] if split["roles"][str(i)] == "dev"]
    require(len(set(expected)) == 2951, "wrong development scope")
    roster = SLATES / "owners_selected.parquet"
    _check_hash(roster, split["inputs_sha256"][str(roster)])
    admitted = (
        pl.scan_parquet(roster)
        .filter(pl.col("mol_id").is_in(expected) & (pl.col("fold_id") == 0))
        .select("mol_id", "key", "regime", "bag_scan_ids", "is_timstof")
        .collect()
    )
    require(len(admitted) == len(expected), "unknown development owner")
    observed = (
        pl.scan_parquet(checked(STORE / "meta.parquet", RAW), row_index_name="scan")
        .filter(pl.col("scan").is_in(admitted["bag_scan_ids"].explode(empty_as_null=False).implode()))
        .select("scan", "mol_id", "mode", "lib")
        .collect()
    )
    source_info = {i: (m, pol == "negative", lab) for i, m, pol, lab in observed.iter_rows()}
    owners = {r["mol_id"]: r for r in admitted.iter_rows(named=True)}
    bank = physical_scans()
    sketch_root = DATA / "cache/reflib_v2_v10_sketches"
    sketches = [
        np.load(sketch_root / (k + ".npy"), mmap_mode="r") for k in ("spec_off", "peak_mz", "peak_in")
    ]
    require(len(sketches[0]) == lib.n_spec + 1, "unpaired sketches")
    for a in sketches:
        random_access(a)
    census = {}
    for path in shards:
        shard = torch.load(path, map_location="cpu", weights_only=False)
        for b, m in zip(shard["bags"], shard["bag_meta"], strict=True):
            oid = int(b["owner_id"])
            d = owners.pop(oid)
            regime = d["regime"]
            require(
                int(m["owner_id"]) == oid and b["fold_id"] == 0 and regime == m["regime"],
                "owner or regime mismatch",
            )
            ids = d["bag_scan_ids"]
            require(all(source_info[j][0] == oid for j in ids), "wrong scan ID space")
            scans = [as_scan(bank, j, source_info[j][1]) for j in ids]
            q = ref.prepare(scans)
            labs = {source_info[j][2] for j in ids}
            key = m["metric_keys"][b["target"]]
            require(len(key) == 14 and bool(m["is_true"][b["target"]]), "invalid positive")
            record = available(lib, key, q, labs, ids)
            matches = retained_exact(lib, key, b["templates"] or [], sketches)
            hits = np.concatenate(matches) if matches else np.array([], np.int64)
            copies = ref.is_query_copy_mask(lib, q, hits)
            collision = np.isin(lib.spec_orig_row[hits], ids)
            if len(hits):
                raw, clean = raw_and_clean(scans)
                for mode, acquisitions in (
                    ("raw", raw),
                    ("raw4", raw[:4]),
                    ("clean", clean),
                    ("clean4", clean[:4]),
                ):
                    flags = ref.is_query_copy_mask(lib, ref.prepare(acquisitions), hits)
                    record[mode + "_forced_copy"] = forced(matches, flags | collision)
                    record[mode + "_possible_nonown_copy"] = bool((flags & ~collision).any())
                    record[mode + "_only_copy"] = bool((flags | collision).all())
            record.update(
                c1=bool(m["is_c1"]),
                key_alias=d["key"] != key,
                supplied=bool(b["templates"]),
                exact_payload=bool(len(hits)),
                independent_payload=bool(independent(lib, hits, labs).any()),
                own_payload=bool(collision.any()),
                forced_own=any(np.isin(lib.spec_orig_row[ix], ids).all() for ix in matches),
                possible_copy=bool(copies.any()),
                independent_clean=bool(independent(lib, hits[~(copies | collision)], labs).any()),
            )
            for cell in [regime, "all", "timsTOF" if d["is_timstof"] else "other"]:
                census.setdefault(cell, Counter()).update(n=1, **record)
        del shard
    require(not owners, "missing development owner")
    return census


def main():
    from casmi.usage import process

    lib = library()
    result = {}
    for label, func in (
        ("alternatives", staged_alternatives),
        ("policy", grade_inventory),
        ("dev", development),
    ):
        result[label] = func(lib)
        print(json.dumps({label: result[label], "usage": process()}, allow_nan=False), flush=True)
    result["usage"] = process()
    ROOT.mkdir(exist_ok=True)
    (ROOT / "inventory.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
