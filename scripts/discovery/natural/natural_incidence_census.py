"""Training custody for a pre-mask incidence report. No held observations or retrieval events."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery.far_panel import DATA, OPEN, OPEN_SHA, PARENT, ROOT
from scripts.discovery.far_panel_release import POPULATION
from scripts.discovery.far_panel_replay import LARGE, RELEASE, larger
from scripts.discovery.lineage import CORPUS, PACK
from scripts.discovery.lineage_core import check
from scripts.v33.masked_policy import DATASET, curated, hits, skeleton_candidates

OUT = DATA / "tmp/discovery_natural_incidence_20261211"
EPOCH = DATA / "cache/forward_v6_libopen2_epoch_v3_clean_b4"
FOLDS = DATA / "tmp/v33_joint_bags_20261211/foldA_pretrain_truth_ik14.txt"
FILTER = Path("runs/isorefine/v11_distill_real_ls0/v4_clean_filter.npz")
ISOMERS = DATA / "e2s/isomers"
CATALOGUE = PARENT / "inputs/catalogue.json"
PINS = {
    FOLDS: "c30fe0bad327233ebf39119678df96ccab2ba24701b58f80a4ef0e98387c027b",
    FILTER: "1ad0029d6cbdbf642be237c7405adb9a75c80fec97b5b1f061e53d6b722bf38d",
    EPOCH / "scan_meta.parquet": "80be29fb381c724a76a1762654f82224b2784e51d162e5a5aee10f5f719841ce",
    EPOCH / "build_report.json": "07b7b05de94d4bab2759313c48c6108c960bb3b689eb7c0f951f924c836f753a",
    ISOMERS / "skel.npy": "286f135579d97c9acee6f7735cc25bbc9d5138616d467bd4bdb77b7bef0b9c02",
    CATALOGUE: "4119f38aba5dd2178bb5f99496c0cd2e2bb03ac43be517e11ad0b59519dead7f",
    OPEN: OPEN_SHA,
    ROOT / "large.json": LARGE,
    ROOT / "population.json": POPULATION,
}


def signed(path: Path) -> Path:
    return checked(path, PINS[path])


def fold_projection(owners, scans, scan_ok, owner_ok, common):
    """Intersect by recording row and require an exact owner match across releases."""
    index = scans["mol"].to_numpy()
    check(len(index) == len(scan_ok) and len(owners) == len(owner_ok), "incompatible role shapes")
    check(index.min() >= 0 and index.max() < len(owners), "invalid pack pointer")
    chosen = np.flatnonzero(scan_ok & owner_ok[index])
    recorded = pl.DataFrame(
        {
            "scan_id": scans["spec_id"].gather(chosen).cast(pl.UInt32),
            "mol_id": owners["mol_id"].gather(index[chosen]),
        }
    )
    paired = common.join(recorded, on="scan_id", how="inner", validate="1:1")
    check(paired["mol_id"].equals(paired["mol_id_right"]), "mismatched acquisition owner")
    return paired.drop("mol_id_right")


def projection():
    masks = larger()
    audit = json.loads(signed(ROOT / "large.json").read_bytes())
    history = json.loads(signed(EPOCH / "build_report.json").read_bytes())
    for key in ("h2_mask", "h2_alias_closure", "v4", "contradictory_scan"):
        check(history[key + "_leak_check"] == 0, "unclean epoch")

    def read(name):
        return checked(DATA / name, audit["bindings"][name])

    fold = signed(FOLDS).read_text().splitlines()
    check(len(set(fold)) == len(fold) == 121058, "unexpected training whitelist")
    eligible = (
        pl.scan_parquet(signed(OPEN))
        .filter(pl.col("key").is_in(fold))
        .select("mol_id", "key", "train_ik14s", "libs", "smiles")
        .collect()
    )
    check(len(eligible) == eligible["key"].n_unique() == len(fold), "unresolved training key")
    pool = (
        pl.scan_parquet(signed(EPOCH / "scan_meta.parquet"))
        .filter(pl.col("mol_id").is_in(eligible["mol_id"].implode()))
        .select("scan_id", "mol_id", "lib", "domain", "adduct")
        .collect()
    )
    check(pool["mol_id"].n_unique() == len(fold), "incomplete training acquisition map")
    counts = {"clean_epoch_scans": history["totals"]["scans"], "fold23": len(fold), "fold23_scans": len(pool)}
    owners = pl.read_parquet(read(PACK + "molecules.parquet"), columns=["mol_id", "key"])
    scans = pl.read_parquet(read(PACK + "spectra.parquet"), columns=["mol", "spec_id"])
    with np.load(signed(FILTER)) as z:
        real, rows, off = z["mols"], z["rows"], z["off"]
    check(len(rows) == 1557350 and len(real) == 237795, "V4 eligibility changed")
    check(np.array_equal(scans["mol"].to_numpy()[rows], np.repeat(real, np.diff(off))), "V4 alignment")
    clean = np.zeros(len(scans), bool)
    clean[rows] = True
    check(np.isin(scans["mol"].to_numpy()[clean], real).all(), "invalid V4 owner")
    selected = fold_projection(owners, scans, masks["scan"] & clean, masks["measured"], pool)
    counts.update(v4_scans=len(rows), large_scans=int(masks["scan"].sum()), joint_scans=len(selected))
    frame = eligible.join(selected, on="mol_id", how="semi").sort("mol_id")
    corrected = (
        pl.scan_parquet(read(CORPUS))
        .filter(pl.col("mol_id").is_in(frame["mol_id"].implode()))
        .select("mol_id", "metric_key", "key", "smiles")
        .collect()
    )
    physical = (
        frame.join(corrected, on=["mol_id", "key", "smiles"], validate="1:1")
        .join(owners.rename({"key": "metric_key"}), on=["mol_id", "metric_key"], validate="1:1")
        .sort("mol_id")
    )
    check(len(frame) == len(physical), "wrong drawing or supervised identity")
    counts["joint_owners"] = len(frame)
    meta = pl.scan_parquet(read("corpus/spectra_store/meta.parquet")).with_row_index("scan_id")
    meta = (
        meta.filter(pl.col("scan_id").is_in(selected["scan_id"].implode())).select(selected.columns).collect()
    )
    check(meta.sort("scan_id").equals(selected.sort("scan_id")), "recording provenance")
    return physical, selected, counts, audit["bindings"]["corpus/spectra_store/meta.parquet"]


def reference_closure(groups, left, right):
    """Close through reference aliases. Both ends of every *catalogue* edge already prove presence."""
    check(left.shape == right.shape, "unaligned aliases")
    changed = (left != right) & (left != b"") & (right != b"")
    adjacency = defaultdict(set)
    for x, y in zip(left[changed].tolist(), right[changed].tolist(), strict=True):
        adjacency[x].add(y)
        adjacency[y].add(x)
    closed = []
    for group in groups:
        keys = {k.encode("ascii") for k in group}
        frontier = list(keys)
        while frontier:
            other = adjacency.get(frontier.pop(), set()) - keys
            keys.update(other)
            frontier.extend(other)
        check(keys and all(len(k) == 14 and k.isalpha() and k.isupper() for k in keys), "invalid key")
        closed.append(keys)
    return closed


def clean_identities(groups, denied):
    """Refuse every owner in a shared alias component or panel collision."""
    seen = {}
    keep = np.ones(len(groups), bool)
    for i, keys in enumerate(groups):
        keep[i] = keys.isdisjoint(denied)
        for key in keys:
            first = seen.setdefault(key, i)
            if first != i:
                keep[i] = keep[first] = False
    return keep


def matches(columns, wanted):
    result = set()
    for column in columns:
        result.update(column[hits(column, wanted)].tolist())
    return result


def skeleton_uncertainty(smiles):
    """Bound unrecorded tautomer aliases by a necessary condition on the drawn skeleton."""
    if not len(smiles):
        return np.zeros(0, bool), ""
    digests = DigestStore()
    digests.check()
    resolved = smiles.to_frame().join(
        graph_cache().found(smiles), on="smiles", how="left", validate="m:1", maintain_order="left"
    )
    ix = resolved["row"]
    check(not ix.null_count() and ix.max() < len(digests), "unresolved structure id")
    sk = digests.skeleton[ix.to_numpy()]
    db = np.load(signed(ISOMERS / "skel.npy"), mmap_mode="r")
    potential = skeleton_candidates(db, np.unique(sk))
    return np.isin(sk, db[potential]), receipt.frame_digest(pl.DataFrame({"sk": sk}))


def annotate(fit, scans):
    pins = json.loads(signed(CATALOGUE).read_bytes())["sha256"]

    def array(name):
        prefix = "isomers" if name in ("ik14", "key") else "reflib"
        folder = ISOMERS if prefix == "isomers" else DATASET / "reflib_v2"
        return np.load(checked(folder / f"{name}.npy", pins[f"{prefix}/{name}.npy"]), mmap_mode="r")

    aliases = fit.select(pl.concat_list("key", "metric_key", "train_ik14s").list.drop_nulls()).to_series()
    groups = reference_closure(aliases.to_list(), array("mol_ik14"), array("mol_metric_key"))
    panel = json.loads(signed(ROOT / "population.json").read_bytes())
    held = (
        pl.scan_parquet(checked(ROOT / "population.parquet", panel["population"]["sha256"]))
        .filter(pl.col("selected"))
        .select("closure")
        .collect()
    )
    check(len(held) == 739, "wrong exclusion set")
    denied = {k.encode() for k in held["closure"].explode(empty_as_null=False)}
    keep = clean_identities(groups, denied)
    groups = [g for g, ok in zip(groups, keep, strict=True) if ok]
    wanted = set().union(*groups)
    check(denied.isdisjoint(wanted), "held alias in fit")
    fit = fit.filter(pl.Series(keep))
    raw = matches([array("ik14")], wanted)
    sparse = matches([array("key")], wanted)
    extra = set()
    for key, table in (("curated_prior", "curated_prior"), ("curated_missing", "curated_missing_structures")):
        extra.update(matches(curated(checked(DATASET / f"{table}_v2.parquet", pins[key])), wanted))
    db = raw | sparse
    available = db | extra
    missing = np.array([g.isdisjoint(available) for g in groups])
    maybe = np.zeros(len(fit), bool)
    maybe[missing], sk_hash = skeleton_uncertainty(fit["smiles"].filter(pl.Series(missing)))
    history = {
        "shared_or_vetoed_alias": int((~keep).sum()),
        "alias_keys": len(wanted),
        "raw_present": sum(not g.isdisjoint(raw) for g in groups),
        "sparse_extra": sum(g.isdisjoint(raw) and not g.isdisjoint(sparse) for g in groups),
        "curated_extra": sum(g.isdisjoint(db) and not g.isdisjoint(extra) for g in groups),
        "skeletons": sk_hash,
    }
    records = scans.group_by("mol_id").agg(pl.col("scan_id").sort().alias("rows"))
    frame = fit.select(
        "mol_id",
        pl.col("libs").list.eval(pl.element().str.contains("gnps")).list.any().alias("gnps"),
        pl.col("libs").list.eval(pl.element().str.contains("enveda")).list.any().alias("enveda"),
        pl.Series("missing", missing),
        pl.Series("ambiguous", maybe),
    ).join(records, on="mol_id", validate="1:1", maintain_order="left")
    check(len(frame) == len(fit) and not any(frame.null_count().row(0)), "unresolved fit")
    return frame, history


def census(table):
    absent = table.filter("missing")
    return {
        "owners": len(table),
        "scans": int(table["rows"].list.len().sum()),
        "absences": len(absent),
        "absent_scans": int(absent["rows"].list.len().sum()),
        "ambiguous_absences": int(absent["ambiguous"].sum()),
    }


def run():
    check(not OUT.exists(), "choose a new output root")
    scope = usage.Scope()
    owners, scans, counts, meta = projection()
    print(counts, flush=True)
    table, lookup = annotate(owners, scans)
    check(
        len(table)
        == lookup["raw_present"] + lookup["sparse_extra"] + lookup["curated_extra"] + table["missing"].sum(),
        "inconsistent membership",
    )
    support = {"all": census(table)}
    for name, where in {
        "outside_gnps": ~pl.col("gnps"),
        "outside_both": ~pl.col("gnps") & ~pl.col("enveda"),
        "gnps": pl.col("gnps"),
        "enveda": pl.col("enveda"),
        "both": pl.col("gnps") & pl.col("enveda"),
    }.items():
        support[name] = census(table.filter(where))
    by_library = {}
    accepted = table.select("mol_id", "missing", "ambiguous").join(scans, on="mol_id")
    for lib in sorted(accepted["lib"].unique()):
        sub = (
            accepted.filter(pl.col("lib") == lib)
            .group_by("mol_id")
            .agg("scan_id", pl.first("missing", "ambiguous"))
        )
        by_library[lib] = census(sub.rename({"scan_id": "rows"}))
    OUT.mkdir()
    path = OUT / "eligible.parquet"
    table.write_parquet(path)
    report = {
        "release": RELEASE,
        "inputs": {str(k): v for k, v in PINS.items()},
        "meta": meta,
        "eligibility": receipt.file_digest(path),
        "projection": counts,
        "lookup": lookup,
        "support": support,
        "by_library": by_library,
        "script": receipt.file_digest(Path(__file__)),
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(OUT / "census.json", report)
    print(support, by_library, lookup, report["process"], flush=True)


if __name__ == "__main__":
    run()
