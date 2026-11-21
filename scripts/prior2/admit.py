"""Bind prior donors and controls to a whole-source, identity and family exclusion."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi import receipt, usage
from casmi.cache import CACHE, FingerprintCache, cached_values
from casmi.chem import _morgan_bits_chunk, pack_morgan
from casmi.data.held_panels import CLEAN_SERIES, PANELS, SERIES, SCAFFOLDS, WHOLE_SOURCE, exclusion
from casmi.e2s.isomers import LOTUS, RADICAL, IsomerStore
from casmi.prior2.families import FamilyIndex
from casmi.roster import TRAIN_EXCLUDE
from casmi.structure.digests import DigestStore, _code_digest
from casmi.structure.graph import graph_cache

RING_LABEL = r"%\(\d+\)|%\d{2}|\d"


def multicycle(column):
    return pl.col(column).str.replace_all(r"\[[^\]]*\]", "").str.count_matches(RING_LABEL) >= 4


def scaffold_chunk(smiles):
    RDLogger.DisableLog("rdApp.*")
    result = []
    for spelling in smiles:
        mol = Chem.MolFromSmiles(spelling)
        if mol is None:
            result.append((None,))
            continue
        Chem.RemoveStereochemistry(mol)
        try:
            core = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), isomericSmiles=False)
        except (RuntimeError, ValueError):
            core = None
        result.append((core,))
    return result


def scaffold_values(data, drawings, workers):
    return cached_values(
        data / "cache" / CACHE.name / "murcko_scaffolds_stereo_free",
        drawings, scaffold_chunk, {"scaffold": pl.String}, workers, chunk=1024,
    )


def row_witnesses(data, digest, smiles, workers):
    graph = graph_cache(data / "cache")
    wanted = pl.DataFrame({"smiles": smiles})
    found = graph.found(wanted["smiles"]).filter(pl.col("row") < len(digest))
    lookup = wanted.join(found, on="smiles", how="left", maintain_order="left")
    missing = lookup["row"].is_null().to_numpy()
    result = np.empty(len(smiles), dtype=np.uint64)
    result[~missing] = digest.skeleton[lookup["row"].drop_nulls().to_numpy()]
    if missing.any():
        from casmi.structure.skeleton import SKELETON

        fallback = cached_values(
            data / "cache" / CACHE.name / f"held_skeleton_{SKELETON}",
            lookup["smiles"].filter(pl.Series(missing)).to_list(),
            skeleton_chunk, {"skeleton": pl.UInt64}, workers,
        )
        result[missing] = (lookup.filter(pl.Series(missing)).join(
            fallback, on="smiles", validate="1:1", maintain_order="left"
        )["skeleton"].to_numpy())
    return result


def skeleton_chunk(smiles):
    from casmi.structure.skeleton import skeleton_digest

    return [(skeleton_digest(spelling),) for spelling in smiles]


def held_drawings(data, inputs):
    def read(name, columns, expected=None):
        digest = receipt.file_digest(data / name)
        if expected is not None and expected != digest["sha256"]:
            raise ValueError(f"held input changed: {name}")
        inputs[str(name)] = digest
        return pl.read_parquet(data / name, columns=columns)

    guard = exclusion(CLEAN_SERIES, data / "corpus", bench=data / "bench")
    corpus = read("corpus/structures.parquet", ["mol_id", "key", "smiles"])
    library = read("library/structures.parquet", ["key", "smiles"])
    series = []
    for arm in ("enveda", "np"):
        path = f"bench/{arm}-series/v1"
        manifest = json.loads((data / path / "manifest.json").read_text())
        series.append(read(f"{path}/queries.parquet", ["key"], manifest["outputs"]["queries.parquet"]["sha256"]))
    legacy_manifest = json.loads((data / "bench/v3/dev/binding.json").read_text())
    legacy = read("bench/v3/dev/queries.parquet", ["truth_key"],
                  legacy_manifest["outputs"]["queries.parquet"]["sha256"]).rename({"truth_key": "key"})
    whole = PANELS[WHOLE_SOURCE]
    relative_root = f"bench/series-guard/{WHOLE_SOURCE}"
    whole_receipt = json.loads((data / relative_root / "manifest.json").read_text())
    sources = read(
        f"{relative_root}/source-ledger.parquet", ["key", "normalized_smiles"],
        expected=whole_receipt["outputs"]["source-ledger.parquet"]["sha256"],
    ).rename({"normalized_smiles": "smiles"}).drop_nulls()
    whole_keys = read(f"{relative_root}/held-keys.parquet", ["key"], whole.keys[0][1])
    external_receipt = json.loads((data / "tmp/macro_20261120/panels/enveda_ext_freeze.json").read_text())
    external = read("splits/panel_enveda_ext_frozen.parquet", ["key"], external_receipt["frozen_sha256"]).unique()
    verified = "tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/enveda_verified.parquet"
    external_drawings = read(verified, ["key", "smiles"], external_receipt["inputs"][f"data/{verified}"])
    external_drawings = external_drawings.join(external, on="key", how="semi")
    anchors = pl.concat([*series, legacy, whole_keys, external]).unique()
    excluded = pl.concat([guard.keys.to_frame("key"), anchors]).unique()
    known = pl.concat([library, sources, external_drawings]).unique()
    held = excluded.join(known, on="key", how="left")
    if held["smiles"].null_count():
        raise ValueError(f"{held['smiles'].null_count()} excluded keys have no signed library or source drawing")

    known_cores = read(SCAFFOLDS[0].relative_to(SCAFFOLDS[0].parents[2]), ["mol_id", "key", "scaffold"], SCAFFOLDS[1])
    bench_cores = read("bench/series-guard/v2/held-scaffolds.parquet", ["scaffold"], PANELS[SERIES].scaffolds[0][1])
    eval_cores = (known_cores.join(anchors, on="key", how="semi").select("scaffold"))
    cores = pl.concat([bench_cores, eval_cores]).filter(multicycle("scaffold"))["scaffold"].unique()
    return held, anchors.join(known, on="key"), corpus, cores


def positive_rows(records, store):
    # The same LOTUS release populated the catalogue's standard-key flag.
    # Project only its physical rows and retain the indexed metric representative.
    blocks = []
    for lo in range(0, len(store), 1 << 22):
        flags = store.flags[lo:lo + (1 << 22)]
        blocks.append(lo + np.flatnonzero(flags & LOTUS))
    rows = np.concatenate(blocks)
    mapping = pl.DataFrame({
        "ik14": store.ik14[rows].astype("U14"), "tgroup": store.group_of(rows),
        "row": store.ident[rows].astype(np.int64),
    }).unique()
    return records.join(mapping, on=["ik14", "tgroup"], validate="m:1").drop("ik14").unique()


def bind_guard(data, out, store, workers, inputs):
    held, anchors, corpus, cores = held_drawings(data, inputs)
    held_spellings = held["smiles"].unique().sort().to_list()
    digests = DigestStore(graph_cache(data / "cache").root / f"digests_{_code_digest()}")
    skeletons = np.unique(row_witnesses(data, digests, held_spellings, workers))
    if np.any(skeletons == 0):
        raise ValueError("an excluded structure has no skeleton certificate")
    primary_anchors = anchors.join(corpus, on=["key", "smiles"], how="left").select("mol_id", "smiles").unique()
    measured = primary_anchors.filter(pl.col("mol_id").is_not_null())
    measured_fp = store.anchors.fp[measured["mol_id"].to_numpy()]
    keep = np.any(measured_fp != 0, axis=1)
    fp = [measured_fp[keep]]
    missing = pl.concat([
        primary_anchors.filter(pl.col("mol_id").is_null())["smiles"],
        measured["smiles"].filter(pl.Series(~keep)),
    ]).unique().sort()
    if len(missing):
        cache = FingerprintCache(data / "cache" / CACHE.name / "morgan2-2048",
                                 _morgan_bits_chunk, val_dtype=None)
        at = cache.rows(missing, workers=workers)
        ids, _, offsets = cache.arrays()
        fp.append(pack_morgan(ids, offsets, at))
        outside_cores = scaffold_values(data, missing.to_list(), workers).filter(multicycle("scaffold"))["scaffold"]
        cores = pl.concat([cores, outside_cores]).unique()
    reference = np.unique(np.concatenate(fp), axis=0)
    if not np.all(np.any(reference != 0, axis=1)):
        raise ValueError("a held family anchor has no fingerprint")
    np.save(out / "held-skeletons.npy", skeletons)
    np.save(out / "held-fp.npy", reference)
    cores.sort().to_frame("scaffold").write_parquet(out / "held-cores.parquet")
    return skeletons, reference, cores


def alias_pairs(store):
    offsets = np.asarray(store.group_off, dtype=np.int64)
    counts = np.diff(offsets) - store.group_rep
    groups = np.flatnonzero(counts)
    stop = offsets[groups + 1]
    count = counts[groups]
    start = np.cumsum(count) - count
    alias = np.repeat(stop - count - start, count) + np.arange(count.sum())
    return alias, store.ident[alias]


def guard_rows(data, store, rows, roles, masks, workers, packed_reader=None):
    # Read all catalogue spellings of each metric representative, even
    # when a chosen formula aliases the held structure under another key.
    alias, representatives = alias_pairs(store)
    take = np.isin(representatives, rows)
    physical = np.concatenate([rows, alias[take]])
    order = np.argsort(physical)
    physical = physical[order]
    owner = np.concatenate([np.arange(len(rows)), np.searchsorted(rows, representatives[take])])[order]

    skeletons, reference, cores = masks
    reasons = np.zeros(len(rows), dtype=np.uint8)
    role_veto = ((roles[physical] & TRAIN_EXCLUDE) != 0) | ((store.flags[physical] & RADICAL) != 0)
    np.bitwise_or.at(reasons, owner, role_veto.astype(np.uint8))
    alive = reasons[owner] == 0
    digests = store.skel[physical[alive]]
    equal = (digests == 0) | np.isin(digests, skeletons)
    np.bitwise_or.at(reasons, owner[alive], 2 * equal)

    alive = reasons[owner] == 0
    eligible = physical[alive]
    families = FamilyIndex.build(reference)
    owners = owner[alive]
    for lo in range(0, len(eligible), 1 << 16):
        hi = lo + (1 << 16)
        selected = eligible[lo:hi]
        packed = store.fp[selected] if packed_reader is None else packed_reader.take(selected)
        hits = ~np.any(packed, axis=1) | families.excludes(packed, workers)
        np.bitwise_or.at(reasons, owners[lo:hi], 4 * hits)

    alive = reasons[owner] == 0
    if not alive.any():
        return reasons
    # A candidate's Murcko core cannot have more cycles than its drawing.
    spellings = pl.DataFrame({"smiles": store.smiles(physical[alive])})
    has_ring = spellings.select(multicycle("smiles")).to_series()
    keys = spellings["smiles"].filter(has_ring)
    known = scaffold_values(data, keys.to_list(), workers)
    ring_cores = keys.to_frame().join(known, on="smiles", how="left", validate="m:1", maintain_order="left")
    bad = (pl.col("scaffold").is_null() | pl.col("scaffold").is_in(cores.implode()))
    np.bitwise_or.at(reasons, owner[alive][has_ring.to_numpy()], 8 * ring_cores.select(bad).to_series().to_numpy())
    return reasons


def build(data, census, out, workers):
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    info = json.loads((census / "census.json").read_text())
    role_path = "roster/v2/roles.npy"
    roles = np.load(data / role_path, mmap_mode="r")
    inputs = {"census": receipt.file_digest(census / "census.json"), role_path: receipt.file_digest(data / role_path)}
    meta_path = "e2s/isomers/meta.json"
    inputs[meta_path] = receipt.file_digest(data / meta_path)
    if info["inputs"][role_path] != inputs[role_path]:
        raise ValueError("role release differs from the census")
    if info["inputs"][meta_path] != inputs[meta_path] or roles.shape != store.flags.shape:
        raise ValueError("the catalogue differs from the census")
    for name in ("lotus-census.parquet", "measurement-census.parquet"):
        if receipt.file_digest(census / name) != info["outputs"][name]:
            raise ValueError(f"{name} differs from the census")
    lotus = positive_rows(pl.read_parquet(census / "lotus-census.parquet"), store)
    measured = (pl.read_parquet(census / "measurement-census.parquet")
                .filter(pl.col("lib").is_in(["massbank", "riken"]))
                .rename({"truth_row": "row"}))
    rows = np.union1d(lotus["row"].to_numpy(), measured["row"].to_numpy())
    masks = bind_guard(data, out, store, workers, inputs)
    decisions = guard_rows(data, store, rows, roles, masks, workers)
    ledger = pl.DataFrame({"row": rows, "veto": decisions})
    tables = {
        "guard-ledger.parquet": ledger,
        "lotus.parquet": lotus.join(ledger.filter(pl.col("veto") == 0), on="row", how="semi")
            .sort("tgroup", "row", "reference", "taxon"),
        "measurement.parquet": measured.join(ledger.filter(pl.col("veto") == 0), on="row", how="semi")
            .sort("lib", "tgroup", "row"),
    }
    for name, table in tables.items():
        table.write_parquet(out / name)
    return {
        "inputs": inputs,
        "outputs": {path.name: receipt.file_digest(path) for path in sorted(out.iterdir())},
        "lotus_supported": lotus["row"].n_unique(),
        "lotus_admitted": tables["lotus.parquet"]["row"].n_unique(),
        "measurement_supported": measured.group_by("lib").agg(pl.col("row").n_unique()).to_dicts(),
        "measurement_admitted": tables["measurement.parquet"].group_by("lib")
            .agg(pl.col("row").n_unique()).to_dicts(),
        "vetoes": {name: int(((decisions & bit) != 0).sum())
                   for name, bit in (("role", 1), ("skeleton", 2), ("morgan_family", 4), ("core", 8))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("census", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".admit-") as stage:
        staging = Path(stage)
        with usage.Scope(whole=True, interval=.05) as scope:
            result = build(args.data.resolve(), args.census, staging, args.workers)
        io = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
        receipt.write(staging / "admission.json", result | {
            "source": receipt.file_digest(Path(__file__)), "scope": scope.report(), "process": usage.process(),
            "read_bytes": int(io["read_bytes"]), "write_bytes": int(io["write_bytes"]),
        })
        staging.rename(args.out)


if __name__ == "__main__":
    main()
