"""Count protected TRAIN reciprocal isomers and reference/catalogue exposure."""

from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.receipt import file_digest

AREA = Path("data/tmp/c2rank_20261119")
SPLIT = Path("data/tmp/hardneg_20261120/c2/draw_split")
REGISTRY = SPLIT / "c2rank/allowed_bags.parquet"
CORPUS = Path("data/corpus/spectra.parquet")
LIBRARY = Path("data/library")
CATALOGUE = Path("data/kaggle/assets/data/db/structures.parquet")
PACK = Path("data/aligned/wpack2")
OUT = AREA / "protected_blocker_pair_supply.json"


def mirror_veto():
    split = json.loads((SPLIT / "split.json").read_text())
    group_path, = [Path(p) for p in split["inputs"] if p.endswith("/group.npy")]
    fields = ("group", "a", "b", "n", "dmz", "icos", "dprec", "same_mode")
    paths = {f: group_path.with_name(f"{f}.npy") for f in fields}
    for p in paths.values():
        assert file_digest(p) == split["inputs"][str(p)]
    table = {k: np.load(p, mmap_mode="r") for k, p in paths.items()}
    eligible = ((table["n"] >= 1) & (table["n"] < 4) & (table["dmz"] <= .001)
                & (table["icos"] >= .99) & (table["dprec"] <= 1.5) & table["same_mode"])
    sparse = defaultdict(set)
    for a, b in zip(table["a"][eligible].tolist(), table["b"][eligible].tolist(), strict=True):
        sparse[a].add(b)
        sparse[b].add(a)
    return table["group"], sparse, paths.values()


def exposed_owners(bags, query_metadata, group, sparse):
    meta = LIBRARY / "spectra_store/meta.parquet"
    structs = LIBRARY / "structures.parquet"
    lib = pl.read_parquet(meta, columns=["mol_id", "lib"]).with_row_index("scan")
    assert len(lib) == len(group)
    identities = (pl.scan_parquet(structs).select("mol_id", truth_key="key")
                  .join(bags.lazy().select("truth_key"), on="truth_key", how="semi").collect())
    references = lib.join(identities, on="mol_id", how="inner")
    reference = defaultdict(list)
    for key, lib_name, scan in references.select("truth_key", "lib", "scan").iter_rows():
        reference[key].append((lib_name, scan))
    present = set(pl.scan_parquet(CATALOGUE).select(truth_key="ik14")
                  .join(bags.lazy().select("truth_key"), on="truth_key", how="semi")
                  .collect(engine="streaming")["truth_key"])
    query_libraries = {key: set(libraries) for key, libraries in query_metadata.group_by("truth_key")
                       .agg(pl.col("lib").unique()).iter_rows()}
    strata = {}
    for key, scans in bags.select("truth_key", "spectra").iter_rows():
        rich = set(group[scans])
        sparse_ids = set().union(*(sparse.get(s, ()) for s in scans))
        outside = any(other not in query_libraries[key] and group[scan] not in rich and scan not in sparse_ids
                      for other, scan in reference[key])
        strata[key] = ("C1_like" if outside else "C2_like" if key in present
                       else "catalogue_exact_key_absent")
    return strata, (meta, structs, CATALOGUE)


def known(value):
    return (value or "").strip().lower() not in {
        "", "unknown", "unk", "n/a", "na", "unspecified", "not specified", "null", "other",
    }


def formula_pairs(bags, scans, roles, seq, group, sparse):
    cells = defaultdict(set)
    eligible = defaultdict(set)
    all_rows, energy = {}, np.load(PACK / "s_ce.npy", mmap_mode="r")
    for role, formula, key, acquisition in bags.select("role", "hill_formula", "truth_key", "spectra").iter_rows():
        cells[role, formula].add(key)
        all_rows[key] = acquisition
    for role, formula, key, collection, inst, adduct, mode, units, ce, pointer in scans.select(
            "role", "hill_formula", "truth_key", "lib", "instrument", "adduct", "mode", "ce_units", "ce", "pack_rows"
    ).iter_rows():
        units = (units or "").strip().lower()
        first = float(np.asarray(energy[pointer]).flat[0])
        if (all(known(v) for v in (collection, inst, adduct, mode)) and units in {"ev", "v", "nce"}
                and ce and np.isfinite(ce).all() and np.isfinite(first)):
            # Keep the ordered CE vector and explicitly check the model-visible first value.
            eligible[role, formula, collection, inst.strip().lower(), adduct, mode, units, tuple(ce), first].add(key)

    rich = {key: set(group[acqs]) for key, acqs in all_rows.items()}
    near = {key: set().union(*(sparse.get(s, ()) for s in acqs)) for key, acqs in all_rows.items()}
    reports = []
    for tier, blocks in (("same_formula", cells), ("matched_ordered_acquisition", eligible)):
        by_formula = defaultdict(set)
        for (role, formula, *_), keys in blocks.items():
            for a, b in combinations(sorted(keys), 2):
                if tier != "same_formula" and (rich[a] & rich[b] or near[a].intersection(all_rows[b])):
                    continue
                by_formula[role, formula].add((a, b))
        for role in ("fit", "control"):
            grouped = defaultdict(list)
            source = defaultdict(list)
            for (r, f), pairs in by_formula.items():
                if r != role:
                    continue
                for a, b in pairs:
                    record = (f, a, b)
                    grouped["/".join(sorted((roles[a], roles[b])))].append(record)
                    source["/".join(sorted((seq[a], seq[b])))].append(record)
                    grouped["all"].append(record)
            for axis, kinds in (("reference_catalogue", grouped), ("source", source)):
                for kind, records in sorted(kinds.items()):
                    reports.append({"tier": tier, "role": role, "axis": axis, "class": kind,
                                    "pairs": len(records), "formulas": len({f for f, _, _ in records}),
                                    "owners": len({key for _, a, b in records for key in (a, b)})})
    return reports


def run():
    seal_path = REGISTRY.with_name("split.json")
    seal = json.loads(seal_path.read_text())
    assert file_digest(REGISTRY) == seal["outputs"]["allowed_bags"]
    bags = pl.read_parquet(REGISTRY)
    assert len(bags) == bags["truth_key"].n_unique() == 8542
    assert bags.group_by("hill_formula").agg(pl.col("role").n_unique())["role"].max() == 1
    assert bags["external_split"].unique().to_list() == ["TRAIN"]
    indexed = (bags.select("mol_id", "mol", "role", "hill_formula", "truth_key", "spectra", "pack_rows")
               .explode("spectra", "pack_rows", empty_as_null=True).rename({"spectra": "corpus_row"}))
    metadata = (pl.scan_parquet(CORPUS).with_row_index("corpus_row")
                .select("corpus_row", "mol_id", "lib", "instrument", "adduct", "mode", "ce", "ce_units")
                .join(indexed.lazy(), on=["corpus_row", "mol_id"], validate="1:1").collect())
    pack = pl.read_parquet(PACK / "spectra.parquet", columns=["spec_id", "mol", "role"])
    ptr = metadata["pack_rows"].to_numpy()
    assert len(indexed) == len(metadata) == 44252
    np.testing.assert_array_equal(pack["spec_id"].to_numpy()[ptr], metadata["corpus_row"])
    np.testing.assert_array_equal(pack["mol"].to_numpy()[ptr], metadata["mol"])
    assert (pack["role"].to_numpy()[ptr] & 1).all()
    group, sparse, paths = mirror_veto()
    strata, exposure_paths = exposed_owners(bags, metadata, group, sparse)
    source = dict(bags.select("truth_key", pl.when("e180").then(pl.lit("E180"))
                             .otherwise(pl.lit("other")).alias("source")).iter_rows())
    counts = formula_pairs(bags, metadata, strata, source, group, sparse)
    assert {r["role"] for r in counts if r["tier"] == "matched_ordered_acquisition"} == {"fit", "control"}
    return {"registry_owners": len(bags), "scans": len(metadata), "counts": counts,
            "owner_proxy_counts": dict(Counter(strata.values())),
            "exposure_note": "TRAIN owners have no assigned C1/C2/C3. C1_like requires a different collection with a non-mirror exact-key reference; C2_like is remaining exact released catalogue ik14 membership. Exact-key absence does not verify C3 or exclude aliases.",
            "note": "Strict count filters full owner rich/sparse mirror contact. Joint fit/control selection and literal token eligibility remain to be sealed.",
            "sources": {str(p): file_digest(p) for p in
                        (REGISTRY, seal_path, CORPUS, PACK / "spectra.parquet", PACK / "s_ce.npy",
                         *paths, *exposure_paths)}}


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report["usage"] = scope.report()
    with OUT.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "sources"}))
