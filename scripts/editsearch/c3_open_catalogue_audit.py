"""Audit signed allowed structure catalogues against measured C3 precursor windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.chem import formula_mass, formula_vector, hill, metric_keys, parse_formula
from casmi.compile_cache import grant
from casmi.data.catalogue_variants import FILENAME, FORMAT, METADATA
from casmi.data.corpus import build_structures
from casmi.e2s.isomers import COCONUT, LOTUS, PUBCHEM, IsomerStore
from casmi.eval.candidates import BUCKET, window_buckets
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_read import _truth_path
from scripts.editsearch.c3_macro_inputs import CORPUS_META, PPM, _neutral_masses
from scripts.editsearch.c3_neighbor import SIZES
from scripts.editsearch.c3_neighbor_w1 import C3, ISSUED, RECOVERY, _cohort, _native, w1_truths
from scripts.iso_rag.c1_census import checked, output, read
from scripts.iso_rag.source_audit import CATALOGUES, exact_hits
from scripts.iso_rag.source_structures import admitted

SLATES = Path("tmp/c3_macro_20261125/slates")
EXTERNAL = Path("tmp/iso_rag_20261124")
VARIANT_BASELINE = Path("tmp/iso_rag_20261125/variant-nomination")
PRIOR_RAW_DB = EXTERNAL / "open-source-c3-exact"
BAG = ["panel", "qid"]
WINDOW = [*BAG, "source", "formula", "mono", "abs_ppm", "drawings"]
IDENTITY = ["source", "smiles", "ik14", "metric_key", "formula"]
NATIVE = {"db_index": 0, "pubchem_index": PUBCHEM, "np_index": COCONUT | LOTUS}
METADATA_RELEASES = {
    "source-spectra-fast": ("massspecgym_v1", "massspecgym_v1_5", "gnps_nist14_matches",
                            "lipidmaps_standards", "enveda180"),
    "source-spectra-hmdb": ("hmdb_experimental",),
}
FAMILIES = {
    "coconut_union": ("coconut-2026-10", "coconut-2026-11"),
    "lipidmaps_union": ("lipidmaps", "lipidmaps-2026-11-24", "lipidmaps_standards"),
    "massspecgym_union": ("massspecgym_v1", "massspecgym_v1_5"),
    "hmdb_union": ("hmdb", "hmdb_experimental"),
}
SOURCE_FAMILIES = ("chebi", "coconut_union", "lipidmaps_union", "massspecgym_union", "hmdb_union",
                   "lotus", "npatlas", "gnps_nist14_matches")
EXTERNAL_SOURCES = (*CATALOGUES, *(name for names in METADATA_RELEASES.values() for name in names))
PUBLIC_SOURCES = tuple(name for name in EXTERNAL_SOURCES if name != "enveda180")
UNIONS = FAMILIES | {
    "open_structures": PUBLIC_SOURCES,
    "open_plus_enveda180": EXTERNAL_SOURCES,
    "db_live_index": ("db_index", "db_variants"),
    "db_plus_open": ("db_index", "db_variants", *PUBLIC_SOURCES),
}


def _formula_map(names: pl.Series) -> pl.DataFrame:
    result = []
    for name in names.drop_nulls().unique():
        if "+" in name or "-" in name:
            continue
        try:
            counts = parse_formula(name)
            if not counts.get("C") or any(n <= 0 for n in counts.values()):
                continue
            canonical = hill(counts)
            result.append((name, canonical, formula_mass(parse_formula(canonical))))
        except (KeyError, ValueError):
            continue
    return pl.DataFrame(result, schema={"reported": pl.String, "formula": pl.String, "mono": pl.Float64}, orient="row")


def _normalize(rows: pl.DataFrame, *, require_admission: bool) -> pl.DataFrame:
    formulae = _formula_map(rows["formula"])
    rows = rows.rename({"formula": "reported"}).join(formulae, on="reported", how="left", validate="m:1")
    if require_admission:
        rows = rows.filter(admitted())
    return (rows.drop("reported").select(*IDENTITY, "mono").with_columns(
        pl.when(pl.col("metric_key").str.contains(r"^[A-Z]{14}$")).then(pl.col("metric_key")).alias("metric_key")
    ).unique())


def _fill_missing_formulas(rows: pl.DataFrame, workers: int) -> pl.DataFrame:
    missing = rows.filter(pl.col("formula").is_null())
    if missing.is_empty():
        return rows
    drawings = missing.select(normalized_smiles="smiles").unique()
    structure = build_structures(drawings, workers).select(pl.col("normalized_smiles").alias("smiles"), "formula", "key")
    filled = (missing.drop("formula").join(structure, on="smiles", validate="m:1")
              .with_columns(metric_key=pl.coalesce("metric_key", "key")).select(rows.columns))
    return pl.concat([rows.drop_nulls("formula"), filled])


def load_sources(data: Path, workers: int) -> tuple[pl.DataFrame, dict]:
    base = data / EXTERNAL
    folder = base / "source-structures"
    meta = read(folder / "manifest.json")
    if meta["format"] != "iso-rag-source-structures-v1":
        raise ValueError("unexpected signed structure source format")
    path = output(folder, meta, "source_structures.parquet")
    source = (pl.scan_parquet(path).filter("admissible").select(IDENTITY).unique().collect(engine="streaming"))
    spans = {"catalogues": {"manifest": receipt.file_digest(folder / "manifest.json"), "inputs": meta["inputs"],
                             "curated_raw": meta["curated_raw"], "pubchem_snapshot": meta["pubchem_snapshot"]}}
    spectral = []
    for name, releases in METADATA_RELEASES.items():
        folder = base / name
        meta = read(folder / "manifest.json")
        if meta["format"] != "iso-rag-public-spectral-sources-v1":
            raise ValueError("unexpected signed source metadata format")
        spans[name] = {"manifest": receipt.file_digest(folder / "manifest.json"),
                       "inputs": {release: meta["inputs"][release] for release in releases}}
        for release in releases:
            path = output(folder, meta, release + ".parquet")
            rows = pl.scan_parquet(path).filter(pl.col("smiles").is_not_null())
            if release == "gnps_nist14_matches":
                rows = rows.filter(pl.col("admissible_ms2"))
            spectral.append(rows.select(IDENTITY).unique().collect(engine="streaming"))
    labelled_drawings = _fill_missing_formulas(pl.concat(spectral), workers)
    result = pl.concat([_normalize(source, require_admission=False),
                        _normalize(labelled_drawings, require_admission=True)])
    observed = set(result["source"].unique())
    expected = set(EXTERNAL_SOURCES)
    if observed != expected:
        raise ValueError(f"signed source coverage differs: missing {sorted(expected - observed)}, unexpected {sorted(observed - expected)}")
    return result, spans


def load_queries(data: Path, slates: Path, *, full_w1: bool) -> tuple[pl.DataFrame, dict]:
    path = slates / "slates.json"
    signed = read(path)
    config = signed["config"]
    if config["format"] != "c3-neighbor-slates-v1":
        raise ValueError("unexpected signed macro query format")
    queries = pl.read_parquet(output(slates, signed, "queries.parquet")).rename({"formula": "issued_formula"})
    if dict(queries.group_by("pool").len().iter_rows()) != SIZES or queries.select(BAG).is_duplicated().any():
        raise ValueError("macro queries do not match the registered C3 panel sizes")
    query_fields = [*BAG, "pool", "spectra", "issued_formula", "query_mass"]
    clean = queries.filter(panel="clean_z").select(query_fields)
    w1 = queries.filter(panel="w1").select(query_fields)
    meta = checked(data / CORPUS_META, config["clean_z"]["db"]["precursors"])
    proof = {"slates": receipt.file_digest(path), "precursors": config["clean_z"]["db"]["precursors"], "w1": config["w1"]}
    if full_w1:
        _, freeze, w1_binding = _cohort(data)
        if any(proof["w1"][k] != value for k, value in w1_binding.items()):
            raise ValueError("full W1 and macro W1 refer to different archive generations")
        recovery = checked(data / RECOVERY / "queries.parquet", freeze["output"])
        roster = pl.read_parquet(recovery, columns=["qid", "pool"]).rename({"pool": "subset"})
        full, _, _, native = _native(data, roster, freeze)
        full = full.select(pl.lit("w1_full").alias("panel"), pl.col("qid").cast(pl.Int64), pl.lit("w1_full").alias("pool"),
                           "spectra", issued_formula="formula")
        if full.height != 2750 or full["qid"].is_duplicated().any():
            raise ValueError("the full W1 acquisition denominator changed")
        w1 = pl.concat([w1, full.with_columns(query_mass=pl.lit(None, pl.Float64))], how="vertical_relaxed")
        proof["w1_full_native"] = native
    physical = w1.select("qid", "spectra").unique()
    if physical["qid"].is_duplicated().any():
        raise ValueError("the two W1 views bind different physical scans to a qid")
    w1 = w1.drop("query_mass").join(_neutral_masses(physical, meta), on="qid", how="left", validate="m:1")
    return pl.concat([clean, w1]).sort(BAG), proof


def _late_truth(data: Path, queries: pl.DataFrame, proof: dict) -> tuple[pl.DataFrame, dict]:
    path = _truth_path(data / C3)
    names = [*BAG, "pool", "mkey", "formula", "smiles"]
    clean = (pl.scan_parquet(path).filter(panel="clean_z").filter(pl.col("pool").is_in(["z_np", "z_other"]))
             .select(names).with_columns(pl.col("qid").cast(pl.Int64)).collect())
    w1 = w1_truths(data, queries.filter(panel="w1"), binding=proof["w1"]).select(names)
    parts = [clean, w1]
    if "w1_full_native" in proof:
        source = checked(data / ISSUED / "queries.parquet", proof["w1"]["issue_queries"])
        parts.append(pl.read_parquet(source, columns=["qid", "key", "formula", "smiles"]).select(
            pl.lit("w1_full").alias("panel"), pl.col("qid").cast(pl.Int64), pl.lit("w1_full").alias("pool"),
            pl.col("key").alias("mkey"), "formula", "smiles"))
    truth = pl.concat(parts).sort(BAG)
    if not truth.select(*BAG, "pool").equals(queries.select(*BAG, "pool")):
        raise ValueError("late labels do not match every physical query")
    truth = truth.rename({"mkey": "truth_key", "formula": "truth_formula", "smiles": "truth_smiles"})
    distinct = truth.select("truth_key", "truth_smiles").unique()
    if not np.array_equal(metric_keys(distinct["truth_smiles"].to_list(), grant()).astype(str), distinct["truth_key"].to_numpy()):
        raise ValueError("late labels do not reproduce the competition key")
    return truth, {"clean_labels": receipt.file_digest(path)}


def catalogue_windows(rows: pl.DataFrame, queries: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Join distinct formulae to measured windows before opening any labels."""
    ratio = PPM * 1e-6
    query_windows = window_buckets(queries.select(*BAG, "query_mass").filter(pl.col("query_mass").is_finite())
                                   .with_columns(lo=pl.col("query_mass") * (1 - ratio),
                                                 hi=pl.col("query_mass") * (1 + ratio)))
    formulas = rows.select("formula", "mono").drop_nulls().unique().with_columns(
        bucket=(pl.col("mono") * BUCKET).floor().cast(pl.Int64))
    matched = (formulas.join(query_windows, on="bucket").filter(pl.col("mono").is_between(pl.col("lo"), pl.col("hi")))
               .select(*BAG, "formula", "mono", abs_ppm=(pl.col("mono") / pl.col("query_mass") - 1).abs() * 1e6))
    drawing_counts = (rows.filter(pl.col("formula").is_not_null())
                      .group_by("source", "formula").agg(drawings=pl.col("smiles").n_unique()))
    matched_drawings = rows.join(matched.select("formula").unique(), on="formula", how="semi")
    mapped = pl.DataFrame([(source, union) for union, releases in UNIONS.items()
                           if union not in ("db_live_index", "db_plus_open") for source in releases],
                          schema=["source", "union"], orient="row")
    # Native rows are counted in their formula index. The external union counts
    # distinct drawings directly so repeated accessions and versions do not add slots.
    union_drawings = matched_drawings.join(mapped, on="source")
    union_counts = (union_drawings.group_by("union", "formula").agg(drawings=pl.col("smiles").n_unique())
                    .rename({"union": "source"}))
    return (matched.join(pl.concat([drawing_counts, union_counts]), on="formula"), drawing_counts.select("source", "formula"))


def _native_counts(store: IsomerStore, groups: np.ndarray) -> pl.DataFrame:
    records = []
    for group in np.unique(groups):
        begin = int(store.group_off[group])
        end = begin + int(store.group_rep[group])
        flags = store.flags[begin:end]
        formula = store.formula(group)
        for source, mask in NATIVE.items():
            count = int(np.count_nonzero(flags & mask)) if mask else len(flags)
            if count:
                records.append((int(group), source, formula, count))
    return pl.DataFrame(records, schema={"group": pl.Int64, "source": pl.String, "formula": pl.String,
                                         "drawings": pl.UInt32}, orient="row")


def native_windows(store: IsomerStore, queries: pl.DataFrame) -> pl.DataFrame:
    observed = []
    ratio = PPM * 1e-6
    observed_masses = queries.select(*BAG, "query_mass").filter(pl.col("query_mass").is_finite())
    for panel, qid, mass in observed_masses.iter_rows():
        lo = np.searchsorted(store.group_mass, mass * (1 - ratio))
        hi = np.searchsorted(store.group_mass, mass * (1 + ratio), side="right")
        for group in range(lo, hi):
            mono = float(store.group_mass[group])
            observed.append((panel, qid, group, mono, abs(mono / mass - 1) * 1e6))
    windows = pl.DataFrame(observed, schema={"panel": pl.String, "qid": pl.Int64, "group": pl.Int64,
                                            "mono": pl.Float64, "abs_ppm": pl.Float64}, orient="row")
    return windows.join(_native_counts(store, windows["group"].to_numpy()), on="group").drop("group")


def _native_truth_formulae(store: IsomerStore, truth: pl.DataFrame) -> pl.DataFrame:
    valid = _formula_map(truth["truth_formula"])
    vectors = np.array([formula_vector(parse_formula(formula)) for formula in valid["formula"]])
    groups = store.groups_of(vectors)
    return _native_counts(store, groups[groups >= 0]).select("source", "formula")


def _native_truth_exact(store: IsomerStore, truth: pl.DataFrame, workers: int) -> pl.DataFrame:
    distinct = truth.select("truth_key", "truth_smiles").unique()
    label_row, index_row = store.matches(distinct["truth_smiles"].to_list(), workers, any_formula=True)
    index = pl.DataFrame({"metric_key": distinct["truth_key"].gather(label_row),
                          "formula": [store.formula(group) for group in store.group_of(index_row)],
                          "smiles": store.smiles(index_row), "flags": store.flags[index_row]})
    return pl.concat([index.filter((pl.col("flags") & mask) != 0 if mask else pl.lit(True))
                      .select(pl.lit(source).alias("source"), "smiles", "metric_key", "formula")
                      for source, mask in NATIVE.items()]).unique()


def _read_variants(path: Path, database: dict) -> pl.DataFrame:
    signed = json.loads((pq.read_schema(path).metadata or {}).get(METADATA, b"{}"))
    if (signed["config"]["format"] != FORMAT or signed["config"]["scope"] != "complete"
            or signed["inputs"]["database"] != database):
        raise ValueError("live drawing variants do not address the current structure database")
    table = pl.read_parquet(path, columns=["source_ik14", "smiles", "formula"])
    return _normalize(table.rename({"source_ik14": "ik14"}).with_columns(
        source=pl.lit("db_variants"), metric_key=pl.lit(None, pl.String)), require_admission=False)


def rank_windows(external: pl.DataFrame, native: pl.DataFrame) -> pl.DataFrame:
    windows = pl.concat([external.select(WINDOW), native.select(WINDOW)], how="vertical_relaxed")
    composite = []
    for name in ("db_live_index", "db_plus_open"):
        components = ("db_index", "db_variants") if name == "db_live_index" else ("db_index", "db_variants", "open_structures")
        composite.append(windows.filter(pl.col("source").is_in(components)).sort("source")
                         .unique([*BAG, "formula"], keep="first")
                         .with_columns(source=pl.lit(name), drawings=pl.lit(None, pl.UInt32)))
    return (pl.concat([windows, *composite], how="vertical_relaxed")
            .sort(*BAG, "source", "abs_ppm", "formula")
            .with_columns(formula_rank=pl.col("formula").cum_count().over(*BAG, "source")))


def _memberships(table: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    views = [table.select("source", *keys)]
    for union, releases in UNIONS.items():
        views.append(table.filter(pl.col("source").is_in(releases)).select(pl.lit(union).alias("source"), *keys))
    return pl.concat(views).unique()


def _archive_baselines(data: Path, proof: dict) -> tuple[pl.DataFrame, dict]:
    w1 = checked(data / RECOVERY / "queries.parquet", proof["w1"]["cohort_rows"])
    w1 = (pl.read_parquet(w1, columns=["qid", "union128_hit"]).select(
        pl.col("qid").cast(pl.Int64), archived_reach="union128_hit"))
    root = data / VARIANT_BASELINE
    path = root / "manifest.json"
    old = output(root, read(path), "queries.parquet")
    clean = pl.read_parquet(old, columns=["qid", "truth_key", "nomination_reached", "added_to_archived"]).select(
        pl.lit("clean_z").alias("panel"), pl.col("qid").cast(pl.Int64), "truth_key",
        archived_reach=pl.col("nomination_reached") | pl.col("added_to_archived"))
    archive = [clean]
    for panel in ["w1", "w1_full"]:
        archive.append(w1.with_columns(panel=pl.lit(panel), truth_key=pl.lit(None, pl.String)))
    return pl.concat(archive, how="diagonal_relaxed"), {"np_variant_baseline": receipt.file_digest(path)}


def query_results(queries: pl.DataFrame, windows: pl.DataFrame, formulas: pl.DataFrame,
                  exact: pl.DataFrame) -> pl.DataFrame:
    names = (*EXTERNAL_SOURCES, *NATIVE, "db_variants", *UNIONS)
    source_rows = queries.join(pl.DataFrame({"source": names}), how="cross")
    presence = _memberships(formulas, ["formula"]).with_columns(formula_present=pl.lit(True))
    witnessed = _memberships(exact, ["metric_key", "formula"])
    intrinsic = witnessed.select("metric_key", "source").unique().with_columns(exact_present=pl.lit(True))
    matched = witnessed.with_columns(exact_formula_present=pl.lit(True))
    counts = windows.group_by(*BAG, "source").agg(
        window_formulae=pl.len(), window_drawings=pl.when(pl.col("drawings").is_not_null().any()).then(pl.col("drawings").sum()))
    fields = [*BAG, "source", "formula"]
    # The drawing's own formula decides mass-window reach. Join its exact key
    # first to bound the work even when formulas are shared by many queries.
    on_mass = (queries.select(*BAG, metric_key="truth_key").join(witnessed, on="metric_key")
               .join(windows.select(fields), on=fields, how="semi")
               .select(*BAG, "source", "metric_key").unique().with_columns(exact_in_window=pl.lit(True)))
    return (source_rows.join(presence, left_on=["source", "truth_formula"], right_on=["source", "formula"], how="left", validate="m:1")
            .join(intrinsic, left_on=["source", "truth_key"], right_on=["source", "metric_key"], how="left", validate="m:1")
            .join(matched, left_on=["source", "truth_key", "truth_formula"], right_on=["source", "metric_key", "formula"],
                  how="left", validate="m:1")
            .join(windows.select(*fields, "formula_rank"), left_on=[*BAG, "source", "truth_formula"], right_on=fields,
                  how="left", validate="m:1")
            .join(on_mass, left_on=[*BAG, "source", "truth_key"], right_on=[*BAG, "source", "metric_key"], how="left", validate="m:1")
            .join(counts, on=[*BAG, "source"], how="left", validate="m:1")
            .with_columns(pl.col("formula_present", "exact_present", "exact_formula_present", "exact_in_window").fill_null(False),
                          window_formulae=pl.col("window_formulae").fill_null(0),
                          correct_issued_formula=(pl.col("issued_formula") == pl.col("truth_formula")).fill_null(False))
            .with_columns(exact_formula_in_window=pl.col("exact_formula_present") & pl.col("formula_rank").is_not_null(),
                          window_drawings=pl.when(~pl.col("source").is_in(["db_live_index", "db_plus_open"]))
                          .then(pl.col("window_drawings").fill_null(0)))
            .sort("pool", "source", *BAG))


def summarize(per_query: pl.DataFrame) -> pl.DataFrame:
    labelled = per_query
    for control in ("db_live_index", "np_index"):
        baseline = labelled.filter(source=control).select(
            *BAG, pl.col("exact_present").alias(f"{control}_exact"),
            pl.col("exact_formula_in_window").alias(f"{control}_reach"),
            pl.col("formula_present").alias(f"{control}_intrinsic_formula"),
            pl.col("formula_rank").is_not_null().alias(f"{control}_formula"))
        labelled = labelled.join(baseline, on=BAG, validate="m:1")
    exclusive = (labelled.filter(pl.col("source").is_in(SOURCE_FAMILIES)).group_by(*BAG).agg(
        n_exact_families=pl.col("exact_present").sum(),
        n_reachable_families=pl.col("exact_formula_in_window").sum(),
        n_formula_families=pl.col("formula_rank").is_not_null().sum()))
    labelled = labelled.join(exclusive, on=BAG, validate="m:1")
    f = pl.col("formula_rank")
    exact = pl.col("exact_present")
    reach = pl.col("exact_formula_in_window")
    a = pl.col("archived_reach")
    family = pl.col("source").is_in(SOURCE_FAMILIES)
    prior = pl.col("prior_raw_db_present")
    return labelled.group_by("pool", "source").agg(
        queries=pl.len(), query_mass_available=pl.col("query_mass").is_not_null().sum(),
        correct_issued_formula=pl.col("correct_issued_formula").sum(), formula_present=pl.col("formula_present").sum(),
        formula_10ppm=f.is_not_null().sum(), formula_top1=(f <= 1).sum(), formula_top3=(f <= 3).sum(),
        formula_top5=(f <= 5).sum(), formula_top10=(f <= 10).sum(),
        formula_10ppm_over_issued=(f.is_not_null() & ~pl.col("correct_issued_formula")).sum(),
        exact_present=exact.sum(), exact_formula_present=pl.col("exact_formula_present").sum(),
        exact_key_10ppm=pl.col("exact_in_window").sum(), exact_formula_10ppm=reach.sum(),
        exact_new_over_live_index=(exact & ~pl.col("db_live_index_exact")).sum(),
        exact_10ppm_over_live_index=(reach & ~pl.col("db_live_index_reach")).sum(),
        formula_present_over_live_index=(pl.col("formula_present") & ~pl.col("db_live_index_intrinsic_formula")).sum(),
        formula_10ppm_over_live_index=(f.is_not_null() & ~pl.col("db_live_index_formula")).sum(),
        exact_new_over_np_index=(exact & ~pl.col("np_index_exact")).sum(),
        exact_10ppm_over_np_index=(reach & ~pl.col("np_index_reach")).sum(),
        formula_present_over_np_index=(pl.col("formula_present") & ~pl.col("np_index_intrinsic_formula")).sum(),
        formula_10ppm_over_np_index=(f.is_not_null() & ~pl.col("np_index_formula")).sum(),
        exact_10ppm_over_archived=pl.when(a.is_not_null().any()).then((reach & ~a).sum()),
        archive_union_10ppm=pl.when(a.is_not_null().any()).then((reach | a).filter(a.is_not_null()).sum()),
        archived_comparison_queries=a.is_not_null().sum(), prior_raw_db_adjudicated=prior.is_not_null().sum(),
        exact_confirmed_outside_raw_db=(exact & ~prior).sum(),
        exact_unique_family=pl.when(family.first()).then((exact & (pl.col("n_exact_families") == 1)).sum()),
        exact_10ppm_unique_family=pl.when(family.first()).then((reach & (pl.col("n_reachable_families") == 1)).sum()),
        formula_10ppm_unique_family=pl.when(family.first()).then(
            (f.is_not_null() & (pl.col("n_formula_families") == 1)).sum()),
        median_formula_options=pl.col("window_formulae").median(),
        mean_drawing_options=pl.col("window_drawings").mean(), max_drawing_options=pl.col("window_drawings").max(),
    ).sort("pool", "source")


def _prior_raw_db(data: Path, database: dict, index: dict) -> tuple[pl.DataFrame, dict]:
    root = data / PRIOR_RAW_DB
    manifest = root / "manifest.json"
    signed = read(manifest)
    if signed["inputs"]["db"] != database or signed["inputs"]["isomer_index"] != index:
        raise ValueError("prior raw DB adjudication used another index or snapshot")
    table = pl.read_parquet(output(root, signed, "queries.parquet"), columns=["truth_key", "db_present"]).unique()
    if table["truth_key"].is_duplicated().any():
        raise ValueError("prior raw DB adjudication has conflicting exact-key verdicts")
    return table.rename({"db_present": "prior_raw_db_present"}), {"prior_raw_db": receipt.file_digest(manifest)}


def run(data: Path, slates: Path, out: Path, *, full_w1: bool = False) -> dict:
    workers = min(grant(), 4)
    queries, proof = load_queries(data, slates, full_w1=full_w1)
    db = data / "db/structures.parquet"
    database = receipt.file_digest(db)
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    index = receipt.file_digest(store.path / "meta.json")
    if any(store.meta["database"][k] != value for k, value in database.items()):
        raise ValueError("the live exact isomer index addresses another catalogue database")
    variants_path = db.with_name(FILENAME)
    variants = _read_variants(variants_path, database)
    sources, source_proof = load_sources(data, workers)
    drawings = pl.concat([sources, variants])
    print(f"Loaded {drawings.height:,} distinct source drawing rows and {queries.height:,} physical bags.", flush=True)
    external_windows, external_formulas = catalogue_windows(drawings, queries)
    windows = rank_windows(external_windows, native_windows(store, queries))
    windows.write_parquet(out / "formula-windows.parquet")
    sealed = receipt.file_digest(out / "formula-windows.parquet")
    print(f"Sealed {windows.height:,} measured formula-window rows before opening truth labels.", flush=True)

    truth, labels = _late_truth(data, queries, proof)
    archive, archive_proof = _archive_baselines(data, proof)
    prior, prior_proof = _prior_raw_db(data, database, index)
    base = (queries.drop("spectra").join(truth.drop("truth_smiles", "pool"), on=BAG, validate="1:1")
            .join(archive.rename({"truth_key": "archived_key"}), on=BAG, how="left", validate="1:1")
            .join(prior, on="truth_key", how="left", validate="m:1"))
    if base.filter(pl.col("archived_key").is_not_null() & (pl.col("archived_key") != pl.col("truth_key"))).height:
        raise ValueError("archival nomination comparison carries a different metric truth key")
    complete = _formula_map(base["truth_formula"])
    base = (base.drop("archived_key").rename({"truth_formula": "reported"})
            .join(complete.drop("mono"), on="reported", how="left", validate="m:1")
            .rename({"formula": "truth_formula", "reported": "reported_truth_formula"}))
    exact = exact_hits(drawings.select(IDENTITY), truth, workers).select("source", "smiles", "metric_key", "formula")
    native_exact = _native_truth_exact(store, truth, workers)
    exact = pl.concat([exact, native_exact]).unique().sort("source", "metric_key", "smiles")
    print(f"Verified {exact.height:,} distinct source/drawing exact-key witnesses.", flush=True)
    formulas = pl.concat([external_formulas, _native_truth_formulae(store, base)]).unique()
    per_query = query_results(base, windows, formulas, exact)
    totals = summarize(per_query)
    per_query.write_parquet(out / "per-query.parquet")
    exact.write_parquet(out / "exact-witnesses.parquet")
    totals.write_parquet(out / "panel-counts.parquet")
    return {
        "format": "c3-open-catalogue-audit-v1",
        "inputs": proof | labels | archive_proof | prior_proof | {
            "db": database, "isomer_index": index, "variants": receipt.file_digest(variants_path), "sources": source_proof},
        "policy": {
            "ppm": PPM, "scope": "Signed structure-only metadata. No imported spectral peak values or fit/retrieval references.",
            "db_scope": "Native isomer index and complete signed drawing variants. The prior raw index-omission audit contributes exact-key verdicts for its earlier roster only.",
            "mass": "Median acquisition neutral mass using the recorded interpretable adduct. No truth-derived recalibration or formula conditioning.",
            "formula": "Hill formula and theoretical monoisotopic mass from admitted source formulas, or the cached drawing formula for metadata with no label. Exact key uses the drawing itself.",
            "ranking": "Absolute measured precursor ppm, then Hill formula. Every formula inside measured 10 ppm also gets a coverage read.",
            "source_drawings": "Unique source SMILES strings within each formula. Native DB counts distinct metric identities per formula.",
            "db_composite_drawings": "Formula and exact coverage are set unions; candidate burden is null because native and alternate SMILES may share keys.",
            "gnps_scope": "Only signed admissible public depositor GNPS-NIST14-MATCHES rows. No matching NIST spectra or vendor records.",
            "msg_scope": "Official v1/v1.5 structure labels only. Upstream acquisition lineage unavailable.",
            "hmdb_scope": "Signed local HMDB structure projection and separately reported admitted experimental metadata; no HMDB spectra used.",
            "pubchem_scope": "Admitted rows in the signed native snapshot. Raw PubChem rows and later updates are outside this comparison.",
            "lotus_scope": "Local frozen v11; individual accessions collapse only for the rollup.",
            "curated_scope": "Local admitted ChEBI, HMDB, NPAtlas and archived LIPID MAPS projections plus the signed dated LIPID MAPS export.",
            "archive_scope": "Archived W1 union-128 reach and the z_np archived comparator with prior drawing variants. No counterpart for z_other.",
            "enveda_scope": "Signed public structure labels as a supplemental source with possible competition corpus exposure.",
            "exposure_scope": "Competition training rows excluded from open structure unions. Benchmark overlaps are evaluation only.",
            "unions": UNIONS,
        },
        "outputs": {"formula-windows.parquet": sealed} | {
            name: receipt.file_digest(out / name) for name in ("per-query.parquet", "exact-witnesses.parquet", "panel-counts.parquet")},
        "totals": totals.to_dicts(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--slates", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full-w1", action="store_true")
    args = parser.parse_args()
    data = args.data.resolve()
    slates = (args.slates or data / SLATES).resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(args.out.resolve()) as out, usage.Scope() as measured:
        report = run(data, slates, out, full_w1=args.full_w1)
        report["usage"] = measured.report()
        receipt.write(out / "manifest.json", report)
    for result in report["totals"]:
        if result["source"] in ("db_live_index", "np_index", "open_structures", "db_plus_open"):
            print(result, flush=True)


if __name__ == "__main__":
    main()
