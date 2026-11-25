"""Join allowed open source evidence to frozen CASMI coverage and misses."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.chem import metric_keys, skeletons
from casmi.compile_cache import grant
from casmi.e2s.isomers import IsomerStore
from scripts.iso_rag.c1_census import ATLAS, GUARD, checked, output, read
from scripts.iso_rag.source_panels import load_panels

IDENTITY = ("source", "record_id", "smiles", "ik14", "metric_key", "formula")
DB_BATCH = 1 << 18
CATALOGUES = ("chebi", "coconut-2026-10", "coconut-2026-11", "hmdb", "lipidmaps",
              "lipidmaps-2026-11-24", "lotus", "npatlas")


def exact_hits(source, truth, workers):
    """Use safe connectivity screens before the costly competition key."""
    if source.is_empty():
        return source
    targets = truth["truth_key"].unique()
    verified = source.filter(pl.col("metric_key").is_in(targets.implode()))
    unresolved = source.filter(pl.col("metric_key").is_null() & pl.col("smiles").is_not_null())
    if unresolved.is_empty():
        return verified
    # Published formula fields may refer to a salt or use another drawing.
    # Decide the necessary connectivity test using each actual drawing.
    drawings = unresolved.select("smiles").unique()
    skels = skeletons(truth["truth_smiles"].to_list(), workers)
    if (skels == 0).any():
        raise ValueError("an advertised truth has no heavy connectivity witness")
    eligible = np.isin(skeletons(drawings["smiles"].to_list(), workers), skels)
    right = drawings.filter(pl.Series(eligible))
    if right.is_empty():
        return verified
    keys = metric_keys(right["smiles"].to_list(), workers).astype(str)
    m = right.with_columns(metric_key=pl.Series(keys)).filter(pl.col("metric_key").is_in(targets.implode()))
    exact = unresolved.drop("metric_key").join(m, on="smiles", how="inner", validate="m:1").select(source.columns)
    return pl.concat([verified, exact])


def present_db(db, store, truth, workers, known=None):
    """Measure exact truth coverage over the indexed DB and its omitted rows."""
    target = truth.select("truth_key", "truth_smiles").unique("truth_key", maintain_order=True)
    if known is None:
        first, _rows = store.matches(target["truth_smiles"].to_list(), workers, any_formula=True)
        found = set(target["truth_key"].gather(np.unique(first)))
    else:
        found = set(known)
    pending = target.filter(~pl.col("truth_key").is_in(list(found)))
    if pending.is_empty():
        return found
    indexed = np.load(store.path / "db_to_row.npy", mmap_mode="r", allow_pickle=False)
    omitted = np.flatnonzero(indexed < 0)
    unusual = take_database_rows(db, omitted).with_columns(metric_key=pl.lit(None, pl.String))
    witnessed = exact_hits(unusual, truth.join(pending, on=["truth_key", "truth_smiles"], how="semi"), workers)
    found.update(witnessed["metric_key"])
    return found


def take_database_rows(db, rows, *, columns=("ik14", "smiles", "formula")):
    """Read sorted exceptional ordinals with one projected batch resident."""
    fields = list(columns)
    parquet = pq.ParquetFile(db)
    parts = []
    start = 0
    for group in range(parquet.num_row_groups):
        stop = start + parquet.metadata.row_group(group).num_rows
        lo, hi = np.searchsorted(rows, [start, stop])
        if lo < hi:
            block_start = start
            for batch in parquet.iter_batches(DB_BATCH, row_groups=[group], columns=fields, use_threads=False):
                block_end = block_start + batch.num_rows
                step = lo + np.searchsorted(rows[lo:hi], block_end)
                if step > lo:
                    parts.append(batch.take(pa.array(rows[lo:step] - block_start)))
                lo, block_start = step, block_end
        start = stop
    if not parts:
        return pl.from_arrow(pa.Table.from_batches([], pa.schema([parquet.schema_arrow.field(name) for name in fields])))
    return pl.from_arrow(pa.Table.from_batches(parts))


def standard_catalogue(db, source):
    parquet = pq.ParquetFile(db)
    kind = parquet.schema_arrow.field("ik14").type
    known = pa.array(source["ik14"].drop_nulls().unique().to_list(), type=kind)
    fields = ["ik14", "in_pubchem"]
    options = pc.SetLookupOptions(known)
    captured = []
    for batch in parquet.iter_batches(DB_BATCH, columns=fields, use_threads=False):
        hits = batch.filter(pc.is_in(batch.column(0), options=options))
        if hits.num_rows:
            captured.append(hits)
    schema = pa.schema([parquet.schema_arrow.field(name) for name in fields])
    captured = pl.from_arrow(pa.Table.from_batches(captured, schema))
    return (source.select("source", "ik14").drop_nulls().unique().join(
        captured.with_columns(present=pl.lit(True)), on="ik14", how="left", validate="m:1",
    ).group_by("source").agg(standard_keys=pl.len(),
                              in_frozen_db=pl.col("present").fill_null(False).sum(),
                              missing_standard_keys=(~pl.col("present").fill_null(False)).sum(),
                              in_frozen_pubchem=pl.col("in_pubchem").fill_null(False).sum())
            .sort("source"))


def spectral_inputs(path):
    meta = read(path / "manifest.json")
    paths = [output(path, meta, name) for name in sorted(meta["outputs"])
             if name.endswith(".parquet")]
    return pl.concat([pl.read_parquet(p).select(*IDENTITY, "admissible_ms2", "copy_of_corpus")
                      for p in paths], how="vertical_relaxed")


def corpus_coverage(data: Path, spectral: list[Path]) -> tuple[set[str], dict]:
    path = data / "corpus/spectra.parquet"
    inputs = [read(p / "manifest.json")["inputs"] for p in spectral]
    signatures = [sig["corpus_parquet"] for sig in inputs]
    stores = [sig["corpus_store"] for sig in inputs]
    if any(sig != signatures[0] for sig in signatures[1:]) or any(sig != stores[0] for sig in stores[1:]):
        raise ValueError("spectral ledgers used different physical corpora")
    checked(path, signatures[0])
    guard_path = data / GUARD / "manifest.json"
    guard = read(guard_path)
    atlas = checked(data / ATLAS, guard["inputs"][str(ATLAS)])
    owners = (pl.scan_parquet(path).filter(pl.col("high_res") & (pl.col("n_peaks") > 0))
              .select("mol_id").unique().collect(engine="streaming"))
    keyed = pl.read_parquet(atlas, columns=["mol_id", "metric_key"])
    joined = owners.join(keyed, on="mol_id", how="left", validate="m:1")
    if joined["metric_key"].null_count():
        raise ValueError("high-resolution corpus owner has no corrected key on the signed atlas")
    return set(joined["metric_key"]), {"corpus": signatures[0], "store": stores[0],
                                     "atlas": receipt.file_digest(atlas), "guard": receipt.file_digest(guard_path)}


def query_groups(panels):
    return (panels.with_columns(
        missing_nomination=~pl.col("nomination_reached"),
        scored_miss=pl.col("ranking_truth_scored") & (pl.col("ranking_expected_rr25") == 0),
        ranked_panel_miss=pl.col("ranking_expected_rr25") == 0,
    ))


def summaries(panels, matched):
    matched = matched.with_columns(matched_identity=pl.lit(True))
    scopes = matched.select("source").unique().sort("source")
    table = panels.join(scopes, how="cross").join(
        matched, left_on=["truth_key", "source"], right_on=["metric_key", "source"], how="left", validate="m:1",
    ).with_columns(pl.col("matched_identity", "new_experimental").fill_null(False))
    return (table.group_by("panel", "source").agg(
        queries=pl.len(),
        confirmed_db_absent=(~pl.col("db_present")).sum(),
        nomination_misses=pl.col("missing_nomination").sum(),
        ranked_panel_misses=pl.col("ranked_panel_miss").sum(),
        scored_misses=pl.col("scored_miss").sum(),
        exact_source_keys=pl.col("matched_identity").sum(),
        db_absent_exact_hits=(~pl.col("db_present") & pl.col("matched_identity")).sum(),
        db_absent_omitted_hits=(~pl.col("db_present") & pl.col("matched_identity") & pl.col("missing_nomination")).sum(),
        known_db_omitted_hits=(pl.col("db_present") & pl.col("matched_identity") & pl.col("missing_nomination")).sum(),
        exact_hits_ranked_panel_miss=(pl.col("matched_identity") & pl.col("ranked_panel_miss")).sum(),
        exact_hits_scored_miss=(pl.col("matched_identity") & pl.col("scored_miss")).sum(),
        new_corpus_acquisition_hits=pl.col("new_experimental").sum(),
        new_corpus_acquisition_on_ranked_panel_miss=(pl.col("new_experimental") & pl.col("ranked_panel_miss")).sum(),
        first_high_res_corpus_reference=(pl.col("new_experimental") & ~pl.col("corpus_has_high_res")).sum(),
    ).sort("panel", "source"))


def source_unions(hits):
    specs = {
        "catalogues_only": hits.filter(pl.col("source").is_in(CATALOGUES)),
        "requested_external_union": hits.filter(~pl.col("source").is_in(["competition_train", "enveda180"])),
        "public_external_union": hits.filter(pl.col("source") != "competition_train"),
        "all_including_baseline": hits,
    }
    portions = [hits]
    for name, records in specs.items():
        total = records.group_by("metric_key").agg(pl.col("new_experimental").any()).with_columns(source=pl.lit(name))
        portions.append(total.select(hits.columns))
    return pl.concat(portions), list(specs)


def audit(data, structures, spectral, out, baseline=None):
    workers = grant()
    structure_manifest = structures / "manifest.json"
    source = pl.read_parquet(output(structures, read(structure_manifest), "source_structures.parquet"))
    source = source.filter("admissible").select(*IDENTITY).with_columns(
        admissible_ms2=pl.lit(False), copy_of_corpus=pl.lit(None, pl.Boolean),
    )
    spectra = pl.concat([spectral_inputs(path) for path in spectral], how="vertical_relaxed")
    source = pl.concat([source, spectra], how="vertical_relaxed")
    # A source can lack identifiers for some records. Keep those records for
    # exact drawing checks. They do not silently enter the standard-key total.
    source = source.with_columns(
        pl.col("ik14").str.strip_chars().str.to_uppercase().str.slice(0, 14),
        pl.when(pl.col("metric_key").str.len_bytes() == 14).then(pl.col("metric_key")).alias("metric_key"),
    ).with_columns(pl.when(pl.col("ik14").str.contains(r"^[A-Z]{14}$")).then(pl.col("ik14")).alias("ik14"))
    panels, panel_proofs = load_panels(data)
    required = ["panel", "qid", "truth_key", "truth_formula", "truth_smiles", "nomination_reached",
                "ranking_expected_rr25", "ranking_truth_scored"]
    if set(required) - set(panels.columns):
        raise ValueError("the panel ledgers do not carry the frozen query and miss definitions")
    if panels.select("panel", "qid").is_duplicated().any():
        raise ValueError("a query was counted twice in one panel")
    truth = panels.select("truth_key", "truth_formula", "truth_smiles").unique()
    values = metric_keys(truth["truth_smiles"].to_list(), workers).astype(str)
    if not np.array_equal(values, truth["truth_key"].to_numpy()):
        raise ValueError("frozen panel truth key differs from the competition key")
    db = data / "db/structures.parquet"
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    database = receipt.file_digest(db)
    if any(store.meta["database"][name] != value for name, value in database.items()):
        raise ValueError("the native isomer keys address another database release")
    print(f"Loaded {source.height:,} source rows and {panels.height:,} signed queries", flush=True)
    sources = {p.name: receipt.file_digest(p / "manifest.json") for p in spectral}
    binding = {"db": database, "isomer_index": receipt.file_digest(store.path / "meta.json"),
               "structure_sources": receipt.file_digest(structure_manifest), "spectral_sources": sources,
               "panels": panel_proofs}
    known = None
    if baseline is not None:
        base = read(baseline / "manifest.json")
        if {name: base["inputs"][name] for name in binding} != binding:
            raise ValueError("the earlier database projection addressed another source or panel release")
        prior = pl.read_parquet(output(baseline, base, "queries.parquet"))
        known = prior.filter("db_present")["truth_key"].unique()
        standard = pl.read_parquet(output(baseline, base, "catalogue-counts.parquet"))
        binding["prior_standard_projection"] = receipt.file_digest(baseline / "manifest.json")
    else:
        standard = standard_catalogue(db, source)
    print("Bound the projected standard-key catalogue", flush=True)
    found = present_db(db, store, truth, workers, known=known)
    print(f"Verified {len(found):,} distinct panel metric keys in the structure DB", flush=True)
    referenced, corpus_proof = corpus_coverage(data, spectral)
    all_queries = query_groups(panels).with_columns(
        db_present=pl.col("truth_key").is_in(sorted(found)),
        corpus_has_high_res=pl.col("truth_key").is_in(sorted(referenced)),
    )
    exact = exact_hits(source, truth, workers).unique().sort("source", "record_id")
    print(f"Verified {exact.height:,} source records on exact panel metric keys", flush=True)
    exact = exact.with_columns(
        new_experimental=(pl.col("admissible_ms2") & ~pl.col("copy_of_corpus")).fill_null(False),
    )
    hits = exact.group_by("source", "metric_key").agg(pl.col("new_experimental").any())
    matches, unions = source_unions(hits)
    all_sources = pl.concat([source.select("source").unique(), pl.DataFrame({"source": unions})])
    missing = all_sources.join(matches.select("source").unique(), on="source", how="anti").with_columns(
        metric_key=pl.lit(None, pl.String), new_experimental=pl.lit(False),
    )
    summary = summaries(all_queries, pl.concat([matches, missing.select(matches.columns)]))
    all_queries.write_parquet(out / "queries.parquet")
    exact.write_parquet(out / "exact-source-witnesses.parquet")
    standard.write_parquet(out / "catalogue-counts.parquet")
    summary.write_parquet(out / "panel-counts.parquet")
    return {
        "format": "iso-rag-open-source-c3-v1",
        "inputs": binding | {"corpus": corpus_proof},
        "catalogue": standard.to_dicts(), "panels": summary.to_dicts(),
        "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.iterdir())},
        "source": receipt.source_digests(),
        "panel_adapter": receipt.file_digest(Path(__file__).with_name("source_panels.py")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--structures", type=Path, required=True)
    parser.add_argument("--spectral", type=Path, action="append", required=True)
    parser.add_argument("--baseline", type=Path, help="reuse a signed standard-key projection with unchanged sources")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".source-audit-", dir=args.out.parent) as tmp:
        stage = Path(tmp) / "audit"
        stage.mkdir()
        with usage.Scope() as scope:
            result = audit(args.data.resolve(), args.structures.resolve(), [p.resolve() for p in args.spectral],
                           stage, args.baseline.resolve() if args.baseline else None)
        receipt.write(stage / "manifest.json", result | {"usage": scope.report()})
        stage.rename(args.out)


if __name__ == "__main__":
    main()
