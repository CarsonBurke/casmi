"""Stage a guarded clean-z catalogue diagnostic on sealed native Omni-NP evidence."""

from __future__ import annotations

import argparse
import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.cache import KeyedStore, generation_of
from casmi.compile_cache import grant
from casmi.e2s.isomers import IsomerStore
from casmi.e2s.kpack import source_of
from casmi.isoformer.library_data import SPECTRA_INPUTS
from casmi.omni.evaluate import count_basis
from casmi.spectra import SpectrumStore
from scripts.analog_ctx.coverage import PANELS_INPUT, SIMDATA, panel_inputs, reference_guard
from scripts.iso_rag.c1_census import ANALOG
from scripts.iso_rag.pack import FORMAT, MAX_DONORS, STORE_FILES, TABLES
from scripts.iso_rag.retrieve import donor_width_fields, extend_donors
from scripts.iso_unified.score import counts_cover

C3 = Path("tmp/c3_search_20261124/inputs")
OMNI = Path("tmp/omni_np_20261124")
OMNI_CKPT = Path("runs/omni/omni-np/sealed-v1/ema_3209.pt")
SHARDS = ("z-np", *(f"z-other-{i}" for i in range(6)))
SCORE_REL = Path("scores/omni-np_channels.parquet")
SCORE_INFO = Path("scores/omni-np.json")
NA_POOL = {"z_np": 204, "z_other": 534}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def check(path: Path, expected: dict) -> dict:
    digest = receipt.file_digest(path)
    if {k: expected[k] for k in digest} != digest:
        raise ValueError(f"registered clean-z bytes changed: {path}")
    return digest


def dispositions(queries: pl.DataFrame, native: pl.DataFrame) -> pl.DataFrame:
    """Check exact ordered physical acquisitions and retain all registered denominators."""
    if queries["qid"].is_duplicated().any() or native["qid"].is_duplicated().any():
        raise ValueError("clean-z query identity is ambiguous")
    if native.join(queries.select("qid"), on="qid", how="anti").height:
        raise ValueError("a clean-z native shard contains a foreign query")
    return (queries.join(native.rename({"spectra": "native_spectra"}), on="qid", how="left", validate="1:1")
            .with_columns(status=(
                pl.when(pl.col("spectra").list.len() == 0).then(pl.lit("scanless"))
                .when(pl.col("native").is_null()).then(pl.lit("missing_native_bucket"))
                .when(pl.col("spectra") != pl.col("native_spectra")).then(pl.lit("changed_acquisitions"))
                .otherwise(pl.lit("native_compatible"))
            )).sort("qid"))


def nominate(rows: pl.DataFrame, scores: pl.DataFrame, active: pl.DataFrame, width: int) -> pl.DataFrame:
    """Cap the catalogue slate using only sealed scores on matching acquisitions."""
    if not 1 <= width <= 128:
        raise ValueError("clean-z candidate cap must be in [1,128]")
    ident = ["qid", "ik14"]
    candidates = (rows.join(active.select("qid", "formula"), on="qid", how="inner", validate="m:1")
                  .filter((pl.col("isomer_row") >= 0) & pl.col("ok")))
    joined = candidates.join(scores.select(*ident, "score", covered=pl.lit(True)), on=ident,
                             how="left", validate="1:1")
    if joined["covered"].null_count():
        raise ValueError("sealed score table omits a readable native candidate")
    return (joined.drop("covered").filter(pl.col("score").is_finite())
            .sort(["qid", "score", "ik14", "row"], descending=[False, True, False, False])
            .group_by("qid", maintain_order=True).head(width))


def rank_keyed(rows: pl.DataFrame) -> pl.DataFrame:
    return (rows.filter(pl.col("key").str.len_bytes() == 14)
            .unique(["qid", "key"], keep="first", maintain_order=True)
            .with_columns(bag_id=pl.col("qid"), rank=pl.col("row").cum_count().over("qid") - 1)
            .select("bag_id", "qid", "ik14", "key", "formula", "row", "rank", "ok", "smiles"))


def verify_drawings(native: Path, rows: pl.DataFrame) -> dict:
    source = source_of(native / "packed")
    if source is None:
        raise ValueError(f"{native}: graph pack does not bind its original cache row map")
    root, generation, addresses = source
    if generation is None or generation_of(root) != generation:
        raise ValueError(f"{native}: graph cache row generation changed")
    decoded = rows.select("row", "smiles").unique()
    if decoded["row"].is_duplicated().any():
        raise ValueError(f"{native}: one graph row addresses multiple drawings")
    decoded = decoded.rename({"row": "packed_row"})
    source_rows = decoded["packed_row"].to_numpy()
    if len(source_rows) and (source_rows.min() < 0 or source_rows.max() >= len(addresses)):
        raise ValueError(f"{native}: a nominated graph row is outside the native pack")
    stored = KeyedStore(root).found(decoded["smiles"])
    joined = decoded.join(stored, on="smiles", how="left", validate="m:1", maintain_order="left")
    if joined["row"].null_count() or not np.array_equal(joined["row"].to_numpy(), addresses[source_rows]):
        raise ValueError(f"{native}: catalogue spelling and frozen graph row disagree")
    return {"cache": str(root), "generation": generation,
            "source_rows": receipt.file_digest(native / "packed/source_rows.npy"),
            "descriptor": receipt.file_digest(native / "packed/packed.json")}


def stage_table(origin: Path, out: Path, rows: pl.DataFrame, bags: pl.DataFrame, graphs: dict) -> dict:
    """Make a metadata projection over the immutable native arrays, with a synthetic row-order ID."""
    out.mkdir()
    packed = out / "packed"
    packed.mkdir()
    for p in (origin / "packed").iterdir():
        if p.name != "packed.json":
            (packed / p.name).symlink_to(p.resolve())
    for name in ("spectra", "edges.npz"):
        (out / name).symlink_to((origin / name).resolve())
    rows_id = graphs["source_rows"]["sha256"]
    build = load_json(origin / "build.json") | {"rows_id": rows_id, "parent_projection": str(origin.resolve())}
    receipt.write(packed / "packed.json", load_json(origin / "packed/packed.json") | {"rows_id": rows_id})
    receipt.write(out / "build.json", build)
    rows.select("qid", "ik14", "row", "ok").write_parquet(out / "table.parquet")
    bags.select("qid", "spectra").write_parquet(out / "queries.parquet")
    counts = load_json(origin / "count.json")
    adducts = tuple(counts["basis"]["adducts"])
    if counts["basis"] != count_basis(origin, adducts):
        raise ValueError(f"{origin}: native edge count basis changed")
    if "output" in counts:
        check(origin / "edges.npz", counts["output"])
    n_pairs = counts_cover(origin / "edges.npz", rows, bags)
    return {"instances": n_pairs, "edges": receipt.file_digest(out / "edges.npz"),
            "parent_counts": receipt.file_digest(origin / "count.json"), "graph": graphs}


def _guarded_hits(hits, queries, library, corrected, blocked, veto):
    at = hits["lib_row"].to_numpy()
    if len(at) and (at.min() < 0 or at.max() >= len(library)):
        raise ValueError("guarded donors index a different reference store")
    if not np.array_equal(library.mol_id[at], hits["mol_id"].to_numpy()):
        raise ValueError("guarded donors have stale physical reference owners")
    hits = hits.join(queries.select("qid", "spectra"), on="qid", how="left", validate="m:1")
    if not hits.select(pl.col("spectra").list.contains(pl.col("query_row")).fill_null(False).all()).item():
        raise ValueError("guarded donor was retrieved using a different acquisition")
    hits = (hits.filter(pl.Series(~blocked[at]))
            .join(corrected.select("mol_id", "metric_key", ref_formula="formula"), on="mol_id", validate="m:1")
            .filter(~pl.col("metric_key").is_in(veto.implode()) & ~pl.col("mkey").is_in(veto.implode())))
    if not hits.select(((pl.col("formula") == pl.col("ref_formula"))
                        & (pl.col("mkey") == pl.col("metric_key"))).all()).item():
        raise ValueError("guarded donor catalogue identity or formula changed")
    return hits


def _deep_hits(data, queries, library, analog, guard):
    coverage_path = data / ANALOG
    coverage = load_json(coverage_path)
    index_path = data / "eval/analog_index/index.json"
    index_digest = check(index_path, coverage["index"])
    index = load_json(index_path)
    if (coverage["guard"] != guard or index["generation"] != coverage["index_generation"]
            or Path(analog["config"]["index_generation"]).name != coverage["index_generation"]):
        raise ValueError("deep clean-z donors bind a different Flash index or reference guard")
    for name, expected in index["definition"]["inputs"].items():
        if fingerprint((library.path / name).resolve()) != expected:
            raise ValueError(f"deep clean-z donors bind a different reference payload: {name}")
    folder, raw = PANELS_INPUT["clean-z"]
    query_path = data / SIMDATA / folder / "queries.parquet"
    bound = coverage["inputs"]["clean-z"]
    query_digest = check(query_path, bound["queries.parquet"])
    check(data / raw / "meta.parquet", bound["spectrum_meta"])
    native = queries.select("qid", "spectra")
    archived = pl.read_parquet(query_path, columns=native.columns).cast(native.schema)
    # Require the whole native acquisition bag to match. A shared winning
    # scan is insufficient when other scans could have displaced its donor.
    matching = (native.join(archived, on="qid", validate="1:1")
                .filter(pl.col("spectra") == pl.col("spectra_right")).select("qid"))
    path = coverage_path.with_name("clean-z-donors.parquet")
    signed = check(path, coverage["outputs"][path.name])
    hits = (pl.read_parquet(path, columns=["qid", "lib_row", "mol_id", "metric_key", "ref_formula", "sim", "query_row"])
            .rename({"metric_key": "mkey", "ref_formula": "formula", "sim": "score"})
            .join(matching, on="qid", how="semi"))
    return hits, {"coverage": receipt.file_digest(coverage_path), "queries": query_digest, "index": index_digest,
                  "donors": signed, "matched_queries": matching.height}


def stage_donors(data: Path, queries: pl.DataFrame, c3_receipt: dict, workers: int, *, donor_width=MAX_DONORS):
    """Reuse candidate-blind signed analog hits, applying the broader joint veto."""
    wide = donor_width_fields(donor_width)
    root = data / C3
    analog_path = root / "analogs.json"
    analog = load_json(analog_path)
    if analog["inputs"][str((root / "queries.parquet").resolve())] != receipt.file_digest(root / "queries.parquet"):
        raise ValueError("the analog ledger addressed different acquisition bags")
    checked = {}
    for name in ("analogs.parquet", "guard_rows.npy", "guard_keys.parquet"):
        expected = analog["outputs"][name] if name == "analogs.parquet" else c3_receipt["outputs"][name]
        checked[name] = check(root / name, expected)
    # Include the signed exact keys, series and processed-copy closure from
    # the joint guard as well as the C3-specific physical/key veto.
    library = SpectrumStore(data / "library/spectra_store")
    inputs = {}
    panels = {name: panel_inputs(data, name, inputs) for name in ("np500", "h1")}
    structures, blocked, guard = reference_guard(data, library, panels, workers)
    prior = np.load(root / "guard_rows.npy", mmap_mode="r")
    if len(prior) and (prior.min() < 0 or prior.max() >= len(library)):
        raise ValueError("clean-z copy veto indexes a different physical library")
    blocked[prior] = True
    veto = pl.read_parquet(root / "guard_keys.parquet").get_column("mkey")
    corrected = structures.select(pl.col("mol_id").cast(pl.Int64), "metric_key", "smiles", "formula")
    hits = (pl.scan_parquet(root / "analogs.parquet").filter((pl.col("panel") == "clean_z")
                                                           & (pl.col("source") == "analog_any"))
            .select("qid", "lib_row", "mol_id", "mkey", "formula", "score", "query_row", "rank").collect())
    hits = _guarded_hits(hits, queries, library, corrected, blocked, veto)
    donors = (hits.sort(["qid", "rank", "lib_row"]).unique(["qid", "mkey"], keep="first", maintain_order=True)
              .group_by("qid", maintain_order=True).head(MAX_DONORS)
              .select(bag_id=pl.col("qid"), lib_row=pl.col("lib_row"), key=pl.col("mkey"),
                      formula=pl.col("formula"), rank=pl.col("lib_row").cum_count().over("qid") - 1,
                      exact_eligible=pl.lit(False), query_row=pl.col("query_row"), sim=pl.col("score")))
    deep_proof = {}
    if wide:
        deeper, proof = _deep_hits(data, queries, library, analog, guard)
        deeper = _guarded_hits(deeper, queries, library, corrected, blocked, veto)
        columns = ("qid", "mkey", "mol_id", "lib_row", "formula", "query_row", "score")
        tail = pl.concat([hits.select(columns), deeper.select(columns)], how="vertical_relaxed")
        at = tail["lib_row"].to_numpy()
        valid = ((library.adduct_id[at] >= 0) & np.isfinite(library.precursor_mz[at])
                 & (library.precursor_mz[at] > 0))
        tail = tail.filter(pl.Series(valid) & pl.col("score").is_finite() & (pl.col("score") > 0))
        tail = (tail.sort("qid", "score", "lib_row", "query_row", descending=[False, True, False, False])
                .rename({"qid": "bag_id", "mkey": "key", "score": "sim"}))
        donors = extend_donors(donors, tail, donor_width, group="bag_id", key="key")
        deep_proof = {"deeper_coverage": proof}
        owners = pl.Series(library.mol_id[donors["lib_row"].to_numpy()].astype(np.int64, copy=False))
        references = corrected.filter(pl.col("mol_id").is_in(owners.implode()))
    else:
        references = corrected.join(hits.select("mol_id").unique(), on="mol_id", how="semi")
    return donors, references, {"analog": receipt.file_digest(analog_path), "outputs": checked,
                                "joint_reference_guard": guard, "external_panels": inputs, **deep_proof}


def stage(data: Path, out: Path, width: int, workers: int, *, donor_width=MAX_DONORS) -> dict:
    width_fields = donor_width_fields(donor_width)
    c3 = data / C3
    c3_meta = load_json(c3 / "panels.json")
    release = data / OMNI / "eval"
    composed = load_json(release / "clean-z-composed.json")
    read = load_json(data / OMNI / "read/clean-z.json")
    ckpt = check(data.parent / OMNI_CKPT, read["inputs"][str(OMNI_CKPT)])
    qbound = check(c3 / "queries.parquet", c3_meta["outputs"]["queries.parquet"])
    q = pl.read_parquet(c3 / "queries.parquet").filter(pl.col("panel") == "clean_z").select("qid", "pool", "formula", "spectra")
    if dict(q.group_by("pool").len().iter_rows()) != NA_POOL:
        raise ValueError("clean-z query denominator changed")
    qparts, signed = [], {}
    for source in SHARDS:
        root = release / source
        stamps = {file: check(root / file, digest) for file, digest in composed["inputs"][source].items()}
        for file in (SCORE_REL, SCORE_INFO):
            stamps[str(file)] = check(root / file, read["inputs"][str((root / file).relative_to(data.parent))])
        r = load_json(root / SCORE_INFO)
        if r["network"]["ckpt"] != str(OMNI_CKPT) or r["precision"] != "float16":
            raise ValueError(f"{source}: score is not from the sealed fp16 Omni-NP checkpoint")
        qparts.append(pl.read_parquet(root / "queries.parquet", columns=["qid", "spectra"])
                      .with_columns(pl.col("qid").cast(pl.Int64), native=pl.lit(source)))
        signed[source] = stamps
    ledger = dispositions(q, pl.concat(qparts))
    active = ledger.filter(pl.col("status") == "native_compatible")
    if (len(active) != 685 or len(ledger.filter(pl.col("status") == "changed_acquisitions")) != 3
            or len(ledger.filter(pl.col("status") == "scanless")) != 1):
        raise ValueError("registered clean-z native intersection changed")

    catalogue = data / "e2s/isomers"
    catalogue_digest = check(catalogue / "meta.json", load_json(release / SHARDS[0] / "build.json")["inputs"]["catalogue"])
    db = IsomerStore.open(catalogue, unmasked=True)
    picked = {}
    for source in SHARDS:
        root = release / source
        rows = pl.read_parquet(root / "table.parquet", columns=["qid", "ik14", "isomer_row", "row", "ok"])
        scores = pl.read_parquet(root / SCORE_REL, columns=["qid", "ik14", "score"])
        bags = active.filter(pl.col("native") == source).select(pl.col("qid").cast(rows.schema["qid"]), "formula")
        picked[source] = nominate(rows, scores, bags, width)
    distinct = pl.concat(picked.values()).get_column("isomer_row").unique().sort().to_numpy()
    keys = db.metric_keys(distinct, workers).astype(str).tolist()
    group_ids = db.group_of(distinct)
    formulas = {g: db.formula(g) for g in np.unique(group_ids)}
    identities = pl.DataFrame({"isomer_row": distinct, "ik14": db.ik14[distinct].astype(str).tolist(),
                               "key": keys, "smiles": db.smiles(distinct),
                               "db_formula": [formulas[g] for g in group_ids]})

    donors, references, donor_receipt = stage_donors(data, q, c3_meta, workers, donor_width=donor_width)
    refs_path = out / "reference_structures.parquet"
    references.write_parquet(refs_path)
    readout = []
    guard_manifests = {}
    for source in SHARDS:
        root, stage_dir = release / source, out / source
        stage_dir.mkdir()
        votes = picked[source].join(identities, on=["isomer_row", "ik14"], how="left", validate="m:1", maintain_order="left")
        if votes["smiles"].null_count() or not (votes["db_formula"] == votes["formula"]).all():
            raise ValueError(f"{source}: native catalogue row identity or formula changed")
        rows = rank_keyed(votes)
        graph = verify_drawings(root, rows)
        bags = active.filter(pl.col("native") == source).select(pl.col("qid").cast(rows.schema["qid"]), "spectra")
        bags = bags.with_columns(bag_id=pl.col("qid")).select("bag_id", "qid", "spectra")
        native = stage_dir / "native"
        stamps = stage_table(root, native, rows, bags, graph)
        bags.write_parquet(stage_dir / "bags.parquet")
        rows.drop("smiles").write_parquet(stage_dir / "lists_s3.parquet")
        rows.select("row", "smiles").unique().sort("row").write_parquet(stage_dir / "drawings.parquet")
        bag_donors = donors.join(bags.select(pl.col("bag_id").cast(pl.Int64)), on="bag_id", how="semi")
        bag_donors = bag_donors.with_columns(pl.col("bag_id").cast(rows.schema["bag_id"]))
        bag_donors.write_parquet(stage_dir / "donors.parquet")
        ref_path = {"path": "../reference_structures.parquet", "digest": receipt.file_digest(refs_path)}
        metadata = {"format": FORMAT, **width_fields, "tables": {"reference_structures": ref_path}, "stores": {},
                    "parents": {"native": signed[source], "nomination_checkpoint": ckpt,
                                "catalogue": catalogue_digest, "c3_acquisitions": qbound,
                                "donor_receipt": donor_receipt,
                                "graph_and_counts": stamps}}
        for role, (filename, _) in TABLES.items():
            if role != "reference_structures":
                metadata["tables"][role] = {"path": filename, "digest": receipt.file_digest(stage_dir / filename)}
        raw, lib = data / "corpus/spectra_store", data / "library/spectra_store"
        for role, path, names in (
            ("packed", native / "spectra", SPECTRA_INPUTS), ("graph", native / "packed", ("packed.json",)),
            ("query_store", raw, STORE_FILES), ("reference_store", lib, STORE_FILES),
        ):
            names = (*names, "packed.json") if role == "packed" and (path / "packed.json").exists() else names
            metadata["stores"][role] = {
                "path": str(path) if role in ("query_store", "reference_store") else f"native/{path.name}",
                "files": {name: fingerprint((path / name).resolve()) for name in names},
            }
        receipt.write(stage_dir / "input.json", metadata)
        guard_manifests[source] = receipt.file_digest(stage_dir / "input.json")
        readout.append(rows.group_by(pl.col("qid").cast(pl.Int64)).len().rename({"len": "n_candidates"}))
    coverage = (ledger.drop("native_spectra").join(pl.concat(readout), on="qid", how="left", validate="1:1")
                .join(donors.group_by("bag_id").len().rename({"bag_id": "qid", "len": "n_guarded_donors"}),
                      on="qid", how="left", validate="1:1").with_columns(pl.col("n_candidates", "n_guarded_donors").fill_null(0))
                .sort("qid"))
    coverage.write_parquet(out / "coverage.parquet")
    census = coverage.group_by("pool", "status").agg(pl.len(), pl.col("n_candidates").sum(),
                                                     (pl.col("n_guarded_donors") > 0).sum().alias("donor_bags")).sort(
                                                         "pool", "status").to_dicts()
    return {"scope": "formula-conditioned catalogue-only native intersection; no truth insertion or full clean-z MRR",
            "width": width, **width_fields,
            "nomination": "sealed Omni-NP fp16 on exact same acquisitions, then metric-key deduplication",
            "checkpoint": ckpt, "inputs": {"c3_queries": qbound,
                                          "native_composed": receipt.file_digest(release / "clean-z-composed.json"),
                                          "sealed_scores": receipt.file_digest(data / OMNI / "read/clean-z.json"),
                                          "donors": donor_receipt},
            "outputs": {"coverage.parquet": receipt.file_digest(out / "coverage.parquet"),
                        "reference_structures.parquet": receipt.file_digest(refs_path), "shards": guard_manifests},
            "coverage": census}


@cache
def fingerprint(path: Path) -> dict:
    return receipt.file_digest(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--donor-width", type=int, default=MAX_DONORS)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".stage-clean-z-") as directory:
        tmp = Path(directory) / "views"
        tmp.mkdir()
        with usage.Scope() as scope:
            manifest = stage(args.data.resolve(), tmp, args.width, grant(), donor_width=args.donor_width)
        manifest["usage"] = scope.report()
        receipt.write(tmp / "clean-z.json", manifest)
        tmp.rename(args.out)
    print(json.dumps({"coverage": manifest["coverage"], "usage": manifest["usage"]}, indent=1))


if __name__ == "__main__":
    main()
