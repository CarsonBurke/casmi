"""Project both independent IsoFormer lanes into one counted native table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.e2s.kpack import CountShape, PackedSpectra, PackedStore, RaggedShape, pack_store
from casmi.e2s.ktrain import KConfig, count_pass, keys_of
from casmi.omni.data import store_peak_counts
from casmi.omni.evaluate import COUNT_HITS, count_basis, readable_spectra
from casmi.omni.evaluate import prepare as prepare_table
from casmi.omni.startup import file_identity
from casmi.spectra import SpectrumStore
from scripts.iso_rag.c1_census import GUARD, LIBRARY, META, checked, output, read
from scripts.iso_rag.pack import SPECTRA_INPUTS, STORE_FILES, _check_spectra
from scripts.iso_unified.geometry import verify_vectors
from scripts.iso_unified.score import counts_cover
from scripts.omni_np.edges import CountInputs, stage_missing

LANES = frozenset({"selection", "calibration"})
VARIANTS = frozenset({"primary", "absent"})
BAG_FIELDS = ("bag_id", "qid", "lane", "variant", "spectra", "truth_key", "truth_formula", "bag_has_truth")
CANDIDATE_FIELDS = ("bag_id", "qid", "ik14", "key", "formula", "rank", "smiles", "ok", "is_true")
FORMAT = "iso-rag-held-native-v1"


def bind_slate(bags: pl.DataFrame, candidates: pl.DataFrame, reserved: pl.DataFrame) -> None:
    """Require the exact issued acquisition bags and a key-disjoint ABSENT intervention."""
    if (bags["bag_id"].is_duplicated().any() or any(bags.select(*BAG_FIELDS).null_count().row(0))
            or any(candidates.select(*CANDIDATE_FIELDS).null_count().row(0))
            or reserved["qid"].is_duplicated().any() or reserved["metric_key"].is_duplicated().any()
            or set(bags["lane"]) != LANES or set(bags["variant"]) != VARIANTS):
        raise ValueError("held slots, candidates or reserved owner roles are ambiguous")
    projection = (reserved.select("qid", "lane", "spectra", truth_key="metric_key", truth_formula="formula")
                  .join(pl.DataFrame({"variant": sorted(VARIANTS)}), how="cross")
                  .with_columns(bag_has_truth=pl.col("variant") == "primary"))
    fields = BAG_FIELDS[1:]
    actual = bags.select(*fields).sort("qid", "variant")
    expected = projection.select(*fields).cast(actual.schema).sort("qid", "variant")
    if not actual.equals(expected):
        raise ValueError("held native bags differ from the certified split or physical acquisition roster")
    if (candidates.select("bag_id", "key").is_duplicated().any()
            or candidates.select("bag_id", "ik14").is_duplicated().any()
            or candidates.select("bag_id", "rank").is_duplicated().any()
            or candidates.filter((pl.col("key").str.len_bytes() != 14) | (pl.col("rank") < 0)).height
            or not candidates["ok"].all()):
        raise ValueError("held candidate identities or ranks are invalid before native packing")
    bound = candidates.join(bags.select("bag_id", "qid", "truth_key", "truth_formula", "bag_has_truth"),
                            on=("bag_id", "qid"), how="left", validate="m:1")
    if (bound["truth_key"].null_count() or bound.filter(
            (pl.col("is_true") != (pl.col("key") == pl.col("truth_key")))
            | (pl.col("is_true") & ~pl.col("bag_has_truth"))
            | (~pl.col("is_true") & pl.col("key").is_in(reserved["metric_key"].implode()))
            | (pl.col("formula") != pl.col("truth_formula"))).height):
        raise ValueError("a held candidate has another query, formula or truth label")
    positive = bags.filter("bag_has_truth").select("bag_id")
    if positive.join(candidates.filter("is_true").select("bag_id"), on="bag_id", how="anti").height:
        raise ValueError("a primary bag lost its inserted truth")


def admitted_bags(bags: pl.DataFrame, usable: np.ndarray) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Keep the denominator and preserve any acquisition names the scorer cannot read."""
    records = bags["spectra"].to_list()
    scans = np.unique(bags["spectra"].explode(empty_as_null=False).to_numpy())
    if (len(scans) and (scans.min() < 0 or scans.max() >= len(usable))
            or any(len(set(scan)) != len(scan) or scan != sorted(scan) for scan in records)):
        raise ValueError("a reserved spectrum lists a nonphysical or repeated acquisition")
    kept = [[s for s in scans if usable[s]] for scans in records]
    missing = [[s for s in scans if not usable[s]] for scans in records]
    coverage = bags.select("bag_id", "qid", "lane", "variant", source_spectra="spectra").with_columns(
        unsupported_spectra=pl.Series(missing, dtype=pl.List(pl.Int64)),
    )
    return bags.with_columns(spectra=pl.Series(kept, dtype=pl.List(pl.Int64))), coverage


def pack_coverage(bags: pl.DataFrame, candidates: pl.DataFrame, coverage: pl.DataFrame) -> pl.DataFrame:
    per_bag = candidates.group_by("bag_id").agg(
        pl.len().alias("candidates"), pl.col("ok").sum().alias("native_candidates"),
        (pl.col("ok") & pl.col("is_true")).sum().alias("native_truths"),
    )
    report = (coverage.join(per_bag, on="bag_id", how="left", validate="1:1").with_columns(
        pl.col("candidates", "native_candidates", "native_truths").fill_null(0),
    ).join(bags.select("bag_id", spectra_kept=pl.col("spectra").list.len()), on="bag_id", validate="1:1"))
    return report.with_columns(paired_eligible=(
        (pl.col("native_candidates").n_unique().over("qid") == 1)
        & (pl.col("native_candidates").min().over("qid") > 0)
        & (pl.col("native_truths").sum().over("qid") == 1)
    )).sort("bag_id")


def physical_keys(candidates: pl.DataFrame, bags: pl.DataFrame) -> np.ndarray:
    """Bind each graph/acquisition once, including pairs shared by the two variants."""
    live = candidates.filter("ok").select("bag_id", "row").join(
        bags.select("bag_id", "spectra"), on="bag_id", validate="m:1",
    ).explode("spectra", empty_as_null=False)
    return np.unique(keys_of(live["row"].to_numpy(), live["spectra"].to_numpy()))


def bind_raw(data: Path, selection: dict, reserved: pl.DataFrame) -> tuple[SpectrumStore, dict]:
    """Check the native raw scans against the exact acquisition prefix used by the copy replay."""
    guard_path = checked(data / GUARD / "manifest.json", selection["inputs"]["guard"])
    guard = read(guard_path)
    meta = checked(data / META, guard["inputs"][str(META)])
    corpus = SpectrumStore(meta.parent)
    library_path = data / LIBRARY
    replay = selection["inputs"]["replay"]["raw_arrays"]
    for name in ("meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy"):
        checked(library_path / name, replay[name])
    library = SpectrumStore(library_path)
    scans = reserved["spectra"].explode(empty_as_null=False).unique().sort().to_numpy()
    if len(scans) == 0 or scans.min() < 0 or scans.max() >= len(corpus) or scans.max() >= len(library):
        raise ValueError("the held roster addresses scans outside the certified corpus prefix")
    key = ("mol_id", "spec_id", "mode", "precursor_mz")
    if (not corpus.meta[scans].select(*key).equals(library.meta[scans].select(*key))
            or not all(all(np.array_equal(q, r) for q, r in zip(corpus.peaks(int(scan)), library.peaks(int(scan)), strict=True))
                       for scan in scans)):
        raise ValueError("the native held scans differ from the acquisitions screened for copies")
    return corpus, {"guard": receipt.file_digest(guard_path), "replay": replay}


def prepare(data: Path, selection_dir: Path, roster_dir: Path, stage: Path, target: Path) -> dict:
    selection_path, roster_path = selection_dir / "manifest.json", roster_dir / "manifest.json"
    selection, roster = read(selection_path), read(roster_path)
    reserve_path = output(selection_dir, selection, "roster.parquet")
    impact_path = checked(selection_dir.parent / "fit-impact/manifest.json", roster["inputs"]["fit_impact"])
    impact = read(impact_path)
    if (selection["format"] != "iso-rag-selection-v1" or roster["format"] != "iso-rag-held-roster-v1"
            or receipt.file_digest(selection_path) != roster["inputs"]["selection"]
            or receipt.file_digest(reserve_path) != roster["inputs"]["selection_roster"]
            or impact["counts"]["selection_issued_witnesses"] != 0):
        raise ValueError("the native held candidates require the certified independent reserve")
    reserved, bags, t = (pl.read_parquet(path) for path in (
        reserve_path, output(roster_dir, roster, "bags.parquet"), output(roster_dir, roster, "lists_s3.parquet"),
    ))
    bind_slate(bags, t, reserved)
    spectra, inputs = bind_raw(data, selection, reserved)
    usable = readable_spectra(spectra, high_res_only=True) & (np.diff(spectra.peak_off) > 0)
    bags, coverage = admitted_bags(bags, usable)
    q = bags.select(qid="bag_id", spectra="spectra")

    # Give the stock reader distinct query IDs for the two candidate contexts.
    # Keep source query IDs and label metadata in the Stage 3 ledger separately.
    network_cols = ["ik14", "key", "formula", "rank", "smiles"]
    projected = t.select(pl.col("bag_id").alias("qid"), *network_cols)
    p = prepare_table(projected, q, spectra, SimpleNamespace(max_peaks=128, intensity_power=.5), workers=grant())
    requested = t.select("bag_id", "qid", *network_cols, "is_true")
    lists = requested.join(p.t.rename({"qid": "bag_id"}).select("bag_id", "key", "row", "ok"),
                           on=("bag_id", "key"), how="left", validate="1:1", maintain_order="left")
    if lists["row"].null_count():
        raise ValueError("a frozen held candidate was lost during graph projection")
    drawings = lists.select("row", "smiles").unique().sort("row")
    if drawings["row"].is_duplicated().any() or drawings.height != len(p.rows):
        raise ValueError("the native graph stream does not preserve the candidate drawing row space")
    report = pack_coverage(bags, lists, coverage)
    keys = physical_keys(lists, bags)
    if not len(keys):
        raise ValueError("the signed held roster has no scorable candidate/acquisition pairs")
    stage.mkdir()
    for name, frame in (("bags", bags), ("lists_s3", lists.drop("smiles")), ("drawings", drawings),
                        ("table", p.t), ("queries", p.q), ("coverage", report)):
        frame.write_parquet(stage / f"{name}.parquet")
    graph, packed = stage / "packed", stage / "spectra"
    pack_store([(p.mols, int(i)) for i in p.rows], graph, threads=grant())
    row_id = receipt.file_digest(stage / "drawings.parquet")["sha256"][:32]
    receipt.write(graph / "packed.json", read(graph / "packed.json") | {"rows_id": row_id})
    p.spectra.save(packed)
    scans = bags["spectra"].explode(empty_as_null=False).unique().sort().to_numpy()
    _check_spectra(PackedSpectra.load(packed), spectra, scans)
    np.save(stage / "raw_peaks.npy", store_peak_counts(p.spectra, spectra.path), allow_pickle=False)
    np.save(stage / "missing.npy", keys, allow_pickle=False)
    count = stage_missing(stage, keys, PackedStore(graph), PackedSpectra.load(packed), KConfig(count_pairs=1_500_000))

    inputs |= {"selection": receipt.file_digest(selection_path), "roster": receipt.file_digest(roster_path),
               "fit_impact": receipt.file_digest(impact_path)}
    receipt.write(stage / "build.json", p.summary | {"format": FORMAT, "rows_id": row_id,
                                                    "inputs": inputs, "physical_pairs": len(keys)})
    payload = {str(p.relative_to(stage)): p for p in stage.rglob("*") if p.is_file()}
    outputs = {name: receipt.file_digest(p) for name, p in payload.items()}
    stores = {
        "graph": {"path": str(target / "packed"), "files": {"packed.json": outputs["packed/packed.json"]}},
        "packed": {"path": str(target / "spectra"),
                   "files": {name: outputs[f"spectra/{name}"] for name in SPECTRA_INPUTS}},
        "query_store": {"path": str(spectra.path),
                        "files": {name: receipt.file_digest(spectra.path / name) for name in STORE_FILES}},
    }
    lanes = report.group_by("lane").agg(pl.len().alias("bags"), pl.col("qid").n_unique().alias("queries"),
                                       pl.col("paired_eligible").sum().alias("paired_bags"),
                                       (pl.col("native_candidates") > 0).sum().alias("scored_bags")).sort("lane")
    return {"format": FORMAT, "inputs": inputs, "outputs": outputs, "stores": stores, "rows_id": row_id,
            "file_identity": {name: file_identity(path) for name, path in payload.items()},
            "adducts": list(spectra.adducts.names), "count": count, "missing_keys": len(keys),
            "bags": bags.height, "candidates": lists.height, "scans": len(scans),
            "unsupported_source_scans": int(report["unsupported_spectra"].list.len().sum()) // 2,
            "lanes": lanes.to_dicts(), "source": receipt.source_digests()}


def count(out: Path) -> dict:
    import torch

    from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
    from casmi.omni.train import isotope_counter

    manifest = out / "manifest.json"
    meta = read(manifest)
    if meta["format"] != FORMAT:
        raise ValueError("expected the signed native held geometry")
    for name, identity in meta["file_identity"].items():
        if file_identity(out / name) != identity:
            raise ValueError(f"native geometry changed after staging: {name}")
    basis = count_basis(out, tuple(meta["adducts"]))
    manifest_digest = receipt.file_digest(manifest)
    result_path = out / "count.json"
    edge_path = out / "edges.npz"
    if result_path.exists():
        existing = read(result_path)
        if existing["manifest"] != manifest_digest or existing["basis"] != basis:
            raise ValueError("existing edge count belongs to another held recipe")
        checked(edge_path, existing["output"])
        return existing
    keys = np.load(output(out, meta, "missing.npy"), allow_pickle=False)
    if len(keys) != meta["missing_keys"] or not len(keys):
        raise ValueError("the held physical count plan changed")
    use_expandable_segments()
    use_blocking_sync()
    shape = CountShape(RaggedShape(**meta["count"]["shape"]))
    loader = CountInputs(out, meta, workers=1)
    if (int(loader.ends[-1]) != len(keys) or np.any(np.diff(np.r_[0, loader.ends]) <= 0)
            or loader.buffers.shape != (len(loader.ends), shape.layout()[1])):
        raise ValueError("staged count batches no longer address the held physical pairs")

    isotope = isotope_counter(torch.device("cuda"), tuple(meta["adducts"]))
    with usage.Scope() as scope:
        edges, widest = count_pass(shape, loader, len(keys), print, "independent", lambda _: isotope)
    verify_vectors(keys, edges)
    if not 0 <= widest <= COUNT_HITS:
        raise ValueError(f"the held geometry needs a wider than {COUNT_HITS} matching window: {widest}")
    with TemporaryDirectory(dir=out, prefix=".held-edge-") as tmp:
        path = Path(tmp) / edge_path.name
        np.savez(path, keys=keys, edges=edges, widest=np.int64(widest), hits=np.int64(COUNT_HITS))
        n = counts_cover(path, pl.read_parquet(out / "lists_s3.parquet"), pl.read_parquet(out / "bags.parquet"))
        if n != len(keys):
            raise ValueError("native edge counts and held candidate/acquisition pairs disagree")
        result = {"manifest": manifest_digest, "basis": basis, "instances": n, "widest": widest,
                  "output": receipt.file_digest(path), "cuda_allocated_peak": torch.cuda.max_memory_allocated(),
                  "usage": scope.report()}
        receipt.write(Path(tmp) / result_path.name, result)
        path.replace(edge_path)
        (Path(tmp) / result_path.name).replace(result_path)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="phase", required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("--data", type=Path, required=True)
    prep.add_argument("--selection", type=Path, required=True)
    prep.add_argument("--roster", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    counter = modes.add_parser("count")
    counter.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    if args.phase == "prepare":
        if out.exists():
            p.error(f"output already exists: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent, prefix=".held-native-") as tmp:
            stage = Path(tmp) / "native"
            with usage.Scope() as scope:
                report = prepare(args.data.resolve(), args.selection.resolve(), args.roster.resolve(), stage, out)
            report["usage"] = scope.report()
            receipt.write(stage / "manifest.json", report)
            stage.rename(out)
    else:
        report = count(out)
    print(json.dumps({k: v for k, v in report.items() if k not in ("outputs", "file_identity", "source")}, indent=2))


if __name__ == "__main__":
    main()
