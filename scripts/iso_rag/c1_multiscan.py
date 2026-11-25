"""Compare exact reference scan expansion on the unchanged signed W1 donor owners."""

from __future__ import annotations

import argparse
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.analogs import _clean
from casmi.isoformer.library_exact import CANDIDATE, pool_exact_scans
from casmi.isoformer.library_pack import _scan_to_ion
from casmi.isoformer.library_peaks import prepare_reference, reference_cosines
from casmi.metric import grouped_rr
from casmi.spectra import SpectrumStore
from scripts.iso_rag.c1_census import (
    ANALOG,
    GUARD,
    HISTORICAL_PROCESSED,
    metadata,
    output,
    source_snapshots,
    w1_roles,
)
from scripts.iso_rag.donor_signal_audit import quarantine
from scripts.iso_rag.reference_guard import copy_components
from scripts.iso_rag.v4_preflight import read, signed_table, verified
from scripts.iso_unified.evaluate import paired

RAG = Path("tmp/iso_rag_20261125")
CENSUS = Path("tmp/iso_rag_20261124/c1-w1")
W1 = Path("tmp/iso_unified_20261124/eval/w1")
SLOT = ("bag_id", "key", "lib_row")
LIVE_BAG = ("bag_id", "key")
ARMS = ("prefix_scans", "prefix_owners_full", "wide_owners_full")
IDENTITY = ("bag_id", "qid", "ik14")
E2E = Path("tmp/gemini_20261125/e2e_v1/w1.parquet")


def copy_rows(data: Path, spec: dict, bags: pl.DataFrame, census: Path, wide: Path) -> tuple[np.ndarray, dict]:
    analog = read(data / ANALOG)["guard"]
    guard_path = verified(data / GUARD / "manifest.json", analog["guard"])
    guard = read(guard_path)
    held = pl.read_parquet(output(guard_path.parent, guard, "outer-keys.parquet"))["metric_key"]
    meta, _ = metadata(data, guard, analog["mirrors"])
    exact, registered, registered_proof = source_snapshots(data, meta, analog["mirrors"])
    blocked, _, _, _ = w1_roles(data, guard, meta, bags, held)
    historical = verified(data / HISTORICAL_PROCESSED, analog["processed_copy_input"])
    legacy = pl.read_parquet(historical, columns=["kind", "row"]).filter(kind="processed")
    blocked = np.union1d(blocked, legacy["row"].to_numpy())
    census_edges = output(census.parent, read(census), "contained-copy-witnesses.parquet")
    edges = wide / "contained-copy-witnesses.parquet"
    processed = pl.read_parquet(edges)
    if len(processed) != spec["exact_library"]["copy_witnesses"]:
        raise ValueError("wide W1 processed-copy roster changed since retrieval")
    union = np.concatenate((registered, *(t.select("query_row", "reference_row").to_numpy() for t in
                                         (processed, pl.read_parquet(census_edges)))), axis=0)
    groups = copy_components(exact, union)
    return np.isin(groups, np.unique(groups[blocked])), {
        "analog_guard": guard_path, "registered": registered_proof, "legacy": historical,
        "current_copy_edges": edges, "census_copy_edges": census_edges}


def metrics(bags, candidates, arm_columns):
    table = candidates.join(bags.select("bag_id", "truth_key"), on="bag_id", validate="m:1").sort("bag_id", "row")
    bid = table["bag_id"].to_numpy()
    start = np.flatnonzero(np.r_[True, np.diff(bid) != 0])
    keys, true = table["key"].to_numpy(), (table["key"] == table["truth_key"]).to_numpy()
    observed = pl.DataFrame({"bag_id": bid[start], **{
        arm: np.nan_to_num(grouped_rr(start, true, table[arm].to_numpy(), keys)) for arm in arm_columns}})
    results = (bags.select("bag_id", "pool", "cls", "family").join(observed, on="bag_id", how="left", validate="1:1")
               .with_columns(pl.col(*arm_columns).fill_null(0)))
    return results, {
        "mrr25": {arm: float(results[arm].mean()) for arm in arm_columns},
        "paired": {f"{a}-vs-{b}": paired((results[a] - results[b]).to_numpy(), results["family"].to_numpy())
                   for a, b in zip(arm_columns[1:], arm_columns[:-1], strict=True)}}


def run(data: Path, out: Path) -> dict:
    root = data / RAG
    c1 = data / CENSUS / "census.json"
    census = read(c1)
    spec_path = root / "wide-donors/w1-input/input.json"
    side = root / "v4-flash-sidecars/w1-r25/manifest.json"
    spec, signed = read(spec_path), read(side)
    if (census["lane"] != "w1" or census.get("cross_adduct") or not census["replay"]
            or signed["inputs"]["origin"] != receipt.file_digest(spec_path) or signed["width"] != 25):
        raise ValueError("C1 requires same-adduct W1 copy replay and the signed full donor roster")
    native = verified(data / W1 / "eval.json", census["inputs"]["native"])
    release = read(native)
    labels_file = output(native.parent, release, "bags.parquet")
    labels = pl.read_parquet(labels_file).sort("bag_id")
    excluded, _ = quarantine(root / "wide-donors", labels, release["outputs"]["bags.parquet"], census["inputs"]["native"])
    eligible = labels.filter(~excluded)
    c1_labels = eligible.filter(pl.col("cls") == "C1")
    candidates = pl.read_parquet(signed_table(spec_path, "candidates"), columns=[*CANDIDATE, "qid", "ik14", "ok"]).filter("ok")
    if eligible.height != 2736 or candidates.select(CANDIDATE).is_duplicated().any():
        raise ValueError("the exact comparison changed the native W1 candidate or query population")
    blocked, copy = copy_rows(data, spec, labels, c1, spec_path.parent)
    pairs_file = output(c1.parent, census, "pairs.parquet")
    historical = pl.read_parquet(pairs_file)
    source_candidates = pl.read_parquet(output(native.parent, release, "lists_s3.parquet"),
                                        columns=list(CANDIDATE))
    if historical.join(source_candidates, on=CANDIDATE, how="anti").height:
        raise ValueError("a census reference addresses an unknown source candidate")
    # The census uses source slate rows. Exact comparisons bind the same
    # corrected key to each of its live, projected native drawings.
    pairs = (historical.select(*LIVE_BAG, "query_row", "lib_row").unique()
             .join(candidates.select(CANDIDATE), on=LIVE_BAG)
             .join(eligible.select("bag_id"), on="bag_id", how="semi"))
    if pairs["lib_row"].min() < 0 or pairs["lib_row"].max() >= len(blocked):
        raise ValueError("a reference pair lies outside the native copy map")
    vetoes = int(blocked[pairs["lib_row"].to_numpy()].sum())
    pairs = pairs.filter(~pl.Series(blocked[pairs["lib_row"].to_numpy()]))

    def array(name):
        file = f"{name}.npy"
        return np.load(verified(side.with_name(file), signed["outputs"][file]), mmap_mode="r", allow_pickle=False)

    ids, present = array("bag_ids"), array("donor_present")
    donors = pl.read_parquet(signed_table(spec_path, "donors"),
                             columns=[*SLOT, "rank", "exact_eligible"])
    at = np.searchsorted(ids, donors["bag_id"].to_numpy())
    slots = donors["rank"].to_numpy()
    if (not np.array_equal(ids, labels["bag_id"].to_numpy()) or present.shape != (len(ids), 25)
            or slots.min() < 0 or slots.max() >= 25 or donors.select("bag_id", "rank").is_duplicated().any()
            or (at >= len(ids)).any() or not np.array_equal(ids[at], donors["bag_id"].to_numpy())):
        raise ValueError("donor evidence disagrees with the signed physical R25 rows")
    donors = donors.filter(pl.Series(present[at, slots]))
    prefix = donors.filter((pl.col("rank") < signed["peak_width"]) & pl.col("exact_eligible"))
    pairs = pairs.join(donors.select(LIVE_BAG).unique(), on=LIVE_BAG, how="semi")
    if not 0 < len(pairs) <= 75_000:
        raise ValueError("retrieved-owner expansion exceeded its preregistered comparison count")

    store = spec_path.parent / spec["stores"]["reference_store"]["path"]
    files = census["inputs"]["replay"]["raw_arrays"]
    for name, digest in files.items():
        if signed["inputs"][f"reference_store/{name}"] != digest:
            raise ValueError("C1 replay and wide reference store bindings differ")
        verified(store / name, digest)
    verified(store / "adducts.txt", signed["inputs"]["reference_store/adducts.txt"])
    spectra = SpectrumStore(store)
    if len(spectra) != len(blocked):
        raise ValueError("spectrum and copy namespaces differ")

    @cache
    def prepared(row):
        _, ion = _scan_to_ion(spectra, row)
        peaks = _clean(*spectra.peaks(row), ion.mz)
        return prepare_reference(peaks[:, 0], np.sqrt(peaks[:, 1]), ion)

    unique = pairs.select("query_row", "lib_row").unique().sort("query_row", "lib_row")
    cosines = []
    for qrow, rrow in unique.iter_rows():
        q, r = prepared(qrow), prepared(rrow)
        cosines.append(min(1., reference_cosines(q, r)[0]) if len(q.mz) and len(r.mz) else None)
    scored = pairs.join(unique.with_columns(cosine=pl.Series(cosines, dtype=pl.Float64)),
                        on=("query_row", "lib_row"), validate="m:1")
    comparisons = {
        "prefix_scans": scored.join(prefix.select(SLOT).unique(), on=SLOT, how="semi"),
        "prefix_owners_full": scored.join(prefix.select(LIVE_BAG).unique(), on=LIVE_BAG, how="semi"),
        "wide_owners_full": scored,
    }
    features = {arm: pool_exact_scans(rows, eligible) for arm, rows in comparisons.items()}
    feature_table = features["wide_owners_full"].rename({"exact_score": "wide_owners_full"})
    for name in ARMS[:2]:
        feature_table = feature_table.join(features[name].rename({"exact_score": name}), on=CANDIDATE,
                                          how="left", validate="1:1")
    ranked_rows = candidates.join(feature_table, on=CANDIDATE, how="left", validate="1:1")
    per_query, overall = metrics(eligible, ranked_rows, ARMS)
    per_c1, c1_read = metrics(c1_labels, ranked_rows, ARMS)

    e2e_file = data / E2E
    e2e_receipt = e2e_file.with_suffix(".receipt.json")
    e2e = read(e2e_receipt)
    if (e2e["inputs"]["default/library"] != receipt.file_digest(side)
            or e2e["inputs"]["candidates"] != spec["tables"]["candidates"]["digest"]):
        raise ValueError("E2E comparator does not address these physical candidates and donors")
    score = pl.read_parquet(verified(e2e_file, e2e["output"]), columns=[*IDENTITY, "score"])
    e2e_rows = ranked_rows.join(score, on=IDENTITY, validate="1:1")
    if e2e_rows.height != ranked_rows.height or not e2e_rows["score"].is_finite().all():
        raise ValueError("E2E comparator lacks live scores on the shared roster")
    e2e_rows = (e2e_rows.with_columns(e2e=pl.col("score").rank().over("bag_id") / 128)
                .with_columns(expanded=pl.col("e2e") + .5 * (pl.col("prefix_owners_full").fill_null(0.)
                                                            - pl.col("prefix_scans").fill_null(0.))))
    _, e2e_all = metrics(eligible, e2e_rows, ("e2e", "expanded"))
    _, e2e_c1 = metrics(c1_labels, e2e_rows, ("e2e", "expanded"))

    out.mkdir(parents=True, exist_ok=False)
    per_query.write_parquet(out / "w1.parquet")
    per_c1.write_parquet(out / "c1.parquet")
    feature_table.sort("bag_id", "row").write_parquet(out / "exact-features.parquet")
    return receipt.receipt({
        "census": c1, "pairs": pairs_file, "w1": native, "spec": spec_path, "sidecar": side,
        **{name: path for name, path in copy.items() if isinstance(path, Path)},
        "c1_query_scores": out / "c1.parquet", "w1_query_scores": out / "w1.parquet",
        "exact_features": out / "exact-features.parquet", "e2e_scores": e2e_receipt},
        {"queries": eligible.height, "c1_bags": c1_labels.height, "new_copy_vetoes": vetoes,
         "scored_physical_pairs": unique.height,
         "pairs": {arm: len(value) for arm, value in comparisons.items()},
         "scored_candidates": {arm: len(value) for arm, value in features.items()},
         "registered_processed": copy["registered"], "overall": overall, "c1": c1_read,
         "e2e_overall": e2e_all, "e2e_c1": e2e_c1})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = run(args.data.resolve(), args.out.resolve())
    report["config"]["usage"] = scope.report()
    receipt.write(args.out / "read.json", report)
    print(report["config"], flush=True)


if __name__ == "__main__":
    main()
