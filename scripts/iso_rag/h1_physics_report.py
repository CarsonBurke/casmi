"""Join observed H1 peaks, native trimming, Stream A edges, and Stream B annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from scripts.iso_rag.c1_census import output, read
from scripts.iso_rag.h1_slate_physics import PACK
from scripts.omni_np.evaluate import H1, H1_DOMINANT_ADDUCTS

ACQ = ["qid", "scan"]
PEAK = [*ACQ, "raw_pos"]
RAW = H1 / "tree/data/test/spectra_store"
RAW_PEAK_FILES = ("mz.npy", "intensity.npy", "peak_off.npy", "ce.npy", "adducts.txt")


def rate(condition: pl.Expr, normalizer: pl.Expr, name: str, *, weighted: bool = True) -> pl.Expr:
    weight = pl.col("raw_weight") if weighted else pl.col("raw_weight").is_not_null().cast(pl.Float64)
    top = pl.when(condition & normalizer).then(weight).otherwise(0.0).sum()
    bottom = pl.when(normalizer).then(weight).otherwise(0.0).sum()
    return pl.when(bottom > 0).then(top / bottom).alias(name)


def peak_metrics(max_matches: int, *, tight: bool) -> list[pl.Expr]:
    all_peaks = pl.lit(True)
    selected = pl.col("keep_p160")
    packed = pl.col("packed_pos") >= 0
    hits = pl.col("marked_matched")
    annotation = pl.col("matched")
    metrics = [
        pl.len().alias("raw_peaks"), packed.sum().alias("packed_peaks"),
        selected.sum().alias("p160_peaks"), pl.col("keep_p256").sum().alias("p256_peaks"),
        rate(packed, all_peaks, "packed_weight_of_raw"),
        rate(selected, all_peaks, "p160_weight_of_raw"),
        rate(pl.col("keep_p256"), all_peaks, "p256_weight_of_raw"),
        rate(pl.col("keep_all_scans_p160"), all_peaks, "all_scans_p160_weight_of_raw"),
        rate(annotation, all_peaks, "annotation_raw_peak_rate", weighted=False),
        rate(annotation, selected, "annotation_p160_peak_rate", weighted=False),
        rate(annotation, selected, "annotation_p160_weight"),
        rate(pl.col("annotation_matches") > 1, selected & annotation, "annotation_p160_ambiguous"),
        rate(pl.col("annotation_matches") >= max_matches, selected & annotation,
             "annotation_p160_at_cap", weighted=False),
        rate(pl.col("carrier_supported") & ~pl.col("proton_supported"), selected,
             "annotation_p160_carrier_only_weight"),
        rate(pl.col("proton_supported") & ~pl.col("carrier_supported"), selected,
             "annotation_p160_proton_only_weight"),
        rate(hits, all_peaks, "edges_raw_peak_rate", weighted=False),
        rate(hits, packed, "edges_packed_peak_rate", weighted=False),
        rate(hits, selected, "edges_p160_peak_rate", weighted=False),
        rate(hits, packed, "edges_packed_weight"),
        rate(hits, selected, "edges_p160_weight"),
        rate(hits & selected, all_peaks, "edges_p160_weight_of_raw"),
        rate(hits & ~selected, all_peaks, "edges_dropped_weight_of_raw"),
        rate(hits & ~pl.col("marked_measured_precursor"), selected & ~pl.col("marked_measured_precursor"),
             "edges_p160_nonprecursor_weight"),
        rate(pl.col("marked_fragment_edge"), selected, "fragment_edges_p160_weight"),
        rate(annotation & ~hits, selected, "annotation_only_p160_weight"),
        rate(hits & ~annotation, selected, "edges_only_p160_weight"),
        rate(pl.col("rival_matched"), selected, "rival_edges_p160_weight"),
        rate(hits & ~pl.col("rival_matched"), selected, "truth_only_p160_weight"),
        rate(pl.col("rival_matched") & ~hits, selected, "rival_only_p160_weight"),
        *(rate(pl.col(f"marked_{name}"), selected, f"{name}_p160_weight") for name in (
            "carrier_only", "proton_only", "both_carrier_and_proton", "isotope_rescue", "water_rescue",
            "h_shift_rescue", "multicut", "intact_solvent_loss", "separate_proton_isotope_rescue",
            "loss_frame_rescue", "loss_frame_lost", "free_carrier_mono_rescue",
        )),
    ]


    if tight:
        clean = pl.col("marked_tight_match")
        rival = pl.col("rival_tight_match")
        metrics.extend([
            rate(clean, selected, "tight_p160_weight"),
            rate(rival, selected, "tight_rival_p160_weight"),
            rate(clean & ~rival, selected, "tight_truth_only_p160_weight"),
            rate(rival & ~clean, selected, "tight_rival_only_p160_weight"),
            rate(pl.col("marked_native_edge_count") > 1, selected & hits, "native_p160_multiple_weight"),
            rate(pl.col("marked_tight_edge_count") > 1, selected & clean, "tight_p160_multiple_weight"),
            rate(pl.col("marked_above_native_precursor_unmatched"), selected & ~hits,
                 "above_precursor_share_of_native_unmatched_p160_weight"),
            rate(hits, pl.col("keep_p256"), "edges_p256_weight"),
            rate(hits & ~pl.col("rival_matched"), pl.col("keep_p256"), "truth_only_p256_weight"),
        ])
    return metrics


def summarize(peaks: pl.DataFrame, scans: pl.DataFrame, max_matches: int) -> dict:
    """Use numerator-preserving aggregate rates and explicit physical denominators."""
    scope = (peaks.join(scans.select(*ACQ, "adduct", "intact_precursor_error_ppm", "precursor_annotated",
                                    "scan_p160", "heavy", "bag_has_truth"),
                        on=ACQ, validate="m:1")
             .with_columns(common=pl.col("adduct").is_in(H1_DOMINANT_ADDUCTS)))
    heavy, common = pl.col("heavy"), pl.col("common")
    groups = {
        "all": pl.lit(True), "lt550": ~heavy, "ge550": heavy,
        "proton_common": common, "minor": ~common,
        "light_common": ~heavy & common, "light_minor": ~heavy & ~common,
        "heavy_common": heavy & common, "heavy_minor": heavy & ~common,
    }
    for ion in scope["adduct"].unique().sort():
        selected = pl.col("adduct") == ion
        groups[ion] = selected
        groups[f"lt550 {ion}"] = selected & ~heavy
        groups[f"ge550 {ion}"] = selected & heavy
    counts = peak_metrics(max_matches, tight="marked_tight_match" in peaks.columns)
    scan_fields = [
        pl.len().alias("scans"), pl.col("qid").n_unique().alias("queries"),
        pl.col("scan_p160").sum().alias("p160_scans"),
        pl.col("precursor_annotated").mean().alias("precursor_annotated_rate"),
        pl.col("intact_precursor_error_ppm").abs().median().alias("median_abs_intact_precursor_ppm"),
        pl.col("intact_precursor_error_ppm").abs().quantile(.9).alias("p90_abs_intact_precursor_ppm"),
    ]
    return {name: part.unique(ACQ).select(scan_fields).row(0, named=True)
            | part.select(counts).row(0, named=True)
            for name, condition in groups.items() if len(part := scope.filter(condition))}


def run(root: Path, tight: bool = False) -> dict:
    edge_name = "edges-tight" if tight else "edges"
    dirs = {"edges": root / edge_name, "peaks": root / "peaks", "slate": root / "slate"}
    manifests = {name: read(path / "manifest.json") for name, path in dirs.items()}
    count_path = str(PACK / "edges.npz")
    edge_counts = manifests["slate"]["inputs"][count_path]
    if manifests["edges"]["inputs"][count_path] != edge_counts:
        raise ValueError("the physics audit and ranking archive used different native edge arrays")
    if manifests["peaks"]["inputs"]["raw_peaks"] != [
            manifests["edges"]["inputs"][str(RAW / name)] for name in RAW_PEAK_FILES]:
        raise ValueError("the edge and annotation audits used different physical peak arrays")
    edges = pl.read_parquet(output(dirs["edges"], manifests["edges"], "peaks.parquet")).cast(
        {"qid": pl.UInt32, "scan": pl.UInt32, "raw_pos": pl.UInt16},
    )
    if set(edges["role"].unique()) != {"truth", "kin2_rival"}:
        raise ValueError("comparison roles changed from frozen truth and fixed same-formula rival")
    geom = edges.select(pl.exclude("role").name.map(lambda name: name if name in PEAK else f"marked_{name}"),
                        "role")
    truth = geom.filter(role="truth").drop("role")
    rival_fields = [pl.col("marked_matched").alias("rival_matched")]
    if tight:
        rival_fields.append(pl.col("marked_tight_match").alias("rival_tight_match"))
    rival = geom.filter(role="kin2_rival").select(*PEAK, *rival_fields)
    peaks = pl.read_parquet(output(dirs["peaks"], manifests["peaks"], "peaks.parquet"))
    scans = pl.read_parquet(output(dirs["peaks"], manifests["peaks"], "scans.parquet"))
    queries = pl.read_parquet(output(dirs["peaks"], manifests["peaks"], "queries.parquet"))
    selection = ["qid", "query_mass", "truth_row"]
    edge_queries = pl.read_parquet(output(dirs["edges"], manifests["edges"], "queries.parquet"),
                                   columns=selection)
    if not queries.select(selection).sort("qid").equals(edge_queries.sort("qid")):
        raise ValueError("the edge and annotation audits selected different truth drawings")
    slate = pl.read_parquet(output(dirs["slate"], manifests["slate"], "queries.parquet"))
    if not queries.select("qid", "query_mass", "bag_has_truth").sort("qid").equals(
            slate.select("qid", "query_mass", bag_has_truth="truth_present").sort("qid")):
        raise ValueError("the frozen owner mass, labels, or IDs diverged between audit parts")
    scans = scans.join(queries.select("qid", "heavy", "bag_has_truth"), on="qid", validate="m:1")
    joined = (peaks.join(queries.filter("bag_has_truth").select("qid"), on="qid", how="semi")
              .join(truth, on=PEAK, validate="1:1")
              .join(rival, on=PEAK, validate="1:1"))
    expected = peaks.join(queries.filter("bag_has_truth").select("qid"), on="qid", how="semi").height
    if not joined.height == truth.height == rival.height == expected:
        raise ValueError("raw peak identities differ between annotations and paired native edge coverage")
    cohorts = summarize(joined, scans, manifests["peaks"]["config"]["max_matches"])
    # Formula-only annotations on the nine absent slates are counted separately.
    all_annotations = {
        "queries": queries.height, "scans": scans.height, "raw_peaks": peaks.height,
        "p160_peaks": int(peaks["keep_p160"].sum()),
        "p160_annotated_peaks": int(peaks.filter("keep_p160")["matched"].sum()),
    }
    result = {
        "scope": "145 reachable H1 standards, exact physical peak joins, rates weighted by original sqrt intensity",
        "inputs": {name: receipt.file_digest(directory / "manifest.json") for name, directory in dirs.items()},
        "native_edge_counts": edge_counts, "all_annotations": all_annotations, "paired_geometry": cohorts,
        "source": receipt.source_digests(),
    }
    path = root / ("mechanisms-tight.json" if tight else "mechanisms.json")
    receipt.write(path, result)
    return cohorts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tight", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope:
        cohorts = run(args.root, args.tight)
    columns = ("scans", "edges_p160_weight", "annotation_p160_peak_rate",
               "truth_only_p160_weight", "rival_only_p160_weight")
    if args.tight:
        columns += ("tight_p160_weight", "tight_truth_only_p160_weight", "tight_rival_only_p160_weight")
    print(json.dumps({name: {c: cohorts[name][c] for c in columns}
                      for name in ("all", "lt550", "ge550", "proton_common", "minor")}, indent=2))
    print(scope.report())


if __name__ == "__main__":
    main()
