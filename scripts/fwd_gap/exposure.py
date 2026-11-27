"""Bind historical and guarded fit exposure and exact acquisition conditions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from scripts.frag_physics.roster import Inputs, read

PAIR = ("panel", "bag_id", "qid", "truth_ik14", "rival_ik14", "truth_row", "rival_row")
V2_COLUMNS = ("fwd_query_exposure", "fwd_truth_exposure", "fwd_rival_exposure", "fwd_pair_clean")
V31_COLUMNS = ("truth_fit_scans", "rival_fit_scans", "both_endpoint_clean")
ROSTER = Path("tmp/frag_physics_20261126")
ADMISSION = Path("tmp/forward_v3_20261126/admission")
REPORT = Path("tmp/forward_v31_20261126/peak-mono-report")
GUARD = Path("tmp/path_ion_full_20261126/audit.json")
CHECKPOINT = "7c5cc914e135e3cb476a528bd515e69d4d826f0332e84365416e531b62901eca"
LEGACY = "e8a7d6f43cea866c33f735410274ab9a4eeb45ce1d763ea49ad31e02c0171a74"
MAJOR = frozenset(("[M+H]+", "[M-H]-"))


def reopen(frame, source, keys, fields, label):
    """Reopen a set of sealed columns, retaining signed nulls and all pair rows."""
    source = source.select(*keys, *fields).cast({key: frame.schema[key] for key in keys}, strict=True)
    cache = [name for name in fields if name in frame]
    merged = frame.join(
        source.rename({name: f"_signed_{name}" for name in fields}),
        on=keys, how="left", validate="1:1", maintain_order="left",
    )
    if cache and merged.filter(pl.any_horizontal([
        pl.col(name).is_not_null() & pl.col(name).ne_missing(pl.col(f"_signed_{name}"))
        for name in cache
    ])).height:
        raise ValueError(f"{label}: existing values differ from the signed source")
    return merged.drop(cache).rename({f"_signed_{name}": name for name in fields})


def _conditions(frame, roster, inputs):
    """Use the signed observation store and exact row addresses, including missing CE."""
    rows = []
    for (panel,), group in frame.group_by("panel"):
        config = roster["panels"][panel]
        query = Path(config["query_store"])
        file = query / "ce.npy"
        metadata = query / "meta.parquet"
        ce = np.load(inputs.bind(file, roster["inputs"][str(file.resolve())]), mmap_mode="r", allow_pickle=False)
        meta = pl.scan_parquet(inputs.bind(metadata, roster["inputs"][str(metadata.resolve())])).select(
            "adduct", "lib", "domain",
        ).with_row_index("ordinal")
        distinct = group["spectra"].explode(empty_as_null=False).unique().to_numpy()
        if distinct.min() < 0 or distinct.max() >= len(ce):
            raise ValueError(f"{panel}: signed acquisition address leaves its source store")
        meta = meta.filter(pl.col("ordinal").is_in(distinct)).collect()
        attrs = {row[0]: row[1:] for row in meta.iter_rows()}
        # The raw source and model-visible packed CE should coincide on all selected scans.
        packed_path = Path(config["packed"]) / "ce.npy"
        packed = np.load(inputs.bind(packed_path), mmap_mode="r", allow_pickle=False)
        if not np.array_equal(ce[distinct], packed[distinct], equal_nan=True):
            raise ValueError(f"{panel}: packed CE differs from the exact measured scan")
        for item in group.select("_pair_order", "qid", "spectra", "adducts").iter_rows(named=True):
            indices = item["spectra"]
            values = ce[indices]
            signatures = {tuple(sorted(set(row[np.isfinite(row)].tolist()))) for row in values}
            signatures.discard(())
            recorded = int(np.isfinite(values).any(axis=1).sum())
            within_scan = any(len(set(row[np.isfinite(row)].tolist())) > 1 for row in values)
            between_scan = len(signatures) > 1
            finite = values[np.isfinite(values)]
            adducts, libraries, domains = (set(a) for a in zip(*(attrs[i] for i in indices), strict=True))
            if adducts != set(item["adducts"]):
                raise ValueError(f"{panel}/{item['qid']}: exact signed adducts changed")
            rows.append({
                "_pair_order": item["_pair_order"],
                "ce_recorded_scans": recorded,
                "ce_partly_recorded": 0 < recorded < len(indices),
                "ce_within_scan_multi": within_scan,
                "ce_across_scan_multi": between_scan,
                "ce_state": ("missing" if not recorded else "within_scan_multi" if within_scan else
                             "between_scan_only" if between_scan else "single_energy"),
                "ce_median": float(np.median(finite)) if recorded else None,
                "ce_span": float(finite.max() - finite.min()) if recorded else None,
                "adduct_class": next(iter(adducts)) if len(adducts) == 1 else "mixed",
                "n_adducts": len(adducts),
                "is_sodium": "[M+Na]+" in adducts,
                "is_chloride": "[M+Cl]-" in adducts,
                "is_minor_adduct": bool(adducts - MAJOR),
                "query_libraries": sorted(libraries),
                "query_domains": sorted(domains),
            })
    return frame.join(
        pl.DataFrame(rows, infer_schema_length=None).cast({"_pair_order": frame.schema["_pair_order"]}),
        on="_pair_order", validate="1:1", maintain_order="left",
    )


def add(frame: pl.DataFrame, data: Path, *, inputs: Inputs | None = None) -> pl.DataFrame:
    """Add held metadata without redefining the frozen pair or both fit closures."""
    if inputs is None:
        inputs = Inputs()
    report = read(inputs.bind(data / REPORT / "report.json"))
    guard = read(inputs.bind(data / GUARD, report["fit"]["guard"]))
    ad_path = (data / ADMISSION / "receipt.json").resolve()
    admission = read(inputs.bind(ad_path, report["inputs"][str(ad_path)]))
    if (report["fit"]["checkpoint"]["sha256"] != CHECKPOINT or report["fit"]["step"] != 7308
            or admission["inputs"]["audit"] != report["fit"]["guard"]
            or guard["epoch"]["manifest"] != admission["inputs"]["epoch"]
            or any(guard["overlap"].values()) or any(guard["fit_binding"]["overlap"].values())
            or admission["config"]["exact_w1_scan_overlap"] != 0):
        raise ValueError("Forward-v3.1 no longer binds the closed fit and endpoint census")
    roster_path = data / ROSTER / "roster.json"
    roster = read(inputs.bind(roster_path, admission["inputs"]["pair_manifest"]))
    if roster["fwd_exposure"]["checkpoint_sha256"] != LEGACY:
        raise ValueError("legacy exposure receipt names a different forward model")
    v2 = pl.read_parquet(inputs.bind(data / ROSTER / "pairs.parquet", roster["pairs"]))
    v31 = pl.read_parquet(inputs.bind(data / ADMISSION / "endpoint-flags.parquet",
                                     admission["outputs"]["endpoint-flags.parquet"]))
    v2_fields = ("truth_key", "rival_key", "spectra", "pool", "mass", "adducts", "n_scans", *V2_COLUMNS)
    merged = reopen(frame.with_row_index("_pair_order"), v2, PAIR, v2_fields, "Fwd-v2 roster")
    if merged["fwd_truth_exposure"].null_count() or merged["fwd_rival_exposure"].null_count():
        raise ValueError("unbound historical fit role")
    merged = reopen(merged, v31, (*PAIR, "truth_key", "rival_key"), V31_COLUMNS, "Fwd-v3.1 admission")
    expected_unknown = (pl.col("panel") == "w1") & ~pl.col("fwd_pair_clean").fill_null(False)
    if merged.filter(
        (pl.col("both_endpoint_clean").is_null() & ~expected_unknown)
        | pl.col("truth_fit_scans").gt(0).fill_null(False)
    ).height:
        raise ValueError("v3.1 exact endpoint census coverage or truth guard changed")
    return _conditions(merged.with_columns(
        legacy_exposure_cell=pl.when(pl.col("fwd_truth_exposure") == "trained").then(pl.lit("truth_trained"))
        .when(pl.col("fwd_truth_exposure") == "validation").then(pl.lit("truth_selection"))
        .when(pl.col("fwd_rival_exposure") == "trained").then(pl.lit("rival_trained"))
        .when(pl.col("fwd_rival_exposure") == "validation").then(pl.lit("rival_selection"))
        .when(pl.col("fwd_pair_clean")).then(pl.lit("replay_clean"))
        .otherwise(pl.col("fwd_query_exposure").fill_null("acquisition_unknown")),
        guarded_exposure_cell=pl.when(pl.col("both_endpoint_clean")).then(pl.lit("both_exact_endpoints_unfit"))
        .when(pl.col("rival_fit_scans") > 0).then(pl.lit("rival_trained"))
        .otherwise(pl.lit("pair_census_unavailable")),
        guarded_truth_copy_series_closed=pl.lit(True),
    ), roster, inputs).drop("_pair_order")
