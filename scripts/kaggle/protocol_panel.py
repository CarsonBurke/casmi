"""Profile the visible acquisitions and gate paired W1 changes across board mixtures."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import parse_adduct
from casmi.receipt import file_digest
from scripts.kaggle.board_forecast import paired_cells

HEAVY_DA = 550
HOST_MEDIAN_DA = 348
HOST_DESCRIPTION_SHA256 = "e10f34485bc909fa57238a56c9252199786880ec3d0e723859040bb44e05504b"
C1_CENTRE = 0.18
C1_RANGE = (0.13, 0.22)
BANDS = ("at_most_348", "348_to_550", "at_least_550")
BLOCKS = tuple(product((True, False), BANDS))
SCAN_COLUMNS = ("adduct", "precursor_mz", "instrument", "ce", "n_peaks")


def acquisition_cells(scans: pl.DataFrame, query: str) -> pl.DataFrame:
    """Summarize original scan metadata once per query, matching the served neutral-mass median."""
    adducts = {a: parse_adduct(a) for a in scans["adduct"].drop_nulls().unique().to_list()}
    ions = [adducts.get(a) for a in scans["adduct"]]
    mass = [i.neutral_mass(m) if i and m is not None and np.isfinite(m) else None
            for i, m in zip(ions, scans["precursor_mz"], strict=True)]
    negative = [i.charge < 0 if i else None for i in ions]
    return (
        scans.with_columns(pl.Series("neutral", mass, dtype=pl.Float64),
                           pl.Series("negative", negative, dtype=pl.Boolean))
        .group_by(query)
        .agg(
            query_mass=pl.col("neutral").median(),
            scans=pl.len(),
            unknown_adducts=pl.col("negative").null_count(),
            has_negative=pl.col("negative").any(),
            has_positive=pl.col("negative").not_().any(),
            has_sodium=(pl.col("adduct") == "[M+Na]+").any(),
            has_ce=pl.col("ce").list.eval(pl.element().is_finite()).list.any().any(),
            instrument=pl.col("instrument").drop_nulls().unique().sort(),
            median_peaks=pl.col("n_peaks").median(),
        )
        .with_columns(
            heavy=pl.col("query_mass") >= HEAVY_DA,
            band=pl.when(pl.col("query_mass").is_null()).then(None)
            .when(pl.col("query_mass") <= HOST_MEDIAN_DA).then(pl.lit(BANDS[0]))
            .when(pl.col("query_mass") < HEAVY_DA).then(pl.lit(BANDS[1]))
            .otherwise(pl.lit(BANDS[2])),
        )
        .sort(query)
    )


def load_panels(data: Path, weights: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, Path]]:
    inputs = {
        "visible": data / "raw/competition/test.parquet",
        "w1_queries": data / "eval_lists/v1/queries.parquet",
        "w1_families": data / "tmp/iso_unified_20261124/eval/w1/bags.parquet",
        "w1_spectra": data / "corpus/spectra_store/meta.parquet",
        "w1_ce": data / "corpus/spectra_store/ce.npy",
        "probe_weights": weights,
    }
    visible = pl.scan_parquet(inputs["visible"]).select(
        "molecule_id", "adduct", "precursor_mz",
        instrument="instrument_type", ce="collision_energy_ev", n_peaks=pl.col("ms2_mzs").list.len(),
    ).collect()
    queries = pl.read_parquet(inputs["w1_queries"], columns=["qid", "pool", "cls", "spectra", "key"])
    spectra = queries.select("qid", "spectra").explode("spectra", empty_as_null=False).rename({"spectra": "scan"})
    scan_meta = pl.scan_parquet(inputs["w1_spectra"]).with_row_index("scan").select(
        pl.col("scan").cast(pl.Int64), "mol_id", "lib", "adduct", "precursor_mz", "n_peaks", instrument="domain"
    )
    meta = scan_meta.join(spectra.lazy(), on="scan", how="inner", validate="1:m").collect()
    if meta.height != spectra.height:
        raise ValueError("the spectrum store does not cover all frozen W1 scan locations")
    ce = np.load(inputs["w1_ce"], mmap_mode="r", allow_pickle=False)

    def acquisitions(rows: pl.DataFrame, key: str) -> pl.DataFrame:
        selected_ce = ce[rows["scan"].to_numpy()]
        return acquisition_cells(rows.with_columns(pl.Series("ce", selected_ce.tolist())).select(key, *SCAN_COLUMNS), key)

    w1_acquisitions = acquisitions(meta, "qid")
    np_examples = acquisitions(scan_meta.filter(pl.col("lib") == "enveda-np-examples").collect(), "mol_id")
    families = (
        pl.scan_parquet(inputs["w1_families"]).filter(pl.col("variant") == "primary")
        .select("qid", "family", "pool", "cls", "spectra", key="truth_key").collect()
    )
    bound_families = queries.join(families, on=["qid", "pool", "cls", "spectra", "key"], validate="1:1")
    panel = (
        bound_families.drop("spectra", "key")
        .join(w1_acquisitions, on="qid", validate="1:1")
        .join(pl.read_parquet(weights), on=["qid", "pool"], validate="1:1")
        .with_columns(c1=pl.col("cls") == "C1")
        .sort("qid")
    )
    if panel.height != queries.height or panel.select("family", "heavy").null_count().row(0) != (0, 0):
        raise ValueError("W1 roster, families, observable masses and probe weights must bind one-to-one")
    if not panel["weight"].is_finite().all() or (panel["weight"] <= 0).any():
        raise ValueError("W1 probe weights must be finite and positive")
    return acquisition_cells(visible, "molecule_id"), np_examples, panel, inputs


def describe_acquisitions(panel: pl.DataFrame) -> dict:
    return {
        "queries": panel.height,
        "scans": int(panel["scans"].sum()),
        "mass_unknown": panel["heavy"].null_count(),
        "heavy_share_among_readable": panel["heavy"].mean(),
        "mass_band_counts": dict(panel.group_by("band").len().sort("band").iter_rows()),
        "neutral_mass_da_p10_p50_p90": [panel["query_mass"].quantile(p) for p in (0.1, 0.5, 0.9)],
        "med_scans": panel["scans"].median(),
        "med_peaks": panel["median_peaks"].median(),
        "sodium_bag_share": panel["has_sodium"].mean(),
        "negative_bag_share": panel["has_negative"].mean(),
        "ce_bag_share": panel["has_ce"].mean(),
        "instrument_query_counts": {
            i: n for i, n in panel.select("instrument").explode("instrument", empty_as_null=False)
            .drop_nulls().group_by("instrument").len().sort("instrument").iter_rows()
        },
    }


def mixtures(block_mass: np.ndarray, visible_mass: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if visible_mass.shape != (len(BANDS),) or not np.isclose(visible_mass.sum(), 1):
        raise ValueError("visible mass-band shares must sum to one")
    class_share = np.array([C1_CENTRE, 1 - C1_CENTRE])
    placeholder = (class_share[:, None] * visible_mass).ravel()
    # Rake the archived class-by-mass table to the host median and probe C1 centre.
    host = block_mass.reshape(2, len(BANDS)).copy()
    above_median = np.array([False, True, True])
    for _ in range(100):
        host *= (class_share / host.sum(axis=1))[:, None]
        host[:, ~above_median] *= 0.5 / host[:, ~above_median].sum()
        host[:, above_median] *= 0.5 / host[:, above_median].sum()
    if not np.allclose(host.sum(axis=1), class_share):
        raise ValueError("protocol weighting failed to reach the host and probe margins")
    identity = np.eye(len(BANDS))
    vertices = np.array([
        np.r_[c1 * a, (1 - c1) * b] for c1, a, b in product(C1_RANGE, identity, identity)
    ])
    return placeholder, host.ravel(), vertices


def block_indices(panel: pl.DataFrame) -> np.ndarray:
    band = panel["band"].replace_strict(dict(zip(BANDS, range(len(BANDS)), strict=True))).to_numpy()
    return len(BANDS) * (~panel["c1"].to_numpy()) + band


def timstof(panel: pl.DataFrame) -> pl.DataFrame:
    return panel.filter(pl.col("instrument") == ["timstof"])


def evaluate(panel: pl.DataFrame, ranks: pl.DataFrame, visible_mass: np.ndarray, *,
             same_instrument: bool = True, draws: int = 10_000) -> dict:
    """Bootstrap complete families across the declared joint class/mass mixtures."""
    paired = pl.concat(paired_cells(panel, ranks)).sort("qid")
    if same_instrument:
        paired = timstof(paired)
    if paired.is_empty():
        return {"queries": 0, "panel_gate_pass": False, "support_failure": "no instrument-matched queries"}
    _, owner = np.unique(paired["family"].to_numpy(), return_inverse=True)
    block = block_indices(paired)
    n_families = int(owner.max()) + 1
    denominator = np.zeros((n_families, len(BLOCKS)), dtype=np.float64)
    numerator = np.zeros_like(denominator)
    weight = paired["weight"].to_numpy()
    np.add.at(denominator, (owner, block), weight)
    delta = paired["delta"].to_numpy()
    # Serialized reciprocal ranks can differ by a rounding bit between tapes.
    np.add.at(numerator, (owner, block), weight * np.where(np.abs(delta) < 1e-12, 0, delta))
    support = (denominator > 0).sum(axis=0)
    if np.any(support == 0):
        return {"queries": paired.height, "block_families": support.tolist(), "panel_gate_pass": False,
                "support_failure": "a class/mass block has no development families"}
    means = numerator.sum(axis=0) / denominator.sum(axis=0)
    nominal, host, scenarios = mixtures(denominator.sum(axis=0), visible_mass)
    rng = np.random.default_rng(20261128)
    boot = []
    for start in range(0, draws, 128):
        chosen = rng.integers(n_families, size=(min(128, draws - start), n_families))
        count = denominator[chosen].sum(axis=1)
        boot.append(np.divide(numerator[chosen].sum(axis=1), count,
                              out=np.full_like(count, np.nan), where=count > 0))
    boot = np.concatenate(boot)
    low = np.nan_to_num(boot, nan=-1.0)
    high = np.nan_to_num(boot, nan=1.0)
    lower = float(np.quantile((low @ scenarios.T).min(axis=1), 0.025))
    upper = float(np.quantile((high @ scenarios.T).max(axis=1), 0.975))

    def interval(weights: np.ndarray) -> list[float]:
        return [float(np.quantile(low @ weights, 0.025)), float(np.quantile(high @ weights, 0.975))]

    return {
        "queries": paired.height,
        "families": n_families,
        "bootstrap_draws": len(boot),
        "block_means": means.tolist(),
        "block_families": support.tolist(),
        "bootstrap_missing_block_share": float(np.isnan(boot).any(axis=1).mean()),
        "placeholder_scenario_delta": float(nominal @ means),
        "placeholder_scenario_ci95": interval(nominal),
        "host_median_scenario_delta": float(host @ means),
        "host_median_scenario_ci95": interval(host),
        "mixture_delta_range": [float((scenarios @ means).min()), float((scenarios @ means).max())],
        "mixture_ci95_envelope": [lower, upper],
        "panel_gate_pass": bool(lower > 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--probe-weights", type=Path, required=True)
    ap.add_argument("--host-description", type=Path, required=True, help="Archived competition data description")
    ap.add_argument("--pairs", type=Path, help="One component's complete W1 qid, control_rr and candidate_rr tape")
    ap.add_argument("--require-pass", action="store_true", help="Fail after writing the report if the statistical gate fails")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.require_pass and args.pairs is None:
        ap.error("--require-pass requires --pairs")
    host_description = file_digest(args.host_description)
    if host_description["sha256"] != HOST_DESCRIPTION_SHA256:
        ap.error("--host-description must match the archived host summary used by this protocol")
    visible, np_examples, panel, inputs = load_panels(args.data, args.probe_weights)
    inputs["code"] = Path(__file__)
    summary = describe_acquisitions(visible)
    counts = np.array([summary["mass_band_counts"].get(b, 0) for b in BANDS])
    if counts.sum() == 0:
        raise ValueError("the visible placeholder has no readable neutral masses")
    visible_mass = counts / counts.sum()
    matched = timstof(panel)
    block = block_indices(matched)
    block_mass = np.bincount(block, weights=matched["weight"].to_numpy(), minlength=len(BLOCKS))
    if (block_mass <= 0).any():
        raise ValueError("instrument-matched development data lack a class/mass block")
    proxy, host, _ = mixtures(block_mass, visible_mass)
    matched = matched.with_columns(
        placeholder_weight=pl.Series(proxy[block] * matched["weight"].to_numpy() / block_mass[block]),
        host_median_weight=pl.Series(host[block] * matched["weight"].to_numpy() / block_mass[block]),
    )
    report = {
        "visible_role": "train-copy acquisition scenario",
        "scored_test_per_query_metadata": "unavailable",
        "visible": summary,
        "same_protocol_np_examples": describe_acquisitions(np_examples),
        "w1": describe_acquisitions(panel),
        "w1_instrument_matched": describe_acquisitions(matched),
        "instrument_matched_share_of_prior_probe_weight": float(matched["weight"].sum() / panel["weight"].sum()),
        "scored_cohort_host_summary": {"neutral_mass_da": [157, 1159], "median_da": HOST_MEDIAN_DA,
                                      "heavy_share_bounds": [0, 0.5], "instrument": "Bruker timsTOF"},
        "blocks_c1_mass_band": BLOCKS,
        "placeholder_scenario_weights": proxy.tolist(),
        "host_median_scenario_weights": host.tolist(),
        "c1_anchor_range": C1_RANGE,
        "conditioning": "frozen probe weights within class/mass blocks, preserving pool/class/PubChem proportions",
        "public_mass_sensitivity": "arbitrary mass-band proportions within C1 and other queries",
        "paired_rank_contract": "complete W1, issued-order RR@25; release and one-change parity need external receipts",
        "host_median_query_weight_ess": 1 / float((matched["host_median_weight"] ** 2).sum()),
        "protocol_cells": matched.group_by("pool", "cls", "absent", "band").agg(
            queries=pl.len(), placeholder_weight=pl.col("placeholder_weight").sum(),
            host_median_weight=pl.col("host_median_weight").sum(),
        ).sort("pool", "cls", "absent", "band").to_dicts(),
    }
    if args.pairs is not None:
        ranks = pl.read_parquet(args.pairs)
        report["paired_instrument_matched"] = evaluate(panel, ranks, visible_mass)
        report["paired_all_instruments_diagnostic"] = evaluate(panel, ranks, visible_mass, same_instrument=False)
        inputs["paired"] = args.pairs
    report["inputs"] = {name: file_digest(path) for name, path in inputs.items()} | {"host_description": host_description}
    args.out.mkdir(parents=True, exist_ok=True)
    visible.write_parquet(args.out / "visible_acquisitions.parquet")
    panel.join(matched.select("qid", "placeholder_weight", "host_median_weight"), on="qid", how="left",
               validate="1:1").with_columns(
        pl.col("placeholder_weight", "host_median_weight").fill_null(0)
    ).sort("qid").write_parquet(args.out / "w1_protocol_cells.parquet")
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.require_pass and not report["paired_instrument_matched"]["panel_gate_pass"]:
        raise SystemExit("protocol-panel gate failed; see report.json")


if __name__ == "__main__":
    main()
