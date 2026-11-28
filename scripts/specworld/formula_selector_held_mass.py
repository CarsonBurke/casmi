"""Bind separate raw and archived-window inputs for held formula selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.chem import parse_adduct
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.formula_picker_panels import OUT, SCORE_FORMAT, open_score_panel

ROSTER_SHA = "db0ca1451566ebff55b4de50a588442232125cb5dae781102bd206ea0b4b393e"
W1_ARCHIVE_SHA = "b4fccbbd93b8b9f72ab9168f347c8eb484fb795e250b6826007cd4b7ac609a2d"
W1_POOL = Path("eval_v2g/pool.parquet")
W1_MARKER = OUT.parent / "w1-archive-union/inputs.json"
HELD = {"h1-k128": (154, 1997), "w1": (1713, 4282)}
SCAN_KEY = ("qid", "bag_id", "spectrum_row")
QUERY_KEY = ("qid", "bag_id", "spectra")


def raw_query_masses(queries: pl.DataFrame, scans: pl.DataFrame) -> pl.DataFrame:
    """Derive the production neutral query median while retaining unmeasured owners."""
    slots = queries.select("qid", "bag_id", spectrum_row="spectra").explode("spectrum_row", empty_as_null=False)
    if (not slots.equals(scans.select(SCAN_KEY)) or any(queries.select(QUERY_KEY).null_count().row(0))
            or queries["qid"].is_duplicated().any() or queries["bag_id"].is_duplicated().any()
            or slots["spectrum_row"].null_count() or slots["spectrum_row"].is_duplicated().any()
            or slots.filter(pl.col("spectrum_row") < 0).height):
        raise ValueError("the signed physical scan identities or ordering changed")
    by_adduct = {name: parse_adduct(name) for name in scans["adduct"].drop_nulls().unique()}

    def neutral(adduct: str, mz: float) -> float | None:
        ion = by_adduct.get(adduct)
        return ion.neutral_mass(mz) if ion is not None and mz is not None and mz > 0 else None

    masses = (scans.select("qid").with_columns(
        query_mass=pl.Series([neutral(adduct, mz) for adduct, mz in scans.select("adduct", "precursor_mz").iter_rows()],
                             dtype=pl.Float64),
    ).filter(pl.col("query_mass").is_finite() & (pl.col("query_mass") > 0))
        .group_by("qid").agg(pl.col("query_mass").median()))
    return queries.select(QUERY_KEY).join(masses, on="qid", how="left", validate="1:1", maintain_order="left")


def archived_query_masses(queries: pl.DataFrame, pool: pl.LazyFrame) -> pl.DataFrame:
    """Read the one historical neutral search window per owner without target data."""
    bounds = (pool.select(pl.col("qid").cast(queries.schema["qid"]), "query_mass")
              .join(queries.select("qid").lazy(), on="qid", how="semi")
              .group_by("qid").agg(
                  minimum=pl.col("query_mass").min(), maximum=pl.col("query_mass").max(),
                  invalid=pl.col("query_mass").null_count(),
              ).collect(engine="streaming"))
    if bounds.filter(((pl.col("minimum") != pl.col("maximum")) | ~pl.col("minimum").is_finite()
                      | (pl.col("minimum") <= 0) | (pl.col("invalid") > 0)).fill_null(True)).height:
        raise ValueError("the historical pool does not give one finite positive neutral mass per covered query")
    return queries.select(QUERY_KEY).join(bounds.select("qid", query_mass="minimum"), on="qid", how="left",
                                          validate="1:1", maintain_order="left")


def _panel(data: Path, manifest: dict, name: str, inputs: Inputs):
    score = data / OUT / "score"
    query_path, raw = open_score_panel(score, name)
    check_unsealed(raw)
    role = manifest["panels"][name]
    queries = pl.read_parquet(inputs.bind(check_unsealed(query_path), role["outputs"]["queries.parquet"]), columns=QUERY_KEY)
    scan_path = inputs.bind(check_unsealed(score / name / "scans.parquet"), role["outputs"]["scans.parquet"])
    scans = pl.read_parquet(scan_path, columns=[*SCAN_KEY, "adduct", "precursor_mz"])
    if (len(queries), len(scans)) != HELD[name]:
        raise ValueError("the held acquisition denominator changed")
    return raw_query_masses(queries, scans), scan_path, role


def build(data: Path, out: Path) -> dict:
    data, out = map(check_unsealed, (data, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as dest:
        source = inputs.bind(check_unsealed(data / OUT / "score/manifest.json"), ROSTER_SHA)
        manifest = json.loads(source.read_text())
        by_panel = {name: _panel(data, manifest, name, inputs) for name in HELD}
        archived = json.loads(inputs.bind(check_unsealed(data / W1_MARKER), W1_ARCHIVE_SHA).read_text())
        pool = inputs.bind(check_unsealed(data / W1_POOL), archived["pool"])
        w1, scans, role = by_panel.pop("w1")
        replay = archived_query_masses(w1, pl.scan_parquet(pool))
        absent = replay.filter(pl.col("query_mass").is_null())["qid"].to_list()
        if absent != [910]:
            raise ValueError("W1 archived mass-window scope changed")
        shifted = (w1.select("qid", raw_mass="query_mass").join(replay.select("qid", "query_mass"), on="qid", validate="1:1")
                   .filter(pl.col("query_mass").is_not_null()).select(
                       ((pl.col("query_mass") - pl.col("raw_mass")).abs()
                        > pl.col("query_mass").abs() * 1e-12).sum()
                   ).item())
        by_panel["w1-raw"] = w1, scans, role
        by_panel["w1-legacy-mass"] = replay, scans, role
        panels = {}
        for name, (queries, scan_path, role) in by_panel.items():
            lane = dest / name
            lane.mkdir()
            queries.write_parquet(lane / "queries.parquet")
            (lane / "scans.parquet").symlink_to(scan_path)
            window = "archived_eval_pool_neutral_mass" if name == "w1-legacy-mass" else "median_recorded_neutral_mass"
            panels[name] = {
                "raw_store": role["raw_store"], "physical": role["physical"],
                "counts": role["counts"] | {"missing_neutral_mass": queries["query_mass"].null_count()},
                "mass_window": {"column": "query_mass", "scope": window, "when_missing": "no_menu",
                                "precursor_scope": "recorded_per_scan", "contains_simulated_precursor_mass": name == "w1-legacy-mass"},
                "outputs": {file.name: receipt.file_digest(file) for file in sorted(lane.iterdir())},
            }
        meta = {
            "format": SCORE_FORMAT, "panels": panels, "inputs": inputs.digests,
            "w1_changed_mass_centers": shifted,
            "precursor": "recorded per-scan m/z and adduct; explicit query_mass is the neutral catalogue window",
            "scope": "W1 archived windows replay a historical simulation. No formula, truth mass or structure labels are read.",
        }
        meta["usage"] = scope.report()
        receipt.write(dest / "manifest.json", meta)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.data, args.out)
    print({name: lane["counts"] for name, lane in result["panels"].items()}, flush=True)


if __name__ == "__main__":
    main()
