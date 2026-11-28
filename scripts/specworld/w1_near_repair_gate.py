"""Bind the fixed historical W1 Writer V5 near-miss oracle for diagnostic reads."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.forward.refit import signed
from casmi.specworld.data import check_unsealed
from scripts.specworld.w1_c3_seed_roles import DATA, V5_BLIND, V5_SHA, V5_TAPE, _order

CERTIFIED = Path("data/tmp/specworld_w1_c3_seed_distance_20261128/certified")
CERTIFIED_REPORT = {
    "bytes": 28108,
    "sha256": "8b951abe9438220c2169ee30e8522e1248cc09391cacbc6ec93dae1e6965818f",
}
FORMAT = "casmi-specworld-w1-v5-near-repair-oracle-v1"
NEAR_OWNERS = 55
MAX_DISTANCE = 6


@dataclass(frozen=True)
class W1NearRepairGate:
    """Diagnostic-only roles with oracle seed selection and archived corpus scan positions."""

    roles: pl.DataFrame
    inputs: dict


def _near_roles(cohort, pairs, owners, prefix, *, expected_near=NEAR_OWNERS):
    """Replay the no-exact gate and select the lowest feasible distance, then archive rank."""
    rows = pairs.filter(source=V5_BLIND)
    identity = ["qid", "rank", "key", "smiles"]
    if not rows.select(identity).sort("qid", "rank").equals(prefix.select(identity).sort("qid", "rank")):
        raise ValueError("certified Writer V5 rows differ from the original ranked K16 archive")
    rows = rows.join(cohort.select("qid", "truth_key"), on="qid", validate="m:1")
    if (rows.height != prefix.height or rows["exact_key"].null_count()
            or rows.filter(pl.col("exact_key") != (pl.col("key") == pl.col("truth_key"))).height
            or rows.filter(pl.col("upper").is_not_null() & (
                pl.col("lower").is_null() | (pl.col("lower") < 0) | (pl.col("upper") < pl.col("lower"))
                | pl.any_horizontal(pl.col(c).is_null() for c in ("atom_changes", "bond_changes", "node_changes"))
                | (pl.col("upper") != pl.sum_horizontal("atom_changes", "bond_changes", "node_changes"))
            )).height):
        raise ValueError("certified Writer V5 keys or distance bounds disagree with their witness")
    missed = rows.group_by("qid").agg(pl.col("exact_key").any()).filter(~pl.col("exact_key"))
    near = (rows.join(missed.select("qid"), on="qid", how="semi").filter(pl.col("upper") <= MAX_DISTANCE)
            .sort("qid", "upper", "rank").unique("qid", keep="first", maintain_order=True))
    archived = (owners.filter(source=V5_BLIND, mode="nearest", status="certified_near")
                .filter(~pl.col("exact_key")).select("qid", "upper").sort("qid"))
    if near.height != expected_near or not near.select("qid", "upper").equals(archived):
        raise ValueError("no-exact Writer V5 selection changed the frozen near-case denominator")
    return (near.select("qid", "seed_graph", "lower", "upper", seed_key="key", seed_smiles="smiles", seed_rank="rank",
                        same_seed_formula="same_formula")
            .join(cohort.select("qid", "family", "truth_key", "truth_formula", "c3_copy_exposed"),
                  on="qid", validate="1:1").sort("qid"))


def open_w1_near_repair_gate() -> W1NearRepairGate:
    """Verify the distance, generation, and physical W1 tapes before exposing 55 query roles.

    The historical rank orders every prefix without labels. Selecting the closest
    seed and restricting evaluation to this cohort both use the truth graph.
    The returned truth formula is available for an explicitly labeled oracle arm.
    Target atom labels or correspondences never enter the returned inputs.
    """
    from casmi.e2s.evaluate import SPLIT_QUERIES
    from casmi.queries import read_queries
    from scripts.specworld import train_editor
    from scripts.specworld.measure_w1_seed_distance import GRAFT, cohort_rows

    report = signed(check_unsealed(CERTIFIED / "report.json"), CERTIFIED_REPORT)
    meta = json.loads(report.read_text())
    if meta["config"] != {"cohort": 220, "threshold": MAX_DISTANCE, "graph_gauge": "as drawn, aromatic"}:
        raise ValueError("unexpected historical W1 distance geometry")
    paths = {"distance_report": report}
    cohort = cohort_rows(paths)
    for name, path in paths.items():
        if name != "distance_report":
            signed(path, meta["inputs"][name])
    for name in ("pairs", "owners"):
        paths[name] = signed(check_unsealed(CERTIFIED / f"{name}.parquet"), meta["outputs"][name])
    paths["v5_prefix"] = signed(check_unsealed(DATA / V5_TAPE), meta["inputs"]["c3_engine_v5_blind"])
    if meta["inputs"]["c3_engine_v5_blind"]["sha256"] != V5_SHA:
        raise ValueError("historical W1 distance proof binds an unexpected Writer V5 archive")
    raw = (pl.read_parquet(paths["v5_prefix"], columns=["qid", "ik14", "smiles", "gen_score"])
           .with_row_index("archive_row").rename({"ik14": "key"})
           .join(cohort.select("qid"), on="qid", how="semi")
           .filter(pl.col("gen_score").is_finite()).with_columns(admitted=pl.lit(False)))
    prefix = _order(raw, V5_BLIND, "gen_score", tie_break="archive_row")
    roles = _near_roles(cohort, pl.read_parquet(paths["pairs"]), pl.read_parquet(paths["owners"]), prefix)

    paths["v4_menu_receipt"] = signed(check_unsealed(GRAFT / "prepare.json"),
                                      meta["inputs"]["v4_analog_preparation"])
    prep = json.loads(paths["v4_menu_receipt"].read_text())
    menu_digest = meta["inputs"]["v4_analog_menu"]
    if prep["outputs"]["menus"]["digest"] != menu_digest:
        raise ValueError("distance and preparation receipts bind different W1 formula menus")
    paths["v4_menu"] = signed(check_unsealed(GRAFT / "menus.parquet"), menu_digest)
    menus = (pl.read_parquet(paths["v4_menu"], columns=["panel", "qid", "scans", "formulas"])
             .filter(panel="w1").select(pl.col("qid").cast(pl.Int64), scan_rows="scans", blind_formulas="formulas")
             .join(roles.select("qid"), on="qid", how="semi"))
    acquisition_paths = {
        "queries": train_editor.W1_BAGS,
        "query_roster": SPLIT_QUERIES,
        "sft_pack_queries": train_editor.PACK / "queries.parquet",
        "sft_pack_scans": train_editor.PACK / "spectra.parquet",
    }
    for name, path in acquisition_paths.items():
        paths[f"w1_{name}"] = signed(check_unsealed(path), prep["inputs"][f"w1_{name}"]["digest"])
    acquisitions, verified_paths = train_editor.w1_acquisitions(roles["qid"])
    if verified_paths != acquisition_paths:
        raise ValueError("W1 acquisition reader no longer uses the signed physical inputs")
    if not menus.select("qid", "scan_rows").sort("qid").equals(
            acquisitions.select(pl.col("qid").cast(pl.Int64), scan_rows="spectra").sort("qid")):
        raise ValueError("fixed W1 near-case acquisitions changed from the signed menu")
    owners = read_queries(paths["w1_query_roster"]).select(pl.col("qid").cast(pl.Int64), query_owner="mol_id")
    roles = roles.join(menus, on="qid", validate="1:1").join(owners, on="qid", validate="1:1").sort("qid")
    if roles.height != NEAR_OWNERS or roles.filter(
            (pl.col("scan_rows").list.len() == 0) | (pl.col("blind_formulas").list.len() == 0)).height:
        raise ValueError("fixed W1 near cases need complete archived spectra and formula menus")
    paths["role_builder"] = Path(__file__)
    return W1NearRepairGate(roles, {name: receipt.file_digest(path) for name, path in paths.items()})
