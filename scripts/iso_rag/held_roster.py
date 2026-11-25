"""Issue a signed, formula-conditioned Stage 3 holdout with paired absence.

The candidate generator sees only the formula. A single reserved drawing
enters after retrieval, replacing one candidate at a matched slot.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.e2s.isomers import IsomerStore
from scripts.iso_rag.c1_census import ATLAS, GUARD, OMNI_FIT, checked, output, read

FORMAT = "iso-rag-held-roster-v1"
BASE = Path("tmp/iso_rag_20261124")
ISOMERS = Path("e2s/isomers")
WIDTH = 64
REFILL = 16
LANES = ("calibration", "selection")
BAG_SCHEMA = {
    "bag_id": pl.UInt32, "qid": pl.UInt32, "mol_id": pl.UInt32, "lane": pl.String,
    "component": pl.Int64, "variant": pl.String, "spectra": pl.List(pl.Int64),
    "truth_key": pl.String, "truth_formula": pl.String, "bag_has_truth": pl.Boolean,
    "matched_width": pl.Boolean, "n_rivals": pl.UInt32,
}
LIST_SCHEMA = {
    "bag_id": pl.UInt32, "qid": pl.UInt32, "ik14": pl.String, "key": pl.String,
    "formula": pl.String, "rank": pl.UInt32, "smiles": pl.String, "isomer_row": pl.Int64,
    "ok": pl.Boolean, "is_true": pl.Boolean, "origin": pl.String,
}


class Candidate(NamedTuple):
    ik14: str
    key: str
    smiles: str
    isomer_row: int
    origin: str


def _slot(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), byteorder="little")


def _lane_counts(roster: pl.DataFrame) -> list[dict]:
    return (roster.group_by("lane").agg(queries=pl.len(), formulas=pl.col("formula").n_unique(),
                                       scans=pl.col("spectra").list.len().sum()).sort("lane").to_dicts())


def verify_roster(roster: pl.DataFrame, scan_decisions: pl.DataFrame, lane_counts: list[dict]) -> None:
    required = ("qid", "mol_id", "metric_key", "key", "smiles", "formula", "spectra", "component", "lane")
    if (any(roster.select(required).null_count().row(0)) or tuple(sorted(roster["lane"].unique())) != LANES
            or any(roster[c].n_unique() != roster.height for c in ("qid", "mol_id", "metric_key"))
            or roster["qid"].max() >= np.iinfo(np.uint32).max // 2
            or (roster["metric_key"].str.len_bytes() != 14).any()
            or (roster["key"].str.len_bytes() != 14).any()
            or (roster["formula"].str.len_bytes() == 0).any()
            or (roster["smiles"].str.len_bytes() == 0).any()
            or (roster["spectra"].list.len() == 0).any()
            or not roster["spectra"].list.sort().equals(roster["spectra"])):
        raise ValueError("invalid independent query roster")
    if _lane_counts(roster) != lane_counts or any(count["queries"] == 0 for count in lane_counts):
        raise ValueError("independent lane counts changed")
    shared = roster.group_by("formula").agg(pl.col("lane").n_unique().alias("count")).filter(pl.col("count") > 1)
    if shared.height or roster.group_by("component").agg(pl.col("lane").n_unique())["lane"].max() > 1:
        raise ValueError("a formula or acquisition-copy component crosses the evaluation lanes")
    scans = roster.select("mol_id", spec_row="spectra").explode("spec_row", empty_as_null=False)
    allowed = scan_decisions.filter("kept_for_lane").select("mol_id", "spec_row")
    if (scans["spec_row"].n_unique() != scans.height or scans["spec_row"].min() < 0
            or scans.join(allowed, on=("mol_id", "spec_row"), how="anti").height):
        raise ValueError("an issued physical acquisition is not independently admitted")


def _catalogue_rows(store: IsomerStore, formula: str, count: int) -> tuple[np.ndarray, int]:
    try:
        group = store.group(formula)
    except KeyError:
        return np.empty(0, np.int64), 0
    if store.formula(group.index) != formula:
        # The generic formula index allows charge suffixes in lookup.
        return np.empty(0, np.int64), 0
    rng = np.random.default_rng(_slot(formula))
    return (group.start + rng.choice(group.reps, min(count, group.reps), replace=False), group.reps)


def formula_rivals(store: IsomerStore, formula_lanes: dict[str, str], atlas: pl.DataFrame, blocked: set[str],
                   width: int, workers: int) -> tuple[dict[str, list[Candidate]], dict]:
    """Draw independent catalogue representatives, filling sparse formulas from the corrected corpus atlas."""
    sampled, pool_count = {}, 0
    for formula in sorted(formula_lanes):
        sampled[formula], reps = _catalogue_rows(store, formula, width + REFILL)
        pool_count += reps
    rows = np.concatenate(list(sampled.values()))
    resolved = store.metric_keys(rows, workers=workers) if len(rows) else np.empty(0, dtype="S14")
    candidates = {}
    pos = 0
    for formula, matching in sampled.items():
        at = pos + len(matching)
        keys = resolved[pos:at].astype(str).tolist()
        spellings = store.ik14[matching].astype(str).tolist()
        smiles = store.smiles(matching)
        candidates[formula] = [Candidate(ik14, key, name, row, "catalogue") for ik14, key, name, row in
                               zip(spellings, keys, smiles, matching.tolist(), strict=True)]
        pos = at

    # Tie-breaks use chemical identifiers alone. Neither an owner ID nor a
    # catalogue popularity field is used to select a rival.
    corpus = (atlas.filter(pl.col("formula").is_in(list(formula_lanes)) & (pl.col("metric_key").str.len_bytes() == 14)
                           & (pl.col("key").str.len_bytes() == 14) & (pl.col("smiles").str.len_bytes() > 0))
              .sort("metric_key", "key", "smiles").group_by("formula", maintain_order=True))
    for (formula,), part in corpus:
        candidates[formula].extend(Candidate(ik14, key, name, -1, "corpus") for ik14, key, name in
                                   part.select("key", "metric_key", "smiles").iter_rows())

    kept, identity_lane = {}, {}
    for formula, available in candidates.items():
        lane = formula_lanes[formula]
        keys, drawings, picked = set(), set(), []
        for row in available:
            if (len(row.key) != 14 or len(row.ik14) != 14 or not row.smiles
                    or row.key in blocked or row.ik14 in blocked or row.key in keys or row.ik14 in drawings
                    or identity_lane.get(row.key, lane) != lane or identity_lane.get(row.ik14, lane) != lane):
                continue
            keys.add(row.key)
            drawings.add(row.ik14)
            identity_lane[row.key] = identity_lane[row.ik14] = lane
            picked.append(row)
            if len(picked) == width:
                break
        kept[formula] = picked
    return kept, {"formula_representatives": pool_count, "sampled_catalogue_representatives": len(rows),
                  "resolved_catalogue_keys": int(np.count_nonzero(resolved != b""))}


def issue(roster: pl.DataFrame, rivals: dict[str, list[Candidate]], blocked: set[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    bags, lists = [], []
    for query in roster.sort("qid").iter_rows(named=True):
        qid, formula, truth_key = (query[c] for c in ("qid", "formula", "metric_key"))
        bank = rivals[formula]
        if truth_key not in blocked or query["key"] not in blocked:
            raise ValueError("an issued truth alias is missing from the rival veto")
        if any(c.key in blocked or c.ik14 in blocked for c in bank):
            raise ValueError("an embargoed identity entered the candidate bank")
        truth = Candidate(query["key"], truth_key, query["smiles"], -1, "inserted_truth")
        slot = _slot(f"qid:{qid}") % len(bank) if bank else 0
        present = [*bank[:slot], truth, *bank[slot + 1:]]
        for offset, (variant, draw) in enumerate((("primary", present), ("absent", bank))):
            bag_id = qid * 2 + offset
            bags.append((bag_id, qid, query["mol_id"], query["lane"], query["component"], variant,
                         query["spectra"], truth_key, formula, offset == 0, bool(bank), len(bank)))
            lists.extend((bag_id, qid, c.ik14, c.key, formula, rank, c.smiles, c.isomer_row, True,
                          c.origin == "inserted_truth", c.origin) for rank, c in enumerate(draw))
    return (pl.DataFrame(bags, schema=BAG_SCHEMA, orient="row"),
            pl.DataFrame(lists, schema=LIST_SCHEMA, orient="row"))


def prepare(data: Path, selection: Path, fit_impact: Path, out: Path, width: int, workers: int) -> dict:
    selection_path = selection / "manifest.json"
    panel, impact = read(selection_path), read(fit_impact)
    guard_path = checked(data / GUARD / "manifest.json", panel["inputs"]["guard"])
    fit_path = checked(data / OMNI_FIT / "manifest.json", panel["inputs"]["fit"])
    guard = read(guard_path)
    rp = output(selection, panel, "roster.parquet")
    dp = output(selection, panel, "scan-decisions.parquet")
    if (panel["format"] != "iso-rag-selection-v1" or impact["format"] != "iso-rag-fit-impact-v1"
            or impact["counts"]["selection_issued_witnesses"] != 0
            or impact["inputs"]["selection"] != receipt.file_digest(selection_path)
            or impact["inputs"]["selection_roster"] != panel["outputs"][rp.name]
            or impact["inputs"]["selection_decisions"] != panel["outputs"][dp.name]
            or any(read(fit_path)["report"]["overlap"].values())):
        raise ValueError("the selected roster is not bound to an independently screened native fit")
    roster = pl.read_parquet(rp)
    verify_roster(roster, pl.read_parquet(dp), panel["lanes"])
    veto_inputs = [output(selection, panel, name) for name in ("reserved-keys.parquet", "inherited-veto-keys.parquet")]
    veto_inputs += [output(guard_path.parent, guard, name) for name in
                    ("outer-keys.parquet", "synthetic-excluded-keys.parquet")]
    blocked = set(roster["key"]).union(*(pl.read_parquet(path)["metric_key"].to_list() for path in veto_inputs))
    atlas_path = checked(data / ATLAS, guard["inputs"][str(ATLAS)])
    atlas = pl.read_parquet(atlas_path, columns=["key", "metric_key", "formula", "smiles"])
    store = IsomerStore(data / ISOMERS, unmasked=True)
    formula_lanes = dict(roster.select("formula", "lane").unique().iter_rows())
    rivals, sampled = formula_rivals(store, formula_lanes, atlas, blocked, width, workers)
    bags, lists = issue(roster, rivals, blocked)
    identities = (lists.join(bags.select("bag_id", "lane"), on="bag_id", validate="m:1")
                  .unpivot(on=("key", "ik14"), index="lane", value_name="identity")
                  .group_by("identity").agg(pl.col("lane").n_unique()).filter(pl.col("lane") > 1))
    if identities.height:
        raise ValueError("candidate keys cross the two evaluation lanes")
    bags.write_parquet(out / "bags.parquet")
    lists.write_parquet(out / "lists_s3.parquet")
    return {
        "format": FORMAT,
        "scope": "constructed same-formula held twins; report lane eligibility and absence by paired owner",
        "candidate_policy": "formula-only sampled isomer representatives, corrected corpus fallback, signed reserve and outer veto",
        "width": width,
        "lanes": (bags.group_by("lane").agg(bags=pl.len(), queries=pl.col("qid").n_unique(),
                  matched_pairs=pl.col("matched_width").sum() // 2).sort("lane").to_dicts()),
        "candidates": lists.height,
        "candidate_keys_crossing_lanes": identities.height,
        "unique_drawings": lists["smiles"].n_unique(),
        "unique_catalogue_rows": lists.filter(pl.col("isomer_row") >= 0)["isomer_row"].n_unique(),
        "singleton_primaries": bags.filter((pl.col("variant") == "primary") & ~pl.col("matched_width")).height,
        "blocked_draw_keys": len(blocked),
        "sampling": sampled,
        "inputs": {"selection": receipt.file_digest(selection_path), "selection_roster": panel["outputs"][rp.name],
                   "selection_scan_decisions": panel["outputs"][dp.name], "fit": panel["inputs"]["fit"],
                   "fit_impact": receipt.file_digest(fit_impact), "guard": panel["inputs"]["guard"],
                   "corpus_keys": receipt.file_digest(atlas_path), "isomer_store": receipt.file_digest(store.path / "meta.json"),
                   "veto": {str(path.relative_to(data)): receipt.file_digest(path) for path in veto_inputs}},
        "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.iterdir())},
        "source": receipt.source_digests(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--fit-impact", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, choices=range(2, WIDTH + 1), default=WIDTH)
    args = parser.parse_args()
    data = args.data.resolve()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    selection = args.selection.resolve() if args.selection is not None else data / BASE / "selection"
    fit_impact = args.fit_impact or data / BASE / "fit-impact/manifest.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".held-roster-") as tmp:
        stage = Path(tmp) / "held"
        stage.mkdir()
        with usage.Scope() as scope:
            result = prepare(data, selection, fit_impact, stage, args.width, min(4, grant()))
        result["usage"] = scope.report()
        receipt.write(stage / "manifest.json", result)
        stage.rename(args.out)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
