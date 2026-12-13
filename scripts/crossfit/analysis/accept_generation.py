from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core.chem import metric_keys
from casmi.pipeline.crossfit import FOLDS, ROOT, catalogue, folds, panel, roster

RUN = panel.RUNS / "acceptance"
S1_POPULATIONS = RUN / "s1_populations.parquet"
THRESHOLD = 13 / 20


def unpack(bits: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.unpackbits(bits.view(np.uint8), axis=1)).to(device=device, dtype=torch.float32)


def nearest_to(bits: np.ndarray, judged: np.ndarray, fit: np.ndarray, device: str, rows: int = 8192, cols: int = 16384) -> np.ndarray:
    best = np.zeros(len(judged), np.float32)
    for i in range(0, len(judged), rows):
        a = unpack(bits[judged[i:i + rows]], device)
        ca = a.sum(1, keepdim=True)
        top = torch.zeros(a.shape[0], device=device)
        for j in range(0, len(fit), cols):
            b = unpack(bits[fit[j:j + cols]], device)
            inter = a @ b.T
            union = ca + b.sum(1)[None, :] - inter
            top = torch.maximum(top, (inter / union.clamp(min=1)).max(1).values)
        best[i:i + rows] = top.cpu().numpy()
    return best


def leak(table: pl.DataFrame, device: str) -> dict:
    rel = folds.relations()
    f = folds.load().sort("mol_id")
    fold, buffer = f["fold"].to_numpy(), f["buffer"].to_numpy()
    corpus = pl.read_parquet(folds.CORPUS, columns=["mol_id", "key", "train_ik14s"]).sort("mol_id")
    keys = corpus.select("mol_id", pl.concat_list("key", "train_ik14s").alias("k")).explode("k", keep_nulls=False, empty_as_null=False).filter(pl.col("k") != "").unique()
    stored = folds.nearest().sort("mol_id")["nearest_in_fit"].to_numpy()
    t = roster.judged(table)
    np_tims = t.filter(roster.natural(t) & (pl.col("domain") == "timstof"))["mol_id"].unique().to_numpy()
    is_np = np.zeros(len(fold), bool)
    is_np[np_tims] = True
    scaffold, rings, skeleton = rel["scaffold"], rel["scaffold_rings"], rel["skeleton"]
    out = {"molecules": len(fold), "empty_skeletons": int((skeleton == 0).sum()), "folds": []}
    recomputed = np.full(len(fold), np.nan, np.float32)
    for k in range(FOLDS):
        judged = np.flatnonzero(fold == k)
        fit = np.flatnonzero(folds.fit_mask(fold, buffer, (k,)))
        near = nearest_to(rel["bits"], judged, fit, device)
        recomputed[judged] = near
        kj = keys.filter(pl.col("mol_id").is_in(judged))["k"].unique()
        kf = keys.filter(pl.col("mol_id").is_in(fit))["k"].unique()
        sj, sf = np.unique(skeleton[judged]), np.unique(skeleton[fit])
        fit_scaffold = {r: set(np.unique(scaffold[fit][(rings[fit] == r if r == 1 else rings[fit] >= r) & (scaffold[fit] >= 0)]).tolist()) for r in (1, 2)}
        mine = judged[is_np[judged]]
        multi = np.array([rings[m] >= 2 and int(scaffold[m]) in fit_scaffold[2] for m in mine], bool)
        single = np.array([rings[m] == 1 and int(scaffold[m]) in fit_scaffold[1] for m in mine], bool)
        q = np.quantile(near, [.5, .9, .99, .999])
        n = near[is_np[judged]]
        out["folds"].append({
            "fold": k, "judged": len(judged), "fit": len(fit), "buffered_out": int((fold != k).sum() - len(fit)),
            "nearest_max": float(near.max()), "nearest_at_or_over_threshold": int((near >= THRESHOLD - 1e-6).sum()), "nearest_over_.6": int((near >= .6).sum()),
            "nearest_quantiles_.5_.9_.99_.999": [float(x) for x in q],
            "max_abs_difference_to_nearest_parquet": float(np.abs(near - stored[judged]).max()),
            "alias_keys_shared_with_fit": int(kj.is_in(kf.implode()).sum()),
            "skeletons_shared_with_fit": int(np.isin(sj[sj != 0], sf).sum()),
            "np_timstof_molecules": len(mine), "np_timstof_nearest_max": float(n.max()), "np_timstof_nearest_median": float(np.median(n)),
            "np_timstof_nearest_over_.55": int((n >= .55).sum()),
            "np_timstof_sharing_2plus_ring_scaffold_with_fit": int(multi.sum()), "np_timstof_sharing_only_single_ring_scaffold_with_fit": int((single & ~multi).sum()),
            "np_timstof_without_scaffold": int((scaffold[mine] < 0).sum()), "np_timstof_single_ring": int((rings[mine] == 1).sum()),
            "all_judged_sharing_2plus_ring_scaffold_with_fit": int(np.isin(scaffold[judged][rings[judged] >= 2], list(fit_scaffold[2])).sum()),
            "all_judged_sharing_single_ring_scaffold_with_fit": int(np.isin(scaffold[judged][rings[judged] == 1], list(fit_scaffold[1])).sum()),
        })
    np.save(RUN / "nearest_in_fit_recomputed.npy", recomputed)
    return out


def classes(table: pl.DataFrame, staged: pl.DataFrame, removal: pl.DataFrame) -> dict:
    train = pl.scan_parquet(ROOT / "data/raw/competition/train.parquet").select("normalized_smiles", "instrument_type").collect()
    smiles = train["normalized_smiles"].unique().drop_nulls().to_list()
    keyed = pl.DataFrame({"normalized_smiles": smiles, "key": [k.decode() or None for k in metric_keys(smiles, 4)]}, schema={"normalized_smiles": pl.String, "key": pl.String})
    per = train.join(keyed, on="normalized_smiles").drop_nulls("key").group_by("key").agg(
        timstof=(pl.col("instrument_type") == "timsTOF").fill_null(False).sum(), null=pl.col("instrument_type").is_null().sum(),
        other=((pl.col("instrument_type") != "timsTOF") & pl.col("instrument_type").is_not_null()).sum())
    now = table[staged["bag"].to_numpy()]
    assert now["bag"].to_list() == staged["bag"].to_list()
    mine = now.with_columns(roster.cell(now)).select("bag", "key", "domain", "absent", "synth", "np", "cell", "libs").join(per, on="key", how="left").with_columns(
        pl.col("timstof", "null", "other").fill_null(0))
    reference = (pl.col("null") + pl.col("other")) > 0
    mine = mine.with_columns(mine_class=pl.when((pl.col("domain") == "timstof") & reference).then(1).when("absent").then(3).otherwise(2).cast(pl.Int8),
                             null_only=(pl.col("domain") == "timstof") & (pl.col("null") > 0) & (pl.col("other") == 0))
    both = mine.join(removal.select("bag", "class", pl.col("cell").alias("panel_cell")), on="bag").join(staged.select("bag", "paired", pl.col("cell").alias("staged_cell")), on="bag")
    return {"bags": both.height, "class_disagreements": int((both["mine_class"] != both["class"]).sum()),
            "confusion_mine_vs_panel": both.group_by("mine_class", "class").len().sort("mine_class", "class").to_dicts(),
            "class1_resting_only_on_null_instrument_rows": int(both.filter((pl.col("class") == 1) & pl.col("null_only")).height),
            "cell_disagreements_roster_vs_staged": int((both["cell"] != both["staged_cell"]).sum()), "cell_disagreements_roster_vs_removal": int((both["cell"] != both["panel_cell"]).sum()),
            "paired_flag_vs_class1": both.group_by("paired", "class").len().sort("paired", "class").to_dicts(),
            "synth_bags": int(both["synth"].sum()), "synth_and_np": int((both["synth"] & both["np"]).sum()),
            "multi_library_bags": int((both["libs"].list.len() > 1).sum()),
            "by_class_cell": both.group_by("class", "cell").len().sort("class", "cell").to_dicts()}


def populations(table: pl.DataFrame, staged: pl.DataFrame, removal: pl.DataFrame) -> dict:
    sets = dict(pl.read_parquet(S1_POPULATIONS).partition_by("population", as_dict=True, include_key=False).items())
    sets = {name[0]: frame for name, frame in sorted(sets.items())}
    new = staged.select("mol_id", "domain", "cell", "bag").join(removal.select("bag", "class"), on="bag")
    live = roster.judged(table).select("mol_id", "domain").unique()
    out = {}
    for name, frame in sets.items():
        pairs = frame.select("mol_id", "domain").unique()
        hit = pairs.join(new, on=["mol_id", "domain"])
        out[name] = {"molecule_domain_pairs": pairs.height, "still_judged_in_s2_roster": pairs.join(live, on=["mol_id", "domain"]).height,
                     "pairs_in_panel_s2": hit.select("mol_id", "domain").unique().height, "panel_s2_bags": hit.height,
                     "panel_s2_bags_by_class_cell": hit.group_by("class", "cell").len().sort("class", "cell").to_dicts()}
    tims = new.filter((pl.col("cell") == "present|np|timstof") & (pl.col("class") == 1))["mol_id"].unique()
    other = new.filter(pl.col("cell").str.starts_with("present|np|") & (pl.col("domain") != "timstof"))
    out["panel_s2"] = {"present|np|timstof by class": dict(new.filter(pl.col("cell") == "present|np|timstof").group_by("class").len().sort("class").iter_rows()),
                       "absent np bags": new.filter(pl.col("cell").str.starts_with("absent|np|")).height,
                       "other-instrument present np bags": other.height,
                       "of which molecules of class-1 NP timsTOF panel bags": other.filter(pl.col("mol_id").is_in(tims.implode())).group_by("domain").len().sort("domain").to_dicts(),
                       "class-1 NP timsTOF molecules with an other-instrument panel bag": int(tims.is_in(other["mol_id"].implode()).sum()), "class-1 NP timsTOF molecules": tims.len()}
    return out


def gone(union: pl.DataFrame, column: str) -> pl.DataFrame:
    return union.select("batch", pl.col(column).alias("spec_id")).explode("spec_id", keep_nulls=False, empty_as_null=False)


def strata(table: pl.DataFrame, staged: pl.DataFrame, removal: pl.DataFrame, union: pl.DataFrame, mirror: pl.DataFrame | None) -> dict:
    keys = panel.molecule_keys()
    per_key = staged.select("batch", "bag", "mol_id").join(keys, on="mol_id").group_by("batch", "k").agg(pl.col("bag").n_unique().alias("bags"))
    out = {"batches": dict(staged.group_by("batch").len().sort("batch").iter_rows()),
           "batch_molecule_pairs_with_two_bags": int((staged.group_by("batch", "mol_id").len()["len"] > 1).sum()),
           "batch_alias_keys_with_two_bags": int((per_key["bags"] > 1).sum()),
           "molecule_ids_unique": staged["molecule_id"].n_unique() == staged.height,
           "populations": staged.group_by("population", "domain").len().sort("population", "domain").to_dicts()}
    cat = catalogue.Catalogue()
    names = cat.manifest["prior"]
    live = roster.judged(table)
    row = live["truth_row"].to_numpy()
    have = np.flatnonzero((row >= 0) & (row < cat.n))
    order = np.argsort(row[have])
    prior = np.zeros((live.height, len(names)), np.float32)
    prior[have[order]] = np.asarray(cat.prior[row[have][order]])
    stored = np.zeros(live.height, bool)
    stored[have] = True
    outside = stored & (prior[:, names.index("in_pubchem")] == 0) & ((prior[:, names.index("in_coconut")] > 0) | (prior[:, names.index("in_lotus")] > 0))
    by_row = set(live["bag"].to_numpy()[outside].tolist())
    db = pl.scan_parquet(ROOT / "data/db/structures.parquet").filter(~pl.col("in_pubchem")).select("ik14").collect()["ik14"]
    alias = set(live.select("bag", "mol_id").join(keys.filter(pl.col("k").is_in(db.implode())), on="mol_id")["bag"].unique().to_list())
    staged_pop = set(staged.filter(pl.col("population") == "np not in PubChem")["bag"].to_list())
    out["np not in PubChem"] = {"judged_bags_by_truth_row": len(by_row), "judged_bags_by_any_alias": len(alias), "panel_population": len(staged_pop),
                                "population_equals_truth_row_set": staged_pop == by_row, "population_minus_truth_row": len(staged_pop - by_row),
                                "truth_row_minus_population": len(by_row - staged_pop), "population_without_alias_match": len(staged_pop - alias),
                                "alias_only_bags_in_population": len((alias - by_row) & staged_pop),
                                "molecules": staged.filter(pl.col("bag").is_in(list(staged_pop)))["mol_id"].n_unique(),
                                "by_class": dict(removal.filter(pl.col("bag").is_in(list(staged_pop))).group_by("class").len().sort("class").iter_rows())}
    other = staged.filter(pl.col("population") == "other instrument of a class 1 np timstof molecule")
    first = removal.filter((pl.col("cell") == "present|np|timstof") & (pl.col("class") == 1))
    rows = removal.join(other.select("bag"), on="bag")
    expected = live.filter((pl.col("domain") != "timstof") & pl.col("mol_id").is_in(first["mol_id"].implode()))
    info = {"bags": other.height, "molecules": other["mol_id"].n_unique(), "class_1_np_timstof_panel_molecules": first["mol_id"].n_unique(),
            "molecules_not_class_1_np_timstof_on_panel": int((~other["mol_id"].is_in(first["mol_id"].implode())).sum()),
            "judged_other_instrument_bags_of_those_molecules": expected.height,
            "of_which_missing_from_population": int((~expected["bag"].is_in(staged["bag"].implode())).sum()),
            "of_which_in_another_stratum": staged.filter(pl.col("bag").is_in(expected["bag"].implode()) & (pl.col("population") != "other instrument of a class 1 np timstof molecule").fill_null(True)).group_by("population", "cell").len().to_dicts(),
            "by_class": dict(rows.group_by("class").len().sort("class").iter_rows()), "by_batch_domain": other.group_by("batch", "domain").len().sort("batch").to_dicts(),
            "same_batch_as_timstof_bag": other.join(first.select("mol_id", pl.col("batch").alias("first_batch")), on="mol_id").filter(pl.col("batch") == pl.col("first_batch")).height,
            "weights": other["design_weight"].unique().to_list(),
            "bags_without_timstof_rows": int((rows["timstof_rows"].list.len() == 0).sum()), "bags_without_query_rows": int((rows["query_rows"].list.len() == 0).sum()),
            "query_rows_outside_remove_rows": int(rows.select(pl.col("query_rows").list.set_difference("remove_rows").list.len().sum()).item()),
            "timstof_rows_outside_remove_rows": int(rows.select(pl.col("timstof_rows").list.set_difference("remove_rows").list.len().sum()).item()),
            "mirror_file": mirror is not None}
    if mirror is not None:
        info["mirror_batches"] = mirror["batch"].to_list()
        info["mirror_columns"] = mirror.columns
        train = pl.scan_parquet(ROOT / "data/raw/competition/train.parquet").select("inchikey14", "instrument_type").with_row_index("spec_id").collect()
        own = rows.select("bag", "batch", "mol_id").join(keys, on="mol_id").join(train, left_on="k", right_on="inchikey14").with_columns(
            timstof=pl.col("instrument_type").eq_missing(panel.TIMSTOF)).unique(["batch", "spec_id"])
        query = rows.select("batch", pl.col("query_rows").alias("spec_id")).explode("spec_id").with_columns(query=pl.lit(True)).unique()
        own = own.join(query, on=["batch", "spec_id"], how="left").with_columns(pl.col("query").fill_null(False))
        for arm, keeps in (("remove_rows_keep_timstof", True), ("remove_rows_keep_other_instruments", False)):
            seen = own.join(gone(mirror, arm).with_columns(gone=pl.lit(True)), on=["batch", "spec_id"], how="left").with_columns(pl.col("gone").fill_null(False))
            kept = pl.col("timstof") == keeps
            info[arm] = {"own_train_rows": seen.height, "query_rows_surviving": seen.filter(pl.col("query") & ~pl.col("gone")).height,
                         "rows_meant_removed_surviving": seen.filter(~kept & ~pl.col("gone")).height,
                         "rows_meant_kept_removed": seen.filter(kept & pl.col("gone") & ~pl.col("query")).height,
                         "rows_meant_kept_surviving": seen.filter(kept & ~pl.col("gone")).height,
                         "bags_with_a_surviving_kept_row": seen.filter(kept & ~pl.col("gone"))["bag"].n_unique()}
    out["other instrument of a class 1 np timstof molecule"] = info
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, default=panel.PANEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sha256", nargs="*", default=[])
    parser.add_argument("--parts", nargs="+", choices=["panel", "leak"], default=["panel", "leak"])
    args = parser.parse_args()
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.panel.iterdir()) if p.is_file()}
    expected = dict(pair.split("=") for pair in args.sha256)
    assert all(hashes.get(name) == digest for name, digest in expected.items()), (hashes, expected)
    RUN.mkdir(parents=True, exist_ok=True)
    table = roster.load()
    staged = pl.read_parquet(args.panel / "staged_bags.parquet")
    removal = pl.read_parquet(args.panel / "removal.parquet")
    union = pl.read_parquet(args.panel / "removal_by_batch.parquet")
    mirror = pl.read_parquet(args.panel / "removal_mirror_by_batch.parquet") if (args.panel / "removal_mirror_by_batch.parquet").exists() else None
    out = {"generation": folds.generation(), "panel_generation": json.loads((args.panel / "summary.json").read_text())["fold_generation"], "sha256": hashes,
           "asserted_sha256": sorted(expected), "roster_bags": table.height, "panel_bags": staged.height}
    out["roster_identity"] = {"bag_is_row": table["bag"].to_list() == list(range(table.height)),
                              "staged_rows_equal_roster": all(table[staged["bag"].to_numpy()][c].equals(staged[c]) for c in ("mol_id", "domain", "key", "fold", "buffer", "cluster", "family")),
                              "libraries_per_bag": dict(table.group_by(pl.col("libs").list.len().alias("n")).len().sort("n").iter_rows())}
    if "panel" in args.parts:
        out["verify"] = panel.verify(removal, union, table)
        out["strata"] = strata(table, staged, removal, union, mirror)
        out["classes"] = classes(table, staged, removal)
        out["populations"] = populations(table, staged, removal)
    if "leak" in args.parts:
        out["leak"] = leak(table, args.device)
    (RUN / f"acceptance_{out['generation']}_{'_'.join(args.parts)}.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
