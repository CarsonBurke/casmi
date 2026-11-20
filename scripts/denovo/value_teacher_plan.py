"""Bind exact terminal graph/native scan requests for the physics teacher."""

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.receipt import file_digest
from casmi.usage import Scope, process
from scripts.denovo.crossed_bags_plan import copy_pair, scans
from scripts.denovo.td_decode import digest

CONDITIONS = ["lib", "domain", "adduct", "mode", "high_res"]
ROLE_TRAIN = 1


def partitions(data, bags, forbidden, protected_scans):
    formulas = bags["formula"].unique()
    candidates = (
        pl.scan_parquet(data / "corpus/structures.parquet")
        .filter(pl.col("formula").is_in(formulas.implode()))
        .select("mol_id", "key", "formula").collect(engine="streaming")
        .join(forbidden, on="key", how="anti")
    )
    store = data / "corpus/spectra_store"
    donor = (
        pl.scan_parquet(store / "meta.parquet").with_row_index("spec")
        .filter(pl.col("mol_id").is_in(candidates["mol_id"].implode()))
        .select("spec").collect(engine="streaming")["spec"].cast(pl.Int64)
    )
    own = bags["spectra"].explode(empty_as_null=False).cast(pl.Int64)
    if own.is_in(protected_scans.implode()).any():
        raise ValueError("A signed FIT bag contains a protected acquisition")
    donor = donor.filter(~donor.is_in(protected_scans.implode()))
    wanted = pl.concat([own, donor]).unique()
    meta, peaks = scans(data, wanted)
    training = (
        pl.scan_parquet(data / "aligned/wpack2/spectra.parquet")
        .filter(pl.col("spec_id").is_in(wanted.implode()) & ((pl.col("role") & ROLE_TRAIN) != 0))
        .select(pl.col("spec_id").cast(pl.UInt32).alias("spec")).collect(engine="streaming")
    )
    d = (
        meta.join(training, on="spec", how="semi").join(candidates, on="mol_id", validate="m:1")
        .filter(pl.col("ce").is_finite())
    )
    own = bags.select("bag_id", "formula", "spectra").explode("spectra", empty_as_null=False)
    a = own.join(meta, left_on="spectra", right_on="spec", validate="m:1").filter(
        pl.col("pack_row").is_not_null() & pl.col("ce").is_finite(),
    )
    possible = (
        a.join(d, on=["formula", *CONDITIONS], suffix="_donor")
        .with_columns(gap=(pl.col("ce") - pl.col("ce_donor")).abs())
        .filter(pl.col("gap") <= 5)
    )
    return possible, peaks


def selected_pairs(possible, peaks):
    used = set()
    records = []
    for (bag,), choices in possible.sort("bag_id", "mol_id_donor", "gap", "spectra", "spec").group_by(
        "bag_id", maintain_order=True,
    ):
        best = []
        winner = None
        objective = (0, 0., 0)
        for (molecule,), group in choices.group_by("mol_id_donor", maintain_order=True):
            if molecule in used:
                continue
            own_seen, donor_seen = set(), set()
            selected = []
            for r in group.iter_rows(named=True):
                a, d = r["spectra"], r["spec"]
                if a in own_seen or d in donor_seen or a == d:
                    continue
                donor_meta = {"mode": r["mode"], "precursor_mz": r["precursor_mz_donor"]}
                if copy_pair(peaks(a), peaks(d), r, donor_meta):
                    continue
                own_seen.add(a)
                donor_seen.add(d)
                selected.append((bag, a, d, r["pack_row"], r["pack_row_donor"], molecule, r["gap"]))
                if len(selected) == 2:
                    break
            score = (len(selected), -sum(row[-1] for row in selected), -molecule)
            if score > objective:
                best, winner, objective = selected, molecule, score
        if best:
            used.add(winner)
            records.extend(best)
    schema = {"bag_id": pl.String, "own": pl.UInt32, "donor": pl.UInt32, "pack_own": pl.UInt32,
              "pack_donor": pl.UInt32, "donor_mol": pl.UInt32, "ce_gap": pl.Float64}
    return pl.DataFrame(records, orient="row", schema=schema)


def run(data, side, out):
    branches_path = out / "branches.parquet"
    branches = pl.read_parquet(branches_path).filter("fit_eligible")
    manifest = json.loads((side / "side.json").read_text())
    for name in ("bags.parquet", "pairs.parquet"):
        if file_digest(side / name) != manifest["files"][name]:
            raise ValueError(f"Changed native training side: {name}")
    ids = branches.select("bag_id").unique()
    bags = pl.read_parquet(side / "bags.parquet").join(ids, on="bag_id", how="semi")
    terminal = pl.concat([
        branches.select("bag_id", metric_key=pl.col(key)) for key in ("truth_key", "rival_key")
    ]).unique()
    drawings = pl.read_parquet(side / "pairs.parquet").join(terminal, on=["bag_id", "metric_key"], how="semi")
    if len(drawings) != len(terminal) or not drawings["graph_available"].all():
        raise ValueError("Missing terminal physical drawings")
    guard = manifest["guard_files"]
    ledger = Path(guard["ledger_exclusions"])
    ledger_receipt = json.loads((ledger.parent / "manifest.json").read_text())
    if digest(ledger) != ledger_receipt["holdout_sha256"]:
        raise ValueError("The physical training embargo changed")
    ledger_keys, excluded_scans = json.loads(ledger.read_text())
    panel_keys = pl.read_parquet(Path(guard["protected_keys"])).select("key")
    protected = pl.concat([panel_keys, pl.DataFrame({"key": ledger_keys})]).unique()
    if (len(protected) != manifest["guard_counts"]["union_keys"]
            or len(excluded_scans) != manifest["guard_counts"]["ledger_spectra"]):
        raise ValueError("Guarded training exclusion counts changed")
    forbidden = pl.concat([terminal.select(key="metric_key"), protected]).unique()
    possible, peaks = partitions(data, bags, forbidden, pl.Series(excluded_scans, dtype=pl.Int64))
    matching = selected_pairs(possible, peaks).join(bags.select("bag_id", "spectra"), on="bag_id", validate="m:1")
    matching = matching.with_columns(slot=pl.struct("spectra", "own").map_elements(
        lambda x: x["spectra"].index(x["own"]), return_dtype=pl.Int64,
    )).drop("spectra").sort("bag_id", "slot")
    physical = drawings.select("bag_id", "metric_key", "graph_sid", "is_true").join(
        matching.select("bag_id", "own", "donor", "slot"), on="bag_id",
    )
    requests = pl.concat([
        physical.select("graph_sid", spectrum_row=pl.col(key)) for key in ("own", "donor")
    ]).unique().sort("graph_sid", "spectrum_row")
    targets = dict(pairs=matching, draws=physical, requests=requests)
    for name, t in targets.items():
        t.write_parquet(out / f"teacher_{name}.parquet")
    return {"eligible_bags": len(bags), "supported_bags": matching["bag_id"].n_unique(), "scan_pairs": len(matching),
            "physical_requests": len(requests), "matched_scan_candidates": len(possible),
            "branches_sha256": digest(branches_path), "signed_side_sha256": digest(side / "side.json"),
            "ledger_scan_embargo_sha256": digest(ledger), "protected_keys_sha256": digest(Path(guard["protected_keys"])),
            "outputs": {name: digest(out / f"teacher_{name}.parquet") for name in targets}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "side", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    with Scope(.05, whole=True) as scope:
        result = run(args.data, args.side, args.out)
    result.update(scope=scope.report(), process=process(), gpu_s=0)
    (args.out / "teacher_plan.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
