"""Bind Forward-v3 to the exact guarded epoch and audit held pair endpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from scripts.omni_np.fitrows import CORPUS_KEYS, SCAN_META
from scripts.path_ion_full.audit import open_audit
from scripts.path_ion_full.pack import open_epoch

FORMAT = "forward-v3-endpoint-admission-v1"
DEFAULT_AUDIT = Path("data/tmp/path_ion_full_20261126/audit.json")
DEFAULT_ROSTER = Path("data/tmp/frag_physics_20261126/roster.json")
PAIR_ID = ("panel", "bag_id", "qid", "truth_ik14", "rival_ik14", "truth_row", "rival_row")


def fixed_pairs(roster_path: Path) -> tuple[pl.DataFrame, dict, Path]:
    roster = json.loads(roster_path.read_text())
    if roster["format"] != "frag-physics-pair-roster-v1":
        raise ValueError("expected the registered equal-support pair roster")
    path = signed(roster_path.with_name("pairs.parquet"), roster["pairs"])
    pair = pl.read_parquet(path, columns=[*PAIR_ID, "truth_key", "rival_key", "spectra", "mass", "adducts",
                                         "fwd_pair_clean"])
    if pair.select(*PAIR_ID).is_duplicated().any() or pair.filter(
        (pl.col("truth_key") == pl.col("rival_key"))
        | (pl.col("rival_key").str.len_bytes().fill_null(0) != 14)
        | (pl.col("truth_key").str.len_bytes().fill_null(0) != 14)
    ).height:
        raise ValueError("invalid exact-key endpoints in the registered comparison")
    fixed = pl.concat([
        pair.filter((pl.col("panel") == "w1") & pl.col("fwd_pair_clean")),
        pair.filter(pl.col("panel").is_in(("h1-k128", "np500-k128"))),
    ])
    counts = dict(fixed.group_by("panel").len().iter_rows())
    if counts != {"w1": 1548, "h1-k128": 58, "np500-k128": 475}:
        raise ValueError(f"registered fixed-pair scope changed: {counts}")
    return fixed, roster, path


def summarize(pairs: pl.DataFrame) -> dict:
    exposures = pairs.filter(pl.col("rival_fit_scans") > 0)
    keys = exposures.select("rival_key", "rival_fit_scans", "rival_fit_owners").unique("rival_key")
    return {
        "fixed_pairs": len(pairs),
        "truth_exposed_pairs": int((pairs["truth_fit_scans"] > 0).sum()),
        "rival_exposed_pairs": len(exposures),
        "rival_exposed_keys": len(keys),
        "rival_fit_owners": int(keys["rival_fit_owners"].sum()),
        "rival_fit_scans": int(keys["rival_fit_scans"].sum()),
        "both_endpoint_clean_pairs": int(pairs["both_endpoint_clean"].sum()),
    }


def build(audit_path: Path, roster_path: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    audit = open_audit(audit_path)
    epoch_path = Path(audit["epoch"]["path"])
    epoch = open_epoch(epoch_path, expected_corpus=audit["fit_binding"])
    pair, roster, pair_path = fixed_pairs(roster_path)
    key_path, meta_path = (Path("data") / path for path in (CORPUS_KEYS, SCAN_META))
    key_path, meta_path = (signed(path, audit["inputs"][str(path)]) for path in (key_path, meta_path))
    keys = pl.read_parquet(key_path, columns=["mol_id", "metric_key"])
    owners = pl.read_parquet(meta_path, columns=["mol_id"])["mol_id"].to_numpy()
    scans = epoch.roster[:, 1]
    if (epoch.receipt != audit["epoch"]["manifest"] or scans.max() >= len(owners)
            or not np.array_equal(keys["mol_id"].to_numpy(), np.arange(len(keys)))
            or owners[scans].max() >= len(keys)):
        raise ValueError("corpus owner ordinals do not bind to the audited training scans")
    active, counts = np.unique(owners[scans], return_counts=True)
    if len(active) != audit["inventory"]["unique_owners"]:
        raise ValueError("physical endpoint census lost a released training owner")
    active_keys = keys["metric_key"].gather(active)
    if (active_keys.str.len_bytes().fill_null(0) != 14).any():
        raise ValueError("training owner has no corrected metric key")
    exposure = pl.DataFrame({"key": active_keys, "scans": counts}).group_by("key").agg(
        pl.col("scans").sum(), pl.len().alias("owners"),
    )
    for role in ("truth", "rival"):
        columns = {"key": f"{role}_key", "scans": f"{role}_fit_scans", "owners": f"{role}_fit_owners"}
        pair = pair.join(exposure.rename(columns), on=f"{role}_key", how="left", validate="m:1")
        pair = pair.with_columns(pl.col(f"{role}_fit_scans", f"{role}_fit_owners").fill_null(0))
    pair = pair.with_columns(both_endpoint_clean=(pl.col("truth_fit_scans") == 0) & (pl.col("rival_fit_scans") == 0))
    if (pair["truth_fit_scans"] > 0).any():
        raise ValueError("a registered held truth appears in the exact fit epoch")

    w1 = pair.filter(panel="w1")
    if Path(roster["panels"]["w1"]["query_store"]).resolve() != meta_path.parent.resolve():
        raise ValueError("the registered W1 acquisition ordinals use a different physical store")
    direct_w1 = np.intersect1d(w1["spectra"].explode().to_numpy(), scans)
    if len(direct_w1):
        raise ValueError("a registered W1 acquisition appears in the exact fit epoch")

    h1 = pair.filter(panel="h1-k128")
    cohorts = {
        "w1_registered_1548": w1, "h1_fixed": h1,
        "h1_heavy": h1.filter(pl.col("mass") >= 550),
        "h1_sodium": h1.filter(pl.col("adducts").list.contains("[M+Na]+")),
        "h1_chloride": h1.filter(pl.col("adducts").list.contains("[M+Cl]-")),
        "np500_fixed_diagnostic": pair.filter(panel="np500-k128"),
    }
    summary = {name: summarize(block) for name, block in cohorts.items()}
    veto_keys = pair["rival_key"].unique()
    veto_owners = active[active_keys.is_in(veto_keys.implode()).to_numpy()]
    veto_scans = np.sort(scans[np.isin(owners[scans], veto_owners)])
    summary["all_fixed_rival_veto"] = {"fit_scans": len(veto_scans), "fit_owners": len(veto_owners)}

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
        temp = Path(tmp)
        pair_file, veto_file = temp / "endpoint-flags.parquet", temp / "rival-veto-scans.npy"
        pair.drop("spectra").sort(*PAIR_ID).write_parquet(pair_file)
        np.save(veto_file, veto_scans, allow_pickle=False)
        result = receipt.receipt(
            {"audit": audit_path, "epoch": epoch_path / "manifest.json", "physical_roster": epoch_path / "roster.npy",
             "registered_pairs": pair_path, "pair_manifest": roster_path, "corpus_keys": key_path,
             "physical_owners": meta_path},
            {"format": FORMAT, "initializer": None, "fit_scans": len(scans), "fit_owners": len(active),
             "exact_w1_scan_overlap": len(direct_w1), "default_policy": "retain full truth-clean epoch"},
        ) | {"cohorts": summary, "outputs": {p.name: receipt.file_digest(p) for p in (pair_file, veto_file)}}
        receipt.write(temp / "receipt.json", result)
        temp.rename(out)
    return result


def open_admission(path: Path, *, audit_path: Path, epoch) -> dict:
    """Require the endpoint receipt for the exact source audit and unmodified physical epoch."""
    proof = json.loads(path.read_text())
    config, inputs, cohorts = (proof[name] for name in ("config", "inputs", "cohorts"))
    if (config["format"] != FORMAT or config["initializer"] is not None
            or config["default_policy"] != "retain full truth-clean epoch"
            or config["exact_w1_scan_overlap"] != 0 or inputs["audit"] != receipt.file_digest(audit_path)
            or inputs["epoch"] != epoch.receipt or config["fit_scans"] != len(epoch.roster)
            or config["fit_scans"] != int(epoch.step_scan_count.sum())
            or any(block["truth_exposed_pairs"] for name, block in cohorts.items() if name != "all_fixed_rival_veto")
            or cohorts["w1_registered_1548"]["both_endpoint_clean_pairs"] != 1548):
        raise ValueError("Forward-v3 endpoint admission does not bind the complete audited positive run")
    return proof


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--roster", type=Path, default=DEFAULT_ROSTER)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = build(args.audit, args.roster, args.out)
    receipt.write(args.out / "receipt.json", result | {"usage": scope.report()})
    print(json.dumps(result["cohorts"], indent=2))


if __name__ == "__main__":
    main()
