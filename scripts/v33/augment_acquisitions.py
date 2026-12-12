"""Reassemble additional measured fold-1 acquisitions with the original training roster.

The registered inputs are ready for verify under cpujob. Export under mlq
with --arm control or --arm augmented. Use pack with the same arm after
export or --arm vanilla for a complete, pre-existing training_slates export.
Every route keeps the full accounting roster and quarantines before fitting.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import torch

if not __package__:
    tree = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(tree), str(tree / "src")]

from casmi.chem import parse_adduct
from casmi.eval.replay import require
from casmi.retrieval.a1_context import A1_CONTEXT, check_context
from casmi.usage import process
from scripts.v33 import training_slates as train
from scripts.v33.blind_split import EPOCH, _forward_population
from scripts.v33.profile_training_export import PLAN, TOTAL

ROOT = Path("data/tmp/v33_augment_acquisitions_20261211")
STORE = Path("data/library_open_v2/spectra_store")
META = STORE / "meta.parquet"
EXTERNAL = Path("data/cache/clean_ext_spectral_lib_v1.parquet")
CONTRADICTIONS = Path("data/tmp/dup_scan_audit_20261209/contradictory_train_ids.parquet")
H2 = Path("data/splits/h2_embargo_mask_library_open_v2.npy")
BAD_SHA = "a63beaee855fa943e7fefc223ac8ecb63a98a2227f8a2fd82401bb0da5e6adde"
H2_SHA = "43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70"
BOARD_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+Cl]-", "[M+NH4]+", "[M+K]+")


def _original():
    train._check_hash(train.ROOT / "plan.json", PLAN)
    split = train._split()
    source, spec = train._source(split)
    train._plan(train.ROOT, split, source, spec)
    require(len(source) == TOTAL, "partial training roster")
    return split, source, spec


def _accounting(panel, scans):
    """Count observable availability. No copy independence is assumed here."""
    groups = scans.group_by("mol_id").agg(
        pl.len().alias("n"),
        (pl.col("precursor_mz").max() - pl.col("precursor_mz").min() > 0.05).alias("multi_pmz"),
        (pl.col("adduct").n_unique() > 1).alias("multi_adduct"),
    )
    return dict(
        scans=len(scans),
        owners=len(groups),
        missing=len(panel) - len(groups),
        multi_scan=int((groups["n"] > 1).sum()),
        multi_pmz=int(groups["multi_pmz"].sum()),
        multi_adduct=int(groups["multi_adduct"].sum()),
    )


def _eligible(panel):
    """Provenance join to actual store rows, never by formula, mass or alias alone."""
    bound = train._split()["inputs_sha256"]
    for path in (STORE.parent / "structures.parquet", EPOCH / "scan_meta.parquet", EXTERNAL.resolve()):
        train._check_hash(path, bound[str(path)])
    train._check_hash(CONTRADICTIONS, BAD_SHA)
    train._check_hash(H2, H2_SHA)
    owner_ids = panel["owner_id"].to_list()
    h2 = np.load(H2, mmap_mode="r")
    require(min(owner_ids) >= 0 and max(owner_ids) < len(h2) and not h2[owner_ids].any(), "H2 owner")
    owners = (
        pl.scan_parquet(STORE.parent / "structures.parquet")
        .filter(pl.col("mol_id").is_in(owner_ids))
        .select(pl.col("mol_id").cast(pl.Int64), "key", "formula", "mass")
        .collect()
    )
    matched = owners.join(
        panel, left_on=["mol_id", "key", "formula"], right_on=["owner_id", "key", "formula"], validate="1:1"
    )
    require(len(matched) == len(panel), "different library owner")
    rows = (
        pl.scan_parquet(META)
        .with_row_index("scan_id")
        .filter(pl.col("mol_id").is_in(owner_ids))
        .select(
            "scan_id", pl.col("mol_id").cast(pl.Int64), "high_res", "lib", "domain", "adduct", "precursor_mz"
        )
        .collect()
    )
    epochs = (
        pl.scan_parquet(EPOCH / "scan_meta.parquet")
        .filter(pl.col("mol_id").is_in(owner_ids))
        .select("scan_id", pl.col("mol_id").cast(pl.Int64), "lib", "domain", "adduct")
        .collect()
    )
    bad = pl.read_parquet(CONTRADICTIONS, columns=["scan_id"])
    joined = rows.join(epochs, on=epochs.columns, validate="1:1")
    require(
        len(joined) == len(epochs)
        and joined["high_res"].all()
        and joined.join(bad, on="scan_id", how="semi").is_empty(),
        "contradiction or epoch mismatch",
    )
    clean = joined.join(owners.select("mol_id", "mass"), on="mol_id", validate="m:1")
    source_ids = panel.select(
        pl.col("owner_id").alias("mol_id"), pl.col("scan_ids").alias("scan_id")
    ).explode("scan_id", empty_as_null=False)
    actual = source_ids.join(clean, on=["scan_id", "mol_id"], validate="1:1")
    parse = {ad: parse_adduct(ad) for ad in clean["adduct"].unique()}
    # Census by stored mass. The final selection also requires agreement with chemical formula.
    good = [
        (a := parse[ad]) is not None
        and abs(a.charge) == 1
        and a.n_mol == 1
        and mz > 0
        and abs(mz / a.ion_mz(mass) - 1) <= 20e-6
        for ad, mz, mass in clean.select("adduct", "precursor_mz", "mass").iter_rows()
    ]
    usable = clean.filter(pl.Series(good))
    board = usable.filter(pl.col("adduct").is_in(BOARD_ADDUCTS))
    counts = {
        **{
            name: _accounting(panel, table)
            for name, table in [
                ("library", rows),
                ("bound_epoch", clean),
                ("single_carrier_20ppm", usable),
                ("test_adducts", board),
                ("timstof_only", board.filter(pl.col("domain") == "timstof")),
                ("control_orig_rows_in_epoch", actual),
            ]
        },
        "n_control_orig_rows": len(source_ids),
        "n_baseline_sanitized": int(panel["scan_precursor_mz"].list.len().sum()),
        "n_epoch_rows_contradictory": 0,
    }
    return clean.sort("mol_id", "scan_id"), board.sort("mol_id", "scan_id"), counts


def _audit():
    split, panel, _ = _original()
    audit = {}
    _, fit, _ = _forward_population(panel, audit)
    require(all(split["inputs_sha256"].get(k) == v for k, v in audit.items()), "changed Forward membership")
    aliases = {x.decode() for x in train.alias_keys(train._mask_panel(panel))}
    external = (
        pl.scan_parquet(EXTERNAL)
        .filter(pl.any_horizontal(pl.col(k).is_in(aliases) for k in ("key", "ik14", "metric_key")))
        .select("key", "ik14", "metric_key", "high_res")
        .collect()
    )
    epoch, board, availability = _eligible(panel)
    counts = dict(
        version=1,
        allow_promotion=False,
        plan_sha256=PLAN,
        n_owners=len(panel),
        availability=availability,
        n_forward_alias_overlaps=len(aliases & fit),
        n_external_alias_records=len(external),
        n_external_exact_key_records=int(external["metric_key"].is_in(panel["key"].implode()).sum()),
        hashes={
            str(p): train._sha(p)
            for p in [
                META,
                STORE / "adducts.txt",
                STORE / "ce.npy",
                STORE / "peak_off.npy",
                H2,
                CONTRADICTIONS,
            ]
        },
    )
    return panel, epoch, board, counts


def census():
    counts = _audit()[-1]
    ROOT.mkdir(parents=True, exist_ok=True)
    train._write(ROOT / "census.json", counts)
    return counts


PAIR_SHA = "0d3ada3ef3c2f03c3e5daea73ddf42c7b7318c78c8f71d047e4986da6fae3332"


def _bound(arm):
    from scripts.v33.augment_acquisitions_plan import GUARD, excluded

    split, source, spec = _original()
    excluded(source)
    if arm == "vanilla":
        return train.ROOT, split, source, spec, json.loads((train.ROOT / "plan.json").read_bytes())
    from scripts.v33.augment_acquisitions_pair import ARMS, MEASURED, PAIR, selection

    train._check_hash(PAIR / "pair.json", PAIR_SHA)
    receipt = json.loads((PAIR / "pair.json").read_bytes())
    require(
        arm in ARMS and receipt["allow_promotion"] is False and receipt["n_queries"] == len(source),
        "invalid pair",
    )
    root = PAIR / arm
    path = root / "inputs"
    train._check_hash(root / "plan.json", receipt["arms"][arm])
    train._check_hash(path / "references.json", receipt["reference_sha256"])
    if arm == "augmented":
        ids, _ = selection(source)
        # Roster and row order are pinned by the independently generated acquisition manifest.
        measured = (
            pl.read_parquet(path / "test.parquet")
            .group_by("molecule_id", maintain_order=True)
            .agg([pl.col(v).alias(k) for k, v in train.OBSERVATIONS.items()])
        )
        require(source["id"].equals(measured["molecule_id"]), "different owner sequence")
        source = source.with_columns(
            pl.Series("scan_ids", ids, dtype=source.schema["scan_ids"]),
            *[measured[k] for k in train.OBSERVATIONS],
        )
    plan = train._plan(root, split, source, spec)
    require(
        plan["arm"] == arm and plan["guard_sha256"] == GUARD and plan["measured_sha256"] == MEASURED,
        "different paired plan",
    )
    return root, split, source, spec, plan


def verify():
    from scripts.kaggle import run_v33_serve as runner
    from scripts.v33.augment_acquisitions_pair import ARMS
    from scripts.v33.augment_acquisitions_plan import excluded

    stats = {}
    for arm in ARMS:
        root, _, source, spec, plan = _bound(arm)
        args = runner.build_parser().parse_args(train._cli(root, spec))
        runner._require_masked_assets(args)
        expected = runner.catalogue_input_hashes(
            args.test_parquet,
            args.reference_exclusions,
            args.isomers_index_dir,
            args.curated_prior,
            args.curated_missing,
            args.reflib_v2,
        )
        masks, _ = runner._read_catalogue_exclusions(args.catalogue_exclusions, expected)
        orig = np.load(args.reflib_v2 / "spec_orig_row.npy", mmap_mode="r")
        roster = source["id"].to_list()
        hidden = runner._read_exclusions(
            args.reference_exclusions,
            roster,
            len(orig),
            expected_sha256=expected["reference_exclusions"],
            require_global=True,
        )
        withheld = hidden[roster[0]]
        visible = np.ones(len(orig), bool)
        visible[withheld] = False
        ids = source["scan_ids"].explode(empty_as_null=False)
        require(
            all(hidden[k] is withheld for k in roster) and not np.isin(orig[visible], ids.to_numpy()).any(),
            "visible acquisition or local exclusions",
        )
        original = json.loads((train.ROOT / "inputs/catalogue.json").read_bytes())
        require(all(np.array_equal(mask, original[k]) for k, mask in masks.items()), "different catalogue")
        stats[arm] = dict(
            n_owners=len(source),
            n_raw=len(ids),
            n_quarantined=len(excluded(source)),
            n_reference_rows=len(withheld),
            reference_sha256=plan["provenance"]["exclusions_sha256"],
        )
    require(
        stats["control"]["reference_sha256"] == stats["augmented"]["reference_sha256"],
        "different reference availability",
    )
    return dict(arms=stats, allow_promotion=False)


def export(arm, *, a1_context=None, fresh_observations=False):
    from scripts.kaggle.run_v33_gate2_replay import _run_replay_runner

    require(arm in ("control", "augmented"), "use the original exporter for vanilla inputs")
    root, _, _, spec, _ = _bound(arm)
    require(not (root / "export").exists(), "existing export")
    tree = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        work = stage / "runner"
        check_context(a1_context)
        cli = train._cli(root, spec, output=stage)
        if a1_context:
            cli += ["--a1-context", a1_context]
        if fresh_observations:
            cli += ["--fresh-observations"]
        try:
            _run_replay_runner(
                sys.executable,
                tree / "src",
                tree / "scripts/kaggle/run_v33_serve.py",
                cli,
                work,
            )
        finally:
            if (work / "runner.log").exists():
                (work / "runner.log").rename(root / f"{stage.name}.log")
        require((stage / "export/receipt.json").exists(), "incomplete export")
        receipt = json.loads((stage / "export/receipt.json").read_bytes())
        require(
            receipt.get("a1_context") == a1_context
            and receipt.get("observations", {}).get("profile") == ("fresh-v1" if fresh_observations else None),
            "exported context differs from requested training inputs",
        )
        report = json.loads((stage / "report.json").read_bytes())
        require(
            report["n_queries"] == TOTAL and not report["errors"] and report["assembly_only"],
            "invalid serving output",
        )
        (stage / "report.json").replace(root / "report.json")
        (stage / "export").rename(root / "export")
    return dict(n_queries=TOTAL, arm=arm, allow_promotion=False)


def _scan_libraries(panel, split):
    """Recover exact sources for exchange matching, without changing serving inputs."""
    epoch = EPOCH / "scan_meta.parquet"
    train._check_hash(epoch, split["inputs_sha256"][str(epoch)])
    required = panel["scan_ids"].explode(empty_as_null=False)
    ids = [i for i in required if i >= 0]
    records = (
        pl.scan_parquet(epoch)
        .filter(pl.col("scan_id").is_in(ids))
        .select("scan_id", "mol_id", "lib")
        .collect()
    )
    lookup = {(sid, owner): lib for sid, owner, lib in records.iter_rows()}
    external = [-1 - i for i in required if i < 0]
    if external:
        train._check_hash(EXTERNAL, split["inputs_sha256"][str(EXTERNAL.resolve())])
        rows = (
            pl.scan_parquet(EXTERNAL)
            .filter(pl.col("high_res"))
            .with_row_index("ext_id")
            .filter(pl.col("ext_id").is_in(external))
            .select("ext_id", "metric_key", "source")
            .collect()
        )
        lookup.update({(-1 - i, key): name for i, key, name in rows.iter_rows()})
    result = {}
    for uid, owner, key, sids in panel.select("id", "owner_id", "truth_key", "scan_ids").iter_rows():
        libs = [lookup.get((sid, owner if sid >= 0 else key)) for sid in sids]
        require(libs and all(libs), "unresolved or misassigned scan library")
        result[uid] = libs
    return result


def verify_fit(path: Path, table: dict) -> dict:
    """Independently check that the fit is exactly the admissible nonempty support."""
    from scripts.v33.augment_acquisitions_plan import GUARD, excluded

    require(table.get("guard_sha256") == GUARD, "missing training quarantine, use augment_acquisitions pack")
    ledger = path.parent / "reach.parquet"
    train._check_hash(ledger, table["ledger_sha256"])
    reach = pl.read_parquet(ledger)
    blocked = excluded(reach)
    if "scan_selection" in table or "source_ordinals" in reach.columns:
        from scripts.v33.coverage_training import check_ledger

        check_ledger(table, reach)
    if "disable_alt_hyps" in table or "disable_alt_hyps" in reach.columns:
        require(
            table.get("disable_alt_hyps") is True
            and table.get("base_plan_sha256") == PLAN
            and "disable_alt_hyps" in reach.columns
            and reach["disable_alt_hyps"].dtype == pl.Boolean
            and reach["disable_alt_hyps"].all(ignore_nulls=False),
            "different precursor policy in training ledger",
        )
    inputs = train._split()["inputs_sha256"]
    train._check_hash(train.OWNERS, inputs[str(train.OWNERS)])
    owners = pl.scan_parquet(train.OWNERS).filter(pl.col("fold_id") == 1).select("mol_id", "key").collect()
    expected = {str(i): key for i, key in owners.iter_rows()}
    require(
        len(expected) == len(owners) == len(reach) and table["forward_sha256"] == inputs[str(train.FORWARD)],
        "different training roster or Forward lineage",
    )
    rows = {}
    for row in reach.iter_rows(named=True):
        uid = str(row["owner_id"])
        fit = uid not in blocked and row["n_candidates"] > 0
        require(
            row["fold_id"] == 1
            and expected.pop(uid, None) == row["truth_key"]
            and row["quarantined"] == (uid in blocked)
            and row["in_fit"] == fit,
            "training ledger violates owner identities or quarantine",
        )
        if fit:
            rows[uid] = row
    require(
        {uid: r["truth_key"] for uid, r in rows.items()} == table["truth_keys"],
        "training support differs from the quarantined roster",
    )
    return rows


def _restrict_fit(dest, blocked):
    """Modify only unpublished training shards after the full serving receipt passed."""
    ledger = dest / "reach.parquet"
    reach = pl.read_parquet(ledger)
    owners = set(str(i) for i in reach["owner_id"])
    require(owners > blocked and len(owners) == len(reach), "incomplete quarantine ledger")
    manifest = dest / "reach_manifest.json"
    data = json.loads(manifest.read_bytes())
    support = reach.filter(pl.col("n_candidates") > 0)
    expected = {str(i): k for i, k in support.select("owner_id", "truth_key").iter_rows()}
    require(data["truth_keys"] == expected, "incomplete training annotations")
    eligible = set(expected) - blocked
    require(eligible, "all training slates quarantined")
    seen = set()
    for name in list(data["shards"]):
        path = dest / "train" / name
        train._check_hash(path, data["shards"][name])
        obj = torch.load(path, map_location="cpu", weights_only=False)
        keep = []
        for j, (bag, meta) in enumerate(zip(obj["bags"], obj["bag_meta"], strict=True)):
            uid = bag.owner_id
            require(uid in expected and uid not in seen and meta["owner_id"] == uid, "changed training owner")
            seen.add(uid)
            if uid in eligible:
                keep.append(j)
        if not keep:
            path.unlink()
            del data["shards"][name]
        elif len(keep) < len(obj["bags"]):
            for field in ("bags", "bag_meta"):
                obj[field] = [obj[field][i] for i in keep]
            torch.save(obj, path)
            data["shards"][name] = train._sha(path)
    require(seen == set(expected), "missing labelled training owner")
    data["truth_keys"] = {k: v for k, v in expected.items() if k in eligible}
    reach.with_columns(
        pl.col("owner_id").cast(pl.String).is_in(blocked).alias("quarantined"),
        pl.col("owner_id").cast(pl.String).is_in(eligible).alias("in_fit"),
    ).write_parquet(ledger)
    from scripts.v33.augment_acquisitions_plan import GUARD

    data.update(guard_sha256=GUARD, ledger_sha256=train._sha(ledger))
    manifest.write_text(json.dumps(data, indent=2))
    fit = support.filter(pl.col("owner_id").cast(pl.String).is_in(eligible))
    return dict(
        n_quarantined=len(blocked),
        n_quarantined_nonempty=len(expected) - len(eligible),
        n_train=len(eligible),
        n_train_hit=int((fit["n_hits"] > 0).sum()),
        n_train_miss=int((fit["n_hits"] == 0).sum()),
    )


def pack(arm):
    return _publish_pack(arm, *_bound(arm))


def _publish_pack(arm, root, split, panel, spec, plan):
    """Every admitted training arm passes the same library and quarantine checks."""
    from scripts.v33.augment_acquisitions_plan import GUARD, excluded

    require(
        plan.get("scan_selection") == (arm if arm == "coverage-v1" else None),
        "unexpected training scan selection",
    )
    out = root / "packed"
    require(not out.exists(), "existing training output")
    receipt = train._receipt(root, plan, spec)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        dest = Path(tmp) / "packed"
        dest.mkdir()
        libs = _scan_libraries(panel, split) if receipt.get("training_cache") is not None else None
        info = train._pack(root, split, panel, receipt, dest, scan_libraries=libs)
        report = json.loads((root / "report.json").read_text())
        require(
            info["n_candidates"] == report["n_cands_total"]
            and info["max_slate_size"] == report["max_slate_size"]
            and info["n_empty_support"] == report["n_empty_support"],
            "inconsistent training census",
        )
        stats = _restrict_fit(dest, excluded(panel))
        info.update(n_train_before_quarantine=info["n_train"], guard_sha256=GUARD, arm=arm, **stats)
        train._write(dest / "summary.json", info)
        dest.rename(out)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subcommands = p.add_subparsers(dest="stage", required=True)
    for stage in ("census", "verify"):
        subcommands.add_parser(stage)
    issue = subcommands.add_parser("export")
    issue.add_argument("--arm", choices=["augmented", "control"], required=True)
    issue.add_argument("--a1-context", choices=[A1_CONTEXT])
    issue.add_argument("--fresh-observations", action="store_true")
    subcommands.add_parser("pack").add_argument(
        "--arm", choices=["augmented", "control", "vanilla"], required=True
    )
    args = vars(p.parse_args())
    result = {"census": census, "verify": verify, "export": export, "pack": pack}[args.pop("stage")](**args)
    print(json.dumps(dict(result, usage=process()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
