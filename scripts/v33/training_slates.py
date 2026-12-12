"""Build full, train-only fold-1 slates with the shared stage-6 serving export.

Run census, prepare and verify under cpujob, export under mlq, then pack under cpujob.
The sealed Arm A split supplies an immutable training roster. No validation bags,
locked predictions or old candidate lists enter serving. These data cannot be
used to confirm Arm A. Keep the exported spectra and molecule store together.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict, replace
from itertools import batched
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.eval.replay import require
from casmi.oof_folds import OOF_SPLIT_MODE
from casmi.retrieval.a1_context import A1_CONTEXT, check_context
from casmi.usage import process
from casmi.v33.precursor_policy import check_physics, check_precursor_policy
from scripts.v33.blind_split import FORWARD, SLATES, _sha
from scripts.v33.confirm_pair import ROOT as SPLIT_ROOT
from scripts.v33.dev_bias_aliases import _positive_sets
from scripts.v33.masked_policy import DATASET, alias_keys, index_masks, opaque
from scripts.v33.training_support import Quarantine, SupportWriter
from scripts.v33.verify_blind_split import ARM_A_SHA256, _check_hash

ROOT = Path("data/tmp/v33_training_slates_20261211")
OWNERS = SLATES / "owners_selected.parquet"
OBSERVATIONS = {
    "scan_precursor_mz": "precursor_mz",
    "scan_adduct": "adduct",
    "scan_ce": "collision_energy_ev",
    "scan_instrument": "instrument_type",
    "scan_raw_mzs": "ms2_mzs",
    "scan_raw_ints": "ms2_normalized_intensities",
}


def _split() -> dict:
    manifest = SPLIT_ROOT / "manifest.json"
    _check_hash(manifest, ARM_A_SHA256)
    return json.loads(manifest.read_text())


def _join_queries(owners: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    """Preserve the entire source roster independent of retrieval, including misses."""
    keys = ["family_id", "regime", "fold_id"]
    joined = queries.join(owners, left_on=["owner_id", *keys], right_on=["mol_id", *keys], validate="1:1")
    require(
        0 < len(joined) == len(owners) == len(queries) == joined["owner_id"].n_unique()
        and (joined["fold_id"] == 1).all()
        and joined["truth_key"].equals(joined["key"])
        and joined["truth_formula"].equals(joined["formula"])
        and joined["scan_ids"].equals(joined["bag_scan_ids"])
        and joined["scan_ids"].explode(empty_as_null=False).is_unique().all(),
        "fold-1 roster or acquisition mismatch",
    )
    ids = [opaque(f"train-f1/{i}") for i in joined["owner_id"]]
    require(len(set(ids)) == len(ids), "training ID collision")
    return joined.with_columns(pl.Series("id", ids)).sort("id")


def _source(split: dict) -> tuple[pl.DataFrame, Path]:
    inputs = split["inputs_sha256"]
    files = sorted(
        Path(p) for p in inputs if Path(p).parent == SLATES / "queries" and p.endswith("-f1.parquet")
    )
    for path in [OWNERS, FORWARD, FORWARD.with_name("config.json"), *files]:
        _check_hash(path, inputs[str(path)])
    owners = (
        pl.scan_parquet(OWNERS)
        .filter(pl.col("fold_id") == 1)
        .select("mol_id", "family_id", "regime", "fold_id", "key", "train_ik14s", "formula", "bag_scan_ids")
        .collect()
    )
    queries = pl.read_parquet(
        files,
        columns=[
            "owner_id",
            "family_id",
            "regime",
            "fold_id",
            "scan_ids",
            "truth_key",
            "truth_ik14",
            "truth_aliases",
            "truth_formula",
            "truth_smiles",
            "spec2fp_ckpt",
            "spec2fp_step",
            *OBSERVATIONS,
        ],
    )
    panel = _join_queries(owners, queries)
    path, step = panel.select("spec2fp_ckpt", "spec2fp_step").unique().row(by_predicate=pl.lit(True))
    _check_hash(Path(path), inputs[path])
    ckpt = torch.load(path, map_location="meta", weights_only=False)
    meta = ckpt["oof_meta"]
    require(
        meta["oof_fold"] == 1
        and meta["oof_n_folds"] == 4
        and meta["oof_split_mode"] == OOF_SPLIT_MODE
        and ckpt["step"] == step,
        "expected fold-1 Spec2FP",
    )
    return panel, Path(path)


def _mask_panel(panel: pl.DataFrame) -> pl.DataFrame:
    """Global catalogue/library masks include all declared aliases, never inferred slot labels."""
    return panel.select(
        "id",
        "truth_key",
        "truth_ik14",
        pl.col("truth_smiles").alias("smiles"),
        pl.col("regime").alias("v13_cls"),
        (pl.col("regime") == "C3").alias("masked_c3"),
        pl.concat_list("key", "train_ik14s", "truth_aliases").list.unique().alias("key"),
    ).explode("key", empty_as_null=False)


def _raw(panel: pl.DataFrame) -> pl.DataFrame:
    """Only opaque IDs and recorded measurements cross the label boundary."""
    return (
        panel.select(pl.col("id").alias("molecule_id"), *OBSERVATIONS)
        .explode(list(OBSERVATIONS), empty_as_null=False)
        .rename(OBSERVATIONS)
        .with_row_index("spectrum_id")
        .with_columns(pl.format("s{}", pl.col("spectrum_id")).alias("spectrum_id"))
    )


def _census(panel: pl.DataFrame, split: dict) -> dict:
    registered, expanded = _positive_sets(split)
    require(registered <= expanded, "lost Arm A positives")
    by_regime = (
        panel.group_by("regime")
        .agg(
            pl.len().alias("owners"),
            (pl.col("scan_precursor_mz").list.len() > 1).sum().alias("multi_scan"),
            ((pl.col("scan_precursor_mz").list.max() - pl.col("scan_precursor_mz").list.min()) > 0.05)
            .sum()
            .alias("multi_pmz"),
            pl.col("truth_key").is_in(registered).sum().alias("registered"),
            pl.col("truth_key").is_in(expanded).sum().alias("expanded"),
        )
        .sort("regime")
    )
    raw = _raw(panel)
    masks = _mask_panel(panel)
    require(raw["molecule_id"].n_unique() == len(panel), "owner without a measurement")
    require(masks["id"].n_unique() == len(panel), "missing mask alias")
    require(
        alias_keys(masks.filter(pl.col("masked_c3"))).isdisjoint(
            alias_keys(masks.filter(~pl.col("masked_c3")))
        ),
        "catalogue controls share aliases",
    )
    return {
        "split_sha256": ARM_A_SHA256,
        "allow_promotion": False,
        "n_prior_retained": split["counts"]["train_retained"],
        "n_scans": len(raw),
        "n_mask_alias_rows": len(masks),
        "regimes": by_regime.to_dicts(),
        "total": by_regime.drop("regime").sum().to_dicts()[0],
    }


def _write(path: Path, payload: dict) -> None:
    with path.open("x") as dst:
        json.dump(payload, dst, indent=2, allow_nan=False)


def _observed(panel: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Match the scan eligibility of ServeSpectraPacker. Never discard a partial bag."""
    raw = _raw(panel)
    eligible = set()
    for uid, pmz, mz, it in raw.select(
        "molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"
    ).iter_rows():
        if uid in eligible or not pmz or not np.isfinite(pmz) or pmz <= 0:
            continue
        x, y = np.asarray(mz), np.asarray(it, dtype=np.float32)
        require(x.shape == y.shape, "mismatched peak arrays")
        if np.any((x > 0) & (x <= pmz + 2) & np.isfinite(y) & (y > 0)):
            eligible.add(uid)
    require(len(eligible), "no usable training observations")
    return panel.filter(pl.col("id").is_in(eligible)), raw.filter(pl.col("molecule_id").is_in(eligible))


def _reference_rows(panel, raw_path, library, blocked):
    from casmi.v32.input import load_test_bags
    from casmi.v32.retrieval import bag_to_reflib_scans

    bags = load_test_bags(raw_path)
    require([q.molecule_id for q in bags] == panel["id"].to_list(), "different serving roster")
    masked = np.isin(library.spec_mol, blocked)
    by_identity = int(masked.sum())
    for bag, own in zip(bags, panel["scan_ids"], strict=True):
        scans = bag_to_reflib_scans(bag)
        require(len(own) and scans, "missing scan provenance")
        masked[library.eval_exclusions(scans, (), own_rows=own)] = True
    remaining = set(library.mol_metric_key[np.unique(library.spec_mol[~masked])].tolist())
    c1 = panel.filter(pl.col("regime") == "C1")
    return np.flatnonzero(masked), {
        "n_reference_by_identity": by_identity,
        "n_reference_extra_acquisitions": int(masked.sum()) - by_identity,
        "n_c1_remaining": sum(k.encode() in remaining for k in c1["truth_key"]),
    }


def _seed(path: Path) -> None:
    """Pass-1 uses only the verified foldA Forward. No pairformer scoring is permitted."""
    from casmi.v33.serve_pipeline import build_joint_v33_from_forward_ckpt

    model, adducts, _ = build_joint_v33_from_forward_ckpt(FORWARD, device="cpu", min_k_total=640)
    torch.save(
        {
            "ema_model_state_dict": model.state_dict(),
            "forward_cfg": asdict(model.forward_model.cfg),
            "pairformer_cfg": asdict(model.pairformer.cfg),
            "joint_cfg": asdict(model.joint_cfg),
            "adducts": list(adducts),
            "step": 0,
            "epoch": 0,
        },
        path,
    )


def _provenance(inputs: Path) -> dict:
    return {
        "test_sha256": _sha(inputs / "test.parquet"),
        "exclusions_sha256": _sha(inputs / "references.json"),
        "catalogue_exclusions_sha256": _sha(inputs / "catalogue.json"),
        "checkpoint_sha256": _sha(inputs / "seed.pt"),
    }


def _inputs(
    root: Path, scan_selection: str | None, disable_alt_hyps: bool = False, precursor_physics: str | None = None,
) -> Path:
    """Opt-in arms reference the original signed measurements and masks read-only."""
    require(scan_selection in (None, "coverage-v1"), "unknown training scan policy")
    require(type(disable_alt_hyps) is bool, "unknown training precursor policy")
    check_physics(precursor_physics, disabled=disable_alt_hyps)
    return (ROOT if scan_selection is not None or disable_alt_hyps or precursor_physics else root) / "inputs"


def _variant(scan_selection: str | None, disable_alt_hyps: bool, precursor_physics: str | None = None) -> dict:
    from scripts.v33.augment_acquisitions_plan import GUARD
    from scripts.v33.coverage_training import signed_plan
    from scripts.v33.profile_training_export import PLAN, TOTAL

    check_physics(precursor_physics, disabled=disable_alt_hyps)
    if scan_selection is not None:
        plan = signed_plan()
    else:
        require(disable_alt_hyps or precursor_physics is not None, "empty training intervention")
        path = ROOT / "plan.json"
        _check_hash(path, PLAN)
        plan = json.loads(path.read_bytes())
        require(plan["n_queries"] == TOTAL and plan["allow_promotion"] is False, "different training roster")
        plan.update(base_plan_sha256=PLAN, guard_sha256=GUARD)
    if disable_alt_hyps:
        plan["disable_alt_hyps"] = True
    if precursor_physics:
        plan["precursor_physics"] = precursor_physics
    return plan


def _policies(plan: dict) -> dict:
    return dict(
        scan_selection=plan.get("scan_selection"), disable_alt_hyps=plan.get("disable_alt_hyps", False),
        precursor_physics=plan.get("precursor_physics"),
    )


def prepare(
    root: Path, *, scan_selection: str | None = None, disable_alt_hyps: bool = False, precursor_physics: str | None = None,
) -> dict:
    from casmi.retrieval.reflib_v2 import Reflib
    from scripts.kaggle.run_v33_serve import catalogue_input_hashes

    inputs = _inputs(root, scan_selection, disable_alt_hyps, precursor_physics)
    if scan_selection is not None or disable_alt_hyps or precursor_physics:
        require(not root.resolve().is_relative_to(ROOT.resolve()), "choose a separate coverage or precursor output root")
        plan = _variant(scan_selection, disable_alt_hyps, precursor_physics)
        require(_provenance(inputs) == plan["provenance"], "changed baseline measurements or masks")
        root.mkdir(parents=True, exist_ok=False)
        _write(root / "plan.json", plan)
        return plan
    split = _split()
    source, spec = _source(split)
    census = _census(source, split)
    panel, raw = _observed(source)
    inputs.mkdir(parents=True, exist_ok=False)
    _seed(inputs / "seed.pt")
    pq, refs = inputs / "test.parquet", inputs / "references.json"
    raw.write_parquet(pq)
    db, reflib = Path("data/e2s/isomers"), DATASET / "reflib_v2"
    library = Reflib(reflib)
    rows, blocked, sizes = index_masks(_mask_panel(panel), DATASET, db, library)
    # index_masks receives one row per source alias. Keep counts in the same units.
    sizes["n_c3_alias_rows_with_db_match"] = sizes.pop("n_c3_with_db_match")
    hidden, ref_stats = _reference_rows(panel, pq, library, blocked)
    require(len(hidden) and rows["isomer_rows"], "empty training mask")
    _write(refs, {"version": 1, "roster": panel["id"].to_list(), "global_rows": hidden.tolist()})
    hashes = catalogue_input_hashes(
        pq,
        refs,
        db,
        DATASET / "curated_prior_v2.parquet",
        DATASET / "curated_missing_structures_v2.parquet",
        reflib,
    )
    _write(inputs / "catalogue.json", {"version": 1, "sha256": hashes, **rows})
    plan = {
        **census,
        "n_queries": len(panel),
        "mask_counts": sizes,
        "n_reference_rows": len(hidden),
        **ref_stats,
        "provenance": _provenance(inputs),
        "forward_sha256": split["inputs_sha256"][str(FORWARD)],
        "spec2fp_sha256": split["inputs_sha256"][str(spec)],
    }
    _write(root / "plan.json", plan)
    return plan


def _cli(
    root: Path, spec: Path, *, output: Path | None = None, scan_selection: str | None = None,
    disable_alt_hyps: bool = False, precursor_physics: str | None = None,
    a1_context: str | None = None, fresh_observations: bool = False,
) -> list[str]:
    from casmi.cache import CACHE
    from scripts.kaggle.run_v33_gate2_replay import _resolve_templates_store, _v33_cli_args

    check_context(a1_context)
    inputs = _inputs(root, scan_selection, disable_alt_hyps, precursor_physics)
    output = output or root
    cli = _v33_cli_args(
        DATASET,
        _resolve_templates_store(DATASET, None),
        Path.cwd(),
        inputs / "test.parquet",
        output / "forbidden.csv",
        output / "report.json",
        scan_selection=scan_selection,
        disable_alt_hyps=disable_alt_hyps,
        precursor_physics=precursor_physics,
    )
    cli[cli.index("--joint-ckpt") + 1] = str(inputs / "seed.pt")
    cli[cli.index("--spec2fp-ckpt") + 1] = str(spec)
    return [
        *cli,
        "--reference-exclusions",
        str(inputs / "references.json"),
        "--catalogue-exclusions",
        str(inputs / "catalogue.json"),
        "--export-slates",
        str(output / "export"),
        "--training-export-cache",
        str(CACHE.parent.resolve()),
        *(["--a1-context", a1_context] if a1_context else []),
        *(["--fresh-observations"] if fresh_observations else []),
    ]


def _check_requested_context(receipt: dict, a1_context: str | None, fresh_observations: bool) -> None:
    require(
        receipt.get("a1_context") == a1_context and ("observations" in receipt) == fresh_observations,
        "exported context differs from requested training inputs",
    )
    if fresh_observations:
        from casmi.v33.observations import verify_export

        verify_export(receipt)


def _plan(root: Path, split: dict, source: pl.DataFrame, spec: Path) -> dict:
    plan = json.loads((root / "plan.json").read_text())
    inputs = _inputs(root, **_policies(plan))
    if {"scan_selection", "base_plan_sha256", "disable_alt_hyps", "precursor_physics"} & plan.keys():
        from scripts.v33.augment_acquisitions_plan import excluded

        require(
            plan == _variant(**_policies(plan)) and not root.resolve().is_relative_to(ROOT.resolve()),
            "coverage or precursor plan differs from the signed baseline",
        )
        excluded(source)
    panel, raw = _observed(source)
    require(
        plan["split_sha256"] == ARM_A_SHA256
        and plan.get("scan_selection") in (None, "coverage-v1")
        and plan["allow_promotion"] is False
        and plan["forward_sha256"] == split["inputs_sha256"][str(FORWARD)]
        and plan["spec2fp_sha256"] == split["inputs_sha256"][str(spec)]
        and plan["n_queries"] == len(panel)
        and plan["provenance"] == _provenance(inputs)
        and raw.equals(pl.read_parquet(inputs / "test.parquet")),
        "training inputs or checkpoint differ from the fold-1 plan",
    )
    return plan


def _binding() -> dict:
    from casmi.molstore import Heavy3CutMolStore, mol_cache
    from casmi.v33.serve_pipeline import training_cache_binding

    return training_cache_binding(Heavy3CutMolStore(mol_cache(), persistent=True))


def verify(root: Path) -> dict:
    """Verify deployed loaders and actual scan coverage without evaluating any model."""
    from casmi.retrieval.spec2fp_window import load_spec2fp_v4_checkpoint
    from casmi.v32.input import bag_to_serve_scans
    from casmi.v33.serve_pipeline import ServeSpectraPacker, build_joint_v33_from_forward_ckpt
    from scripts.kaggle import run_v33_serve as runner

    split = _split()
    source, spec = _source(split)
    plan = _plan(root, split, source, spec)
    args = runner.build_parser().parse_args(_cli(root, spec, **_policies(plan)))
    runner._require_masked_assets(args)
    hashes = runner.catalogue_input_hashes(
        args.test_parquet,
        args.reference_exclusions,
        args.isomers_index_dir,
        args.curated_prior,
        args.curated_missing,
        args.reflib_v2,
    )
    masks, _ = runner._read_catalogue_exclusions(args.catalogue_exclusions, hashes)
    # Strictly load, never execute, both OOF components through serving's own loaders.
    load_spec2fp_v4_checkpoint(args.spec2fp_ckpt, device=torch.device("cpu"))
    model, adducts, meta = runner.load_joint_v33_checkpoint(args.joint_ckpt, device="cpu")
    expected, vocab, _ = build_joint_v33_from_forward_ckpt(FORWARD, device="cpu")
    require(meta["used_ema"] and meta["step"] == 0 and adducts == vocab, "invalid Pass-1 seed")
    seeded = model.forward_model.state_dict()
    for key, value in expected.forward_model.state_dict().items():
        require(torch.equal(seeded[key], value), "different Forward seed")
    del expected, model, seeded
    bags = runner.load_test_bags(args.test_parquet)
    roster = [b.molecule_id for b in bags]
    original = np.load(args.reflib_v2 / "spec_orig_row.npy", mmap_mode="r")
    refs = runner._read_exclusions(
        args.reference_exclusions,
        roster,
        len(original),
        expected_sha256=hashes["reference_exclusions"],
        require_global=True,
    )
    hidden = refs[roster[0]]
    require(all(refs[k] is hidden for k in roster), "query-dependent training masks")
    own = source.filter(pl.col("id").is_in(roster))["scan_ids"].explode(empty_as_null=False)
    require(np.isin(np.flatnonzero(np.isin(original, own.to_numpy())), hidden).all(), "visible own scan")
    packer = ServeSpectraPacker(adducts, scan_selection=args.scan_selection)
    counts = dict(n_scans=0, n_multi_scan=0, n_multi_pmz=0)
    for group in batched(bags, args.chunk_size):
        spectra, sids, _, _ = packer.pack_chunk(
            [bag_to_serve_scans(q) for q in group], max_scans_per_bag=meta["max_scans_per_bag"]
        )
        for idx in sids:
            require(len(idx), "owner without a usable packed scan")
            counts["n_scans"] += len(idx)
            counts["n_multi_scan"] += int(len(idx) > 1)
            counts["n_multi_pmz"] += int(np.ptp(spectra.precursor_mz[idx]) > 0.05)
    return dict(
        **counts,
        **({"scan_selection": args.scan_selection} if args.scan_selection is not None else {}),
        **({"disable_alt_hyps": True} if args.disable_alt_hyps else {}),
        **({"precursor_physics": args.precursor_physics} if args.precursor_physics else {}),
        n_questions=len(roster),
        n_reference_rows=len(hidden),
        allow_promotion=False,
        withheld={k: len(v) for k, v in masks.items()},
        plan_sha256=_sha(root / "plan.json"),
        training_cache=_binding(),
        n_scanless=len(source) - plan["n_queries"],
    )


def export(root: Path, *, a1_context: str | None = None, fresh_observations: bool = False) -> dict:
    split = _split()
    source, spec = _source(split)
    plan = _plan(root, split, source, spec)
    if fresh_observations:
        require(
            root.resolve() == ROOT.resolve() or "base_plan_sha256" in plan,
            "fresh observations require a quarantined pack path",
        )
    del source
    return export_bound(root, spec, plan, a1_context=a1_context, fresh_observations=fresh_observations)


def export_bound(
    root: Path, spec: Path, plan: dict, *, a1_context: str | None, fresh_observations: bool
) -> dict:
    """Run one already-verified training plan through the same checkout and publication gate."""
    from scripts.kaggle.run_v33_gate2_replay import _run_replay_runner

    tree = Path(__file__).resolve().parents[2]
    # Incomplete attempts cannot publish shards. Any committed molecule rows
    # remain usable by the next attempt via the shared append-only cache.
    require(not (root / "export").exists(), "training export already exists")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp)
        work = staging / "runner"
        try:
            _run_replay_runner(
                sys.executable,
                tree / "src",
                tree / "scripts/kaggle/run_v33_serve.py",
                _cli(
                    root, spec, output=staging, **_policies(plan),
                    a1_context=a1_context, fresh_observations=fresh_observations,
                ),
                work,
            )
        finally:
            if (work / "runner.log").exists():
                (work / "runner.log").rename(root / f"{staging.name}.log")
        require((staging / "export/receipt.json").is_file(), "missing training export receipt")
        issued = json.loads((staging / "export/receipt.json").read_text())
        _check_requested_context(issued, a1_context, fresh_observations)
        report = json.loads((staging / "report.json").read_text())
        _check_training_output(issued, report, plan, spec, root)
        (staging / "report.json").replace(root / "report.json")
        (staging / "export").rename(root / "export")
    return report


def _receipt(root: Path, plan: dict, spec: Path) -> tuple[dict, dict]:
    from scripts.kaggle.score_v33_slates import verify_export

    seed = _inputs(root, **_policies(plan)) / "seed.pt"
    receipt = verify_export(root / "export", seed, training_cache=_binding())
    report = json.loads((root / "report.json").read_text())
    _check_training_output(receipt, report, plan, spec, root)
    return receipt, report


def _check_training_output(receipt: dict, report: dict, plan: dict, spec: Path, root: Path) -> None:
    """Check settings and roster before publication and again when reading a completed export."""
    from scripts.kaggle.run_v33_serve import build_parser

    prov = receipt["provenance"]
    expected = vars(build_parser().parse_args(_cli(root, spec, **_policies(plan))))
    expected = {k: str(v) if isinstance(v, Path) else v for k, v in expected.items()}
    policy = prov["policy"]
    require(
        {k: v for k, v in prov.items() if k != "policy"} == plan["provenance"]
        and policy.get("scan_selection") == plan.get("scan_selection")
        and all(k in expected and expected[k] == v for k, v in policy.items())
        and policy["spec2fp_ckpt"] == str(spec)
        and policy["strict_no_failsafe"]
        and policy["pin_ppm_cal"]
        and policy["max_queries"] is None
        and policy["max_candidates"] == 608
        and policy["isorefine_max_candidates"] == 32,
        "training export uses a different policy",
    )
    ck = report["checkpoint_meta"]
    check_precursor_policy(
        plan.get("disable_alt_hyps", False), policy, report, precursor_physics=plan.get("precursor_physics")
    )
    require(receipt.get("precursor_physics") == plan.get("precursor_physics"), "different exported precursor physics")
    require(
        receipt.get("version") == 1
        and receipt.get("assembly_only") is True
        and list(receipt.get("digests", {})) == receipt["roster"]
        and report["assembly_only"] is True
        and report.get("scan_selection") == plan.get("scan_selection")
        and report["output_csv"] is None
        and report["n_queries"] == plan["n_queries"] == len(receipt["roster"])
        and ck.get("a1_context") == receipt.get("a1_context")
        and ck["used_ema"]
        and ck["step"] == 0
        and ck["max_scans_per_bag"] == 4
        and not any(report[k] for k in ("errors", "n_fallbacks", "n_fp32_fallbacks", "n_deadline_skips")),
        "incomplete or degraded training export",
    )


def _confirm_overlap(split: dict, train_keys) -> int:
    """A one-way post-hoc identity audit. Never return held keys or alter the training population."""
    _check_hash(OWNERS, split["inputs_sha256"][str(OWNERS)])
    ids = [int(i) for i, role in split["roles"].items() if role.startswith("confirm:")]
    rows = (
        pl.scan_parquet(OWNERS)
        .filter((pl.col("fold_id") == 0) & pl.col("mol_id").is_in(ids))
        .select("mol_id", "key", "train_ik14s")
        .collect()
    )
    require(0 < len(rows) == len(ids) == rows["mol_id"].n_unique(), "incomplete identity audit")
    held = set(rows["key"]) | set(rows["train_ik14s"].explode(empty_as_null=False))
    # Consume every training key even if a collision was already found.
    return len({k for k in train_keys if k in held})


def _label(bag, meta, row, blocked: set[str]):
    """The trainer expects a single positive. Keep all drawings in their original order."""
    require(
        row["fold_id"] == 1
        and str(row["id"]) == bag.owner_id == meta["query_id"]
        and bag.fold_id == -1
        and bag.target == -1
        and not np.any(meta["is_true"])
        and bag.cand_ik14
        and len(bag.scan_ids)
        and bag.scan_instrument_ids is not None,
        "expected an unlabelled serving bag for a training owner",
    )
    issued = meta["issued_keys"]
    require(len(issued) == len(bag.cand_mc_rows) and all(issued), "invalid issued slots")
    for raw, key, mk, generated in zip(
        bag.cand_ik14, meta["metric_keys"], issued, meta["is_c3"], strict=True
    ):
        if not generated and (raw in blocked or key in blocked or mk in blocked):
            raise ValueError("masked C3 alias returned through the catalogue")
    truth = row["truth_key"]
    target = issued.index(truth) if truth in issued else -1
    owner = str(row["owner_id"])
    labelled = replace(bag, target=target, owner_id=owner, fold_id=1)
    labels = dict(
        meta,
        query_id=owner,
        cand_ik14=list(bag.cand_ik14),
        owner_id=owner,
        fold_id=1,
        truth_key=truth,
        truth_ik14=row["truth_ik14"],
        truth_aliases=row["truth_aliases"],
        family_id=row["family_id"],
        regime=row["regime"],
        is_true=np.arange(len(issued)) == target,
    )
    return labelled, labels


def _ledger(path: Path):
    keys = pl.scan_parquet(path).select("uid", "metric_key", "smiles", "mk")
    for batch in keys.collect_batches(chunk_size=32768):
        yield from batch.iter_rows()


def _pack(
    root: Path,
    split: dict,
    source: pl.DataFrame,
    receipt: dict,
    destination: Path,
    *,
    scan_libraries: dict[str, list[str]] | None = None,
    quarantine: Quarantine | None = None,
) -> dict:
    from casmi.e2s.kpack import PackedSpectra
    from casmi.molstore import mol_cache
    from scripts.kaggle.score_v33_slates import _check_shard, _verified_empty_support
    from scripts.v33.eval_joint_v33_panel import list_bag_shards, load_bags_and_meta, validate_panel_bags

    panel, _ = _observed(source)
    require(panel["id"].to_list() == receipt["roster"], "unexpected or missing training owner")
    export_dir = root / "export"
    shared = receipt.get("training_cache")
    cache = mol_cache() if shared else mol_cache(export_dir / "molstore")
    spectra = PackedSpectra.load(export_dir / "spectra")
    empty = set(_verified_empty_support(receipt, spectra))
    ordered = [uid for uid in receipt["roster"] if uid not in empty]
    masks = _mask_panel(panel)
    c3 = masks.filter(pl.col("masked_c3"))
    blocked = {k.decode() for k in alias_keys(c3)}
    rows = {
        r["id"]: r
        for r in source.select(
            "id",
            "owner_id",
            "fold_id",
            "truth_key",
            "truth_ik14",
            "family_id",
            "regime",
            pl.col("scan_precursor_mz").alias("source_pmz"),
            pl.concat_list("truth_aliases", "train_ik14s").list.unique().list.sort().alias("truth_aliases"),
        ).iter_rows(named=True)
    }
    for uid, row in rows.items():
        row.update(scan_ids=receipt.get("empty_scan_ids", {}).get(uid, []), n_candidates=0, n_hits=0)
    writer = SupportWriter(destination, shared, quarantine)
    manifest = {"version": 1}
    policy = receipt["provenance"].get("policy", {})
    selection = policy.get("scan_selection")
    disabled = policy.get("disable_alt_hyps", False)
    physics = policy.get("precursor_physics")
    check_physics(physics, disabled=disabled)
    if disabled or physics:
        plan = _variant(selection, disabled, physics)
        require(
            shared and scan_libraries is not None and json.loads((root / "plan.json").read_bytes()) == plan,
            "precursor training requires the signed plan and shared cache",
        )
        manifest["base_plan_sha256"] = plan["base_plan_sha256"]
        if physics:
            manifest["precursor_physics"] = physics
        if disabled:
            manifest["disable_alt_hyps"] = True
    if "observations" in receipt:
        from casmi.v33.observations import verify_export

        manifest["observations"] = verify_export(receipt)
    if selection is not None:
        from scripts.v33.coverage_training import source_ordinals

        plan = _variant(selection, disabled, physics)
        require(
            shared
            and scan_libraries is not None
            and selection == plan["scan_selection"]
            and json.loads((root / "plan.json").read_bytes()) == plan,
            "coverage requires the signed plan, source libraries and shared cache",
        )
        manifest.update(
            scan_selection=selection,
            base_plan_sha256=plan["base_plan_sha256"],
            ordinals_sha256=plan["ordinals_sha256"],
        )
        positions = source_ordinals(panel, _inputs(root, selection) / "test.parquet", spectra)
        require(set(positions) == set(rows) == set(scan_libraries), "incomplete coverage scan roster")
        for uid, pos in positions.items():
            require(len(scan_libraries[uid]) == len(rows[uid]["source_pmz"]), "source metadata size mismatch")
            rows[uid].update(source_ordinals=pos, scan_libraries=[scan_libraries[uid][i] for i in pos])
    if shared:
        manifest.update(
            training_cache=shared,
            forward_sha256=split["inputs_sha256"][str(FORWARD)],
            spectra_sha256={
                name.removeprefix("spectra/"): sha
                for name, sha in receipt["files"].items()
                if name.startswith("spectra/")
            },
        )
    if "a1_context" in receipt:
        require(shared and receipt["a1_context"] == A1_CONTEXT, "unsupported training A1 context")
        manifest["a1_context"] = A1_CONTEXT
    ledger = _ledger(export_dir / "issued_keys.parquet")

    def stream():
        yield from (k.decode() for k in alias_keys(masks))
        seen = []
        for path in list_bag_shards([export_dir]):
            bags, meta = load_bags_and_meta([path])
            _check_shard(bags, meta, cache, spectra, receipt)
            if not bags:
                continue
            for j, (b, m) in enumerate(zip(bags, meta, strict=True)):
                uid = b.owner_id
                seen.append(uid)
                r = rows[uid]
                bags[j], meta[j] = _label(b, m, r, blocked)
                if scan_libraries is not None:
                    if selection is not None:
                        libs = r["scan_libraries"]
                        pmz = [r["source_pmz"][i] for i in r["source_ordinals"]]
                    else:
                        libs, pmz = scan_libraries[uid][:4], r["source_pmz"][:4]
                    require(
                        len(libs) == len(b.scan_ids)
                        and np.array_equal(spectra.precursor_mz[b.scan_ids], pmz),
                        "changed scan order or selection in acquisition export",
                    )
                    meta[j]["scan_libraries"] = libs
                r.update(
                    scan_ids=b.scan_ids.tolist(),
                    n_candidates=len(b.cand_mc_rows),
                    n_hits=m["issued_keys"].count(r["truth_key"]),
                )
                for source_key, smi, mk in zip(m["metric_keys"], m["smiles"], m["issued_keys"], strict=True):
                    require(next(ledger, None) == (uid, source_key, smi, mk), "issued drawings misaligned")
                    yield source_key
                    yield mk
                yield from b.cand_ik14
            # A multi-precursor union can exceed the nominal 608 + 32.
            validate_panel_bags(bags, meta)
            writer.write(path.name, bags, meta)
        require(next(ledger, None) is None and seen == ordered, "incomplete or repeated training slates")

    n_overlap = _confirm_overlap(split, stream())
    scans = [s for row in rows.values() for s in row["scan_ids"]]
    require(
        scans == list(range(len(spectra.kept)))
        and spectra.kept.all()
        and all(1 <= len(rows[uid]["scan_ids"]) <= 4 for uid in receipt["roster"]),
        "missing or reused packed scans",
    )
    for row in rows.values():
        row["packed_pmz"] = spectra.precursor_mz[row["scan_ids"]].tolist()
    reach = pl.DataFrame(list(rows.values()), infer_schema_length=None)
    if disabled:
        reach = reach.with_columns(disable_alt_hyps=pl.lit(True))
    if physics:
        reach = reach.with_columns(precursor_physics=pl.lit(physics))
    if selection is not None:
        from scripts.v33.coverage_training import check_ledger

        check_ledger(manifest, reach)
    reach, fit_counts = writer.finish(reach, manifest)
    ledger_path = destination / "reach.parquet"
    reach.write_parquet(ledger_path)
    if quarantine is not None:
        manifest["ledger_sha256"] = _sha(ledger_path)
    _write(destination / "reach_manifest.json", manifest)
    return {
        "version": 1,
        "split_sha256": ARM_A_SHA256,
        "allow_promotion": False,
        "scope": "Training diagnostics only. No reuse of Arm A confirmation.",
        "n_confirmation_alias_overlaps": n_overlap,
        "receipt_sha256": _sha(export_dir / "receipt.json"),
        **({"scan_selection": selection} if selection is not None else {}),
        **({"a1_context": manifest["a1_context"]} if "a1_context" in manifest else {}),
        **({"observations": manifest["observations"]} if "observations" in manifest else {}),
        **({"disable_alt_hyps": True} if disabled else {}),
        **({"precursor_physics": physics} if physics else {}),
        "n_owners": len(rows),
        "n_scanless": len(rows) - len(panel),
        "n_empty_support": len(empty),
        **fit_counts,
        "n_hit": int((reach["n_hits"] > 0).sum()),
        "n_multiple_hits": int((reach["n_hits"] > 1).sum()),
        "n_miss": len(ordered) - int((reach["n_hits"] > 0).sum()),
        "n_candidates": int(reach["n_candidates"].sum()),
        "max_slate_size": int(reach["n_candidates"].max()),
        "n_multi_scan": int((reach["scan_ids"].list.len() > 1).sum()),
        "n_multi_pmz": int(((reach["packed_pmz"].list.max() - reach["packed_pmz"].list.min()) > 0.05).sum()),
    }


def pack(root: Path) -> dict:
    if root.resolve() == ROOT.resolve():
        # The original CLI must publish the same guarded fit as --arm vanilla.
        from scripts.v33.augment_acquisitions import pack as pack_acquisitions

        return pack_acquisitions("vanilla")
    split = _split()
    source, spec = _source(split)
    plan = _plan(root, split, source, spec)
    arm = plan.get("scan_selection") or plan.get("precursor_physics") or ("declared-only" if plan.get("disable_alt_hyps") else None)
    return publish_pack(arm, root, split, source, spec, plan)


def publish_pack(arm: str | None, root: Path, split: dict, source: pl.DataFrame, spec: Path, plan: dict) -> dict:
    """Publish one training pack after full validation, including the owners excluded from fit."""
    from scripts.v33.augment_acquisitions import _scan_libraries
    from scripts.v33.augment_acquisitions_plan import GUARD, excluded

    require(
        plan.get("scan_selection") == (arm if arm == "coverage-v1" else None),
        "unexpected training scan selection",
    )
    out = root / "packed"
    require(not out.exists(), "existing training output")
    receipt, report = _receipt(root, plan, spec)
    shared = receipt.get("training_cache") is not None
    quarantine = Quarantine(frozenset(excluded(source)), GUARD) if shared or arm is not None else None
    libs = _scan_libraries(source, split) if shared else None
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        dest = Path(tmp) / "packed"
        dest.mkdir()
        counts = _pack(root, split, source, receipt, dest, scan_libraries=libs, quarantine=quarantine)
        require(
            counts["n_candidates"] == report["n_cands_total"]
            and counts["max_slate_size"] == report["max_slate_size"]
            and counts["n_empty_support"] == report["n_empty_support"],
            "inconsistent training census",
        )
        if arm is not None:
            counts["arm"] = arm
        _write(dest / "summary.json", counts)
        dest.rename(out)
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["census", "prepare", "verify", "export", "pack"])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument(
        "--scan-selection", choices=("coverage-v1",), help="Record at prepare. Later stages use plan.json."
    )
    p.add_argument("--precursor-physics", choices=("observed-ion-v1",))
    p.add_argument("--disable-alt-hyps", action="store_true", help="Prepare a declared-only raw training arm")
    p.add_argument("--a1-context", choices=[A1_CONTEXT])
    p.add_argument("--fresh-observations", action="store_true")
    args = p.parse_args()
    if (args.scan_selection is not None or args.disable_alt_hyps or args.precursor_physics) and args.stage != "prepare":
        p.error("Set scan and precursor selection only at prepare. Later stages must follow plan.json.")
    if (args.a1_context or args.fresh_observations) and args.stage != "export":
        p.error("Set context and fresh observation policies at export.")
    if args.stage == "census":
        split = _split()
        result = _census(_source(split)[0], split)
    elif args.stage == "prepare":
        result = prepare(args.root, scan_selection=args.scan_selection, disable_alt_hyps=args.disable_alt_hyps,
                         precursor_physics=args.precursor_physics)
    elif args.stage == "export":
        result = export(args.root, a1_context=args.a1_context, fresh_observations=args.fresh_observations)
    else:
        result = {"verify": verify, "pack": pack}[args.stage](args.root)
    print(json.dumps(dict(result, usage=process()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
