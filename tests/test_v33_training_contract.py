"""Acquisition export-to-trainer bindings. Only tiny synthetic fixtures, no model evaluation."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from test_joint_forward_pairformer_v33 import toy_world as toy_world
from test_v33_exchange import _meta
from test_v33_training_slates import served as served

from casmi.v33.exchange import ExchangePool
from scripts.v33 import augment_acquisitions as acq
from scripts.v33 import augment_acquisitions_plan as plan
from scripts.v33 import train_joint_v33 as trainer
from scripts.v33 import training_slates as train
from scripts.v33.reach_audit import ReachAudit


def test_export_validation_uses_a_distinct_measurement_namespace(tmp_path, toy_world):
    sp = toy_world["packed"]
    args = SimpleNamespace(spectra_store=tmp_path / "train", val_spectra_store=None, reach_manifest="reach")
    path = tmp_path / "bags.pt"
    bag = toy_world["bags"][0]
    torch.save({"bags": [bag]}, path)
    assert trainer._validation_inputs(args, [], sp, None)[1] is sp
    for location in (None, args.spectra_store):
        args.val_spectra_store = location
        with pytest.raises(ValueError, match="separate --val-spectra-store"):
            trainer._validation_inputs(args, [path], sp, None)
    args.val_spectra_store = tmp_path / "other"
    other = replace(sp, precursor_mz=sp.precursor_mz + 150)
    other.save(args.val_spectra_store)
    bags, measured = trainer._validation_inputs(args, [path], sp, None)
    assert bags[0].owner_id == bag.owner_id
    np.testing.assert_array_equal(measured.precursor_mz, other.precursor_mz)
    with pytest.raises(ValueError, match="Arm A"):
        trainer._validation_inputs(args, [path], sp, "locked")
    with pytest.raises(ValueError, match="requires --val-bags"):
        trainer._validation_inputs(args, [], sp, None)
    torch.save({"bags": [bag], "training_cache": {}}, path)
    with pytest.raises(ValueError, match="Training-only"):
        trainer._validation_inputs(args, [path], sp, None)
    torch.save({"bags": [replace(bag, scan_ids=np.array([-1]))]}, path)
    with pytest.raises(ValueError, match="Validation scans"):
        trainer._validation_inputs(args, [path], sp, None)
    torch.save({"bags": [bag]}, path)
    args.reach_manifest = args.val_spectra_store = None
    assert trainer._validation_inputs(args, [path], sp, "locked")[1] is sp


def test_exchange_keeps_real_library_identity_after_anonymous_serving(toy_world):
    x, y = toy_world["bags"][:2]
    pool = ExchangePool(toy_world["packed"])
    for b, source in ((x, "A"), (y, "B")):
        pool.add(b, dict(_meta(b), scan_libraries=[source] * len(b.scan_ids)))
    with pytest.raises(ValueError, match="No acquisition-matched"):
        pool.roster(42)
    with pytest.raises(ValueError, match="aligned scan libraries"):
        pool.add(x, dict(_meta(x), scan_libraries=[]))
    pool.add(y, dict(_meta(y), scan_libraries=["A"] * len(y.scan_ids)))
    assert len(pool.roster(42)) == 1


def test_source_ordinals_include_high_resolution_external_only(tmp_path, monkeypatch):
    monkeypatch.setattr(acq, "EPOCH", tmp_path)
    epoch = tmp_path / "scan_meta.parquet"
    pl.DataFrame({"scan_id": [11], "mol_id": [1], "lib": ["src"]}).write_parquet(epoch)
    ext = tmp_path / "ext.parquet"
    monkeypatch.setattr(acq, "EXTERNAL", ext)
    pl.DataFrame(
        {"metric_key": ["q", "q"], "source": ["wrong", "extra"], "high_res": [False, True]}
    ).write_parquet(ext)
    split = {"inputs_sha256": {str(p): train._sha(p) for p in (ext, epoch)}}
    panel = pl.DataFrame({"id": ["a"], "owner_id": [1], "truth_key": ["q"], "scan_ids": [[-1, 11]]})
    assert acq._scan_libraries(panel, split) == {"a": ["extra", "src"]}
    with pytest.raises(ValueError, match="misassigned"):
        acq._scan_libraries(panel.with_columns(pl.lit(3).alias("owner_id")), split)


def test_quarantine_to_full_trainer_audit_and_initializer(tmp_path, served, monkeypatch):
    panel, split, receipt, *_ = served
    dest = tmp_path / "fit"
    dest.mkdir()
    libs = {uid: ["base"] * len(sids) for uid, sids in panel.select("id", "scan_ids").iter_rows()}
    guard = train.Quarantine(frozenset({"101"}), plan.GUARD)
    train._pack(tmp_path, split, panel, receipt, dest, scan_libraries=libs, quarantine=guard)
    manifest = dest / "reach_manifest.json"
    table = json.loads(manifest.read_bytes())
    unguarded = dict(table)
    unguarded.pop("guard_sha256")
    with pytest.raises(ValueError, match="missing training quarantine"):
        acq.verify_fit(manifest, unguarded)
    forward = tmp_path / "forward.pt"
    torch.save(
        dict(
            oof_exclusion=dict(
                split_mode="skeleton_disjoint_v1",
                n_skeleton_folds=4,
                excluded_folds=[0, 1],
                ik14_overlap=0,
                skel_overlap=0,
            )
        ),
        forward,
    )
    table["forward_sha256"] = train._sha(forward)
    owners = tmp_path / "source.parquet"
    panel.select(pl.col("owner_id").alias("mol_id"), "key", "fold_id").write_parquet(owners)
    monkeypatch.setattr(train, "OWNERS", owners)
    split["inputs_sha256"].update({str(owners): train._sha(owners), str(train.FORWARD): train._sha(forward)})
    monkeypatch.setattr(train, "_split", lambda: split)
    monkeypatch.setattr(plan, "excluded", lambda _: {"101"})
    paths = trainer.list_bag_shards([dest / "train"])
    spectra = trainer.load_packed_spectra(tmp_path / "export/spectra")
    table["spectra_sha256"] = {p.name: train._sha(p) for p in (tmp_path / "export/spectra").glob("*.npy")}
    binding = {"generation": "fixture"}
    table["training_cache"] = binding
    for path in paths:
        payload = torch.load(path, weights_only=False)
        payload["training_cache"] = binding
        torch.save(payload, path)
        table["shards"][path.name] = train._sha(path)
    manifest.write_text(json.dumps(table))
    monkeypatch.setattr("casmi.v33.serve_pipeline.training_cache_binding", lambda ms: binding)
    audit = ReachAudit(
        manifest,
        paths,
        4,
        mol_store=SimpleNamespace(status=[0] * 30),
        spectra_root=tmp_path / "export/spectra",
        forward_ckpt=forward,
    )
    with pytest.raises(ValueError, match="initializer"):
        audit.verify_training_fit("unverified", warm_start=True)
    audit.verify_training_fit(audit.digest, warm_start=True)
    exchange = ExchangePool(spectra)
    bags = [
        bag
        for path in paths
        for bag in trainer.load_joint_bags(
            path, reach_audit=audit, audit_training_input=True, exchange_pool=exchange
        )
    ]
    assert [b.target for b in bags] == [2, -1]
    assert exchange.n_bags == 2 and exchange.n_positives == 1
    assert audit.finish()["n_misses"] == 1
    iso = tmp_path / "isomers"
    iso.mkdir()
    raw = bags[0].cand_ik14[bags[0].target]
    keys = sorted({raw, *audit.truths.values()})
    np.save(iso / "ik14.npy", np.asarray(keys, dtype="S14"))
    np.save(iso / "skel.npy", np.arange(1, len(keys) + 1, dtype=np.uint64))
    report = trainer.verify_joint_split_and_forward_ckpt_disjointness(
        bags,
        [],
        forward,
        isomers_dir=iso,
        reach_truths=audit.truths,
    )
    assert report["n_train_truth_ik14"] == len(keys)
    assert report["forward_excluded_folds"] == [0, 1]
    bad_val = replace(
        bags[0],
        owner_id="other",
        fold_id=0,
        cand_ik14=tuple(audit.truths["102"] for _ in bags[0].cand_ik14),
    )
    with pytest.raises(RuntimeError, match="truth ik14"):
        trainer.verify_joint_split_and_forward_ckpt_disjointness(
            bags,
            [bad_val],
            forward,
            isomers_dir=iso,
            reach_truths=audit.truths,
        )
    args = trainer.build_arg_parser().parse_args(
        [
            "--forward-ckpt",
            str(forward),
            "--train-bags",
            str(dest / "train"),
            "--out-dir",
            str(dest),
            "--spectra-store",
            str(tmp_path / "export/spectra"),
            "--persistent-heavy-overlay",
            "--reach-manifest",
            str(manifest),
            "--w-outside",
            "0.3",
            "--detach-outside",
            "--w-exchange",
            "0.2",
        ]
    )
    cfg = trainer.build_configs_from_args(args)[1]
    assert cfg.detach_outside and cfg.w_outside == 0.3 and args.w_exchange == 0.2
    with pytest.raises(ValueError, match="quarantined roster"):
        acq.verify_fit(manifest, dict(table, truth_keys={"100": table["truth_keys"]["100"]}))
    with pytest.raises(ValueError, match="ledger violates"):
        monkeypatch.setattr(plan, "excluded", lambda _: {"100"})
        acq.verify_fit(manifest, table)
