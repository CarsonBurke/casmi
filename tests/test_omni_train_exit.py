"""A `train` stage exits nonzero only when a kill line stopped its run, so mlq's `--after-success` dependents don't
start on a run that never finished."""

from types import SimpleNamespace

import pytest

from casmi.omni import train as T


def _main_with(monkeypatch, status: str) -> None:
    args = SimpleNamespace(defer_read_warmup=False, time_first_step=False, startup_cache=None)
    monkeypatch.setattr(T, "parse", lambda: ("train", object(), args))
    monkeypatch.setattr(T, "use_expandable_segments", lambda: None)
    monkeypatch.setattr(T, "use_blocking_sync", lambda: None)  # a CUDA call: no device in a CPU job (cpujob)
    monkeypatch.setattr(T, "train", lambda cfg, **kw: {"status": status})
    T.main()


def test_killed_run_exits_with_exit_killed(monkeypatch):
    with pytest.raises(SystemExit) as e:
        _main_with(monkeypatch, "killed")
    assert e.value.code == T.EXIT_KILLED != 0


@pytest.mark.parametrize("status", ["done", "culled", "paused"])
def test_finished_culled_or_paused_run_exits_zero(monkeypatch, status):
    _main_with(monkeypatch, status)


def test_sealed_fit_checks_current_role_files(tmp_path):
    from casmi import receipt

    manifest = tmp_path / "manifest.json"
    members = tmp_path / "members.parquet"
    cands = tmp_path / "cands.parquet"
    mined = tmp_path / "lists.parquet"
    s2 = tmp_path / "s2.parquet"
    (tmp_path / "spectra").mkdir()
    roles = {"members": members, "cands": cands, "mined": mined, "s2": s2,
             "spectra_offsets": tmp_path / "spectra/off.npy"}
    for name, path in roles.items():
        path.write_text(name)
    (tmp_path / "packed").mkdir()
    (tmp_path / "packed" / "packed.json").write_text('{"rows_id": "fixture"}')
    receipt.write(manifest, {"format": "omni-kinetic-fit-v1", "zero_exposure": True, "packed_rows": "fixture",
                             "spectra": {"off.npy": {"identity": T.startup.file_identity(roles["spectra_offsets"])}},
                             "packed_files": {"packed.json": T.startup.file_identity(tmp_path / "packed" / "packed.json")},
                             "training": {role: receipt.file_digest(path) for role, path in roles.items()}})
    cfg = T.OConfig(groups=str(tmp_path), sel=str(tmp_path), mined=str(mined), sealed_fit=str(manifest),
                    exclude="", prior="none", phase_b=0, alphas=(1.0,), steps=100, read_every=10)
    assert cfg.read_steps() == [100]
    assert T.fit_binding(cfg) == receipt.file_digest(manifest)
    members.write_text("different")
    with pytest.raises(ValueError, match="physical fit roles"):
        T.fit_binding(cfg)


def test_sealed_warm_parent_requires_complete_matching_ancestry(tmp_path):
    import torch

    from casmi import receipt
    from scripts.omni_np.fresh import POSITIVE_OVERLAP, validate_parent
    from scripts.omni_np.v4_likelihood import FORMAT, PLAN_FORMAT

    ema, proof_path = tmp_path / "ema_17000.pt", tmp_path / "likelihood-ancestry.json"
    plan_path = tmp_path / "manifest.json"
    positive = {"corpus": {"sha256": "corpus"}, "copy_closure": {"sha256": "copy"}}
    manifest = {"likelihood_parent": positive}
    audit = {"overlap": POSITIVE_OVERLAP, "final_owner_mirror_closure": {"blocked_corpus_scans": 2},
             "fixed_schedule": {"scans": 16_800_000, "public_scans": 5_000_000}}
    plan_binding = positive | {"members": {"sha256": "members"}, "overlap": audit["overlap"],
                               "final_owner_mirror_closure": audit["final_owner_mirror_closure"]}
    plan = {"format": PLAN_FORMAT, "steps": 17_000, "phase_boundary": 14_000, "fit_binding": plan_binding,
            "audit": {"fixed_schedule": audit["fixed_schedule"]}, "plan_info": {"nll": {"steps_per_epoch_a": 100}}}
    receipt.write(plan_path, plan)
    lineage = positive | {"format": FORMAT, "initializer": None, "steps": 17_000, "phase_boundary": 14_000,
                          "members": plan_binding["members"], "plan": receipt.file_digest(plan_path),
                          "tape": {"bytes": 2048, "sha256": "a" * 64}}
    train = {"lr": .001, "muon_lr": .002, "min_lr_frac": .1, "warmup_epochs": .1}
    config = {"neutral_domain": True, "initializer": None, "steps": 17_000, "train": train}
    checkpoint = {"weights": "ema", "step": 17_000, "fit_binding": lineage, "config": config}
    torch.save(checkpoint, ema)
    proof = positive | {"format": FORMAT, "stage_complete": True, "initializer": None,
                        "checkpoint": receipt.file_digest(ema), "step": 17_000, "schedule": 17_000,
                        "fit_binding": lineage, "audit": audit}
    receipt.write(proof_path, proof)
    result = validate_parent(ema, proof_path, plan_path, manifest)
    assert result["checkpoint"] == proof["checkpoint"]
    assert result["rates"]["lr"] > 0
    with pytest.raises(ValueError, match="requires"):
        validate_parent(ema, proof_path, None, manifest)
    for change in ({"initializer": "legacy"}, {"stage_complete": False}, {"copy_closure": {"sha256": "old"}}):
        receipt.write(proof_path, proof | change)
        with pytest.raises(ValueError, match="registered clean corpus fit"):
            validate_parent(ema, proof_path, plan_path, manifest)
    receipt.write(proof_path, proof | {"audit": audit | {"overlap": {"wrong_positive_key": 0}}})
    with pytest.raises(ValueError, match="audited exposure or training dose"):
        validate_parent(ema, proof_path, plan_path, manifest)
    foreign = lineage | {"corpus": {"sha256": "old"}}
    torch.save(checkpoint | {"fit_binding": foreign}, ema)
    receipt.write(proof_path, proof | {"fit_binding": foreign, "checkpoint": receipt.file_digest(ema)})
    with pytest.raises(ValueError, match="metadata differs"):
        validate_parent(ema, proof_path, plan_path, manifest)


def test_warm_joint_plan_audit_binds_actual_roles(tmp_path):
    from casmi import receipt
    from scripts.omni_np.fresh import validate_joint_plan
    from scripts.omni_np.v4_plan_audit import JOINT_OVERLAP

    proof = tmp_path / "plan.json"
    archive, fit, corpus = {"sha256": "archive"}, {"sha256": "fit"}, {"sha256": "corpus"}
    record = {"format": "omni-v4-joint-plan-v1", "archive": archive, "fit_binding": fit,
              "parent_corpus": corpus, "overlap": JOINT_OVERLAP, "steps": 9}
    receipt.write(proof, record)
    assert validate_joint_plan(proof, archive, fit, corpus, 9) == receipt.file_digest(proof)
    with pytest.raises(ValueError, match="realized role audit"):
        validate_joint_plan(None, archive, fit, corpus, 9)
    with pytest.raises(ValueError, match="zero-exposure role audit"):
        validate_joint_plan(proof, archive, fit, corpus, 10)
    receipt.write(proof, record | {"overlap": {"negative_keys": 0}})
    with pytest.raises(ValueError, match="zero-exposure role audit"):
        validate_joint_plan(proof, archive, fit, corpus, 9)


def test_sealed_warm_recipe_requires_parent_only_at_runtime():
    cfg = T.OConfig(sealed_fit="manifest.json", mined="lists.parquet", exclude="", prior="none",
                    phase_b=0, alphas=(1.0,), steps=100, warm_lr_mult=4., schedule="wsd",
                    warm_lr_warmup=5, decay_share=.1)
    inp = SimpleNamespace(plan=SimpleNamespace(nll=SimpleNamespace(ends=range(cfg.steps))))
    with pytest.raises(ValueError, match="verified initializer"):
        T.Run(cfg, inp, None)
    state = SimpleNamespace(cfg=cfg, schedule_steps=300, schedule=SimpleNamespace(decay=30))
    assert T.Run.warm_scale(state, 200) == 4.
    assert 1. < T.Run.warm_scale(state, 299) < 1.1


def test_native_topup_binds_legacy_counts_to_packed_row_order(tmp_path):
    from casmi import receipt
    from scripts.omni_np.edges import count_receipt

    packed = tmp_path / "packed"
    packed.mkdir()
    (packed / "packed.json").write_text('{"rows_id": "physical-order"}')
    previous = tmp_path / "edges_kinetics.json"
    ancestor = {"emission": "kinetics", "base_counted": 13, "missing": 5}
    receipt.write(previous, ancestor)
    edge = tmp_path / "edges_m2.npz"
    meta = {"base": str(previous.with_suffix(".npz")), "base_counted": 18, "missing": 4, "emission": "kinetics",
            "store": str(packed), "rows_id": "physical-order", "count": {"instances": 4}}
    note = edge.with_suffix(".json")
    receipt.write(note, meta)
    receipts, keys = count_receipt(edge, packed)
    assert receipts == [receipt.file_digest(note), receipt.file_digest(previous)]
    assert keys == 22
    receipt.write(note, meta | {"rows_id": "other-order"})
    with pytest.raises(ValueError, match="packed row layout"):
        count_receipt(edge, packed)
    receipt.write(note, meta)
    receipt.write(previous, ancestor | {"missing": 6})
    with pytest.raises(ValueError, match="inherited kinetic count receipt"):
        count_receipt(edge, packed)
