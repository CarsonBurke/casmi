"""Only synthetic records and tiny tensors. No competition or development assets."""

import json

import numpy as np
import pytest
import torch

from scripts.v34 import package_probe as probe
from scripts.v34 import preflight as pf


def put(path, data):
    path.write_text(json.dumps(data))
    return pf.digest(path)


def test_inference_inventory_is_closed_and_external_digest_is_mandatory(tmp_path, monkeypatch):
    code = tmp_path / "issue_physical.py"
    code.write_bytes(b"original")
    pins = pf.inventory(tmp_path)
    monkeypatch.setattr(pf, "lineage", lambda _: pins)
    manifest = {"schema": pf.SCHEMA, "diagnostic_only": True, "files": pins}
    expected = put(tmp_path / pf.MANIFEST, manifest)
    assert pf.verify_inventory(tmp_path, expected) == manifest
    code.write_bytes(b"stale")
    with pytest.raises(ValueError, match="changed=.*issue_physical"):
        pf.verify_inventory(tmp_path, expected)
    rebound = put(tmp_path / pf.MANIFEST, manifest | {"files": pf.inventory(tmp_path)})
    with pytest.raises(ValueError, match="digest mismatch"):
        pf.verify_inventory(tmp_path, expected)
    with pytest.raises(ValueError, match="unregistered"):
        pf.verify_inventory(tmp_path, rebound)
    code.unlink()
    (tmp_path / "predictions.npz").touch()
    with pytest.raises(ValueError, match="missing=.*issue_physical.*extra=.*predictions"):
        pf.verify_inventory(tmp_path, rebound)
    code.symlink_to(tmp_path / pf.MANIFEST)
    with pytest.raises(ValueError, match="symlink"):
        pf.verify_inventory(tmp_path, rebound)


def test_fold_config_is_bound_before_loading_weights():
    exc = dict(
        split_mode="skeleton_disjoint_v1",
        excluded_folds=[0, 1],
        n_skeleton_folds=4,
        kept_vs_excluded_ik14_overlap=0,
        kept_vs_excluded_skel_overlap=0,
    )
    cfg = dict(fixed_steps=17, oof_exclusion=exc)
    ckpt = dict(config=cfg, step=17)
    probe.forward_check(ckpt, cfg)
    with pytest.raises(ValueError, match="step"):
        probe.forward_check(ckpt | {"step": 0}, cfg)
    with pytest.raises(ValueError, match="config"):
        probe.forward_check(ckpt, cfg | {"adducts": ["X"]})
    for edits in (
        dict(excluded_folds=[2, 3]),
        dict(kept_vs_excluded_ik14_overlap=1),
        dict(n_skeleton_folds=5),
    ):
        other = cfg | {"oof_exclusion": exc | edits}
        with pytest.raises(ValueError, match="FoldA"):
            probe.forward_check(ckpt | {"config": other}, other)


def test_scales_and_signed_outputs_are_checked():
    off, _, query, blocks = probe.projected()
    moments = {k: (torch.zeros(n), torch.ones(n)) for k, n in probe.WIDTHS.items()}
    normalized = probe.normalized(blocks, moments)
    x, q, valid = probe.reader_inputs(off, query, list(normalized.values()))
    assert x.shape == (2, 48, 2, 126) and q.shape == (2, 48, 8)
    assert valid.sum(1).tolist() == [3, 1]
    with pytest.raises(ValueError, match="reordered"):
        probe.normalized(blocks, dict(reversed(moments.items())))
    moments["paths"][1][0] = 0.0
    with pytest.raises(ValueError, match="normalization"):
        probe.normalized(blocks, moments)
    good = np.array([1.0, -1.0])
    probe.check_margins({"test": good}, {"test": -good})
    for bad in (good, good * 0, good * np.nan):
        with pytest.raises(ValueError):
            probe.check_margins({"test": good}, {"test": bad})


def parity():
    def e2e(n):
        return dict(
            passed=True,
            n_queries=n,
            validation=dict(passed=True, roster_matches=True, n_rows=n, n_valid_25_unique=n),
            runner_report=dict(
                n_queries=n,
                n_fallbacks=0,
                n_fp32_fallbacks=0,
                n_deadline_skips=0,
                errors=[],
                assembly_only=False,
            ),
            proj_1000q_2xt4_conservative_min=101.0,
        )

    def groups():
        return dict(
            passed=True, by_group={key: dict(n=10, mean_top25_overlap=0.992) for key in pf.REPLAY_GROUPS}
        )

    raw = groups()
    raw["per_query"] = [
        {"uid": f"{g}-{i}", "group": g, "top25_overlap": 0.92 if i == 0 else 1.0}
        for g in pf.REPLAY_GROUPS
        for i in range(10)
    ]

    return dict(
        all_passed=True,
        trained_checkpoint=True,
        contracts=dict(verified_release=True),
        rule4_parity_30q=dict(
            passed=True,
            semantic_input_parity=dict(passed=True),
            raw_e2e_parity=raw,
            same_slate_scorer_parity=groups(),
        ),
        heavy_stress_10q=e2e(10),
        comp_test_e2e=e2e(400),
    )


@pytest.mark.parametrize("scope", ["same_slate_scorer_parity", "raw_e2e_parity"])
@pytest.mark.parametrize("group", pf.REPLAY_GROUPS)
def test_recomputed_group_limits_overrule_declared_pass(scope, group):
    report = parity()
    pf.check_parity(report)
    rows = report["rule4_parity_30q"][scope]["by_group"]
    for invalid in (0.9899, float("nan"), True):
        rows[group]["mean_top25_overlap"] = invalid
        with pytest.raises(ValueError, match=group):
            pf.check_parity(report)
    del rows[group]
    with pytest.raises(ValueError, match="three groups"):
        pf.check_parity(report)


def test_execution_proof_includes_stress_and_full_roster():
    report = parity()
    rows = report["rule4_parity_30q"]["raw_e2e_parity"]["per_query"]
    rows[0]["top25_overlap"] = 0.72
    with pytest.raises(ValueError, match="individual overlaps"):
        pf.check_parity(report)
    rows[1]["uid"] = rows[0]["uid"]
    with pytest.raises(ValueError, match="distinct"):
        pf.check_parity(report)
    for name in ("heavy_stress_10q", "comp_test_e2e"):
        report = parity()
        report[name]["runner_report"]["n_fallbacks"] = 1
        with pytest.raises(ValueError, match=name):
            pf.check_parity(report)
    report = parity()
    report["comp_test_e2e"]["proj_1000q_2xt4_conservative_min"] = 450
    with pytest.raises(ValueError, match="runtime"):
        pf.check_parity(report)


@pytest.fixture
def candidate(tmp_path):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    roles = {
        role: f"{role}.py"
        for role in (
            "raw_runner",
            "candidate_builder",
            "feature_projection",
            "ranker",
            "kernel",
            "environment",
        )
    }
    for name in roles.values():
        (runtime / name).write_text(name)
    files = {
        name: put(runtime / name.replace("/", "_"), {"asset": name})
        for name in (
            "assets/forward.pt",
            "assets/config.json",
            "casmi/v34/physical_grid.py",
            "scripts/v33/physical_grid.py",
        )
    }
    rid = "0" * 64
    manifest = dict(
        schema="casmi.v34.runtime.v1",
        diagnostic_only=False,
        reader_manifest_sha256=rid,
        files=pf.inventory(runtime),
        roles=roles,
        readers=["raw"],
    )
    identity = put(tmp_path / "runtime_manifest.json", manifest)
    roster = put(tmp_path / "roster.json", {"molecule_ids": ["owner"]})
    exclusion = put(
        tmp_path / "oof.json",
        dict(
            runtime_manifest_sha256=identity,
            roster_sha256=roster,
            n_checked=1,
            owner_overlap=0,
            ik14_overlap=0,
            skeleton_overlap=0,
        ),
    )
    output = tmp_path / "issued.csv"
    output.write_text("molecule_id,smiles\nowner," + ";".join("C" * n for n in range(1, 26)) + "\n")
    put(
        tmp_path / "eligible_ranks.json",
        dict(
            schema="casmi.v34.raw-ranks.v1",
            runtime_manifest_sha256=identity,
            allow_promotion=True,
            diagnostic_only=False,
            oof_verified=True,
            n_queries=1,
            n_valid_25_unique=1,
            n_eligible=1,
            n_fallbacks=0,
            issued_sha256=pf.digest(output),
            roster_sha256=roster,
            oof_sha256=exclusion,
        ),
    )
    put(
        tmp_path / "gate2_summary.json",
        parity() | dict(schema="casmi.v34.raw-gate2.v1", runtime_manifest_sha256=identity),
    )
    return tmp_path, {"reader_manifest_sha256": rid}, files


def test_raw_evidence_files_are_separate_and_bound(candidate):
    root, result, assets = candidate
    assert pf.deployment_gaps(*candidate) == []
    assert len(pf.deployment_gaps(None, result, assets)) == 3
    put(root / "eligible_ranks.json", dict(schema="casmi.v34.direct-decision.v1", allow_promotion=False))
    (root / "gate2_summary.json").unlink()
    (root / "runtime/raw_runner.py").write_text("different")
    errors = pf.deployment_gaps(*candidate)
    assert len(errors) == 3
    assert "Direct development" in errors[1]
    assert "inventory" in errors[0]
    assert "gate2_summary" in errors[2]


def test_oof_evidence_checked_after_digest(candidate):
    root, _, _ = candidate
    proof = pf.read(root / "eligible_ranks.json")
    changed = put(root / "oof.json", pf.read(root / "oof.json") | {"owner_overlap": 1})
    with pytest.raises(ValueError, match="overlap"):
        pf.check_ranks(root, proof | {"oof_sha256": changed})


def test_actual_ranks_checked_after_digest(candidate):
    root, _, _ = candidate
    proof = pf.read(root / "eligible_ranks.json")
    output = root / "issued.csv"
    output.write_text("molecule_id,smiles\nowner,C;C\n")
    with pytest.raises(ValueError, match="different issuance"):
        pf.check_ranks(root, proof)
    with pytest.raises(ValueError, match="incomplete top"):
        pf.check_ranks(root, proof | {"issued_sha256": pf.digest(output)})


def test_check_does_not_return_success_for_diagnostics_by_default(tmp_path, monkeypatch):
    identity = put(tmp_path / pf.MANIFEST, {"files": {}})
    monkeypatch.setattr(pf, "inspect", lambda *args: {"reader_manifest_sha256": identity})
    command = ["check", str(tmp_path), "--manifest-sha256", identity]
    assert pf.main(command) == 1
    assert pf.main([*command, "--diagnostic-only"]) == 0


def test_legacy_or_incomplete_runtime_does_not_qualify(candidate):
    root, result, assets = candidate
    bundle = pf.read(root / "runtime_manifest.json")
    with pytest.raises(ValueError, match="distinct runtime"):
        pf.check_runtime(root, bundle | {"diagnostic_only": True}, result["reader_manifest_sha256"], assets)
    with pytest.raises(ValueError, match="conditional"):
        pf.check_runtime(
            root,
            bundle | {"readers": ["conditional"]},
            result["reader_manifest_sha256"],
            assets | {"assets/conditional.json": "b" * 64, "issue_physical.py": "a" * 64},
        )
    put(root / "runtime_manifest.json", bundle | {"unexpected": "revision"})
    assert sum("different runtime" in error for error in pf.deployment_gaps(*candidate)) == 2
