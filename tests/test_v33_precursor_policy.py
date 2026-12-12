"""A precursor intervention must alter retrieval before the Forward/Pass-2 boundary."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import polars as pl
import pytest
from test_molstore import _full_store
from test_v33_coverage_training import baseline as baseline
from test_v33_masked_catalogue import BAG, REMOVED, _catalogue, _FingerprintSpy
from test_v33_masked_runner import _mixed_masked_inputs
from test_v33_rule4_audit import _References
from test_v33_stage_contracts import _release

from casmi.cache import CACHE
from casmi.chem import metric_key
from casmi.molstore import mol_cache
from casmi.retrieval.precursor_hypotheses import ELECTRON_MASS, PrecursorHypConfig
from casmi.v32.retrieval import CuratedCatalogue
from casmi.v33 import pass1
from casmi.v33 import serve_pipeline as serve
from casmi.v33.precursor_policy import check_precursor_policy
from kaggle.v33_joint import casmi_v33_joint as kernel
from scripts.kaggle import run_v33_gate2_replay as gate
from scripts.kaggle.run_v33_serve import build_parser
from scripts.v33 import augment_acquisitions as acq
from scripts.v33 import masked_replay as replay
from scripts.v33 import profile_training_export as profile
from scripts.v33 import training_slates as train


def test_whole_database_only_scores_requested_mass_windows():
    db = _catalogue().without_rows(REMOVED)
    scores = _FingerprintSpy()
    rows = db.retrieve(
        BAG,
        curated=CuratedCatalogue.load(None),
        max_db_candidates=1,
        dynamic_k=False,
        spec2fp_scorer=scores,
        spec2fp_enc=object(),
        precursor_hyp_cfg=PrecursorHypConfig(enable_alt_hypotheses=False),
    )
    assert {r["precursor_hyp_type"] for r in rows} == {"declared"}
    # The radical and M-1 rows must never reach Spec2FP.
    assert scores.rows == [[6, 9]]


@pytest.mark.parametrize("disabled,physics", [(True, None), (False, None), (False, "observed-ion-v1")])
def test_real_forward_and_pass2_receive_declared_clusters_before_generation(
    tmp_path, monkeypatch, disabled, physics
):
    opts = _mixed_masked_inputs()
    bag = opts["bags"][-1]
    catalog = opts["curated"]
    drawing = "O=Cc1ccc(O)c(O)c1"
    new = dict(
        catalog.missing_rows[-1],
        smiles=drawing,
        metric_key=metric_key(drawing),
        exact_mass=bag.precursor_mz + ELECTRON_MASS,
    )

    class Reference(_References):
        def inject(self, scans, hyps, **kwargs):
            observed = [m for kind, m in hyps if kind == "declared"]
            assert observed == list(bag.neutral_mass_clusters)
            assert any(kind == "radical_M" for kind, m in hyps) is not disabled
            return super().inject(scans, hyps, **kwargs)

    opts.update(
        bags=[bag],
        curated=CuratedCatalogue(
            prior_by_mk={},
            prior_by_ik14={},
            missing_masses=np.r_[catalog.missing_masses, new["exact_mass"]],
            missing_rows=[*catalog.missing_rows, new],
        ),
        reflib=Reference(),
        reflib_exclude_fn=lambda bag, _: np.array([2]),
        max_candidates=24,
        enable_move_regioisomers=True,
        move_top_k=1,
    )
    seen = []
    original = serve.run_pass2_c3_for_bag

    def observe(*args, **kwargs):
        candidates = kwargs["cands"]
        keys = [c["metric_key"] for c in candidates]
        assert (new["metric_key"] in keys) is not disabled
        assert set(keys) >= {c["metric_key"] for c in catalog.missing_rows}
        assert len(keys) == len(kwargs["pass1_scores"]) == 5 - int(disabled)
        assert np.isfinite(kwargs["pass1_scores"]).all()
        seen.append(keys)
        return original(*args, **kwargs)

    monkeypatch.setattr(serve, "run_pass2_c3_for_bag", observe)
    physics_calls = []
    for module in (pass1, serve):
        score = module.compute_bag_iso_ppm_scores

        def measured(*args, _score=score, _module=module, **kwargs):
            cfg = kwargs["precursor_hyp_cfg"]
            assert cfg.precursor_physics == physics and cfg.enable_alt_hypotheses is not disabled
            physics_calls.append((_module, cfg))
            return _score(*args, **kwargs)

        monkeypatch.setattr(module, "compute_bag_iso_ppm_scores", measured)
    provenance = {"policy": {"disable_alt_hyps": disabled}}
    if physics:
        provenance["policy"]["precursor_physics"] = physics
    export, raw = tmp_path / "export", tmp_path / "raw.json"
    for capture in (
        serve.ServeSlateCapture(export_dir=export, provenance=provenance),
        serve.ServeSlateCapture(digest_path=raw, provenance=provenance),
    ):
        report = serve.run_v33_serving(
            **opts,
            output_csv=tmp_path / "out.csv",
            slate_capture=capture,
            enable_alt_hypotheses=not disabled,
            precursor_physics=physics,
        )
        check_precursor_policy(disabled, provenance["policy"], report, precursor_physics=physics)
        assert report["n_alt_pass1"] == int(not disabled)
    assert [module for module, _ in physics_calls] == [pass1, serve, pass1, serve]
    for idx in (0, 2):
        assert physics_calls[idx][1] is physics_calls[idx + 1][1]
    assert len(seen) == 2 and seen[0] == seen[1]
    assert gate._semantic_parity(
        [(bag.molecule_id, "x")],
        json.loads((export / "receipt.json").read_bytes()),
        json.loads(raw.read_bytes()),
    )["passed"]
    with pytest.raises(ValueError, match="precursor"):
        serve.run_v33_serving(
            **opts, output_csv=tmp_path / "out.csv", slate_capture=capture, enable_alt_hypotheses=disabled
        )


@pytest.mark.parametrize("selection", [None, "coverage-v1"])
@pytest.mark.parametrize("physics", [None, "observed-ion-v1"])
def test_signed_training_export_reuses_measurements_and_preserves_quarantine(baseline, selection, physics):  # noqa:F811
    root, panel, opts, spec = baseline
    disabled = physics is None
    field, expected = ("disable_alt_hyps", True) if disabled else ("precursor_physics", physics)
    plan = train.prepare(root, scan_selection=selection, disable_alt_hyps=disabled, precursor_physics=physics)
    assert train._plan(root, train._split(), panel, spec) == plan
    assert plan["base_plan_sha256"] == profile.PLAN and plan[field] == expected
    assert not (root / "inputs").exists()
    opts_cli = build_parser().parse_args(train._cli(root, spec, **train._policies(plan)))
    assert opts_cli.test_parquet == train.ROOT / "inputs/test.parquet"
    assert opts_cli.disable_alt_hyps is disabled and opts_cli.scan_selection == selection
    assert opts_cli.precursor_physics == physics
    _full_store(mol_cache().root, ["CCC"])
    policy = {
        k: getattr(opts_cli, k)
        for k in (
            "disable_alt_hyps",
            "scan_selection",
            "max_queries",
            "strict_no_failsafe",
            "pin_ppm_cal",
            "max_candidates",
            "isorefine_max_candidates",
        )
    }
    policy["spec2fp_ckpt"] = str(spec)
    if physics:
        policy["precursor_physics"] = physics
    capture = serve.ServeSlateCapture(
        export_dir=root / "export",
        training_cache=CACHE.parent.resolve(),
        provenance=dict(plan["provenance"], policy=policy),
    )
    report = serve.run_v33_serving(
        **opts,
        output_csv=opts_cli.output_csv,
        enable_alt_hypotheses=not disabled,
        precursor_physics=physics,
        scan_selection=selection,
        slate_capture=capture,
    )
    report["checkpoint_meta"] = dict(used_ema=True, step=0, max_scans_per_bag=4)
    changed = dict(report, n_alt_pass1=1)
    if physics:
        del changed["precursor_physics"]
    train._write(root / "report.json", changed)
    with pytest.raises(ValueError, match="Pass-1|precursor physics"):
        train.pack(root)
    assert not (root / "packed").exists()
    (root / "report.json").write_text(json.dumps(report))
    summary = train.pack(root)
    assert summary[field] == expected and summary["n_train"] == 2
    dest = root / "packed"
    manifest = dest / "reach_manifest.json"
    table = json.loads(manifest.read_bytes())
    assert table[field] == expected and table["base_plan_sha256"] == profile.PLAN
    assert (pl.read_parquet(dest / "reach.parquet")[field] == expected).all()
    assert set(acq.verify_fit(manifest, table)) == {"100", "102"}
    del table[field]
    with pytest.raises(ValueError, match="precursor"):
        acq.verify_fit(manifest, table)
    (root / "plan.json").write_text(json.dumps(dict(plan, disable_alt_hyps=1)))
    with pytest.raises(ValueError, match="precursor"):
        train._plan(root, train._split(), panel, spec)


def test_only_precursor_assignment_can_change_between_masked_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "INPUTS", tmp_path)
    monkeypatch.setattr(replay, "checked", lambda p, _: p)
    monkeypatch.setattr(gate, "_resolve_templates_store", lambda *_: tmp_path)
    (tmp_path / "references.json").write_text('{"roster":["q"]}')
    paired = []
    for disabled in (False, True):
        commands, _ = replay.command(tmp_path / "chk.pt", tmp_path, disable_alt_hyps=disabled)
        assert build_parser().parse_args(commands).disable_alt_hyps is disabled
        paired.append(commands)
    assert paired[0] == [s for s in paired[1] if s != "--disable-alt-hyps"]
    policy = {"disable_alt_hyps": False, "max_candidates": 608}
    trial = dict(policy, disable_alt_hyps=True)
    ctl = dict(policy=(policy, "stack", "assets"), checkpoint="p", writer=None, n_alt_pass1=4)
    off = dict(ctl, policy=(trial, "stack", "assets"), n_alt_pass1=0)
    replay.verify_pair(ctl, off, False, precursor_treatment=True)
    with pytest.raises(ValueError):
        replay.verify_pair(ctl, off, False)
    for change in (
        {"checkpoint": "other"},
        {"writer": "extra"},
        {"n_alt_pass1": 1},
        {"policy": (dict(trial, max_candidates=8), "stack", "assets")},
        {"policy": (trial, "stack", "different")},
    ):
        with pytest.raises(ValueError, match="precursor"):
            replay.verify_pair(ctl, dict(off, **change), False, precursor_treatment=True)
    with pytest.raises(ValueError, match="precursor"):
        replay.verify_pair(dict(ctl, n_alt_pass1=0), off, False, precursor_treatment=True)
    with pytest.raises(ValueError, match="precursor"):
        replay.verify_pair(ctl, off, False, scan_treatment=True, precursor_treatment=True)


def test_stale_kernel_and_policy_mismatch_are_rejected(tmp_path):
    release = _release(tmp_path)
    path = release[0] / kernel.MANIFEST_NAME
    manifest = json.loads(path.read_bytes())
    with pytest.raises(ValueError, match="precursor"):
        kernel.verify_release(*release, disable_alt_hyps=True)
    manifest["disable_alt_hyps"] = True
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest"):
        kernel.verify_release(*release, disable_alt_hyps=True)
    name = "casmi/v33/precursor_policy.py"
    (release[2] / name).parent.mkdir()
    (release[2] / name).write_bytes(b"fixture")
    manifest["casmi_src_files"][name] = hashlib.sha256(b"fixture").hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest"):
        kernel.verify_release(*release, disable_alt_hyps=True)
    manifest["schema_version"] = "v33_joint_release.v4"
    path.write_text(json.dumps(manifest))
    assert kernel.verify_release(*release, disable_alt_hyps=True)
    for changed in (False, 1, None, "false"):
        with pytest.raises(ValueError, match="precursor"):
            kernel.verify_release(*release, disable_alt_hyps=changed)
