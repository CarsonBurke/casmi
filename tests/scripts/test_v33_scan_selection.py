"""Production packer, metadata, capture and explicit scan-selection policy guards."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields, replace

import numpy as np
import pytest
from test_v33_masked_runner import invoke
from test_v33_masked_runner import sources as sources
from test_v33_serve_slates import _tiny_inputs
from test_v33_stage_contracts import _release

from casmi.e2s.kpack import PackedSpectra
from casmi.forward.serve_scorer import ServeScanRecord
from casmi.v33 import serve_pipeline as serve
from kaggle.v33_joint import casmi_v33_joint as kernel
from scripts.kaggle import run_v33_gate2_replay as gate
from scripts.kaggle import run_v33_serve as runner
from scripts.v33 import masked_replay, training_slates

COVERAGE = "coverage-v1"


def _rows():
    first = ServeScanRecord(np.array([20.0, 40.0]), np.array([4.0, 1.0]), 300.0, "[M+H]+", ce=(10.0,))
    bad = replace(first, intensity=np.array([0.0, np.nan]))
    near = replace(first, ce=(30.0,))
    rich = replace(first, mz=np.array([50.0, 70.0, 80.0]), intensity=np.ones(3), ce=(50.0,))
    farther = replace(first, mz=np.array([90.0]), intensity=np.array([1.0]), ce=(90.0,))
    extra = replace(
        first,
        mz=np.arange(1.0, 155.0),
        intensity=np.arange(1.0, 155.0),
        precursor_mz=322.0,
        ce=(45.0, 55.0),
        adduct="[M+Na]+",
        domain="orbitrap",
    )
    return bad, first, near, rich, farther, extra


def _same(a, b):
    if isinstance(a, list):
        assert len(a) == len(b)
        for lhs, rhs in zip(a, b, strict=True):
            _same(lhs, rhs)
    elif a is None:
        assert b is None
    else:
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _compare(actual, expected):
    for field in fields(PackedSpectra):
        _same(getattr(actual[0], field.name), getattr(expected[0], field.name))
    for a, b in zip(actual[1:], expected[1:], strict=True):
        _same(a, b)


def test_coverage_compacts_ragged_rows_and_keeps_every_scan_aligned():
    bad, first, near, rich, farther, extra = _rows()
    legacy = serve.ServeSpectraPacker()
    enabled = serve.ServeSpectraPacker(scan_selection=COVERAGE)
    before = [[], [bad, near, first]]
    after = [[bad], [rich, first, farther]]
    raw = [*before, [bad, first, bad, near, rich, farther, extra], *after]
    # The first valid anchor stays first. Another carrier enters before
    # same-channel observations. Duplicating its fragment support adds nothing.
    _compare(legacy.pack_chunk(raw), legacy.pack_chunk([*before, [first, near, rich, farther], *after]))
    selected = enabled.pack_chunk(raw)
    _compare(selected, legacy.pack_chunk([*before, [first, extra, rich, farther], *after]))
    assert len(selected[2][2][1]) == 154  # pre-cap m/z metadata
    assert np.diff(selected[0].off)[3] == 128
    _compare(enabled.pack_chunk(before), legacy.pack_chunk(before))
    _compare(enabled.pack_chunk([[], [bad]]), legacy.pack_chunk([[], [bad]]))


def test_packer_rejects_unregistered_policy_or_power():
    for kwargs in (
        dict(scan_selection="future"),
        dict(scan_selection=COVERAGE, power=1.0),
        dict(scan_selection=COVERAGE, max_peaks=512),
    ):
        with pytest.raises(ValueError, match="coverage-v1"):
            serve.ServeSpectraPacker(**kwargs)


def test_real_raw_builder_and_export_share_policy_and_selected_scan_rows(tmp_path):
    kw = _tiny_inputs()
    bag = kw["bags"][0]
    first = bag.scans[0]
    repeated = [replace(first, ce_ev=(float(energy),)) for energy in (10, 20, 30, 40)]
    alternate = replace(first, ce_ev=(55.0,), precursor_mz=161.02, adduct="[M+Na]+")
    kw["bags"][0] = replace(bag, scans=(*repeated, alternate))
    provenance = {"policy": {"scan_selection": COVERAGE}}
    root = tmp_path / "export"
    capture = serve.ServeSlateCapture(export_dir=root, provenance=provenance)
    out = tmp_path / "sub.csv"
    report = serve.run_v33_serving(
        **kw, scan_selection=COVERAGE, output_csv=out, chunk_size=1, slate_capture=capture
    )
    assert report["scan_selection"] == COVERAGE and not out.exists()
    saved = PackedSpectra.load(root / "spectra")
    assert saved.ce[:, 0].tolist() == [10.0, 55.0, 20.0, 30.0, 35.0, 20.0]
    digest = tmp_path / "digest.json"
    raw = serve.ServeSlateCapture(digest_path=digest, provenance=provenance)
    serving = serve.run_v33_serving(
        **kw, scan_selection=COVERAGE, output_csv=out, chunk_size=2, slate_capture=raw
    )
    assert out.exists() and serving["scan_selection"] == COVERAGE
    receipt = json.loads((root / "receipt.json").read_text())
    live = json.loads(digest.read_text())
    assert gate._semantic_parity([("q1", "a"), ("q2", "b")], receipt, live)["passed"]
    legacy = serve.ServeSlateCapture(export_dir=tmp_path / "default", provenance={})
    with pytest.raises(ValueError, match="registered replay policy"):
        serve.run_v33_serving(**kw, scan_selection=COVERAGE, output_csv=out, slate_capture=legacy)
    with pytest.raises(ValueError, match="registered replay policy"):
        serve.run_v33_serving(**kw, output_csv=out, slate_capture=capture)


@pytest.mark.parametrize("selection", [None, COVERAGE])
def test_runner_receipt_train_and_gate_policy_agree(sources, monkeypatch, tmp_path, selection):  # noqa: F811
    flags, calls = sources
    monkeypatch.setattr(gate, "_resolve_templates_store", lambda *_: tmp_path)
    train_cli = training_slates._cli(tmp_path, tmp_path / "spec.pt", scan_selection=selection)
    release_cli = gate._v33_cli_args(*([tmp_path] * 6), scan_selection=selection)
    parser = runner.build_parser()
    assert (
        parser.parse_args(train_cli).scan_selection
        == parser.parse_args(release_cli).scan_selection
        == selection
    )
    if selection:
        flags["--scan-selection"] = selection
    else:
        assert "--scan-selection" not in train_cli + release_cli
    assert invoke(flags) == 0
    (kw,) = calls
    assert kw["scan_selection"] == selection
    policy = kw["slate_capture"].provenance["policy"]
    assert policy.get("scan_selection") == selection
    assert ("scan_selection" in policy) is bool(selection)


def test_staged_scan_policy_cannot_change_in_gate_or_lack_source(tmp_path):
    release = _release(tmp_path)
    assets, _, src = release
    path = assets / kernel.MANIFEST_NAME
    manifest = json.loads(path.read_text())
    with pytest.raises(ValueError, match="scan selection"):
        kernel.verify_release(*release, scan_selection=COVERAGE)
    manifest["scan_selection"] = COVERAGE
    path.write_text(json.dumps(manifest))
    for requested in (None, COVERAGE, "future"):
        with pytest.raises(ValueError, match="scan selection"):
            kernel.verify_release(*release, scan_selection=requested)
    name = "casmi/v33/scan_fusion.py"
    (src / name).parent.mkdir()
    (src / name).write_bytes(b"fixture")
    manifest["casmi_src_files"][name] = hashlib.sha256(b"fixture").hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest"):
        kernel.verify_release(*release, scan_selection=COVERAGE)
    manifest["schema_version"] = "v33_joint_release.v3"
    path.write_text(json.dumps(manifest))
    assert kernel.verify_release(*release, scan_selection=COVERAGE)


def test_only_explicit_single_treatment_can_change_scan_policy():
    ctl = dict(policy=({"pin_ppm_cal": True}, "stack", "assets"), checkpoint="same", writer=None)
    coverage = {"pin_ppm_cal": True, "scan_selection": COVERAGE}
    trial = dict(ctl, policy=(coverage, "stack", "assets"))
    masked_replay.verify_pair(ctl, trial, False, scan_treatment=True)
    with pytest.raises(ValueError, match="different serving"):
        masked_replay.verify_pair(ctl, trial, False)
    for change in (
        dict(writer="other"),
        dict(checkpoint="other"),
        dict(policy=(coverage, "other", "assets")),
        dict(policy=(dict(coverage, pin_ppm_cal=False), "stack", "assets")),
    ):
        with pytest.raises(ValueError, match="scan intervention"):
            masked_replay.verify_pair(ctl, dict(trial, **change), False, scan_treatment=True)
    with pytest.raises(ValueError, match="scan intervention"):
        masked_replay.verify_pair(ctl, trial, True, scan_treatment=True)
