"""Only synthetic runs. Each change targets an independently checked replay assertion."""

from __future__ import annotations

import json

import polars as pl
import pytest
from test_masked_release_roundtrip import _refresh_file_hash, _save
from test_masked_release_roundtrip import releases as releases
from test_v33_masked_replay import fixture

from casmi.retrieval.a1_context import A1_CONTEXT
from scripts.v33 import masked_replay as replay


def _edit(root, name, change):
    data = json.loads((root / name).read_bytes())
    change(data)
    _save(root / name, data)
    if name != "release.json":
        _refresh_file_hash(root, name)


def test_weights_do_not_change_the_observed_context(releases):  # noqa: F811
    control, trial, _ = releases
    _edit(trial, "digests.json", lambda d: d.update(a1_context=A1_CONTEXT))
    _edit(trial, "report.json", lambda d: d["checkpoint_meta"].update(a1_context=A1_CONTEXT))
    with pytest.raises(ValueError, match="policies|context"):
        replay.compare(control, trial)


@pytest.mark.parametrize("field", ["max_scans_per_bag", "max_templates"])
def test_weights_do_not_change_available_measurements(releases, field):  # noqa: F811
    control, trial, _ = releases
    _edit(trial, "report.json", lambda d: d["checkpoint_meta"].update({field: 3}))
    with pytest.raises(ValueError, match="policies"):
        replay.compare(control, trial)


def test_observation_binding_needs_training_proof(releases):  # noqa: F811
    control, trial, _ = releases
    _edit(trial, "digests.json", lambda d: d.update(observations={"profile": "fresh-v1"}))
    with pytest.raises(ValueError, match="observation"):
        replay.compare(control, trial)


def test_support_does_not_resume_an_earlier_owner():
    panel, support, emitted = fixture()
    with pytest.raises(ValueError, match="missing proposal"):
        replay.score(panel, support[[0, 2, 1]], emitted, ["3"])


def test_writer_preserves_native_order_and_issued_identity():
    _, base, _ = fixture()
    added = pl.DataFrame(
        dict(id=["1", "1"], mk=["D" * 14, "E" * 14], source_key=["D" * 14, "E" * 14], is_c3=[True, True])
    )
    offers = added.select("id", "mk")

    def check(rows):
        replay.check_expansion(base, pl.concat([base[:2], rows, base[2:]]), offers, 2)

    check(added)
    with pytest.raises(ValueError, match="writer"):
        check(added.reverse())
    with pytest.raises(ValueError, match="writer"):
        check(added.with_columns(source_key=pl.col("source_key").reverse()))


def _fake_runtime(tmp_path, monkeypatch):
    from scripts.kaggle import run_v33_gate2_replay as gate
    from scripts.kaggle.run_v33_serve import build_parser

    cli = gate._v33_cli_args(
        tmp_path, tmp_path / "templates", tmp_path, tmp_path / "test", tmp_path / "out", tmp_path / "report"
    )
    cli.extend(
        [
            "--reference-exclusions",
            str(tmp_path / "references"),
            "--catalogue-exclusions",
            str(tmp_path / "catalogue"),
            "--slate-digests",
            str(tmp_path / "digests"),
        ]
    )
    args = build_parser().parse_args(cli)
    files = [getattr(args, name) for name in replay.contract.SINGLE]
    files.extend([args.test_parquet, args.reference_exclusions, args.catalogue_exclusions, args.joint_ckpt])
    files.extend(args.isomers_index_dir / (name + ".npy") for name in (*replay.contract.INDEX, "fp"))
    files.extend(
        [
            args.reflib_v2 / "peak_mz.npy",
            args.reflib_v2 / "calibration.json",
            args.templates_store / "comp_sketch_32.npy",
        ]
    )
    for path in files:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(path.name)
    args.joint_ckpt.write_text("control")
    code = tmp_path / "runner"
    code.write_text("script")
    monkeypatch.setattr(replay.contract, "_sources", lambda: {"runner.py": code})
    return cli, args


def test_inventory_seals_store_data_and_detects_changes_during_inference(tmp_path, monkeypatch):
    _, args = _fake_runtime(tmp_path, monkeypatch)

    def register():
        with replay.contract.inventory(args) as inputs:
            return inputs["assets"]

    baseline = register()
    for path, role in (
        (args.reflib_v2 / "calibration.json", "reflib_v2"),
        (args.reflib_v2 / "peak_mz.npy", "reflib_v2"),
        (args.templates_store / "comp_sketch_32.npy", "templates_store"),
        (args.isomers_index_dir / "fp.npy", "fp"),
        (args.isomers_index_dir / "flags.npy", "isomers"),
        (args.isomers_index_dir / "smiles_heap.npy", "isomers"),
        (args.isomers_index_dir / "np_likeness.npy", "isomers"),
    ):
        with pytest.raises(ValueError, match="inputs changed"), replay.contract.inventory(args):
            path.write_text("changed")
        current = register()
        assert [key for key in current if current[key] != baseline[key]] == [role]
        baseline = current


@pytest.mark.parametrize("change", ["valid", "partial", "truncated", "changed"])
def test_issue_only_publishes_complete_products(releases, tmp_path, monkeypatch, change):  # noqa: F811
    from scripts.kaggle import run_v33_gate2_replay as gate

    reference, _, _ = releases
    cli, args = _fake_runtime(tmp_path, monkeypatch)
    dest = tmp_path / "new"
    panel = replay.population(None)
    monkeypatch.setattr(replay, "command", lambda *_a, **_kw: (cli, panel["id"].to_list()))

    def produce(*_):
        for name in replay.FILES:
            (dest / name).write_bytes((reference / name).read_bytes())
        if change == "partial":
            path = dest / "submission.csv"
            pl.read_csv(path).head(3).write_csv(path)
        elif change == "truncated":
            path = dest / "report.json"
            _save(path, dict(json.loads(path.read_bytes()), n_cands_total=1))
        elif change == "changed":
            (args.templates_store / "comp_sketch_32.npy").write_text("changed")

    monkeypatch.setattr(gate, "_run_replay_runner", produce)
    if change == "valid":
        issued = replay.issue(args.joint_ckpt, dest)
        release = replay.read_release(dest, panel)
        assert issued["checkpoint"] == release["checkpoint"]
        assert release["padding"] == 94
        assert issued["version"] == 2
    else:
        with pytest.raises(ValueError, match="CSV roster|census|inputs changed"):
            replay.issue(args.joint_ckpt, dest)
        assert not (dest / "release.json").exists()


@pytest.mark.parametrize("change", ["version", "assets", "writer", "duplicate"])
def test_release_header_is_unambiguous_and_complete(releases, change):  # noqa: F811
    control, trial, _ = releases
    path = trial / "release.json"
    data = json.loads(path.read_bytes())
    if change == "version":
        data["version"] = 1
    elif change == "assets":
        del data["assets"]["templates_store"]
    elif change == "writer":
        data["writer"] = replay.WRITER_SHA
    if change == "duplicate":
        path.write_text('{"writer":"unknown",' + path.read_text()[1:])
    else:
        _save(path, data)
    with pytest.raises(ValueError, match="incomplete release|writer assignment|duplicate"):
        replay.compare(control, trial)


def test_weight_grades_reject_changed_store_or_precision(releases):  # noqa: F811
    control, trial, _ = releases
    _edit(trial, "report.json", lambda d: d.update(amp_dtype="torch.float16"))
    with pytest.raises(ValueError, match="policies"):
        replay.compare(control, trial)
    _edit(trial, "report.json", lambda d: d.update(amp_dtype="torch.bfloat16"))
    _edit(trial, "release.json", lambda d: d["assets"].update(templates_store="a" * 64))
    with pytest.raises(ValueError, match="policies"):
        replay.compare(control, trial)


def test_fresh_grade_rechecks_fit_lineage_assets_and_acquisition_recipe(releases):  # noqa: F811
    from casmi.v33 import observations

    control, trial, _ = releases
    served = observations.binding(replay.PINS, training=False, scan_selection=None, disable_alt_hyps=False)
    evidence = {
        "binding": dict(
            served, inputs=sorted(observations.TRAIN_INPUTS)[0], spec2fp=observations.TRAIN_SCORER
        ),
        "guard": observations.GUARD,
        "reach_manifest": "a" * 64,
        "nonzero": [1] * 11,
    }
    for root in (control, trial):
        _edit(root, "digests.json", lambda d: d.update(observations=served))
        _edit(root, "report.json", lambda d: d["checkpoint_meta"].update(observations=evidence))
        _edit(
            root,
            "release.json",
            lambda d: d["assets"].update(
                spec2fp_ckpt=observations.SERVE_SCORER,
                reflib_v2=observations.REFERENCE,
            ),
        )
    assert replay.compare(control, trial)["intervention"] == "weights"
    _edit(trial, "release.json", lambda d: d["assets"].update(reflib_v2="a" * 64))
    with pytest.raises(ValueError, match="observation assets"):
        replay.compare(control, trial)
    _edit(trial, "release.json", lambda d: d["assets"].update(reflib_v2=observations.REFERENCE))
    evidence["binding"]["scan_selection"] = "coverage-v1"
    _edit(trial, "report.json", lambda d: d["checkpoint_meta"].update(observations=evidence))
    with pytest.raises(ValueError, match="recipe"):
        replay.compare(control, trial)
    evidence["guard"] = "0" * 64
    _edit(trial, "report.json", lambda d: d["checkpoint_meta"].update(observations=evidence))
    with pytest.raises(ValueError, match="lineage"):
        replay.compare(control, trial)
