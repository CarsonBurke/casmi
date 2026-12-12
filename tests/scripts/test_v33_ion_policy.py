"""The raw intervention must travel with signed products through to the paired ledger."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from test_masked_release_roundtrip import releases as releases
from test_v33_masked_contract import _edit
from test_v33_serve_slates import _tiny_inputs

from casmi.retrieval.precursor_hypotheses import OBSERVED_ION_POLICY as ION
from casmi.v33 import observations, serve_pipeline
from scripts.kaggle import run_v33_gate2_replay as gate
from scripts.kaggle.run_v33_serve import build_parser
from scripts.v33 import masked_replay as replay


def test_matched_raw_command_changes_only_the_explicit_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "INPUTS", tmp_path)
    monkeypatch.setattr(replay, "checked", lambda p, _: p)
    monkeypatch.setattr(gate, "_resolve_templates_store", lambda *_: tmp_path)
    (tmp_path / "references.json").write_text('{"roster":["q"]}')
    base, ids = replay.command(tmp_path / "checkpoint", tmp_path)
    ion, new_ids = replay.command(tmp_path / "checkpoint", tmp_path, precursor_physics=ION)
    assert ids == new_ids
    assert build_parser().parse_args(ion).precursor_physics == ION
    assert base == [x for x in ion if x not in ("--precursor-physics", ION)]
    with pytest.raises(ValueError, match="precursor physics"):
        replay.command(tmp_path / "checkpoint", tmp_path, precursor_physics=ION, disable_alt_hyps=True)


def _issue_synthetic_pair(control, trial):
    ckpt = json.loads((control / "release.json").read_bytes())["checkpoint"]

    def edit_digest(d):
        d["provenance"]["checkpoint_sha256"] = ckpt
        d["provenance"]["policy"]["precursor_physics"] = ION
        d["precursor_physics"] = ION

    _edit(trial, "digests.json", edit_digest)
    _edit(trial, "report.json", lambda d: d.update(precursor_physics=ION, n_alt_pass1=7))
    _edit(trial, "release.json", lambda d: d.update(precursor_physics=ION, checkpoint=ckpt))


def test_compare_requires_explicit_registered_change_without_other_interventions(releases):  # noqa: F811
    control, trial, _ = releases
    _issue_synthetic_pair(control, trial)
    for options in ({}, {"ion_treatment": True, "writer_treatment": True}):
        with pytest.raises(ValueError, match="polic"):
            replay.compare(control, trial, **options)
    read = replay.compare(control, trial, ion_treatment=True)
    assert read["intervention"] == ION and read["cumulative"]["comparisons"] == 1
    assert [r["n_alt_pass1"] for r in read["runs"].values()] == [4, 7]
    _edit(trial, "report.json", lambda d: d.update(n_alt_pass1=0))
    with pytest.raises(ValueError, match="alternatives"):
        replay.compare(control, trial, ion_treatment=True)


@pytest.mark.parametrize("filename", ["digests.json", "release.json", "report.json"])
def test_tamper_evident_assignment_in_each_product(releases, filename):  # noqa: F811
    control, trial, _ = releases
    _issue_synthetic_pair(control, trial)
    _edit(trial, filename, lambda d: d.pop("precursor_physics"))
    with pytest.raises(ValueError, match="precursor physics"):
        replay.compare(control, trial, ion_treatment=True)


def test_fresh_proofs_and_checkpoint_must_bind_training_physics(tmp_path):
    old = observations.binding({}, training=False, disable_alt_hyps=False, scan_selection=None)
    current = observations.binding(
        {}, training=False, disable_alt_hyps=False, scan_selection=None, precursor_physics=ION
    )
    observations.verify_recipe(current, dict(binding=current))
    for proof, trained in ((old, current), (current, old)):
        with pytest.raises(ValueError, match="recipe"):
            observations.verify_recipe(proof, dict(binding=trained))
    opts = _tiny_inputs()
    model = opts["joint_model"]
    model.joint_cfg = replace(model.joint_cfg, precursor_physics=ION)
    with pytest.raises(ValueError, match="precursor physics"):
        serve_pipeline.run_v33_serving(**opts, output_csv=tmp_path / "results.csv")
    assert not (tmp_path / "results.csv").exists()
