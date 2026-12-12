"""A masked IsoRefine comparison changes sampling only, with a witnessed historical control."""

from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_masked_release_roundtrip import releases as releases
from test_v33_masked_runner import invoke
from test_v33_masked_runner import sources as sources
from test_v33_rule4_audit import _Decoder, _References
from test_v33_serve_slates import _tiny_inputs

from casmi.c3gen.isorefine_serve import ACQUISITION_POLICY
from casmi.v33 import serve_pipeline as serve
from casmi.v33.isorefine_policy import POLICIES, IsoRefineReplay, check_sampling
from scripts.kaggle import run_v33_gate2_replay as gate
from scripts.kaggle.run_v33_serve import build_parser
from scripts.v33 import masked_replay as replay


def test_masked_commands_keep_default_and_receipt_unchanged(tmp_path, monkeypatch, sources):  # noqa: F811
    options, calls = sources
    monkeypatch.setattr(replay, "INPUTS", tmp_path)
    monkeypatch.setattr(replay, "checked", lambda path, _: path)
    monkeypatch.setattr(gate, "_resolve_templates_store", lambda *_: tmp_path)
    base, ids = replay.command(tmp_path / "ckpt", tmp_path)
    assert "--isorefine-sampling" not in base
    assert invoke(options) == 0
    assert "isorefine_sampling" not in calls[0]
    assert "isorefine_sampling" not in calls[0]["slate_capture"].provenance["policy"]
    for policy in POLICIES:
        cli, roster = replay.command(tmp_path / "ckpt", tmp_path, isorefine_sampling=policy)
        assert ids == roster
        assert build_parser().parse_args(cli).isorefine_sampling == policy
        assert invoke({**options, "--isorefine-sampling": policy}) == 0
        kw = calls[-1]
        assert (
            kw["isorefine_sampling"]
            == kw["slate_capture"].provenance["policy"]["isorefine_sampling"]
            == policy
        )
    assert POLICIES[1] == ACQUISITION_POLICY


@pytest.mark.parametrize("change", ["unmasked", "export", "cap"])
def test_sampling_flags_do_not_escape_masked_issuance(sources, change):  # noqa: F811
    options, calls = sources
    options["--isorefine-sampling"] = ACQUISITION_POLICY
    if change == "unmasked":
        del options["--catalogue-exclusions"]
    elif change == "export":
        options["--export-slates"] = options.pop("--slate-digests")
    else:
        options["--isorefine-max-candidates"] = "0"
    with pytest.raises(ValueError, match="IsoRefine"):
        invoke(options)
    assert not calls


def test_boundary_hash_changes_when_neighbor_or_seed_changes():
    bag = SimpleNamespace(molecule_id="a")
    c = {"metric_key": "m", "smiles": "CC", "route": "db"}
    decoder = SimpleNamespace(decode_bags=lambda *_, **__: [[]])

    def digest(candidate=c, seed="s"):
        transcript = IsoRefineReplay("batch-v1")
        transcript.before([bag], [{"cands": [candidate]}], {})
        transcript.decode(decoder, [bag], ["C2H6"], [[seed]], 32)
        return transcript.receipt()["inputs_sha256"]

    assert digest() != digest(dict(c, smiles="C"))
    assert digest() != digest(seed="x")
    with pytest.raises(ValueError, match="No IsoRefine"):
        IsoRefineReplay("batch-v1").receipt()


def test_same_masked_pipeline_evidence_and_control_parity(tmp_path):
    seen = []

    class Decoder(_Decoder):
        def decode_bags(self, *args, **kwargs):
            seen.append(kwargs.pop("sampling_policy", None))
            return super().decode_bags(*args, **kwargs)

    opts = _tiny_inputs()
    opts.update(
        isorefine_runner=Decoder(),
        reflib=_References(),
        reflib_exclude_fn=lambda *_: np.array([1]),
    )
    outputs = []
    for policy in (None, *POLICIES):
        registered = {} if policy is None else {"isorefine_sampling": policy}
        p = tmp_path / f"{policy}.json"
        path = tmp_path / f"{policy}.csv"
        provenance = {**replay.PINS, "policy": registered}
        cap = serve.ServeSlateCapture(digest_path=p, provenance=provenance)
        report = serve.run_v33_serving(**opts, output_csv=path, slate_capture=cap, isorefine_sampling=policy)
        check_sampling(policy, registered, report, 2)
        digest = json.loads(p.read_bytes())
        outputs.append((path.read_bytes(), digest["digests"], digest["support_sha256"], report))
    assert seen == [None, None, ACQUISITION_POLICY]
    # Fixed decoder outputs make the changed arm identical as well.
    assert outputs[0][:3] == outputs[1][:3] == outputs[2][:3]
    audit = [x[-1]["isorefine_sampling"] for x in outputs[1:]]
    assert audit[0]["queries"] == 2
    assert dict(audit[0], policy=ACQUISITION_POLICY) == audit[1]
    with pytest.raises(ValueError, match="IsoRefine"):
        serve.run_v33_serving(**opts, output_csv=path, slate_capture=cap)
    with pytest.raises(ValueError, match="IsoRefine"):
        serve.run_v33_serving(**opts, output_csv=path, isorefine_sampling=ACQUISITION_POLICY)


def _apply(root, policy, checkpoint):
    receipt, digest, report = (
        json.loads((root / name).read_bytes()) for name in ("release.json", "digests.json", "report.json")
    )
    receipt["checkpoint"] = digest["provenance"]["checkpoint_sha256"] = checkpoint
    receipt["isorefine_sampling"] = digest["provenance"]["policy"]["isorefine_sampling"] = policy
    report["isorefine_sampling"] = dict(
        policy=policy, queries=2, inputs_sha256="a" * 64, offers_sha256="b" * 64
    )
    for file, data in [("digests.json", digest), ("report.json", report)]:
        (root / file).write_text(json.dumps(data))
        receipt["files"][file] = replay.sha(root / file)
    (root / "release.json").write_text(json.dumps(receipt))


def test_real_masked_judge_accepts_only_signed_matched_arms(releases):  # noqa: F811
    control, trial, _ = releases
    for root, policy in zip((control, trial), POLICIES, strict=True):
        _apply(root, policy, "d" * 64)
    outcome = replay.compare(control, trial, isorefine_treatment=True)
    assert outcome["intervention"] == "isorefine-acquisition-v1"
    assert outcome["runs"]["trial"]["isorefine_sampling"]["queries"] == 2
    assert outcome["allow_promotion"] is False
    with pytest.raises(ValueError):
        replay.compare(control, trial)
    with pytest.raises(ValueError, match="IsoRefine"):
        replay.compare(trial, control, isorefine_treatment=True)
    panel = replay.population(None)
    c, t = (replay.read_release(path, panel) for path in (control, trial))
    for key, val in (
        ("inputs_sha256", "f" * 64),
        ("policy", "batch-v1"),
        ("queries", 0),
        ("queries", True),
        ("queries", 3),
        ("offers_sha256", None),
    ):
        trial_change = deepcopy(t)
        trial_change["isorefine_sampling"][key] = val
        with pytest.raises(ValueError, match="IsoRefine"):
            replay.verify_pair(c, trial_change, False, isorefine_treatment=True)
    for changes in ({"writer": "other"}, {"checkpoint": "other"}, {"policy": (t["policy"][0], "alt", {})}):
        with pytest.raises(ValueError, match="IsoRefine"):
            replay.verify_pair(c, dict(t, **changes), False, isorefine_treatment=True)
    with pytest.raises(ValueError, match="IsoRefine"):
        replay.verify_pair(c, t, False, scan_treatment=True, isorefine_treatment=True)
    receipt = json.loads((trial / "release.json").read_bytes())
    del receipt["isorefine_sampling"]
    (trial / "release.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="IsoRefine"):
        replay.read_release(trial, panel)
