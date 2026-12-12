"""Hosted receipts must prove both a complete baseline and the selected guarded intervention."""

import json
from pathlib import Path

import pytest

from scripts.kaggle import v13_triad_check as check


@pytest.fixture
def stage(tmp_path):
    output = tmp_path / "submission.csv"
    output.write_text("only the digest is read by the stage validator")
    stamp = dict(sha256=check.digest(output), bytes=output.stat().st_size)
    engines = {k: {"rows_scored": 12000} for k in check.ENGINES}
    shards = [dict(precision="fp16", queries=200, engines=engines) for _ in range(2)]
    receipt = dict(
        format="casmi-v8-release-serve-v1",
        bundle_version="v13-v8contract-cleanlib-v1",
        arm="arm2",
        attached_plugins=check.PLUGINS.copy(),
        queries=400,
        nan_scores=0,
        slot_rows=100000,
        outputs={"submission": stamp},
        live=dict(sharded_devices=["0", "1"], shards=shards),
    )
    return dict(
        format="casmi-v8-stage-v1",
        wall_s=123.45,
        devices="0,1",
        slot_fill_queries=400,
        pack={"queries_total": 400},
        receipt=receipt,
        submission=dict(
            stamp, rows=400, min_answers=25, max_answers=25, const_cco_rows=0, duplicate_metric_keys=0
        ),
    ), output


def test_stage_and_nested_digest(stage):
    summary, output = stage
    assert check.check_receipt(summary, output) == summary["submission"]
    output.write_text("replaced")
    with pytest.raises(ValueError, match="digest"):
        check.check_receipt(summary, output)


@pytest.mark.parametrize(
    "path,value",
    [
        (("slot_fill_queries",), 399),
        (("submission", "const_cco_rows"), 1),
        (("submission", "duplicate_metric_keys"), 1),
        (("receipt", "nan_scores"), 1),
        (("receipt", "outputs", "submission", "bytes"), 1),
        (("receipt", "live", "shards", 1, "queries"), 201),
        (("receipt", "live", "shards", 0, "engines", "forward_v5", "nan_count"), 1),
    ],
)
def test_no_partial_coverage(stage, path, value):
    summary, output = stage
    target = summary
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        check.check_receipt(summary, output)


@pytest.fixture
def movement():
    audit = dict(
        dtype="torch.float16",
        owners=400,
        largest_paths=4_000_000,
        largest_atoms=77,
        blocks=13,
        seconds=22.1,
        applied=398,
        measurement=1,
        unsupported_graph=1,
        abstained=2,
    )
    info = dict(
        selected="weak",
        issue=dict(active=True, changed=46, added=0),
        comparisons=dict(
            original=dict(
                owners=400,
                positions=46,
                lists=21,
                first=2,
                output=10000,
                new=0,
                active=False,
                changed=0,
                added=0,
            )
        ),
        seconds=dict(ion=24.52),
    )
    return audit, info


def test_split_log_and_forecasts(stage, movement):
    summary, _ = stage
    audit, info = movement
    packages = {"torch": "x"}
    rt = dict(torch="x", packages=packages, devices=[dict(name="Tesla T4", capability=[7, 5])] * 2)
    sub = json.dumps(summary["submission"])
    lines = [
        "torch runtime: /path " + json.dumps(rt),
        "v13 evidence stage hook",
        "Ion result " + json.dumps(audit),
        "v13 contrasts " + json.dumps(info),
        "[v8-stage] COMPLETE (123.45s): " + sub,
        "[130s] v13-v8contract published (FAIL-CLOSED verified): wall=123.45s sub=" + sub,
    ]
    text = "\n".join(lines)
    spec = dict(stage="stage", provider="hook")
    parts = [dict(stream_name="stdout", data=text[i : i + 73]) for i in range(0, len(text), 73)]
    report = check.telemetry(parts, spec, summary, packages)
    assert report["observed_movement"] and report["listed_queries"] == 400
    assert report["isomers"] == "unconfirmed"
    parts.append(dict(stream_name="stdout", data="\nisomers catalogue: NOT COPIED, low disk"))
    assert check.telemetry(parts, spec, summary, packages)["isomers"] == "compute_on_demand"
    assert report["firsts_forecast"] and report["eligibility_forecast"] and not report["no_abstentions"]
    for wrong in (
        text.replace("wall=123.45s", "wall=222s"),
        text + "\n" + lines[2],
        text.replace("Tesla T4", "A100"),
        text.replace("stage hook", "wrong hook"),
        text + "\nTraceback (most recent call last)",
    ):
        with pytest.raises(ValueError):
            check.telemetry([dict(stream_name="stdout", data=wrong)], spec, summary, packages)


@pytest.mark.parametrize(
    "field,value",
    [
        ("blocks", 10),
        ("largest_paths", 8_000_001),
        ("applied", 399),
        ("nonfinite", 2),
        ("dtype", "torch.bfloat16"),
    ],
)
def test_guard_accounting(movement, field, value):
    audit, info = movement
    with pytest.raises(ValueError):
        check.contrast(audit | {field: value}, info)


def test_prefix_limit_and_forecast_are_separate(movement):
    audit, info = movement
    base = info["comparisons"]["original"]
    base.update(first=20)
    assert not check.contrast(audit, info)["firsts_forecast"]
    info["issue"]["changed"] = 1000
    base.update(positions=316)
    with pytest.raises(ValueError):
        check.contrast(audit, info)
    base.update(positions=46, new=1)
    with pytest.raises(ValueError):
        check.contrast(audit, info)


def test_key_equivalence_local_to_an_owner():
    keys = [bytes([65 + i]) * 14 for i in range(25)]
    check.metric_lists(keys * 2, 2)
    for invalid in (b"", keys[0], b"abcdef", b"12345678901234"):
        with pytest.raises(ValueError):
            check.metric_lists(keys[:-1] + [invalid], 1)


def test_reject_version_race(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "ROOT", tmp_path)
    states = iter(["COMPLETE", "RUNNING"])
    monkeypatch.setattr(check, "status", lambda: next(states))

    def fake(argv, **kwargs):
        path = Path(argv[argv.index("-p") + 1])
        for name in ("submission.csv", check.RECEIPT, check.LOG):
            (path / name).touch()

    monkeypatch.setattr(check.subprocess, "run", fake)
    with pytest.raises(ValueError, match="version changed"):
        check.fetch(tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_no_movement_is_reported(movement):
    audit, info = movement
    info["comparisons"]["original"].update(positions=0, lists=0, first=0)
    info["issue"]["changed"] = 0
    assert not check.contrast(audit, info)["observed_movement"]
