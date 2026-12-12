"""Only authenticated visible commits may reach the synthetic exercise."""

import time
from pathlib import Path

import pytest

from scripts.kaggle import v13_compass_stub as stub

pytestmark = pytest.mark.skipif(
    not (stub.COMPASS / "release.json").exists(), reason="needs signed 41898 Compass release"
)


@pytest.fixture
def code(monkeypatch, tmp_path):
    spec, _, source, original = stub.material()
    body = stub.wrap(source, original, spec["weights"])
    assert body.startswith(source.removesuffix(stub.ENTRY))
    env = {"__name__": "fixture"}
    exec(body, env)
    env.update(WORK=tmp_path / "working", INPUT=tmp_path / "input")
    monkeypatch.delenv(env["RERUN"], raising=False)
    return env


@pytest.mark.parametrize("value", ["1", "TRUE", "yes"])
def test_rerun_cannot_enter_stub(code, monkeypatch, value):
    monkeypatch.setenv(code["RERUN"], value)
    code.update(main=lambda: "full", visible=lambda _: pytest.fail("stub on rerun"))
    assert code["dispatch"]() == "full"
    assert not code["WORK"].exists()


@pytest.mark.parametrize("value", ["false", "0", "unknown"])
def test_ambiguous_flag_fails_before_mutation(code, monkeypatch, value):
    monkeypatch.setenv(code["RERUN"], value)
    with pytest.raises(ValueError, match="ambiguous"):
        code["dispatch"]()
    assert not code["WORK"].exists()


def test_missing_inputs_cannot_start_full_run(code, monkeypatch):
    monkeypatch.setenv("CASMI_COMMIT_STUB_ONLY", "0")
    code["main"] = lambda: pytest.fail("fallthrough")
    with pytest.raises(FileNotFoundError):
        code["dispatch"]()
    assert not list(code["WORK"].iterdir())


def test_reject_visible_drift(code, tmp_path):
    test = tmp_path / "test.parquet"
    test.touch()
    spec = dict(
        enabled=True, test_sha256=code["VISIBLE_TEST_SHA256"], sample_sha256=code["VISIBLE_SAMPLE_SHA256"]
    )
    with pytest.raises(ValueError, match="size differs"):
        code["check_commit_stub_locks"](
            {"commit_stub": spec},
            test,
            Path("data/raw/competition/sample_submission.csv"),
            check=None,
            probe=None,
            token=None,
            stub_required=True,
        )


def test_rejected_plugin_never_publishes_placeholder(code):
    def stage(tmp):
        (tmp / "submission.csv").write_text("temporary")
        return dict(assets=tmp, runtime=tmp, test=tmp, release=tmp, start=time.monotonic())

    def broken(*_):
        raise ValueError("plugin failed")

    code.update(visible=stage, exercise=broken, prepare_runtime=lambda *_: None)
    with pytest.raises(ValueError, match="plugin failed"):
        code["dispatch"]()
    assert not list(code["WORK"].iterdir())


def test_movement_and_guard_are_required(code):
    with pytest.raises(ValueError, match="missing or repeated"):
        code["report"]("Ion result {}\nIon result {}")


def test_deadline_deducts_preflight_time(code, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    deadlines = []

    @contextmanager
    def deadline(seconds):
        deadlines.append(seconds)
        yield

    def preflight(tmp):
        with deadline(60):
            return dict(assets=tmp, runtime=tmp, test=tmp, release=tmp, start=100.0)

    monkeypatch.setitem(code, "time", SimpleNamespace(monotonic=lambda: 116.3))
    code.update(
        _stub_deadline=deadline,
        visible=preflight,
        prepare_runtime=lambda *_: None,
        exercise=lambda *_: {},
        publish=lambda *_: None,
    )
    code["dispatch"]()
    assert deadlines == [60, 283]


def test_score_path_and_meta_are_unchanged():
    spec, meta, body, old = stub.material()
    code = stub.wrap(body, old, spec["weights"])
    before = {}
    after = {}
    exec(body, before)
    exec(code, after)
    for key in ("PINS", "SERVE_PIN", "PROVIDER", "CAPTURE", "MODULES", "BRIDGE_SOURCE"):
        assert before[key] == after[key]
    assert meta["is_private"] and not meta["enable_internet"]
    assert meta["model_sources"] == [spec["mount"]]


@pytest.mark.skipif(not (stub.ROOT / "integration.json").exists(), reason="needs local 42133 evidence")
def test_offline_audit_rejects_mismatched_host(tmp_path):
    import json

    from scripts.kaggle import v13_compass_stub_check as checker

    assert checker.check()["hosted"] is False
    remote, output = tmp_path / "remote", tmp_path / "output"
    remote.mkdir()
    output.mkdir()
    kernel = stub.ROOT / "kernel"
    meta = json.loads((kernel / "kernel-metadata.json").read_bytes())
    meta["code_file"] = stub.SLUG + ".py"
    (remote / meta["code_file"]).symlink_to(kernel / "v13_discovery.py")
    (remote / "kernel-metadata.json").write_text(json.dumps(meta))
    (output / "submission.csv").symlink_to(stub.ROOT / "verify/output/submission.csv")
    record = json.loads((stub.ROOT / "integration.json").read_bytes())["record"]
    receipt = output / "commit_stub_receipt.json"
    receipt.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="two T4"):
        checker.check(remote, output)
    record["cuda"].update(device_count=2, devices=[{"name": "Tesla T4"}] * 2)
    fixture = record["fixture"]
    fixture["runtime"]["device"] = "Tesla T4"
    receipt.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="FP16"):
        checker.check(remote, output)
    fixture["ion"]["dtype"] = "torch.float16"
    receipt.write_text(json.dumps(record))
    spec = stub.material()[0]
    log = output / (stub.SLUG + ".log")
    lines = ["v13 evidence " + spec["stage"] + " " + spec["provider"]]
    for marker, key in [
        ("Ion result ", "ion"),
        ("Compass result ", "policy"),
        ("v13 contrasts ", "contrast"),
        ("Fixture runtime ", "runtime"),
    ]:
        lines.append(marker + json.dumps(fixture[key]))
    lines.append("Compass preflight complete " + str(record["total_seconds"]))
    entries = [dict(stream_name="stdout", data=line + "\n") for line in lines]
    log.write_text(json.dumps(entries))
    assert checker.check(remote, output)["hosted"]
    log.write_text(json.dumps(entries + entries))
    with pytest.raises(ValueError, match="wrong v13 evidence"):
        checker.check(remote, output)
    log.write_text(json.dumps(entries))
    fixture["policy"]["vs_weak_positions"] += 1
    receipt.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="disagree"):
        checker.check(remote, output)
