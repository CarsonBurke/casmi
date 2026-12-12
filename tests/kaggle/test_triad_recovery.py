import hashlib
import json
import sys
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest

from scripts.kaggle import triad_fast_commit as build
from scripts.kaggle import triad_recovery as recovery

HEADER = "molecule_id,smiles\n"
RANKED = HEADER + "a,CN;CO\nb,CCO\n"
FINAL = HEADER + "a,CO;CN\nb,CCO\n"


@pytest.fixture
def paths(tmp_path):
    files = {k: tmp_path / k for k in ("sample", "checkpoint", "out", "ledger")}
    files["sample"].write_text(HEADER + "a,CCO\nb,CCO\n")
    return files


def publish(src, dst, digest, size):
    raw = src.read_bytes()
    assert len(raw) == size and hashlib.sha256(raw).hexdigest() == digest
    dst.write_bytes(raw)


def write(paths, stage="stage2", event="reached"):
    paths["checkpoint"].write_text(RANKED)
    paths["ledger"].write_text(json.dumps(dict(event=event, stage=stage)) + "\n")


@pytest.mark.parametrize("stage", ["writer", "unknown"])
def test_partial_writer_never_feeds_release(paths, stage, capsys):
    release = Mock()
    recovery.score_stages(
        **paths, writer=lambda: write(paths, stage, "fell_back"), release=release, publish=publish
    )
    release.assert_not_called()
    assert paths["out"].read_text() == RANKED
    assert stage in capsys.readouterr().out


@pytest.mark.parametrize("stage", ["guided", "stage2"])
def test_completed_writer_can_upgrade_earlier_fallback(paths, stage):
    def release():
        assert paths["out"].read_text() == RANKED
        paths["out"].write_text(FINAL)

    recovery.score_stages(
        **paths, writer=lambda: write(paths, stage, "fell_back"), release=release, publish=publish
    )
    assert paths["out"].read_text() == FINAL


@pytest.mark.parametrize("after", [True, False])
def test_release_failure_retains_last_publication(paths, after):
    def release():
        if after:
            paths["out"].write_text(FINAL)
        raise OSError("disk")

    recovery.score_stages(**paths, writer=lambda: write(paths), release=release, publish=publish)
    assert paths["out"].read_text() == (FINAL if after else RANKED)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "wrong,header\na,C\nb,O\n",
        HEADER + "a,C\n",
        HEADER + "b,C\na,O\n",
        HEADER + "a,C\na,O\n",
        HEADER + "a,C\nb,NaN\n",
        HEADER + "a,C;\nb,O\n",
        HEADER + "a,CCO;CCO\nb,CCO\n",
        HEADER + "a," + "C;" * 25 + "N\nb,O\n",
        RANKED + "c,N\n",
        HEADER + 'a,"CN\nb,O\n',
    ],
)
def test_bad_checkpoint_cannot_mask_failure(paths, raw):
    def writer():
        paths["checkpoint"].write_text(raw)
        raise OSError("writer failed")

    with pytest.raises(RuntimeError, match="Stage A") as error:
        recovery.score_stages(**paths, writer=writer, release=Mock(), publish=publish)
    assert isinstance(error.value.__cause__, OSError)
    assert not paths["out"].exists()


def test_no_stale_or_uncommitted_output(paths):
    for name in ("checkpoint", "out"):
        paths[name].write_text(RANKED)
    paths["checkpoint"].with_suffix(".tmp").write_text(RANKED)
    with pytest.raises(RuntimeError, match="Stage A"):
        recovery.score_stages(**paths, writer=Mock(side_effect=MemoryError), release=Mock(), publish=publish)
    assert not paths["out"].exists()


def test_symlink_cannot_be_published(paths):
    paths["checkpoint"].symlink_to(paths["sample"])
    with pytest.raises(ValueError, match="Missing"):
        recovery.publish_checkpoint(paths["checkpoint"], paths["sample"], paths["out"], publish)


@pytest.mark.parametrize("timeout", [False, True])
def test_writer_process_failure(paths, timeout):
    def writer():
        write(paths)
        command = "import time; time.sleep(60)" if timeout else "import os; os.kill(os.getpid(), 9)"
        recovery.run_bounded(
            [sys.executable, "-c", command], cwd=paths["out"].parent, env={}, timeout=0.1 if timeout else 5
        )

    release = Mock()
    recovery.score_stages(**paths, writer=writer, release=release, publish=publish)
    release.assert_not_called()
    assert paths["out"].read_text() == RANKED


def test_no_valid_result(paths):
    def writer():
        write(paths)
        paths["checkpoint"].unlink()

    with pytest.raises(RuntimeError, match="Stage B") as error:
        recovery.score_stages(
            **paths, writer=writer, release=Mock(side_effect=ValueError("receipt")), publish=publish
        )
    assert isinstance(error.value.__cause__, ValueError)
    assert not paths["out"].exists()


@pytest.fixture(scope="module")
def kernel():
    if not all(p.exists() for p in (build.PARENT, build.TRIAD)):
        pytest.skip("Private pinned launcher inputs unavailable")
    ns = {"__name__": "triad_test"}
    exec(build.render(), ns)
    return ns


@pytest.mark.parametrize("fault", ["loader", "shape", "nonfinite", "issuer", None])
def test_generated_provider(kernel, fault):
    ns = {}
    exec(kernel["BRIDGE_SOURCE"], ns)
    exec(kernel["PROVIDER"], ns)
    scores = np.array([2.0, 1.0])
    slots = pl.DataFrame({"qid": [0, 0]})

    def evidence(*args, **kwargs):
        if fault == "loader":
            raise RuntimeError("model")
        if fault == "shape":
            return np.ones(1), None
        if fault == "nonfinite":
            return np.array([1.0, np.nan]), None
        return np.array([-1.0, 1.0]), None

    def issuer(offers, values, **kwargs):
        if fault == "issuer" and values[0] < values[1]:
            raise ValueError("reranked issue")
        return values.argmax(), {}

    def issue(visible):
        return ns["issue"](
            slots,
            scores,
            apply=ns["apply"],
            issuer=issuer,
            selected="weak",
            plans={"weak": {"ion": 1.0}, "original": {}},
            visible=visible,
            loader=lambda name: evidence,
            workers=1,
        )

    _, values, first = issue(False)
    assert first == (1 if fault is None else 0)
    np.testing.assert_array_equal(values, scores[::-1] if fault is None else scores)
    if fault:
        with pytest.raises((RuntimeError, ValueError)):
            issue(True)


def test_generated_release_receipt(kernel, tmp_path):
    host = build.TRIAD.parent / "output"
    if not (host / "v8_stage_receipt.json").exists():
        pytest.skip("Hosted receipt unavailable")
    (tmp_path / "out").mkdir()
    raw = (host / "submission.csv").read_bytes()
    candidate = tmp_path / "out/submission.csv"
    (tmp_path / "v8_stage_receipt.json").write_bytes((host / "v8_stage_receipt.json").read_bytes())
    output = tmp_path / "submission.csv"
    output.write_text(RANKED)

    def release():
        kernel["validate_and_publish_stage_b"](
            v8_work=tmp_path, out=output, ledger=tmp_path / "ledger", rerun=True, expected_rows=400
        )

    candidate.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="mismatch"):
        release()
    assert output.read_text() == RANKED
    candidate.write_bytes(raw)
    release()
    assert output.read_bytes() == raw


@pytest.mark.parametrize("fault", ["writer", "stage_b", "setup", None])
def test_generated_scoring_path(kernel, monkeypatch, tmp_path, fault):
    ns = kernel["main"].__globals__
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1")
    tree = tmp_path / "tree"
    root = tmp_path / "mount"
    (root / "src").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "casmi-writer.json").write_text("{}")
    (root / "casmi-overlay.json").write_text('{"mode":"ranker"}')
    (root / "sample_submission.csv").write_text(HEADER + "a,CCO\nb,CCO\n")
    out = tmp_path / "submission.csv"

    def find(name, required=True, **kwargs):
        return root / name if required else None

    def run(cmd, *, cwd, env, timeout):
        assert cwd == tree and timeout > 0
        if "-m" in cmd:
            assert "casmi.data.test_set" in cmd
            if fault == "setup":
                raise RuntimeError("convert")
            return
        assert cmd[1] == str(root / "w1.py")
        (tree / "writer/stage_a_submission.csv").write_text(RANKED)
        assert env["CASMI_LEDGER"] == str(tree / "ledger.jsonl")
        ns["note"](tree / "ledger.jsonl", "reached", "stage2")
        if fault == "writer":
            ns["note"](tree / "ledger.jsonl", "fell_back", "writer")

    def release(**kwargs):
        assert kwargs["rerun"] and kwargs["out"] == out
        assert out.read_text() == RANKED
        if fault == "stage_b":
            raise ValueError("receipt")
        src = tree / "result.csv"
        src.write_text(FINAL)
        ns["atomic_publish"](src, out, hashlib.sha256(src.read_bytes()).hexdigest(), src.stat().st_size)

    stages = Mock(side_effect=release)
    for key, value in {
        "TREE": tree,
        "WORK": tmp_path,
        "find": find,
        "verify": Mock(),
        "install_runtime": Mock(),
        "start_mirror": Mock(return_value=(None, {})),
        "mount_isomers": Mock(return_value=None),
        "harden": Mock(return_value=root / "test.parquet"),
        "mount_entropy_reference": Mock(),
        "run_bounded": run,
        "run_v8_release_stage": stages,
        "subprocess": Mock(),
    }.items():
        monkeypatch.setitem(ns, key, value)
    out.write_text("stale")
    if fault == "setup":
        with pytest.raises(RuntimeError, match="convert"):
            kernel["main"]()
        assert not out.exists()
    else:
        kernel["main"]()
        assert out.read_text() == (FINAL if fault is None else RANKED)
    assert stages.call_count == int(fault not in ("setup", "writer"))
