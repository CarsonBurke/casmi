import hashlib
import json
from unittest.mock import Mock

import pytest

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

