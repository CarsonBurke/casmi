"""The merge-parity harness (scripts/inverse_architecture/step_losses.py) on the CPU: `record` keeps each step's
statistics and stops the trainer after N steps; `compare` passes bitwise-equal records, and otherwise only within the
reference's own run-to-run spread."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/inverse_architecture"))
import step_losses  # noqa: E402


def test_record_keeps_each_steps_statistics_and_stops_after_n(tmp_path, monkeypatch):
    from casmi.inverse import train

    def fake_call(self, buf):  # the step: statistics (loss, a count) summed into totals, then the step count
        self.totals += torch.tensor([buf * 0.5, 1.0, 1.0], dtype=torch.float64)

    runs = []

    def fake_main(argv):
        runs.append(argv)
        step = object.__new__(train.ContrastiveStep)
        step.totals = torch.zeros(3, dtype=torch.float64)
        for i in range(1000):
            step(i + 1)

    monkeypatch.setattr(train.ContrastiveStep, "__call__", fake_call)
    monkeypatch.setattr(train, "main", fake_main)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "cpu")
    out = tmp_path / "ref.json"
    step_losses.record(tmp_path / "config.json", out, 5, ["seed=0"])
    value = json.loads(out.read_text())
    assert value["stats"] == [[0.5 * (i + 1), 1.0, 1.0] for i in range(5)]
    assert [float.fromhex(b) for b in value["bits"][2]] == value["stats"][2]
    assert runs[0][:2] == ["--config", str(tmp_path / "config.json")] and "session_minutes=0" in runs[0]
    assert not list(tmp_path.glob(".ref-run-*"))  # the run dir is scratch
    with pytest.raises(SystemExit, match="zeroed every 100"):
        step_losses.record(tmp_path / "config.json", out, 100, [])


def _write(path: Path, stats, code="a"):
    path.write_text(json.dumps({"steps": len(stats), "config": "c", "overrides": [], "code_sha256": code,
                                "bits": [[float(v).hex() for v in row] for row in stats]}))
    return path


def test_compare_passes_bitwise_equal_records_and_otherwise_only_within_the_references_spread(tmp_path, capsys):
    ref = _write(tmp_path / "ref.json", [[1.0, 2.0], [1.5, 2.0]])
    same = _write(tmp_path / "same.json", [[1.0, 2.0], [1.5, 2.0]], code="b")
    step_losses.compare(ref, same, None, 4.0)
    assert "PASS: bitwise equal" in capsys.readouterr().out
    near = _write(tmp_path / "near.json", [[1.0, 2.0], [1.5 * (1 + 2e-7), 2.0]], code="b")
    with pytest.raises(SystemExit, match="no repeat"):
        step_losses.compare(ref, near, None, 4.0)
    repeat = _write(tmp_path / "repeat.json", [[1.0, 2.0], [1.5 * (1 + 1e-7), 2.0]])
    step_losses.compare(ref, near, repeat, 4.0)
    assert "PASS: within 4.0 times" in capsys.readouterr().out
    far = _write(tmp_path / "far.json", [[1.0, 2.0], [1.5 * (1 + 1e-5), 2.0]], code="b")
    with pytest.raises(SystemExit, match="FAIL: the candidate differs"):
        step_losses.compare(ref, far, repeat, 4.0)
    other = tmp_path / "other.json"
    other.write_text(json.dumps(json.loads(same.read_text()) | {"config": "d"}))
    with pytest.raises(SystemExit, match="other configs"):
        step_losses.compare(ref, other, None, 4.0)
