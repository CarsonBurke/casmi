import json

import pyarrow as pa
import pytest
import torch

from scripts.bench import stage_inverse_batches as stage


def test_global_ordinal_switches_native_epoch_and_retains_offset(tmp_path, monkeypatch):
    class NativeStub:
        def plan(self, batch):
            return self.epoch, batch

        def build(self, epoch, batch):
            return torch.tensor([epoch, batch % 256], dtype=torch.uint8)

    monkeypatch.setattr(stage, "low_priority", lambda: None)
    monkeypatch.setattr(stage.os, "getpriority", lambda *_: 19)
    monkeypatch.setattr(stage, "_WRITER", {})
    stage.init_worker(NativeStub(), {"epoch_batches": 961, "batch_bytes": 2}, {})
    for step, expected in ((960, b"\x00\xc0"), (961, b"\x01\x00"), (962, b"\x01\x01")):
        name, entry, _, _ = stage.stage_one((step, tmp_path, True))
        actual = pa.decompress((tmp_path / name).read_bytes(), decompressed_size=2, codec="lz4")
        assert actual.to_pybytes() == expected
        assert entry["round_trip"] is True


def test_growth_keeps_frozen_prefix_and_refuses_mutated_part(tmp_path):
    (tmp_path / "parts").mkdir()
    (tmp_path / "snapshots").mkdir()
    state = {"qualification": {"sha256": "fixture"}, "start_step": 8, "stop_step": 8,
             "chunks": [], "outputs": {}, "batch_count": 0, "total_bytes": 0}
    for step in (8, 9):
        part = stage.part_directory(tmp_path, step, step + 1)
        part.mkdir()
        name = f"{step:08d}.lz4"
        (part / name).write_bytes(b"part")
        stage.write_durable(part / "manifest.json", {
            "qualification": state["qualification"], "start_step": step, "stop_step": step + 1,
            "batch_count": 1, "total_bytes": 4,
            "outputs": {name: {"bytes": 4, "stat": stage.file_stat(part / name)}},
        })
        stage.extend_prefix(state, tmp_path, part, step + 1)
        stage.publish_prefix(state, tmp_path)
        if step == 8:
            earlier = (tmp_path / "snapshots/00000009.json").read_bytes()
    assert (tmp_path / "snapshots/00000009.json").read_bytes() == earlier
    assert set(json.loads(earlier)["outputs"]) == {"00000008.lz4"}
    assert json.loads((tmp_path / "manifest.json").read_bytes())["batch_count"] == 2
    (part / name).write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        stage.check_part(part, state, 9, 10)
