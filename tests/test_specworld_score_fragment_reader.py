"""Physical-scope and full-spectrum fixtures for locked fragment reader replay."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi import receipt
from casmi.chem import formula_vector
from casmi.spectra import MAX_CE_VALUES, AdductVocab
from scripts.specworld import score_fragment_reader as scoring
from scripts.specworld.read_fragment_reader import QUARTER_PANELS, _release, stage_positions
from scripts.specworld.score_fragment_reader import (
    CHECKPOINT_FORMAT, FULL_CHECKPOINT_FORMAT, PLAN_FORMAT, _scan_bank, admitted_checkpoint,
)


def test_reader_projects_the_drawings_into_signed_scan_order():
    slab = pl.DataFrame({
        "bag_id": [7, 7, 8], "qid": [10, 10, 11], "ik14": ["A", "B", "C"],
        "row": [9, 3, 4], "cell_index": [0, 1, 2],
    })
    cells = np.array([2, 0, 1, 0, 2])
    positions, selected = stage_positions(slab, cells, slab[[2, 0]])
    np.testing.assert_array_equal(positions, [0, 1, 3, 4])
    np.testing.assert_array_equal(selected, [0, 2])
    with pytest.raises(ValueError, match="differ"):
        stage_positions(slab, cells, slab[[0]].with_columns(pl.lit(100).alias("row")))


def test_reader_report_pins_the_archive_sha(tmp_path: Path):
    stamp = tmp_path / "report.json"
    receipt.write(stamp, {"format": "archive"})
    expected = receipt.file_digest(stamp)
    assert _release(tmp_path, "archive", expected["sha256"])[1] == expected
    with pytest.raises(ValueError, match="differs"):
        _release(tmp_path, "archive", "other")


def test_held_checkpoint_requires_a_completed_plateau(tmp_path: Path):
    fit = tmp_path / "manifest.json"
    receipt.write(fit, {"fold": 0})
    fit_stamp = receipt.file_digest(fit)
    checkpoint = tmp_path / "best.pt"
    saved = {"format": CHECKPOINT_FORMAT, "fold": 0, "epoch": 2, "fit_manifest": fit_stamp, "model": {}}
    torch.save(saved, checkpoint)
    result = tmp_path / "result.json"
    fields = {"format": CHECKPOINT_FORMAT, "checkpoint": receipt.file_digest(checkpoint),
              "fit_manifest": fit_stamp, "quarter_data": True, "epochs": 5}
    receipt.write(result, fields)
    with pytest.raises(ValueError, match="plateau"):
        admitted_checkpoint(checkpoint, fit)
    receipt.write(result, fields | {"endpoint": "validation_plateau"})
    assert admitted_checkpoint(checkpoint, fit)[0] == saved


def test_full_held_checkpoint_requires_a_full_v4_fit(tmp_path: Path):
    fit = tmp_path / "manifest.json"
    receipt.write(fit, {"owners": 240400})
    fit_stamp = receipt.file_digest(fit)
    checkpoint = tmp_path / "best.pt"
    saved = {"format": FULL_CHECKPOINT_FORMAT, "epoch": 2, "fit_manifest": fit_stamp, "model": {}}
    torch.save(saved, checkpoint)
    result = tmp_path / "result.json"
    fields = {"format": FULL_CHECKPOINT_FORMAT, "checkpoint": receipt.file_digest(checkpoint),
              "fit_manifest": fit_stamp, "endpoint": "validation_plateau", "epochs": 5}
    receipt.write(result, fields | {"quarter_data": True})
    with pytest.raises(ValueError, match="fit scope"):
        admitted_checkpoint(checkpoint, fit, full_v4=True)
    receipt.write(result, fields | {"full_v4": True})
    assert admitted_checkpoint(checkpoint, fit, full_v4=True)[0] == saved
    with pytest.raises(ValueError, match="fit scope"):
        admitted_checkpoint(checkpoint, fit)


def test_full_reuse_binds_existing_quarter_lanes_without_copy(tmp_path: Path, monkeypatch):
    archive = {"sha256": "abc", "bytes": 3}
    lanes = {}
    stage = {"sha256": "def", "bytes": 3}
    monkeypatch.setattr(scoring, "stage_reference", lambda _name, _report: (None, stage))
    for name in QUARTER_PANELS:
        lane = tmp_path / name
        lane.mkdir()
        data = lane / "positions.npy"
        np.save(data, np.arange(3))
        lanes[name] = {"stage": stage, "files": {data.name: receipt.file_digest(data)}}
    manifest = tmp_path / "manifest.json"
    receipt.write(manifest, {"format": PLAN_FORMAT, "v6": archive, "lanes": lanes})
    selected, ref = scoring.reused_lanes(tmp_path, {}, archive)
    assert selected == lanes
    assert ref == {"path": str(tmp_path), "manifest": receipt.file_digest(manifest)}
    data.write_bytes(b"short")
    with pytest.raises(ValueError, match="changed file extent"):
        scoring.reused_lanes(tmp_path, {}, archive)


def test_held_scan_bank_keeps_all_peaks_for_each_formula_slot():
    mz = np.r_[30.0 + np.arange(159), 193.049535]
    intensity = np.linspace(.01, 1, num=len(mz), dtype=np.float32)
    raw = SimpleNamespace(
        peak_off=np.array([0, len(mz)]), adducts=AdductVocab(["[M+H]+"]),
        adduct_id=np.array([0]), lib_id=np.array([0]), domain_id=np.array([0]),
        ce=np.zeros((1, MAX_CE_VALUES), np.float32), precursor_mz=np.array([205.]),
        peaks=lambda i: (mz, intensity),
    )
    formulas = np.stack([formula_vector({"C": 10, "H": 8, "O": 4}),
                         formula_vector({"C": 5, "H": 8, "O": 2})])
    packed, annotations = _scan_bank(raw, np.array([0, 0]), formulas, workers=1)
    np.testing.assert_array_equal(np.diff(packed.off), [len(mz), len(mz)])
    np.testing.assert_array_equal(packed.mz.reshape(2, -1), [mz, mz])
    assert not np.array_equal(annotations[:len(mz)], annotations[len(mz):])
