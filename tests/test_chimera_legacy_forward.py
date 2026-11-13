import json
from argparse import Namespace

import numpy as np
import polars as pl
import pytest

from casmi.studies import chimera_legacy_forward as legacy


def receipt(path, bindings=None, outputs=None, **metadata):
    path.write_text(json.dumps({"complete": True, "bindings": bindings or {}, "outputs": outputs or {}, **metadata}))


@pytest.mark.parametrize("stage", ["prepare-probe", "prepare-full"])
def test_prepare_keeps_exact_96_truth_blind_reference(tmp_path, monkeypatch, stage):
    original = tmp_path / "original"
    original.mkdir()
    reference = pl.DataFrame({"qid": np.repeat(np.arange(24, dtype=np.uint32), 4),
                              "ik14": [str(i) for i in range(96)], "smiles": ["C"] * 96,
                              "sd_q": [1.] * 96})
    reference.write_parquet(original / "reference.parquet")
    augmented = pl.concat([reference.select("qid", "ik14", "smiles"), pl.DataFrame({
        "qid": pl.Series([100], dtype=pl.UInt32), "ik14": ["new"], "smiles": ["CC"]})])
    augmented.write_parquet(original / "augmented_candidates.parquet")
    receipt(original / "prepare.json", outputs=legacy.bind([original / "reference.parquet", original / "augmented_candidates.parquet"]),
            limits=legacy.LIMITS, old_rows=96, old_queries=24, new_rows=1, seconds=1.)
    monkeypatch.setattr(legacy, "ORIGINAL_PREPARATION", original / "prepare.json")
    out = tmp_path / "probe"
    legacy.prepare_probe(Namespace(out=out, stage=stage))
    prepared = legacy.checked_report(out / "calibration/prepare.json")
    assert prepared["new_rows"] == (0 if stage == "prepare-probe" else 1)
    assert pl.read_parquet(out / "calibration/reference.parquet").equals(reference)
    assert pl.read_parquet(out / "calibration/augmented_candidates.parquet").equals(
        (reference.select("qid", "ik14", "smiles") if stage == "prepare-probe" else augmented).sort("qid", "ik14"))


def test_full_producer_must_match_probe_paths_content_and_workers(tmp_path):
    source = tmp_path / "archived.py"
    source.write_text("frozen producer")
    bindings = legacy.bind([source])
    probe = {"bindings": bindings, "workers": 8}
    legacy.match_probe_producer(probe, bindings, [source], 8)
    alias = tmp_path / "other.py"
    alias.write_text("frozen producer")
    with pytest.raises(ValueError, match="producer differs"):
        legacy.match_probe_producer(probe, legacy.bind([alias]), [alias], 8)
    source.write_text("changed producer")
    with pytest.raises(ValueError, match="producer differs"):
        legacy.match_probe_producer(probe, legacy.bind([source]), [source], 8)
    with pytest.raises(ValueError, match="worker setting"):
        legacy.match_probe_producer(probe, bindings, [source], 4)


@pytest.mark.parametrize("status,passed,rows", [("fail-LL-envelope", False, 96),
                                               ("density-warning-needs-review", False, 96),
                                               ("pass", True, 95)])
def test_full_dump_cannot_bypass_unchanged_gate(tmp_path, status, passed, rows):
    path = tmp_path / "comparison.json"
    receipt(path, status=status, passed=passed, limits=legacy.LIMITS, pooled={"rows": rows})
    with pytest.raises(ValueError):
        legacy.require_probe(path)


def test_query_layout_weight_descriptor_parity(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    pl.DataFrame({"qid": [1, 2], "peak_off": [0, 2], "n_peaks": [2, 1]}).write_parquet(old / "queries.parquet")
    pl.DataFrame({"qid": [2], "peak_off": [0], "n_peaks": [1]}).write_parquet(new / "queries.parquet")
    np.save(old / "w.npy", np.array([.2, .8, 1], np.float32))
    np.save(new / "w.npy", np.array([1], np.float32))
    np.save(old / "desc.npy", np.arange(12, dtype=np.float32).reshape(3, 4))
    np.save(new / "desc.npy", np.arange(8, 12, dtype=np.float32).reshape(1, 4))
    assert legacy.query_parity(old, new) == 1
    np.save(new / "w.npy", np.array([.5], np.float32))
    with pytest.raises(ValueError, match="w.npy differs"):
        legacy.query_parity(old, new)
    np.save(new / "w.npy", np.array([1], np.float64))
    with pytest.raises(ValueError, match="dtype differs"):
        legacy.query_parity(old, new)


def test_receipt_rejects_changed_input(tmp_path):
    source, report = tmp_path / "input", tmp_path / "report.json"
    source.write_text("bound source")
    receipt(report, bindings=legacy.bind([source]))
    assert legacy.checked_report(report)["complete"]
    source.write_text("changed source")
    with pytest.raises(ValueError, match="changed bound"):
        legacy.checked_report(report)
