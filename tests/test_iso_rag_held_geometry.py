from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.e2s.ktrain import keys_of
from scripts.iso_rag import held_geometry


@pytest.fixture
def roster():
    reserved = pl.DataFrame({
        "qid": [0, 1], "lane": ["selection", "calibration"], "spectra": [[1, 2], [3]],
        "metric_key": ["T" * 14, "U" * 14], "formula": ["C3H6", "C4H8"],
    })
    bags = (reserved.rename({"metric_key": "truth_key", "formula": "truth_formula"})
            .join(pl.DataFrame({"variant": ["primary", "absent"]}), how="cross")
            .with_row_index("bag_id").with_columns(bag_has_truth=pl.col("variant") == "primary"))
    candidates = pl.DataFrame({
        "bag_id": [0, 0, 1, 1, 2], "qid": [0, 0, 0, 0, 1],
        "ik14": ["R" * 14, "T" * 14, "R" * 14, "S" * 14, "U" * 14],
        "key": ["R" * 14, "T" * 14, "R" * 14, "S" * 14, "U" * 14],
        "formula": ["C3H6"] * 4 + ["C4H8"], "rank": [0, 1, 0, 1, 0],
        "smiles": ["r", "t", "r", "s", "u"], "row": [0, 1, 0, 2, 3],
        "ok": [True] * 5, "is_true": [False, True, False, False, True],
    }).with_columns(pl.col("bag_id").cast(pl.UInt32))
    return reserved, bags, candidates


def test_slate_binds_roles_and_twins_to_the_certified_physical_scans(roster):
    reserved, bags, candidates = roster
    held_geometry.bind_slate(bags, candidates, reserved)
    changed = bags.with_columns(spectra=pl.when(pl.col("bag_id") == 1).then(pl.lit([4])).otherwise(pl.col("spectra")))
    with pytest.raises(ValueError, match="certified split or physical acquisition roster"):
        held_geometry.bind_slate(changed, candidates, reserved)


def test_held_candidates_cannot_use_any_reserved_key_as_a_rival(roster):
    reserved, bags, candidates = roster
    changed = candidates.with_columns(key=pl.when(pl.col("key") == "S" * 14).then(pl.lit("U" * 14)).otherwise(pl.col("key")))
    with pytest.raises(ValueError, match="another query, formula or truth label"):
        held_geometry.bind_slate(bags, changed, reserved)


def test_each_twin_keeps_its_denominator_and_shared_physics_is_counted_once(roster):
    _, bags, candidates = roster
    bags, coverage = held_geometry.admitted_bags(bags, np.array([True, False, True, True]))
    assert bags["spectra"].to_list() == [[2], [2], [3], [3]]
    report = held_geometry.pack_coverage(bags, candidates, coverage)
    assert report["source_spectra"].to_list() == [[1, 2], [1, 2], [3], [3]]
    assert report["unsupported_spectra"].to_list() == [[1], [1], [], []]
    assert report["paired_eligible"].to_list() == [True, True, False, False]
    np.testing.assert_array_equal(
        held_geometry.physical_keys(candidates, bags), keys_of(np.arange(4), np.array([2, 2, 2, 3])),
    )


def test_live_twin_width_mismatch_is_excluded_from_paired_reads(roster):
    _, bags, candidates = roster
    bags, coverage = held_geometry.admitted_bags(bags, np.ones(4, dtype=bool))
    changed = candidates.with_columns(ok=pl.col("row") != 2)
    report = held_geometry.pack_coverage(bags, changed, coverage)
    assert report["native_candidates"].to_list() == [2, 1, 1, 0]
    assert report["paired_eligible"].to_list() == [False] * 4


def test_count_reuse_refuses_a_changed_native_projection(tmp_path, monkeypatch):
    (tmp_path / "build.json").write_text("{}\n")
    manifest = {"format": held_geometry.FORMAT, "adducts": ["[M+H]+"],
                "file_identity": {"build.json": held_geometry.file_identity(tmp_path / "build.json")}}
    receipt.write(tmp_path / "manifest.json", manifest)
    path = tmp_path / "edges.npz"
    path.write_bytes(b"counted edges")
    result = {"manifest": receipt.file_digest(tmp_path / "manifest.json"), "output": receipt.file_digest(path),
              "basis": held_geometry.count_basis(tmp_path, tuple(manifest["adducts"]))}
    receipt.write(tmp_path / "count.json", result)
    monkeypatch.setattr(held_geometry, "CountInputs", SimpleNamespace())
    assert held_geometry.count(tmp_path) == result
    (tmp_path / "build.json").write_text("{\"changed\":true}\n")
    with pytest.raises(ValueError, match="native geometry changed"):
        held_geometry.count(tmp_path)


def test_prepare_projects_model_input_and_separate_labels_for_each_twin(roster, tmp_path, monkeypatch):
    reserved, bags, candidates = roster
    selection, slate, impact = (tmp_path / name for name in ("selection", "held-roster", "fit-impact"))
    for directory in (selection, slate, impact):
        directory.mkdir()
    raw = tmp_path / "corpus"
    raw.mkdir()
    for name in held_geometry.STORE_FILES:
        (raw / name).write_bytes(b"fixture")
    reserved.write_parquet(selection / "roster.parquet")
    receipt.write(selection / "manifest.json", {"format": "iso-rag-selection-v1",
                                                 "outputs": {"roster.parquet": receipt.file_digest(selection / "roster.parquet")}})
    receipt.write(impact / "manifest.json", {"counts": {"selection_issued_witnesses": 0}})
    bags.write_parquet(slate / "bags.parquet")
    candidates.drop("row").write_parquet(slate / "lists_s3.parquet")
    receipt.write(slate / "manifest.json", {
        "format": "iso-rag-held-roster-v1",
        "inputs": {"selection": receipt.file_digest(selection / "manifest.json"),
                   "selection_roster": receipt.file_digest(selection / "roster.parquet"),
                   "fit_impact": receipt.file_digest(impact / "manifest.json")},
        "outputs": {f.name: receipt.file_digest(f) for f in slate.glob("*.parquet")},
    })

    spectra = SimpleNamespace(path=raw, peak_off=np.arange(5), adducts=SimpleNamespace(names=["[M+H]+"]))
    monkeypatch.setattr(held_geometry, "bind_raw", lambda *args: (spectra, {}))
    monkeypatch.setattr(held_geometry, "readable_spectra", lambda *a, **k: np.ones(4, dtype=bool))

    class TinyPacked:
        def save(self, out):
            out.mkdir()
            for name in held_geometry.SPECTRA_INPUTS:
                (out / name).write_bytes(b"fixture")

    def prepare_table(t, q, *args, **kwargs):
        assert t["qid"].to_list() == [0, 0, 1, 1, 2]
        assert q["qid"].to_list() == [0, 1, 2, 3]
        assert "is_true" not in t.columns
        native = t.drop("smiles").with_columns(candidates["row"], candidates["ok"])
        return SimpleNamespace(t=native, q=q, mols=None, rows=np.arange(4), spectra=TinyPacked(), summary={})

    def pack_store(refs, out, **kwargs):
        out.mkdir()
        receipt.write(out / "packed.json", {"molecules": len(refs)})

    monkeypatch.setattr(held_geometry, "prepare_table", prepare_table)
    monkeypatch.setattr(held_geometry, "pack_store", pack_store)
    monkeypatch.setattr(held_geometry, "PackedStore", lambda path: None)
    monkeypatch.setattr(held_geometry, "PackedSpectra", SimpleNamespace(load=lambda path: None))
    monkeypatch.setattr(held_geometry, "_check_spectra", lambda *args: None)
    monkeypatch.setattr(held_geometry, "store_peak_counts", lambda *args: np.ones(4, dtype=np.uint32))
    monkeypatch.setattr(held_geometry, "stage_missing", lambda *args: {"batches": 1})
    stage, target = tmp_path / "stage", tmp_path / "held-native"
    report = held_geometry.prepare(tmp_path, selection, slate, stage, target)
    assert report["bags"] == 4
    assert report["missing_keys"] == 7
    assert report["stores"]["graph"]["path"] == str(target / "packed")
    assert report["outputs"]["lists_s3.parquet"] == receipt.file_digest(stage / "lists_s3.parquet")
    assert pl.read_parquet(stage / "lists_s3.parquet")["is_true"].to_list() == candidates["is_true"].to_list()
