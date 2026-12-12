from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.e2s.kpack import PackedStore, append_records, pack_store
from casmi.molstore import _columns, process_smiles
from scripts.specworld import prepare_fragment_reader_drawings as prep
from scripts.specworld.prepare_fragment_reader_drawings import choose_proposals


def test_proposal_bank_keeps_catalogue_head_tail_and_source_overlap():
    negatives = pl.DataFrame({
        "qid": [2] * 41 + [4] * 3,
        "source_flags": [1] * 39 + [3, 4, 1, 2, 4],
        "catalogue_rank": [*range(1, 41), None, 1, None, None],
        "writer_rank": [None] * 39 + [1, None, None, 1, None],
        "edit_moves": [None] * 40 + [1, None, None, 2],
    })
    rows = choose_proposals(negatives, (4, 3, 3))
    assert rows["position"].to_list() == [0, 1, 32, 33, 39, 40, 41, 42, 43]
    assert rows["source_flags"].to_list() == [1, 1, 1, 1, 3, 4, 1, 2, 4]

    bad = negatives.with_columns(pl.lit(None).cast(pl.Int64).alias("writer_rank"))
    with pytest.raises(ValueError, match="sealed writer proposal has no source-native rank"):
        choose_proposals(bad, (4, 3, 3))


def test_native_bank_roundtrip_keeps_exact_proposal_offsets_and_keys(tmp_path, monkeypatch):
    packed = tmp_path / "native" / "packed"
    names = ["CCCO", "CC(C)O", "CCOC"]
    pack_store([], packed, threads=1)
    append_records(packed, [_columns([process_smiles(s) for s in names])], threads=1)
    pl.DataFrame({"smiles": names[:1], "row": [0]}).write_parquet(packed.parent / "smiles.parquet")
    pl.DataFrame({"smiles": names[1:], "row": [1, 2]}).write_parquet(packed.parent / "pool.parquet")
    truth = pl.DataFrame({"mol_id": [7], "row": [0], "key": ["AAAAAAAAAAAAAA"], "spectra": [[16, 17]]})
    source = SimpleNamespace(packed=packed, members=truth, binding={"packed_rows": "test"})
    owners = pl.DataFrame({"qid": [7], "truth_key": ["AAAAAAAAAAAAAA"]})
    negatives = pl.DataFrame({"qid": [7, 7], "smiles": names[1:], "metric_key": ["BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
                              "source_flags": [3, 4], "catalogue_rank": [1, None], "writer_rank": [1, None],
                              "edit_moves": [None, 1]})
    roster = SimpleNamespace(owners=owners, negatives=negatives, binding={"manifest": "test"})
    monkeypatch.setattr(prep, "open_signed_fit", lambda **_: source)
    monkeypatch.setattr(prep, "open_fold", lambda *_: roster)
    monkeypatch.setattr(prep, "load_truth_repairs", lambda *_: (PackedStore(packed), {}, {"format": "test"}))
    target = tmp_path / "drawings"
    result = prep.build(target, tmp_path / "roster", tmp_path / "overflow", (4, 3, 3))
    receipt.write(target / "manifest.json", result)
    bank = prep.open_drawings(target)
    assert len(bank.store) == 3
    assert not bank.proposal_rows.flags.writeable
    assert bank.offsets.tolist() == [0, 2]
    assert bank.proposal_keys.tolist() == [b"BBBBBBBBBBBBBB", b"CCCCCCCCCCCCCC"]
    np.testing.assert_array_equal(bank.proposal_rows, [1, 2])
    assert result["right_acquisitions"] == 2


def test_later_fold_copies_sealed_proposal_repairs_instead_of_enumerating(tmp_path, monkeypatch):
    packed = tmp_path / "native" / "packed"
    names = ["CCCO", "CC(C)O", "CCOC"]
    pack_store([], packed, threads=1)
    append_records(packed, [_columns([process_smiles(s) for s in names])], threads=1)
    pl.DataFrame({"smiles": names[:1], "row": [0]}).write_parquet(packed.parent / "smiles.parquet")
    pl.DataFrame({"smiles": names[1:], "row": [1, 2]}).write_parquet(packed.parent / "pool.parquet")
    native = PackedStore(packed)
    native.status = np.array([0, 0, 1], np.int8)  # the native CCOC row used fewer cuts
    real_store = prep.PackedStore
    monkeypatch.setattr(prep, "PackedStore", lambda path: native if path == packed else real_store(path))
    truth = pl.DataFrame({"mol_id": [7], "row": [0], "key": ["AAAAAAAAAAAAAA"], "spectra": [[16]]})
    source = SimpleNamespace(packed=packed, members=truth, binding={"packed_rows": "test"})
    negatives = pl.DataFrame({"qid": [7, 7], "smiles": names[1:], "metric_key": ["BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
                              "source_flags": [3, 4], "catalogue_rank": [1, None], "writer_rank": [1, None],
                              "edit_moves": [None, 1]})
    roster = SimpleNamespace(owners=pl.DataFrame({"qid": [7], "truth_key": ["AAAAAAAAAAAAAA"]}),
                             negatives=negatives, binding={"manifest": "test"})
    previous = prep.RepairedDrawings(real_store(packed), pl.DataFrame({"smiles": ["CCOC"], "row": [2]}), {"id": 1})
    seen = []
    monkeypatch.setattr(prep, "open_signed_fit", lambda **_: source)
    monkeypatch.setattr(prep, "open_fold", lambda _data, _path, fold: seen.append(fold) or roster)
    monkeypatch.setattr(prep, "load_truth_repairs", lambda *_: (real_store(packed), {}, {"format": "test"}))
    monkeypatch.setattr(prep, "previous_repairs", lambda *_: previous)
    monkeypatch.setattr(prep, "exact_proposal_repairs", lambda *_: pytest.fail("a sealed repair was re-enumerated"))
    bank = tmp_path / "quarter"
    bank.mkdir()
    (bank / "manifest.json").write_text('{"fold": 0}')
    target = tmp_path / "drawings"
    result = prep.build(target, tmp_path / "roster" / "fold-2", tmp_path / "overflow", (4, 3, 3), fold=2, reuse=(bank,))
    assert seen == [2]
    assert result["format"] == prep.FULL_FORMAT and result["fold"] == 2
    assert result["reused_repairs"] == [{"bank": {"id": 1}, "drawings": 1}]
    receipt.write(target / "manifest.json", result)
    drawn = prep.open_drawings(target, fold=2)
    assert len(drawn.store) == 3 and not np.any(drawn.store.status)
    with pytest.raises(ValueError, match="invalid fragment reader training drawings"):
        prep.open_drawings(target, fold=1)
