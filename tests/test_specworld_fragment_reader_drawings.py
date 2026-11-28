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
