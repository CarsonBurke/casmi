from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.aligned.pack import ROLE_TRAIN
from casmi.denovo.tokens import Vocab
from casmi.e2s.isomers import COCONUT, IsomerStore
from casmi.inverse.annotate import formula_counts
from scripts.editsearch.c3_mixed_pack import (
    CATALOGUE,
    ISOMERS,
    LIB_META,
    RAG,
    SLOT_FIELDS,
    assemble_slots,
    catalogue_slots,
    frozen_catalogue_lane,
    measured_slots,
    query_rows,
    stage,
)


def test_parent_lanes_preserve_catalogue_guard_holes_and_measured_first():
    keys = [c * 14 for c in "ABCDE"]
    q = pl.DataFrame({"qid": [23], "pack_mol": pl.Series([2], dtype=pl.UInt32), "formula": ["C3H8O"],
                      "metric_key": [keys[0]]})
    pool = pl.DataFrame({"formula": ["C3H8O"] * 5 + ["C3H6O"], "isomer_row": [1, 3, 6, 9, 11, 0],
                         "metric_key": [*keys, "Z" * 14]})
    lane = frozen_catalogue_lane(pool, q, pl.Series([keys[2]]))
    assert lane.select("isomer_row", "slot").rows() == [(3, 1), (9, 3)]
    db = lane.with_columns(parent=pl.col("isomer_row").cast(pl.Int32)).select(*SLOT_FIELDS)
    measured = pl.DataFrame([(2, 0, 251, keys[1]), (2, 3, 252, "F" * 14)], schema=SLOT_FIELDS, orient="row")
    slots, kinds = assemble_slots(3, measured, db)
    assert slots[2].tolist() == [[251, -1, -1, 252], [-1, 3, -1, 9], [251, -1, -1, -1]]
    assert kinds[2].tolist() == [[1, 0, 0, 1], [0, 2, 0, 2], [1, 0, 0, 0]]
    assert (slots[:2] == -1).all()


def test_query_rows_are_indexed_by_signed_owner_with_original_acquisition_order():
    queries = pl.DataFrame({"pack_mol": [3, 1], "fit_dev": [False, True], "spectra": [[5, 2], [13]],
                            "wpack_rows": [[7, 4], [9]]})
    role, off, rows = query_rows(queries, 5)
    assert role.tolist() == [0, 2, 0, 1, 0]
    assert off.tolist() == [0, 0, 1, 1, 3, 3]
    assert rows.tolist() == [9, 7, 4]


def test_missing_signed_out_of_fold_pmi_fails_before_opening_artifacts(tmp_path):
    with pytest.raises(ValueError, match="owner-disjoint out-of-fold"):
        stage(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, "pmi", 9, 128, 1)


def test_catalogue_token_failure_leaves_signed_rank_and_physical_row(tmp_path, monkeypatch):
    source = tmp_path / CATALOGUE
    source.parent.mkdir(parents=True)
    isomers_path = tmp_path / ISOMERS
    isomers_path.mkdir(parents=True)
    (isomers_path / "meta.json").write_text("{}")
    rows, smiles = [0, 1], ["COC", "CCO"]
    catalogue = pl.DataFrame({"isomer_row": rows, "formula": ["C2H6O"] * 2,
                             "metric_key": ["A" * 14, "B" * 14], "smiles": smiles, "flags": [COCONUT] * 2})
    parquet = source.parent / "np-catalogue.parquet"
    catalogue.write_parquet(parquet)
    guard = {"bytes": 10, "sha256": "guard"}
    receipt.write(source, {"format": 2, "catalogue": "generation", "inputs": {"guard": guard},
                           "outputs": {parquet.name: receipt.file_digest(parquet)}})

    class Store:
        meta = {"build": "generation"}
        path = isomers_path
        ident = np.arange(2)
        flags = np.full(2, COCONUT)
        group_formula = formula_counts(["C2H6O"])

        def __len__(self):
            return 2

        def smiles(self, selected):
            return [smiles[i] for i in selected]

        def group_of(self, selected):
            return np.zeros_like(selected)

    monkeypatch.setattr(IsomerStore, "open", lambda *args, **kwargs: Store())
    q = pl.DataFrame({"qid": [5], "pack_mol": [4], "formula": ["C2H6O"], "metric_key": ["Z" * 14]})
    with pytest.raises(ValueError, match="different joint fit guard"):
        catalogue_slots(tmp_path, {}, q, pl.Series([], dtype=pl.String), Vocab.build({"C", "O"}), 5, 1)
    lane, arrays, _ = catalogue_slots(tmp_path, guard, q, pl.Series(["A" * 14]), Vocab.build({"C", "O"}), 5, 1)
    assert lane.select("slot", "parent", "isomer_row").rows() == [(1, 0, 1)]
    assert arrays["db_off"].tolist() == [0, 5]
    assert arrays["db_catalogue_row"].tolist() == [1]
    lane, arrays, _ = catalogue_slots(tmp_path, guard, q, pl.Series(["A" * 14]), Vocab.build({"C", "O"}), 4, 1)
    assert lane.is_empty()
    assert arrays["db_off"].tolist() == [0]


def test_measured_rejects_a_carrier_with_a_reserved_acquisition(tmp_path):
    data, pack, bank = (tmp_path / name for name in ("data", "pack", "bank"))
    source = data / RAG / "fit-input/input.json"
    ref_meta = data / LIB_META
    source.parent.mkdir(parents=True)
    ref_meta.parent.mkdir(parents=True)
    pack.mkdir()
    bank.mkdir()
    meta = pl.DataFrame({"mol_id": [41, 50, 69, 50]})
    meta.write_parquet(ref_meta)
    keys = [c * 14 for c in "ABCD"]
    owners = pl.DataFrame({"mol_id": [41, 50, 69], "formula": ["CH4"] * 3, "train": [True] * 3, "canonical": [True] * 3})
    owners.write_parquet(pack / "molecules.parquet")
    pl.DataFrame({"mol": [0, 1, 2, 1], "spec_id": [0, 1, 2, 3]}).write_parquet(pack / "spectra.parquet")
    pl.DataFrame({"mol_id": [50, 69], "metric_key": keys[1:3], "formula": ["CH4", "CH4"],
                  "smiles": ["A", "B"]}).write_parquet(source.parent / "reference_structures.parquet")
    pl.DataFrame({"bag_id": pl.Series([1, 1], dtype=pl.UInt32), "lib_row": [1, 2], "key": keys[1:3],
                  "formula": ["CH4", "CH4"], "rank": [0, 1], "exact_eligible": [False, False],
                  "query_row": [0, 0], "sim": [.85, .75]}).write_parquet(source.parent / "donors.parquet")
    stamp = receipt.file_digest(ref_meta)
    receipt.write(source, {"stores": {s: {"files": {"meta.parquet": stamp}} for s in ("reference_store", "query_store")},
                           "outputs": {p.name: receipt.file_digest(p) for p in source.parent.iterdir()}})
    native = SimpleNamespace(inputs={"iso_rag_input": receipt.file_digest(source)}, meta=meta["mol_id"],
                             meta_path=ref_meta, copies=np.array([0, 1, 2, 3]), fit=np.arange(4),
                             blocked_owners=np.empty(0, np.int64), mols=pack / "molecules.parquet",
                             atlas=owners.select("mol_id").with_columns(metric_key=pl.Series(keys[:3])),
                             roles=np.full(4, ROLE_TRAIN, np.uint8))
    queries = pl.DataFrame({"bag_id": pl.Series([1], dtype=pl.UInt32), "qid": [41], "pack_mol": [0],
                            "spectra": [[0]], "metric_key": [keys[0]]})
    np.save(bank / "clean_lib.npy", np.ones(3, bool))
    np.save(bank / "m_canon_len.npy", np.ones(3, np.int16))
    actual, scans, _ = measured_slots(data, pack, bank, native, queries, pl.Series([keys[3]]), np.array([3]), 128)
    assert actual.select("slot", "parent", "query_row", "lib_row").rows() == [(1, 2, 0, 2)]
    assert scans.select("pack_mol", "spectra").rows() == [(2, 2)]


def test_historical_pmi_is_withheld_from_default_held_context(tmp_path):
    from scripts.editsearch.c3_mixed_held import FORMAT, open_context

    receipt.write(tmp_path / "meta.json", {"config": {"format": FORMAT, "db_source": "pmi"}})
    for arm in ("db", "mixed"):
        with pytest.raises(ValueError, match="exposed retriever"):
            open_context(tmp_path, tmp_path, arm)


def test_admitted_pmi_lane_preserves_physical_rank_holes_and_vetoes():
    from scripts.editsearch.c3_mixed_pack import native_pmi_lane

    cat = pl.DataFrame({"isomer_row": [10, 12], "formula": ["C2H6O", "C2H6O"],
                        "metric_key": ["A" * 14, "B" * 14], "smiles": ["COC", "CCO"], "flags": [1, 1]})
    q = pl.DataFrame({"qid": [13], "pack_mol": [2], "formula": ["C2H6O"], "metric_key": ["C" * 14]})
    ranks = cat.drop("flags").with_columns(qid=pl.lit(13, pl.Int64), slot=pl.Series([1, 3], dtype=pl.UInt8),
                                           score=pl.Series([2.0, 1.0]))
    empty = pl.Series([], dtype=pl.String)
    found = native_pmi_lane(cat, q, empty, ranks)
    assert found.select("slot", "isomer_row").rows() == [(1, 10), (3, 12)]
    with pytest.raises(ValueError, match="exact-key guard"):
        native_pmi_lane(cat, q, pl.Series(["A" * 14]), ranks)
    with pytest.raises(ValueError, match="exact-key guard"):
        native_pmi_lane(cat, q, empty, ranks.with_columns(smiles=pl.lit("CO")))
    with pytest.raises(ValueError, match="exact-key guard"):
        native_pmi_lane(cat, q.with_columns(metric_key=pl.lit("A" * 14)), empty, ranks)
