from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.iso_rag import retrieve


class _Store:
    def __init__(self, path, owners, libraries, *, adduct=None):
        self.path = Path(path)
        self.mol_id = np.asarray(owners, dtype=np.int64)
        self.lib_id = np.asarray(libraries, dtype=np.int64)
        self.adducts = SimpleNamespace(names=("[M+H]+", "[M+Na]+"))
        self.adduct_id = np.zeros(len(self.mol_id), dtype=np.int64) if adduct is None else np.array(adduct)
        self.precursor_mz = np.full(len(self.mol_id), 200.0)
        self.high_res = np.ones(len(self.mol_id), dtype=bool)
        self.meta = pl.DataFrame({"lib": [f"collection{value}" for value in libraries],
                                  "mode": ["positive"] * len(owners)})

    def __len__(self):
        return len(self.mol_id)


@pytest.fixture
def native():
    bags = pl.DataFrame({"bag_id": [9, 3, 4, 8], "spectra": [[0, 1], [0, 1], [1, 0], []],
                         "bag_has_truth": [False, True, True, False], "truth_key": ["ignore"] * 4})
    copies = pl.DataFrame({"bag_id": [3, 4, 8, 9], "exclude_spectra": [[1], [8], [], [8]]})
    query = _Store("query", [10, 10], [3, 3])
    refs = _Store("refs", range(100, 109), [2, 2, 3, 2, 2, 2, 2, 2, 2], adduct=[0, 0, 0, 0, 0, 0, 0, 1, 0])
    structures = pl.DataFrame({"mol_id": refs.mol_id,
                               "metric_key": [key * 14 for key in "ABCADFGHI"], "formula": ["C2H6"] * 9})
    return bags, copies, query, refs, object(), structures


def test_paired_present_and_absent_use_same_blind_donors_and_union_copy_veto(native, monkeypatch):
    _, _, _, lib, index, _ = native
    called = []

    def synthetic_search(queries, qstore, bound_index, **settings):
        assert bound_index is index and settings["rows"] and settings["query_rows"]
        assert queries.columns == ["qid", "spectra", "exclude_spectra"]
        assert queries["spectra"].to_list() == [[0, 1], [1, 0]]
        assert queries["exclude_spectra"].to_list() == [[1, 8], [8]]
        assert settings["exclude_index_rows"].tolist() == [4, 5, 6]
        called.append(True)
        choices = [(.9, 2), (.7, 7), (.8, 3), (.8, 0), (.93, 5), (.97, 8), (.99, 1)]
        rows = []
        for qid, scans, banned in queries.iter_rows():
            for sim, row in choices:
                if row not in banned and row not in settings["exclude_index_rows"]:
                    rows.append((qid, lib.mol_id[row], sim, row, scans[0]))
        return pl.DataFrame(rows, schema=["qid", "mol_id", "sim", "lib_row", "query_row"], orient="row")

    monkeypatch.setattr(retrieve, "search_analogs", synthetic_search)
    out = retrieve.retrieve_donors(*native, allowed_rows=[0, 1, 2, 3, 7, 8], exact_rows=[0, 2, 7], width=3)
    assert called == [True]
    kept = out.filter(pl.col("bag_id") == 3)
    assert kept.equals(out.filter(pl.col("bag_id") == 9).with_columns(bag_id=pl.lit(3, dtype=pl.Int64)))
    assert kept["lib_row"].to_list() == [2, 0, 7]
    assert kept["rank"].to_list() == [0, 1, 2]
    assert kept["exact_eligible"].to_list() == [False, True, False]
    assert not out["lib_row"].is_in([4, 5, 6, 8]).any()
    assert 8 not in out["bag_id"]


@pytest.mark.parametrize("ref_row,error", [(1, "excluded or unbound"), (5, "unauthorized row")])
def test_retrieval_refuses_prohibited_physical_hits(native, monkeypatch, ref_row, error):
    def illegal_search(*_args, **_settings):
        return pl.DataFrame({"qid": [0], "mol_id": [100 + ref_row], "sim": [.99],
                             "lib_row": [ref_row], "query_row": [0]})

    monkeypatch.setattr(retrieve, "search_analogs", illegal_search)
    with pytest.raises(ValueError, match=error):
        retrieve.retrieve_donors(*native, allowed_rows=[0, 1, 2], exact_rows=[0])


def test_complete_copy_receipts_are_required_and_empty_lane_does_not_search(native, monkeypatch):
    bags, copies, *stores = native

    def unexpected(*_args, **_settings):
        pytest.fail("the incomplete or empty lane should never reach the entropy index")

    monkeypatch.setattr(retrieve, "search_analogs", unexpected)
    with pytest.raises(ValueError, match="exactly one signed"):
        retrieve.retrieve_donors(bags, copies.head(3), *stores, allowed_rows=[0], exact_rows=[0])
    empty = retrieve.retrieve_donors(*native, allowed_rows=[], exact_rows=[])
    assert empty.is_empty() and "exact_eligible" in empty.columns


def test_exact_lane_uses_collection_names_and_carrier_corrected_precursors(native, monkeypatch):
    _, _, query, refs, *_ = native
    refs.precursor_mz[7] = query.precursor_mz[0] + 21.98194
    refs.lib_id[7] = query.lib_id[0]  # store-local integer codes collide

    def search(queries, *_args, **_settings):
        return pl.DataFrame({"qid": queries["qid"], "mol_id": [107] * queries.height,
                             "sim": [.8] * queries.height, "lib_row": [7] * queries.height,
                             "query_row": queries["spectra"].list.first()})

    monkeypatch.setattr(retrieve, "search_analogs", search)
    options = {"allowed_rows": [7], "exact_rows": [7]}
    assert not retrieve.retrieve_donors(*native, **options)["exact_eligible"].any()
    assert retrieve.retrieve_donors(*native, **options, cross_adduct=True)["exact_eligible"].all()
    refs.meta = refs.meta.with_columns(mode=pl.lit("negative"))
    assert not retrieve.retrieve_donors(*native, **options, cross_adduct=True)["exact_eligible"].any()
