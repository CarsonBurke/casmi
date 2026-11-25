import numpy as np
import polars as pl
import pytest

from casmi.compile_cache import grant
from casmi.e2s.kgroups import records
from casmi.e2s.kpack import PackedStore, pack_store
from casmi.molstore import MolStore, mol_cache
from scripts.iso_rag import topology_site_batch
from scripts.iso_rag.topology_wide import certify_sites


@pytest.fixture
def native_pairs(tmp_path):
    draws = ["OC(=O)CCCC", "NC(=O)CCCC"]
    native = records(pl.Series(draws), workers=1)
    indices = pl.DataFrame({"smiles": draws}).join(native, on="smiles", maintain_order="left")["idx"]
    cache = MolStore(mol_cache())
    path = tmp_path / "packed"
    pack_store([(cache, idx) for idx in indices], path, threads=1)
    pairs = [
        (100 + idx, 24, 0, draws[0], "OC(=O)" + "C" * length)
        for idx, length in enumerate(range(1, 11))
    ] + [
        (7, 9, 0, draws[0], "OC(=O)CCC"),
        (3, 11, 1, draws[1], "NC(=O)CCC"),
        (5, 5, 1, draws[1], "O"),
        (9, 5, 1, draws[1], "O"),
    ]
    selected = pl.DataFrame(pairs[::-1], schema=("cell", "rank", "row", "smiles", "ref_draw"), orient="row")
    return path, selected


def test_site_batch_deduplicates_native_pairs_and_restores_all_slots(native_pairs, monkeypatch):
    path, selected = native_pairs
    expected = certify_sites(selected, PackedStore(path))
    seen = []
    mapper = topology_site_batch.pack_sites

    def count_pairs(witnesses, *args):
        seen.extend(witnesses.select("row", "smiles", "ref_draw").iter_rows())
        return mapper(witnesses, *args)

    monkeypatch.setattr(topology_site_batch, "pack_sites", count_pairs)
    actual = topology_site_batch.certify_parallel(selected, path, workers=1)
    assert actual[0].equals(expected[0])
    for got, want in zip(actual[1:], expected[1:], strict=True):
        np.testing.assert_array_equal(got, want)
    assert len(seen) == len(set(seen)) == selected.height - 2
    assert 7 in actual[0]["cell"].to_list()
    assert 102 in actual[0]["cell"].to_list()
    assert not actual[0]["cell"].is_in([5, 9]).any()


@pytest.mark.slow(reason="starts two real forkserver workers and opens their packed graph maps")
@pytest.mark.skipif(grant() < 2, reason="needs two admitted CPU workers")
def test_site_batch_parallel_matches_serial_packed_store(native_pairs):
    path, selected = native_pairs
    expected = topology_site_batch.certify_parallel(selected, path, workers=1)
    actual = topology_site_batch.certify_parallel(selected, path, workers=2)
    assert actual[0].equals(expected[0])
    for got, want in zip(actual[1:], expected[1:], strict=True):
        np.testing.assert_array_equal(got, want)
