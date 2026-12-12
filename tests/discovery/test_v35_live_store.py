"""Exercise real private metric-key, molecule-record and reader paths on tiny draws."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from test_v35_live_roster import _issuer, scans

from casmi.cache import KeyedStore
from casmi.chem import ELEMENT_INDEX
from casmi.molstore import MolStore
from scripts.discovery import direct_issue as direct
from scripts.discovery.live_inverse import Observation
from scripts.v34.raw_reader import RawReader
from scripts.v35.live_reader import LiveReader
from scripts.v35.live_store import LiveStore


def issue(store, *spellings, reader=None, claim=None):
    def query(rows, **kwargs):
        s = spellings[rows[0]["spectrum_id"]]
        key = claim or store.key_of(s)
        return Observation(
            direct.shortlist([(key, 1.0)], []),
            {key: direct.Evidence(0.1, 0.2, 0.3, 0.4, -1.0, 0.0, -2.0)},
            {key: s},
        )

    return store.score(
        scans(*range(len(spellings))),
        inverse=SimpleNamespace(query=query),
        writer=None,
        search=None,
        issuer=_issuer(),
        reader=reader or SimpleNamespace(score=lambda *a, **kw: pytest.fail("unexpected reader call")),
    )


class Reader(LiveReader):
    """Read atom order directly from each supplied MolStore row."""

    def __init__(self):
        self.raw = RawReader.__new__(RawReader)
        self.raw.adducts = ["[M+H]+"]
        self.sizes = []

    def _score_block(self, out, block, store, spectra):
        assert type(store) is MolStore
        self.sizes.append(len(store))
        out["n_scans"][block.slots] = np.diff(block.off)
        out["full"][block.slots] = [store.atoms(row)[0, 0] for row in block.rows]


def test_real_store_deduplicates_literal_repeats_but_preserves_atom_order(tmp_path, monkeypatch):
    with LiveStore(tmp_path) as store:
        reader = Reader()
        assert store.key_of("CCO") == store.key_of("OCC") == "LFQSCWFLJHTTHZ"
        assert isinstance(store._mols.cache, KeyedStore)
        assert store._mols.cache.root.is_relative_to(tmp_path)
        assert store._mols.cache.drawn.root.is_relative_to(tmp_path)
        calls = []
        ensure = store._mols.ensure_smiles

        def collect(draws):
            calls.append(sorted(draws))
            return ensure(draws)

        monkeypatch.setattr(store._mols, "ensure_smiles", collect)
        first = issue(store, "OCC", "CCO", "OCC", reader=reader)
        repeated = issue(store, "CCO", "OCC", reader=reader)
        extended = issue(store, "OCC", "CN", reader=reader)
        assert calls == [["CCO", "OCC"], ["CN"]]
        assert reader.sizes == [2, 2, 3]
        assert first.slots["store_row"].to_list() == [1, 0, 1]
        assert repeated.slots["store_row"].to_list() == [0, 1]
        assert extended.slots["store_row"].to_list() == [1, 2]
        c, o = ELEMENT_INDEX["C"], ELEMENT_INDEX["O"]
        np.testing.assert_array_equal(first.result.scores["full"], [o, c, o])
        np.testing.assert_array_equal(repeated.result.scores["full"], [c, o])
        np.testing.assert_array_equal(extended.result.scores["full"], [o, c])
    assert not list(tmp_path.iterdir())
    with pytest.raises(RuntimeError, match="context"):
        issue(store, "OCC")


def test_alias_swap_hidden_by_metric_equivalence_fails_against_committed_index(tmp_path, monkeypatch):
    with LiveStore(tmp_path) as store:
        ensure = store._mols.ensure_smiles

        def swap(draws):
            ensure(draws)
            ix = store._mols.smi_to_row
            ix["CCO"], ix["OCC"] = ix["OCC"], ix["CCO"]

        monkeypatch.setattr(store._mols, "ensure_smiles", swap)
        with pytest.raises(ValueError, match="disagrees with committed"):
            issue(store, "OCC", "CCO")


def test_wrong_canonical_key_never_enters_physical_cache(tmp_path):
    with LiveStore(tmp_path) as store:
        with pytest.raises(ValueError, match="Canonical key mismatch"):
            issue(store, "OCC", claim=store.key_of("CCC"))
        assert len(store._mols.cache) == 0


def test_valid_key_with_unsupported_molecular_size_does_not_score(tmp_path):
    with LiveStore(tmp_path) as store:
        oversized = "C" * 129
        assert store.key_of(oversized)
        with pytest.raises(ValueError, match="Unsupported molecule"):
            issue(store, oversized)
        assert store._mols.view().status.tolist() == [2]


def test_stale_view_after_append_rejected(tmp_path, monkeypatch):
    with LiveStore(tmp_path) as store:
        issue(store, "OCC", reader=Reader())
        stale = store._mols.view()
        monkeypatch.setattr(store._mols, "view", lambda: stale)
        with pytest.raises(ValueError, match="physical column"):
            issue(store, "CCO")


def test_misaligned_status_and_offset_columns_or_wrong_store_root_fail(tmp_path, monkeypatch):
    with LiveStore(tmp_path) as store:
        issue(store, "OCC", "CCO", reader=Reader())
        view = store._mols.view()
        for name, change in (
            ("status", view.status[:, None]),
            ("status", view.status.astype(bool)),
            ("atom_off", view.atom_off[:-1]),
            ("atom_feat", view.atom_feat[::-1]),
            ("root", tmp_path / "foreign"),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(view, name, change)
                with pytest.raises(ValueError, match="physical"):
                    issue(store, "OCC")


def test_generation_change_or_malformed_lookup_is_not_a_valid_hit(tmp_path, monkeypatch):
    with LiveStore(tmp_path) as store:
        issue(store, "OCC", reader=Reader())
        for wrong in (False, np.array([0]), 0.0):
            with monkeypatch.context() as patch:
                patch.setitem(store._mols.smi_to_row, "OCC", wrong)
                with pytest.raises(ValueError, match="disagrees with committed"):
                    issue(store, "OCC")
        monkeypatch.setattr(store._mols.cache, "generation", lambda: "other")
        with pytest.raises(ValueError, match="generation"):
            issue(store, "CCO")


def test_out_of_order_commit_is_not_recovered_by_sorting(tmp_path, monkeypatch):
    with LiveStore(tmp_path) as store:
        index = store._mols.cache.index
        monkeypatch.setattr(store._mols.cache, "index", lambda: index().with_columns(pl.col("row").reverse()))
        with pytest.raises(ValueError, match="Committed molecule rows"):
            issue(store, "OCC", "CCO")


def test_reader_cannot_reenter_and_change_the_active_view(tmp_path):
    with LiveStore(tmp_path) as store:

        def nested(*args, **kwargs):
            with pytest.raises(RuntimeError, match="already in use"):
                issue(store, "CN")
            with pytest.raises(RuntimeError, match="already in use"):
                store.__exit__(None, None, None)
            return Reader().score(*args, **kwargs)

        answer = issue(store, "OCC", reader=SimpleNamespace(score=nested))
        assert answer.slots["store_row"].to_list() == [0]
        assert len(store._mols.cache) == 1
