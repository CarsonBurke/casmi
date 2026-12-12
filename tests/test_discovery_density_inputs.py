"""The V5 adapter addresses only signed slots and exact literal spellings."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import polars as pl
import pytest

from casmi.chem import ELEMENTS, formula_vector
from casmi.denovo.tokens import Vocab
from scripts.discovery import density_inputs as density


def offers():
    # C is independently proposed using an alternate spelling on one shared key.
    tab = pl.DataFrame(
        dict(
            slot=[0, 1, 2],
            mk=["A", "B", "C"],
            score=[0.1, None, 0.4],
            smiles=["CC", None, "CO"],
            formula=["C2H6", None, ""],
            metric_key=["A", None, "D"],
            wrow=[None, 1, 0],
            writer_rank=[None, 2, 1],
            writer_formula=[None, "C2H4", "CH4O"],
        )
    )
    written = pl.DataFrame(
        dict(
            molecule_id=["p", "q"],
            rank=[1, 2],
            metric_key=["C", "B"],
            smiles=["OC", "C=C"],
            formula=["CH4O", "C2H4"],
        )
    )
    return tab, written, ["q", "q", "p"]


def test_search_first_keeps_the_raw_alias_and_does_not_borrow_writer_formula():
    t, w, q = offers()
    rows = density._representatives(t, w, q)
    assert rows.to_dict(as_series=False) == dict(smiles=["CC", "C=C", "CO"], formula=["C2H6", "C2H4", ""])


@pytest.mark.parametrize("column", ["rank", "formula", "metric_key", "molecule_id"])
def test_writer_binding_is_checked_even_on_shared_offers(column):
    t, w, q = offers()
    w = w.with_columns(pl.col(column).reverse())
    with pytest.raises(ValueError, match="binding"):
        density._representatives(t, w, q)


def test_stale_slots_and_empty_shared_literal_are_rejected():
    t, w, q = offers()
    with pytest.raises(ValueError):
        density._representatives(t.reverse(), w, q)
    with pytest.raises(ValueError):
        density._representatives(t.with_columns(smiles=pl.Series(["CC", None, None], dtype=pl.String)), w, q)


def test_one_lexical_parse_per_distinct_spelling_and_zero_sentinels(monkeypatch):
    vocab = Vocab.build({"C", "O", "=", "Cl", "[NH4+]"})
    rows = pl.DataFrame(
        dict(
            smiles=["CC", "CC", "CO", "Cl", "[NH4+]", "C=C", "F", "CCO", "C/C=C/C", "[C@@H]O"],
            formula=["C2H6", "C2H6", "CH4O", "Cl", "H4N+", "C2H4", "F", "C2H6", "C4H8", "CH4O"],
        )
    )
    orig = density.lexical.spell
    seen = []

    def spelling(s, vocab):
        seen.append(s)
        return orig(s, vocab)

    monkeypatch.setattr(density.lexical, "spell", spelling)
    formula, tokens, length, stats = density._encode(rows, vocab, 5)
    assert stats == dict(unknown=1, over_length=1, heavy_mismatch=1, repaired=0)
    assert len(seen) == len(set(rows["smiles"]))
    assert formula.shape == (10, len(ELEMENTS)) and formula.dtype == np.int16
    assert tokens.shape == (10, 5) and tokens.dtype == np.uint8
    assert length.tolist() == [4, 4, 4, 3, 3, 5, 0, 0, 0, 4] and length.dtype == np.int64
    assert not formula[6:9].any() and not tokens[6:9].any()
    assert np.array_equal(tokens[9], tokens[2])
    assert np.array_equal(formula[4], formula_vector({"N": 1, "H": 4}))
    for i in np.flatnonzero(length):
        n = length[i]
        assert tokens[i, 0] == vocab.bos and tokens[i, n - 1] == vocab.eos
        assert (tokens[i, n:] == vocab.pad).all()


def test_graph_cache_only_repairs_named_blanks(monkeypatch):
    from casmi.chem import ELEMENT_INDEX
    from casmi.structure import graph

    atoms = np.array([[ELEMENT_INDEX["C"], 0, 3, 0], [ELEMENT_INDEX["O"], 0, 1, 0]], dtype=np.int8)

    class Fake:
        def found(self, names):
            assert names.to_list() == ["CO"]
            return pl.DataFrame(dict(smiles=["CO"], row=[0]))

        def columns(self):
            return dict(atom=atoms, atom_off=np.array([0, 2]), status=np.array([0]))

    monkeypatch.setattr(graph, "graph_cache", Fake)
    tab, writer, q = offers()
    rows = density._representatives(tab, writer, q)
    formula, _, length, stats = density._encode(rows, Vocab.build({"C", "O", "="}), 8)
    assert stats["repaired"] == 1 and length.tolist() == [4, 5, 4]
    assert np.array_equal(formula[2], formula_vector({"C": 1, "H": 4, "O": 1}))
    atoms[0, 3] = 1
    with pytest.raises(ValueError, match="repaired"):
        density._encode(rows, Vocab.build({"C", "O", "="}), 8)


def test_exact_opaque_order_is_independent_of_input_order_and_manifest_is_bound(tmp_path, monkeypatch):
    offered = [density.base.opaque(str(i)) for i in range(845)][::-1]
    vocab = Vocab.build({"C", "N"})
    (tmp_path / "context").mkdir()
    (tmp_path / "context/vocab.json").write_text(json.dumps(dict(tokens=vocab.tokens)))
    pl.DataFrame(dict(molecule_id=offered)).write_parquet(tmp_path / "queries.parquet")
    ordered = hashlib.sha256("\n".join(offered).encode()).hexdigest()

    def sha(name):
        return hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()

    inputs = {name: dict(sha256=sha(name)) for name in ["queries.parquet", "context/vocab.json"]}
    inputs["fit/best.pt"] = dict(sha256=density.FIT)
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(n=845, files=inputs, custody=dict(retained_denied=0, fit_identity_hits=0)))
    )
    monkeypatch.setattr(density.lexical, "BUNDLE", tmp_path)
    monkeypatch.setattr(density.base, "MANIFEST", sha("manifest.json"))
    monkeypatch.setattr(density.system_policy, "ORDER", ordered)
    v, q, digest = density._manifest()
    assert v == vocab and q == offered and digest == ordered
    owner = density.system_policy.align([str(i) for i in range(845)], q)
    assert owner.dtype == np.int64 and np.array_equal(owner, np.arange(845)[::-1])
    with pytest.raises(ValueError, match="configuration"):
        density.inputs(vocab, 161)
    with pytest.raises(ValueError, match="configuration"):
        density.inputs(Vocab.build({"N"}), 162)
    (tmp_path / "queries.parquet").write_bytes(b"edited")
    with pytest.raises(ValueError, match="changed"):
        density._manifest()
