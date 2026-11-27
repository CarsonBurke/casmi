"""Physical query binding and label-free exact-formula reduction for Hop-2."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.aligned.core_edit import DecVocab
from casmi.chem import ELEMENTS, formula_vector, metric_key
from casmi.denovo.tokens import Vocab
from scripts.aligned import eval_core_decorator as hop2


def test_measured_roster_rejects_reordered_queries(tmp_path):
    path = tmp_path / "queries.parquet"
    table = pl.DataFrame({"panel": ["clean_z", "np500", "clean_z"],
                          "qid": [7, 5, 8], "spectra": [[11, 10], [1], [12]]})
    table.write_parquet(path)

    rows = hop2._roster_scans(path, "z_np", np.array([7, 8]))
    assert [row.tolist() for row in rows] == [[11, 10], [12]]
    with pytest.raises(ValueError, match="formula-prompt order"):
        hop2._roster_scans(path, "z_np", np.array([8, 7]))
    with pytest.raises(ValueError, match="formula-prompt order"):
        hop2._roster_scans(path, "z_np", np.array([7]))


def test_sealed_core_pack_detects_changed_formula_vector(tmp_path):
    path = tmp_path / "np500_cores.npz"
    keys = {"qids": np.array([10], np.int64), "pair_qi": np.array([0], np.int32),
            "formulas": np.array([formula_vector({"C": 2, "H": 6})]),
            "core_smis": np.array(["C"]), "atom_z": np.zeros((1, hop2.MAX_CORE_ATOMS), np.uint8),
            "atom_feat": np.zeros((1, hop2.MAX_CORE_ATOMS, 5), np.int8),
            "adj": np.zeros((1, hop2.MAX_CORE_ATOMS, hop2.MAX_CORE_ATOMS), np.uint8),
            "core_formula": np.array([formula_vector({"C": 1, "H": 4})])}
    np.savez(path, **keys)
    hop2.receipt.write(tmp_path / "pack.json", {
        "config": {"format": "c3-core-search-pack-v1"},
        "outputs": {path.name: hop2.receipt.file_digest(path)},
    })

    np.testing.assert_array_equal(hop2._verified_cores(tmp_path, "np500")["formulas"], keys["formulas"])
    keys["formulas"][0, 1] = 4
    np.savez(path, **keys)
    with pytest.raises(ValueError, match="sealed Gate 0 pack"):
        hop2._verified_cores(tmp_path, "np500")


def test_context_joins_each_formula_to_its_own_acquisition(monkeypatch):
    pack = SimpleNamespace(m_sp=[], sp_off=[], sp_tok=[], m_formula=[])
    config = SimpleNamespace(max_len=162, context=1, context_v2=True, peaks=2, pad=0)
    fields = ("p_slot", "p_mz")
    monkeypatch.setattr(hop2, "evidence_fields", lambda _: fields)
    monkeypatch.setattr(hop2, "hypothesis_rows", lambda _, cfg, spectra, formulas: {
        "p_slot": np.zeros((len(spectra), cfg.peaks), np.uint8), "p_mz": np.asarray(spectra),
    })
    monkeypatch.setattr(hop2, "_load_analog_list", lambda _p, _panel, _mode, qids: [(q, None) for q in qids])

    def fill(values, ctx_row, evidence_row, mass, donor, *_args, **_kwargs):
        values["c_feat"][ctx_row, 0, :3] = (values["p_mz"][evidence_row, 0], mass, donor)

    monkeypatch.setattr(hop2, "fill_analog_slots", fill)
    formulas = np.zeros((3, len(ELEMENTS)), dtype=np.int16)
    formulas[:, 0] = [1, 2, 3]
    measured = [[10, 11], [30, 31], [50, 51]]
    ev = hop2._query_evidence(pack, None, config, SimpleNamespace(path=None), "np500",
                              np.array([31, 32, 33]), formulas, measured, np.array([1, 2]))
    assert ev["c_feat"][:, 0, :3].tolist() == [[30, 24, 32], [50, 36, 33]]


def test_canon_deduplicates_support_and_checks_hydrogen():
    vocab = Vocab.build({"C", "O", "=", "#"})
    edits = DecVocab(vocab)
    oxygen = edits.encode_program([(1, "", "O")])
    carbon = edits.encode_program([(0, "", "C")])
    by_core = [
        ("CC", np.stack([oxygen, oxygen, oxygen]), np.array([True, True, False])),
        ("CO", carbon[None, :], np.array([True])),
    ]
    q = [
        (7, formula_vector({"C": 2, "H": 6, "O": 1}), by_core),
        (8, formula_vector({"C": 2, "H": 4, "O": 1}), by_core),
    ]
    rows, draws, valid, unique = hop2._worker_canon_queries((q, vocab.tokens))
    assert rows == [(7, metric_key("CCO"), "CCO", 3, 2)]
    assert (draws, valid, unique) == (8, 3, 4)


def test_checkpoint_rejects_a_mismatched_writer_fit(tmp_path):
    path = tmp_path / "fit_guard.json"
    hop2.receipt.write(path, {"cohort_sha256": "guarded"})
    vocab = Vocab.build({"C", "O"})
    ckpt = {"cohort_sha256": "guarded", "vocab": vocab.tokens}
    hop2._assert_writer_fit(ckpt, vocab, path)
    with pytest.raises(ValueError, match="fit cohort"):
        hop2._assert_writer_fit(ckpt | {"cohort_sha256": "other"}, vocab, path)
    with pytest.raises(ValueError, match="writer vocabulary"):
        hop2._assert_writer_fit(ckpt | {"vocab": vocab.tokens[::-1]}, vocab, path)
