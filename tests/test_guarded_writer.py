from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi import receipt
from casmi.aligned.wdata import SynthStore
from casmi.aligned.writer import Writer, WriterConfig
from casmi.aligned.wtrain import Recipe, starting_states
from casmi.checkpoint import save_atomic
from casmi.denovo.tokens import Vocab
from scripts.bench import refit_writer_prepare
from scripts.bench.refit_writer_run import kept_endpoint
from scripts.bench.refit_writer_synth import graph_slice


def synthetic_projection(path, rows):
    arrays = {"rows": np.asarray(rows, dtype=np.uint32), "eligible": np.ones(100, bool),
              "cond_adduct": np.zeros((2, 2), np.int16), "cond_ce": np.zeros((2, 2), np.float32),
              "cond_pmz": np.ones((2, 2)), "present": np.ones((2, 2), bool), "adduct_line": np.zeros((1, 2)),
              "c_at": np.array([[0, 0], [-1, 1]], np.int32), "c_ion_mz": np.ones((2, 64), np.float32),
              "c_ion_logp": np.zeros((2, 64), np.float16)}
    for name, value in arrays.items():
        np.save(path / f"{name}.npy", value)


def test_guarded_writer_ions_use_physical_rows_and_reject_unplanned(tmp_path):
    synthetic_projection(tmp_path, [8, 72])
    store = SynthStore(tmp_path)
    assert store.position(72) == 1
    np.testing.assert_array_equal(store.at[store.position(8)], [0, 0])
    with pytest.raises(ValueError, match="was not staged"):
        store.position(9)
    synthetic_projection(tmp_path, [72, 8])
    with pytest.raises(ValueError, match="synthetic projection"):
        SynthStore(tmp_path)


def test_guarded_phase_handoff_keeps_ema_but_resets_stream(tmp_path):
    vocab = Vocab.build({"C"})
    config = WriterConfig(vocab=len(vocab.tokens), pad=vocab.pad, d=8, heads=1, enc_layers=1, dec_layers=1)
    model = Writer(config, vocab)
    average = [p.detach() + 1 for p in model.parameters()]
    endpoint, handoff = tmp_path / "step10.pt", tmp_path / "handoff.pt"
    state = {"step": 10, "cursor": 10, "seed": 0, "holdout": "cohort", "model": model.state_dict(),
             "ema": {"avg": average, "n": torch.tensor(10)}, "opts": [{"provisional": 1}],
             "config": config.__dict__, "vocab": vocab.tokens}
    save_atomic(state, endpoint)
    kept_endpoint(endpoint, handoff, 10, "cohort")
    init, branch, resume = starting_states(Recipe(init=str(handoff)), tmp_path / "missing.pt", "cohort",
                                           torch.device("cpu"))
    assert branch is None and resume is None
    assert {"cursor", "seed", "ema", "opts"}.isdisjoint(init)
    model.load_state_dict(init["model"])
    torch.testing.assert_close(list(model.parameters()), average)


def test_scaffold_lookup_uses_exact_fallback_after_live_graph_append(tmp_path, monkeypatch):
    shapes = {"atom": np.zeros((4, 9), np.int8), "bond": np.array([[0, 1], [0, 2]], np.uint8),
              "atom_off": np.array([0, 2, 4]), "bond_off": np.array([0, 1, 2])}
    mapped = {}
    for name, values in shapes.items():
        path = tmp_path / f"{name}.bin"
        values.tofile(path)
        mapped[name] = np.memmap(path, dtype=values.dtype, mode="r", shape=values.shape)
    index = tmp_path / "index.parquet"
    pl.DataFrame({"smiles": ["old", "malformed"], "row": [0, 1]}).write_parquet(index)

    with (tmp_path / "atom.bin").open("ab") as handle:
        np.zeros((2, 9), np.int8).tofile(handle)
    with (tmp_path / "atom_off.bin").open("ab") as handle:
        np.array([6]).tofile(handle)
    with (tmp_path / "bond_off.bin").open("ab") as handle:
        np.array([2]).tofile(handle)
    pl.DataFrame({"smiles": ["old", "malformed", "appended"], "row": [0, 1, 2]}).write_parquet(index)
    graphs = SimpleNamespace(found=lambda _: pl.read_parquet(index))
    guard = SimpleNamespace(measured=pl.DataFrame(schema={"smiles": pl.String, "scaffold": pl.String}),
                            core_held=pl.Series(["held"]), cache=tmp_path)

    def exact(_, smiles, *args):
        assert set(smiles) == {"malformed", "appended"}
        return pl.DataFrame({"smiles": ["malformed", "appended"], "parsed_scaffold": [None, "held"]})

    monkeypatch.setattr(refit_writer_prepare, "cached_values", exact)
    candidates = pl.DataFrame({"row": np.array([8, 14, 18], dtype=np.uint32),
                               "smiles": ["old", "malformed", "appended"]})
    veto, stats = refit_writer_prepare.scaffold_block(candidates, graphs, mapped, np.zeros(1, np.uint64), guard, 1)
    np.testing.assert_array_equal(veto, [14, 18])
    assert stats == {"screened": 1, "cache_lookups": 2, "matched": 1, "unresolved": 1}


def test_graph_substitutions_address_physical_worklist_positions(tmp_path):
    path = tmp_path / "graph-overrides.npy"
    np.save(path, np.array([[1, 300, 8900], [4, 200, 539]], np.uint32))
    receipt.write(tmp_path / "graph-guard.json", {"overrides": receipt.file_digest(path)})
    native = np.array([100, 300, 80, 5, 200], np.uint32)
    np.testing.assert_array_equal(graph_slice(tmp_path, native, 1, 4), [8900, 80, 5])
    np.testing.assert_array_equal(graph_slice(tmp_path, native, 2, 4), [80, 5])
    np.testing.assert_array_equal(graph_slice(tmp_path, native, 4, 5), [539])
    native[4] = 201
    with pytest.raises(ValueError, match="physical source rows"):
        graph_slice(tmp_path, native, 4, 5)


def key_part(path, smiles, keys):
    pl.DataFrame({"smiles": smiles, "key": keys}, schema={"smiles": pl.String, "key": pl.String}).write_parquet(path)


def test_drawing_audit_uses_consistent_full_hits_without_locking(tmp_path, monkeypatch):
    key_part(tmp_path / "01.parquet", ["C", "O"], ["VNWKTOKETHGBQD", None])
    key_part(tmp_path / "02.parquet", ["C"], ["VNWKTOKETHGBQD"])
    monkeypatch.setattr(refit_writer_prepare, "metric_keys", lambda *_, **__: pytest.fail("locked fallback called"))
    found = refit_writer_prepare.audit_metric_keys(["C", "O", "C"], 2, cache=tmp_path)
    assert dict(found.iter_rows()) == {"C": "VNWKTOKETHGBQD", "O": None}


@pytest.mark.parametrize("reason", ["missing", "conflicting", "changed"])
def test_drawing_audit_falls_back_on_incomplete_or_unstable_parts(tmp_path, monkeypatch, reason):
    key_part(tmp_path / "01.parquet", ["C"], ["VNWKTOKETHGBQD"])
    if reason == "missing":
        want = ["C", "O"]
    else:
        want = ["C"]
        if reason == "conflicting":
            key_part(tmp_path / "02.parquet", ["C"], ["XLYOFNOQVPJJNP"])
        else:
            lookup = refit_writer_prepare._lookup

            def append_part(*args, **kwargs):
                out = lookup(*args, **kwargs)
                key_part(tmp_path / "02.parquet", ["O"], ["XLYOFNOQVPJJNP"])
                return out

            monkeypatch.setattr(refit_writer_prepare, "_lookup", append_part)
    expected = pl.DataFrame({"smiles": want, "key": ["frozen"] * len(want)})

    def locked(smiles, workers, *, cache):
        assert smiles == want and workers == 2 and cache == tmp_path
        return expected

    monkeypatch.setattr(refit_writer_prepare, "metric_keys", locked)
    assert refit_writer_prepare.audit_metric_keys(want, 2, cache=tmp_path).equals(expected)
