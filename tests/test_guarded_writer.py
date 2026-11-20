import numpy as np
import pytest
import torch

from casmi.aligned.wdata import SynthStore
from casmi.aligned.writer import Writer, WriterConfig
from casmi.aligned.wtrain import Recipe, starting_states
from casmi.checkpoint import save_atomic
from casmi.denovo.tokens import Vocab
from scripts.bench.refit_writer_run import kept_endpoint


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
