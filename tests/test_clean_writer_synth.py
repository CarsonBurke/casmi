import numpy as np
import torch
from torch import nn

from casmi.aligned.synth import Conditions, RecordStore, adduct_lines, precursor_mz
from casmi.data.domains import DOMAIN_INDEX
from casmi.forward.data import ITEMS, N_PEAK_FEATURES, BatchShape, Collator, MoleculeSource
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.molstore import process_smiles
from casmi.spectra import LIB_INDEX, MAX_CE_VALUES, AdductVocab
from scripts.aligned.build_synth_analog_index import _different_isomer, _heavy_composition, _query_inv_index
from scripts.specworld.build_clean_writer_synth import ION_INPUTS, PeakFreeEmission, item_distribution


def test_item_distribution_normalizes_only_geometrically_valid_items():
    logit = torch.zeros(4, ITEMS)
    logit[0, 0] = torch.log(torch.tensor(2.0))
    logit[0, 1] = 100.0
    result = item_distribution(logit, torch.tensor([1, 3, 0, 1]), torch.tensor([0, 0, 1, 2]), 3)
    torch.testing.assert_close(result[0, 0].exp(), torch.tensor(.5))
    torch.testing.assert_close(result[1, :2].exp(), torch.tensor([.25, .25]))
    assert result[0, 1:].isneginf().all()
    assert result[2].isneginf().all()
    assert result[3, 0] == 0


def test_peak_free_emitter_passes_model_order_adducts_and_never_observed_peaks():
    class Head(nn.Module):
        def _ion_logits(self, batch):
            assert batch.keys() == ION_INPUTS
            assert batch["adduct_id"].tolist() == [1, 0]
            return torch.zeros((2, ITEMS)), None, None, None

    wrapper = PeakFreeEmission(Head(), np.array([1, -1, 0]))
    one = torch.ones((2,), dtype=torch.int32)
    packed = dict.fromkeys(ION_INPUTS, one) | {
        "adduct_id": torch.tensor([0, 2], dtype=torch.int32),
        "row_spec": torch.tensor([0, 1], dtype=torch.int32),
        "spec_valid": torch.tensor([True, True]),
        "item_valid": torch.tensor([1, 1]),
        "peak_feat": torch.full((2, 14), float("nan")),
    }
    logits = wrapper(packed)["log_item"]
    assert packed["adduct_id"].tolist() == [0, 2]
    assert logits[:, 0].eq(0).all()
    assert logits[:, 1:].isneginf().all()


def test_collated_cascade_emitter_matches_forward_signal_distribution():
    record = process_smiles("CCO")
    vocab = AdductVocab(["[M+Na]+", "[M-H]-"])
    adduct = np.arange(len(vocab))
    pmz = precursor_mz(adduct_lines(vocab), adduct, record.formula_mass.max())
    energy = np.full((len(vocab), MAX_CE_VALUES), np.nan, np.float32)
    energy[:, :2] = (20.0, 30.0)
    conditions = Conditions(vocab, adduct, pmz, energy, np.full(2, LIB_INDEX["gnps"]),
                            np.full(2, DOMAIN_INDEX["qtof"]))
    shape = BatchShape(rows=2, row_len=16, mols=2, chunks=4, chunk_len=16, bonds=8, formulas=32,
                       spectra=3, item_rows=64, pairs=64, peaks=3, edges=32, peak_feats=N_PEAK_FEATURES)
    packed = Collator(conditions, shape)([(MoleculeSource(RecordStore(record), 0), [0, 1])])
    batch = {name: torch.from_numpy(x) for name, x in shape.views(packed["buf"].numpy()).items()}
    config = ForwardConfig(d_model=16, d_pair=16, n_layers=1, n_heads=4, n_adducts=2, library=False,
                           frag_layers=1, frag_cascade=True, noise_gate="peak")
    model = ForwardModel(config).eval()
    adapter = PeakFreeEmission(model, np.arange(len(vocab)))
    with torch.inference_mode():
        torch.testing.assert_close(adapter(batch)["log_item"], model(batch)["log_item"])


def test_synthetic_analog_identity_guard_uses_normalized_keys_or_structural_witness():
    drawn = np.array([50, 51, 52, 53], dtype=np.uint64)
    normalized = np.array([10, 10, 0, 0], dtype=np.uint64)
    skeleton = np.array([4, 4, 4, 5], dtype=np.uint64)
    assert not _different_isomer(0, 1, drawn, normalized, skeleton, True)
    assert not _different_isomer(0, 2, drawn, normalized, skeleton, True)
    assert _different_isomer(0, 3, drawn, normalized, skeleton, True)
    assert _different_isomer(0, 2, drawn, normalized, skeleton, False)
    assert _heavy_composition(np.array([[6, 6], [6, 8], [7, 8]])).tolist() == [6, 6, 7]


def test_measured_synthetic_context_excludes_aliases_before_cosine_rerank():
    bins, masses = 400, np.array([50., 50.])
    off = np.zeros(4 * bins + 1, dtype=np.int64)
    off[201:] = 3
    refs = np.arange(3, dtype=np.int32)
    weight = np.ones(3, dtype=np.float32)
    peaks = np.full((2, 1, 1), 10., dtype=np.float32)
    ids = np.empty((2, 8), dtype=np.int32)
    similarities = np.empty((2, 8, 2), dtype=np.float32)
    _query_inv_index(
        np.array([11, 12], dtype=np.uint64), np.array([100, 0], dtype=np.uint64),
        np.array([900, 901], dtype=np.uint64), masses, np.zeros((2, 1), dtype=np.int8),
        peaks, np.zeros_like(peaks), bins, off, refs, weight,
        np.array([100, 101, 102], dtype=np.uint64), np.array([900, 901, 902], dtype=np.uint64), np.full(3, 50.),
        np.array([0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]), np.full(3, 10., dtype=np.float32),
        weight, ids, similarities,
    )
    assert ids[:, :2].tolist() == [[1, 2], [0, 2]]
    assert np.all(ids[:, 2:] == -1)
