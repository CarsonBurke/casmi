"""Legacy decode selection remains compatible with the raw-outcome interface."""
import pytest

from casmi.denovo import sample as decoding
from casmi.denovo.tokens import Vocab


@pytest.mark.parametrize('method', ['sample', 'beam'])
def test_legacy_selection_preserves_raw_multiplicity_and_chemistry(monkeypatch, method):
    vocab = Vocab.build({'C', 'O', 'N'})
    sequences = tuple(tuple(vocab.encode(s).tolist()) for s in ('CCO', 'OCC', 'CCN'))
    raw = decoding.DecodeResult(sequences, (-3., -1., 0.), method)
    calls = []

    def decode(*args, **kwargs):
        calls.append((args, kwargs))
        return raw

    monkeypatch.setattr(decoding, method + '_decode', decode)
    legacy = decoding.sample if method == 'sample' else decoding.beam_search
    model, condition = object(), object()
    result = legacy(model, vocab, condition, 'C2H6O', n=1)
    assert len(result) == 1
    assert result[0].smiles == 'CCO'
    assert result[0].log_probability == -1.
    assert result[0].method == method
    assert raw.sequences == sequences  # raw outcomes retain duplicates and invalid formulae
    assert len(calls) == 1 and calls[0][0] == (model, vocab, condition, 'C2H6O')
    assert 'n' not in calls[0][1]  # requested chemistry limit does not truncate raw search
