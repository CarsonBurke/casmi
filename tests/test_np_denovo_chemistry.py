import numpy as np
import pytest

from scripts.specworld import np_denovo_chemistry as chemistry
from scripts.specworld.evaluate_clean_writer import DrawResolver as CleanDrawResolver


class Vocab:
    def decode(self, row):
        return ["C", "[C@H](O)(F)Cl", "broken(", "OC", "C"][row[0]]


def test_cached_chemistry_deduplicates_and_preserves_clean_output():
    vocab = Vocab()
    tokens = np.array([[1], [0], [4], [2], [3]], dtype=np.uint8)
    expected = CleanDrawResolver(vocab, None)(tokens)

    seen = []

    class RecordingPool:
        def map(self, function, chunks):
            for chunk in chunks:
                seen.extend(chunk)
                yield function(chunk)

    resolve = chemistry.DrawResolver(vocab, RecordingPool())
    assert resolve(tokens[:2]) + resolve(tokens[2:]) == expected
    assert resolve(tokens) == expected
    assert seen == [("[C@H](O)(F)Cl", None), ("C", None), ("broken(", None), ("OC", None)]
    assert resolve.cache_report() == {"store_generation": None, "hits": 0, "misses": 4}

    resolve.publish_cache()
    assert resolve.cache_report()["store_generation"] is not None
    resolve.reset_panel()
    assert resolve(tokens) == expected
    assert sum(key is not None for _, key in seen[4:]) == 3
    assert resolve.cache_report()["hits"] == 3


def test_chemistry_rejects_replaced_store_generation(monkeypatch):
    resolve = chemistry.DrawResolver(Vocab(), None)
    resolve(np.array([[0]], dtype=np.uint8))
    resolve.publish_cache()
    monkeypatch.setattr(resolve.store, "generation", lambda: "replaced")
    with pytest.raises(ValueError, match="generation changed"):
        resolve.cache_report()
