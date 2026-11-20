import numpy as np
import polars as pl

from scripts.denovo.steering_decode import lookup_arrays, sampling_terms
from scripts.denovo.steering_plan import compact
from scripts.denovo.steering_preflight import build_trie
from scripts.denovo.td_score import contest_credit


def test_guide_keeps_unsupported_tokens_neutral_and_preserves_mask():
    import torch

    tree = build_trie([([2, 4], 2.0), ([2, 3], 2.0), ([1, 3], .5), ([1, 4], .5), ([5], .5)])
    capacity, packed = compact(tree)
    transitions, bias = lookup_arrays(packed, capacity, 6)
    assert bias[1, 2] > 0 > bias[1, 1]
    assert bias[1, 5] == 0 and transitions[1, 5] == 0
    assert not np.any(transitions[0]) and not np.any(bias[0])

    nodes = torch.tensor([1])
    logits = torch.tensor([[-float("inf"), 0., 0., 0., 0., 0.]])
    base = logits.log_softmax(-1)
    neutral = sampling_terms(base, torch.from_numpy(bias), nodes, torch.tensor(0.))
    guided = sampling_terms(base, torch.from_numpy(bias), nodes, torch.tensor(1.))
    assert torch.equal(neutral, base.softmax(-1))
    assert guided[0, 0] == 0
    assert guided[0, 2] > guided[0, 5] > guided[0, 1]


def test_expected_top25_counts_ties_and_key_aliases():
    contest = pl.DataFrame({
        "F": [2.] * 24 + [1., 1., 1., 2., float("nan")],
        "key": [str(i) for i in range(24)] + ["truth", "tie", "tie", "1", "unscored"],
        "is_true": [False] * 24 + [True, False, False, False, False],
    })
    assert np.allclose(contest_credit(contest), (.02, .5))
