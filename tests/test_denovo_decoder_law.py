from types import SimpleNamespace

import torch

from casmi.denovo.fast_decode import DecodeWorkspace
from scripts.denovo.decoder_law import allowed_tokens, token_nll


def test_formula_mask_matches_live_decoding_law():
    vocab = SimpleNamespace(pad=0, bos=1, eos=2)
    atoms = torch.tensor([[0, 0], [0, 0], [0, 0], [1, 0], [0, 1], [0, 0]])
    remaining = torch.tensor([[1, 0], [0, 0]])
    logits = torch.tensor([[10., 8., 7., 2., 20., 0.], [1., 2., 3., 4., 5., 6.]])
    targets = torch.tensor([3, 2])
    allowed = allowed_tokens(remaining, atoms, vocab)
    assert allowed.tolist() == [[False, False, False, True, False, True],
                                [False, False, True, False, False, True]]
    workspace = SimpleNamespace(atoms=atoms, remaining=remaining, vocab=vocab,
                                done=torch.zeros(2, dtype=torch.bool), score=torch.zeros(2),
                                method="sample", temperature=1.)
    ref = DecodeWorkspace._probabilities(workspace, logits)[0]
    result = token_nll(logits, logits, allowed, targets)
    assert torch.allclose(result[:, 1], -ref[torch.arange(2), targets])
    assert torch.allclose(result[:, 0], -logits.log_softmax(-1)[torch.arange(2), targets])
    assert torch.isfinite(result).all()


def test_graph_marginal_credits_distinct_paths_as_one_identity():
    from scripts.denovo.decoder_law import graph_log_mass

    log_p = torch.tensor([[.1, .3, 0.], [.2, 0., 0.]]).log().requires_grad_()
    loss = -graph_log_mass(log_p, dim=1)
    assert torch.allclose(loss, -torch.tensor([.4, .2]).log())
    loss.sum().backward()
    assert torch.allclose(log_p.grad, torch.tensor([[-.25, -.75, 0.], [-1., 0., 0.]]))


def test_known_path_reach_keeps_one_denominator_per_graph():
    import polars as pl

    from scripts.denovo.decoder_law import ARMS, summary

    paths = pl.DataFrame({
        "qid": [2, 1, 2],
        "pool": ["z_np", "z_np", "z_np"],
        "canonical": [True, True, False],
        "found": [False, True, False],
        **{arm: [4., 5., 6.] for arm in ARMS},
        "top3_unmasked": [4., 5., 6.],
        "top3_sample": [4., 5., 6.],
    })
    result = summary(paths)["all"]
    assert result["archived_reach"] == .5
    assert result["arms"]["sample"]["known_path_p512"] > result["canonical_p512"]
    expected_draws = 33  # .5 probability for two paths with masses exp(-4) and exp(-6).
    assert result["arms"]["sample"]["median_draws50_on_old_misses"] == expected_draws
