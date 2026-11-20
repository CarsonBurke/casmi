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


def test_bf16_rounding_before_probability_reduction_amplifies_same_path_error():
    # Two competing logits straddle the BF16 rounding midpoint at 64.25.
    # Each pair differs by much less than .01 in FP32, while BF16 jumps .5.
    vocab = SimpleNamespace(pad=0, bos=1, eos=2)
    atoms = torch.tensor([[0], [0], [0], [1], [0]])
    remaining = torch.tensor([[1], [1], [0]])
    targets = torch.tensor([4, 3, 2])
    teacher = torch.tensor([[0., 0., 0., 64.2499, 64.],
                            [0., 0., 0., 64., 64.2499],
                            [0., 0., 4., 0., -8.]])
    incremental = torch.tensor([[0., 0., 0., 64.2501, 64.],
                                [0., 0., 0., 64., 64.2501],
                                [0., 0., 4., 0., -8.]])
    valid = allowed_tokens(remaining, atoms, vocab)
    workspace = SimpleNamespace(atoms=atoms, remaining=remaining, vocab=vocab,
                                done=torch.zeros(3, dtype=torch.bool), score=torch.zeros(3),
                                method="sample", temperature=1.)
    results = []
    for dtype in (torch.float32, torch.bfloat16):
        dense = -token_nll(teacher.to(dtype), teacher.to(dtype), valid, targets)[:, 1]
        step = DecodeWorkspace._probabilities(workspace, incremental.to(dtype))[0]
        sampled = step.gather(1, targets[:, None]).squeeze(1)
        assert sampled[-1] == dense[-1]
        results.append(float((dense - sampled).sum()))
    assert abs(results[0]) < .001
    expected = 2 * (torch.nn.functional.softplus(torch.tensor(.5)) - torch.log(torch.tensor(2.)))
    torch.testing.assert_close(torch.tensor(results[1]), expected)


def test_fp32_teacher_and_incremental_scores_agree_with_reused_cache():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from casmi.denovo.model import N_HEAVY, Generator, GeneratorConfig
    from casmi.denovo.tokens import Vocab
    from scripts.denovo.path_positions import path_logits

    with torch.random.fork_rng(devices=[]), torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        torch.manual_seed(411)
        vocab = Vocab.build({"C", "O"})
        model = Generator(GeneratorConfig(vocab=len(vocab.tokens), d=32, heads=2, enc_layers=0,
                                          dec_layers=1, max_len=8)).eval()
        block = model.decoder[0]
        for layer in (block.out, block.cross_out, block.ffn[-1]):
            torch.nn.init.normal_(layer.weight, std=.1)
        ids = torch.tensor(vocab.encode("CCO"), dtype=torch.long)[None]
        inputs, targets = ids[:, :-1], ids[:, 1:]
        atoms = torch.as_tensor(vocab.atoms())
        assert atoms.shape[1] == N_HEAVY
        remaining = atoms[ids].sum(1)[:, None] - atoms[inputs].cumsum(1)
        memory = torch.randn(1, 5, 32)
        mask = torch.tensor([[True, True, False, True, False]])
        cache = model.init_cache(memory, mask)
        for slot in cache.keys + cache.values:
            slot.fill_(23)
        full = model.decode(inputs, remaining, memory, mask)
        step = torch.stack([model.step(inputs[:, j], remaining[:, j], cache)
                            for j in range(inputs.shape[1])], 1)
        valid = allowed_tokens(remaining, atoms, vocab)
        a = token_nll(full, full, valid, targets)[..., 1]
        b = token_nll(step, step, valid, targets)[..., 1]
        assert cache.position.item() == inputs.shape[1]
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=2e-5, rtol=0)

        # An ambient BF16 read must not leak into the FP32 decoder reference.
        with torch.autocast("cpu", dtype=torch.bfloat16):
            dense, incremental, counts = path_logits(
                model, ids, atoms[ids].sum(1), atoms, memory.bfloat16(), mask, fp32=True,
            )
        assert dense.dtype == incremental.dtype == torch.float32
        assert torch.equal(counts, remaining)
        dense_nll = token_nll(dense, dense, valid, targets)[..., 1]
        inc_nll = token_nll(incremental, incremental, valid, targets)[..., 1]
        torch.testing.assert_close(dense_nll, inc_nll, atol=2e-5, rtol=0)


def test_bf16_score_inputs_use_fp32_reductions_and_path_accumulation(monkeypatch):
    from contextlib import nullcontext

    from scripts.denovo.td_decode import prefix_prefill

    monkeypatch.setattr(torch, "autocast", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(torch, "compile", lambda fn, **_kwargs: fn)
    vocab = SimpleNamespace(pad=0, bos=1, eos=2)
    model = SimpleNamespace(config=SimpleNamespace(d=2, heads=1), decoder=[], step=None)
    atoms = torch.zeros(4, 1, dtype=torch.long)
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        memory = torch.zeros(1, 1, 2)
        mask = torch.ones(1, 1, dtype=torch.bool)
        ws = DecodeWorkspace(model, vocab, memory, mask, atoms, 1, 34, "sample")
        beam = DecodeWorkspace(model, vocab, memory, mask, atoms, 1, 34, "beam")
        scores = torch.tensor([[4., 7., 0., 1.]], dtype=torch.bfloat16)
        prefix = torch.full((1, 32), 3)
        _, _, prefix_score = prefix_prefill(lambda *args: scores, ws.cache, ws.remaining, prefix, atoms, vocab)
    finally:
        torch.set_default_dtype(default)
    assert ws.score.dtype == beam.archive_scores.dtype == prefix_score.dtype == torch.float32
    targets = torch.tensor([3])
    valid = allowed_tokens(ws.remaining, atoms, vocab)
    for pos in range(1, 33):
        ws.cache.position.fill_(pos)
        logp, sample = ws._probabilities(scores)
        assert logp.dtype == sample.dtype == torch.float32
        ws._finish_sample(logp, targets)

    nll = token_nll(scores, scores, valid, targets)
    assert nll.dtype == torch.float32
    expected = -nll[:, 1] * 32
    torch.testing.assert_close(ws.score, expected, atol=2e-5, rtol=0)
    torch.testing.assert_close(prefix_score, expected, atol=2e-5, rtol=0)
    assert not torch.allclose(ws.score, ws.score.bfloat16().float(), atol=.001, rtol=0)
