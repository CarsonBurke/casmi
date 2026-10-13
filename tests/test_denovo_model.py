"""Chemistry checks run normally; generator checks require an mlq CUDA allocation."""
import os

import pytest
import torch

from casmi.denovo.model import Generator, GeneratorConfig
from casmi.denovo.sample import constrain_logits, validate_candidates
from casmi.denovo.tokens import HEAVY, Vocab, heavy_counts

GPU = pytest.mark.skipif(os.environ.get('CASMI_QUEUED_GPU_TESTS') != '1',
                         reason='queue with mlq and CASMI_QUEUED_GPU_TESTS=1')


def test_exact_formula_and_metric_dedup():
    vocab = Vocab.build({'C', 'O', 'N', '(', ')', '='})
    sequences = [vocab.encode(s).tolist() for s in ['CCO', 'OCC', 'CCN', 'C=CO']]
    # Incomplete outputs must never enter the pool.
    sequences.append(vocab.encode('CCO').tolist()[:-1])
    results = validate_candidates(sequences, [-3, -1, -2, -1, 0], vocab, 'C2H6O', 'sample', 32)
    assert len(results) == 1
    assert results[0].smiles == 'CCO'
    assert results[0].log_probability == -1
    assert results[0].rank == 1


def test_formula_order_is_irrelevant():
    vocab = Vocab.build({'C', 'O'})
    rows = validate_candidates([vocab.encode('CO').tolist()], [-1], vocab, 'OH4C', 'beam', 10)
    assert len(rows) == 1


@GPU
@pytest.mark.parametrize("with_relatives", [False, True])
def test_cached_decoder_matches_full_and_is_causal(with_relatives):
    device = 'cuda'
    torch.manual_seed(20261011)
    c = GeneratorConfig(vocab=12, d=32, heads=4, enc_layers=2, dec_layers=2,
                        d_embed=16, cond_tokens=2, relatives=2, max_len=12, rel_len=12)
    model = Generator(c).to(device=device).eval()
    # Nonzero residual projections expose errors hidden by identity initialisation.
    for block in model.decoder:
        for layer in (block.out, block.cross_out, block.ffn[-1]):
            torch.nn.init.normal_(layer.weight, std=0.03)
    for block in model.encoder:
        torch.nn.init.normal_(block.out.weight, std=0.03)
    embedding = torch.randn(2, 16, device=device)
    heavy = torch.zeros(2, len(HEAVY), device=device)
    heavy[:, 0] = 4
    hydrogen, mass = heavy.new_full((2,), 10), heavy.new_full((2,), 58)
    tokens = torch.tensor([[1, 3, 3, 4], [1, 3, 4, 3]], device=device)
    remaining = heavy[:, None].expand(-1, 4, -1).clone()
    remaining[:, :, 0] -= torch.arange(4, device=device)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        kwargs = {}
        if with_relatives:
            kwargs = dict(relative_tokens=tokens[:, None].expand(-1, 2, -1),
                          relative_embeddings=embedding[:, None].expand(-1, 2, -1),
                          relative_scores=heavy.new_ones((2, 2)),
                          relative_heavy=heavy[:, None].expand(-1, 2, -1))
        memory, mask = model.encode(embedding, heavy, hydrogen, mass, **kwargs)
        decode = torch.compile(model.decode, fullgraph=True)
        expected = decode(tokens, remaining, memory, mask)
        cache = model.init_cache(memory, mask)
        assert all(k.dtype == v.dtype == torch.bfloat16 for k, v in zip(cache.keys, cache.values, strict=True))
        assert all(k.dtype == v.dtype == torch.bfloat16 for k, v in cache.cross)
        # Compile the actual cached path; changing tensor position must not trigger
        # a Python-position specialisation at each token.
        step = torch.compile(model.step, fullgraph=True)
        actual = torch.stack([step(tokens[:, i], remaining[:, i], cache) for i in range(4)], 1)
        difference = (actual.float() - expected.float()).abs()
        print({'relatives': with_relatives, 'memory_dtype': str(memory.dtype),
               'cache_dtype': str(cache.keys[0].dtype), 'max_error': difference.max().item(),
               'rms_error': difference.square().mean().sqrt().item(),
               'argmax_agreement': (actual.argmax(-1) == expected.argmax(-1)).float().mean().item()})
        torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.025)
        assert cache.position.item() == tokens.shape[1]
        changed = tokens.clone()
        changed[:, -1] = 7
        other = decode(changed, remaining, memory, mask)
        torch.testing.assert_close(other[:, :-1], expected[:, :-1], atol=0, rtol=0)
        ancestry = cache.index_select(torch.tensor([1, 1, 0], device=device))
        assert ancestry.keys[0].shape[0] == 3
        torch.testing.assert_close(ancestry.keys[0][0], cache.keys[0][1])


@GPU
def test_remaining_counts_and_relative_padding():
    torch.manual_seed(20261011)
    c = GeneratorConfig(vocab=9, d=32, heads=4, enc_layers=1, dec_layers=1,
                        d_embed=16, cond_tokens=2, relatives=2, max_len=10, rel_len=10)
    model = Generator(c).cuda().eval()
    embedding = torch.randn(1, 16, device='cuda')
    heavy = torch.as_tensor(heavy_counts('C2H6O'), device='cuda')[None]
    hydrogen, mass = heavy.new_tensor([6]), heavy.new_tensor([46])
    atoms = torch.zeros(9, len(HEAVY), device='cuda')
    atoms[3, 0] = 1
    tokens = torch.tensor([[1, 3, 3]], device='cuda')
    kwargs = dict(relative_tokens=torch.zeros(1, 2, 5, dtype=torch.long, device='cuda'),
                  relative_embeddings=embedding[:, None].expand(-1, 2, -1),
                  relative_scores=torch.zeros(1, 2, device='cuda'),
                  relative_heavy=heavy[:, None].expand(-1, 2, -1))
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        encode = torch.compile(model.encode, fullgraph=True)
        memory, mask = encode(embedding, heavy, hydrogen, mass)
        rel_memory, rel_mask = encode(embedding, heavy, hydrogen, mass, **kwargs)
        torch.testing.assert_close(memory, rel_memory[:, :memory.shape[1]], atol=0.025, rtol=0.025)
        assert not rel_mask[:, memory.shape[1]:].any()
        changed_kwargs = dict(kwargs, relative_embeddings=kwargs['relative_embeddings'] + 7,
                              relative_scores=kwargs['relative_scores'] - 3,
                              relative_heavy=kwargs['relative_heavy'] + 9)
        ignored_memory, ignored_mask = encode(embedding, heavy, hydrogen, mass, **changed_kwargs)
        torch.testing.assert_close(rel_memory[:, :memory.shape[1]], ignored_memory[:, :memory.shape[1]],
                                   atol=0, rtol=0)
        assert not ignored_mask[:, memory.shape[1]:].any()
        remaining = heavy[:, None].expand(-1, 3, -1).clone()
        remaining[:, 1, 0] -= 1
        remaining[:, 2, 0] -= 2
        @torch.compile(fullgraph=True)
        def manual_reference(tokens, embedding, heavy, hydrogen, mass, remaining):
            memory, mask = model.encode(embedding, heavy, hydrogen, mass)
            return model.decode(tokens, remaining, memory, mask)
        expected = manual_reference(tokens, embedding, heavy, hydrogen, mass, remaining)
        actual = torch.compile(model, fullgraph=True)(tokens, embedding, heavy, hydrogen, mass, atoms)
        difference = (actual.float() - expected.float()).abs()
        print({'manual_remaining_vs_forward_max_error': difference.max().item(),
               'rms_error': difference.square().mean().sqrt().item()})
        torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.025)


@GPU
def test_formula_constraint_excludes_overdraw_and_premature_eos():
    vocab = Vocab.build({'C', 'O', '(', ')'})
    atoms = torch.as_tensor(vocab.atoms(), device='cuda')
    remaining = torch.as_tensor(heavy_counts('CH4'), device='cuda')[None]
    logits = torch.zeros(1, len(vocab.tokens), device='cuda')
    constrained = constrain_logits(logits, remaining, atoms, vocab)
    assert torch.isfinite(constrained[0, vocab.index['C']])
    assert torch.isneginf(constrained[0, vocab.index['O']])
    assert torch.isneginf(constrained[0, vocab.eos])
    complete = constrain_logits(logits, remaining * 0, atoms, vocab)
    assert torch.isfinite(complete[0, vocab.eos])
    assert torch.isneginf(complete[0, vocab.index['C']])


@GPU
def test_sampling_and_beam_complete_exact_formula_with_inactive_beams():
    from casmi.denovo.sample import GeneratorCondition, beam_search, sample

    # With no syntax tokens, CH4 admits exactly the sequence BOS C EOS.
    # An oversized beam also creates impossible paths; they must never yield NaNs.
    vocab = Vocab.build({'C'})
    config = GeneratorConfig(vocab=len(vocab.tokens), d=32, heads=4, enc_layers=1, dec_layers=1,
                             d_embed=16, cond_tokens=2, relatives=0, max_len=6)
    model = Generator(config).cuda().bfloat16().eval()
    condition = GeneratorCondition(torch.randn(1, 16, device='cuda', dtype=torch.bfloat16),
                                   torch.as_tensor(heavy_counts('CH4'), device='cuda')[None],
                                   torch.tensor([4], device='cuda'), torch.tensor([16], device='cuda'))
    sampled = sample(model, vocab, condition, 'CH4', n=1, draws=4, batch_size=4)
    beamed = beam_search(model, vocab, condition, 'CH4', n=1, width=8)
    assert len(sampled) == len(beamed) == 1
    assert sampled[0].smiles == beamed[0].smiles == 'C'
    assert sampled[0].log_probability == beamed[0].log_probability == 0


def test_validation_parses_repeated_finished_string_once(monkeypatch):
    from casmi.denovo import chemistry

    vocab = Vocab.build({'C', 'O'})
    original = chemistry.Chem.MolFromSmiles
    calls = []

    def parse(smiles, *args, **kwargs):
        calls.append(smiles)
        return original(smiles, *args, **kwargs)

    monkeypatch.setattr(chemistry.Chem, 'MolFromSmiles', parse)
    ids = vocab.encode('CO').tolist()
    result = validate_candidates([ids, ids, ids], [-3, -1, -2], vocab, 'CH4O', 'sample', 10)
    assert len(result) == 1 and result[0].log_probability == -1
    # metric_key may itself parse a structure; repeated generated strings must
    # nevertheless take the same chemistry path as one occurrence.
    repeated_calls = len(calls)
    calls.clear()
    validate_candidates([ids], [-1], vocab, 'CH4O', 'sample', 10)
    assert repeated_calls == len(calls)


@GPU
def test_graphed_beam_matches_original_and_reuses_buffers_across_queries():
    import torch.nn.functional as F

    from casmi.denovo.fast_decode import workspace
    from casmi.denovo.sample import GeneratorCondition, beam_search

    vocab = Vocab.build({'C', 'O'})
    config = GeneratorConfig(vocab=len(vocab.tokens), d=32, heads=4, enc_layers=1, dec_layers=1,
                             d_embed=16, cond_tokens=2, relatives=0, max_len=7)
    model = Generator(config).cuda().eval()
    for block in model.decoder:
        for layer in (block.out, block.cross_out, block.ffn[-1]):
            torch.nn.init.normal_(layer.weight, std=0.03)
    condition = GeneratorCondition(torch.randn(1, 16, device='cuda'),
                                   torch.as_tensor(heavy_counts('C2H6O'), device='cuda')[None],
                                   torch.tensor([6], device='cuda'), torch.tensor([46], device='cuda'))
    atoms = torch.as_tensor(vocab.atoms(), device='cuda')
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        encode = torch.compile(model.encode, fullgraph=True)
        memory, mask = encode(**vars(condition))
        step = torch.compile(model.step, fullgraph=True)
        cache = model.init_cache(memory, mask)
        token = torch.full((1,), vocab.bos, device='cuda', dtype=torch.long)
        remaining = condition.heavy.clone()
        done = torch.zeros(1, device='cuda', dtype=torch.bool)
        score = torch.zeros(1, device='cuda')
        ids = torch.full((1, config.max_len), vocab.pad, device='cuda', dtype=torch.long)
        ids[:, 0] = vocab.bos
        archived_ids, archived_scores = [], []
        for pos in range(1, config.max_len):
            logits = constrain_logits(step(token, remaining, cache).float(), remaining, atoms, vocab)
            inactive = done | ~score.isfinite()
            logits.masked_fill_(inactive[:, None], -torch.inf)
            logits[:, vocab.eos] = torch.where(inactive, 0.0, logits[:, vocab.eos])
            logp = F.log_softmax(logits, -1)
            ended = ids.clone()
            ended[:, pos] = vocab.eos
            archived_ids.append(ended)
            archived_scores.append(score + logp[:, vocab.eos])
            flat = (score[:, None] + logp).flatten()
            score, chosen = flat.topk(min(8, flat.numel()))
            parent, token = chosen // len(vocab.tokens), chosen % len(vocab.tokens)
            cache = cache.index_select(parent)
            ids = ids.index_select(0, parent)
            ids[:, pos] = token
            remaining = remaining.index_select(0, parent) - atoms[token]
            done = done.index_select(0, parent) | (token == vocab.eos)
        scores = torch.cat(archived_scores)
        valid = scores.isfinite()
        reference = validate_candidates(torch.cat(archived_ids)[valid].cpu().tolist(),
                                        scores[valid].cpu().tolist(), vocab, 'C2H6O', 'beam', 8)
        actual = beam_search(model, vocab, condition, 'C2H6O', n=8, width=8)
        assert {row.key for row in actual} == {row.key for row in reference}
        expected_scores = {row.key: row.log_probability for row in reference}
        for row in actual:
            assert abs(row.log_probability - expected_scores[row.key]) < 0.06
        state = workspace(model, vocab, memory, mask, atoms, 8, config.max_len, 'beam')
        graph = state.graph
        pointers = [k.data_ptr() for k in state.cache.keys]
        condition.heavy = torch.as_tensor(heavy_counts('C3H8'), device='cuda')[None]
        condition.hydrogen = torch.tensor([8], device='cuda')
        condition.mass = torch.tensor([44], device='cuda')
        other = beam_search(model, vocab, condition, 'C3H8', n=8, width=8)
        assert len(other) == 1 and other[0].smiles == 'CCC'
        assert state.graph is graph
        assert [k.data_ptr() for k in state.cache.keys] == pointers
        assert state.cache.position.item() == config.max_len - 1


@GPU
def test_sampling_capture_preserves_explicit_rng_and_replay_advances_it():
    from casmi.denovo.fast_decode import workspace
    from casmi.denovo.sample import GeneratorCondition

    vocab = Vocab.build({'C', 'O'})
    config = GeneratorConfig(vocab=len(vocab.tokens), d=32, heads=4, enc_layers=1, dec_layers=1,
                             d_embed=16, cond_tokens=2, relatives=0, max_len=7)
    model = Generator(config).cuda().eval()
    condition = GeneratorCondition(torch.randn(1, 16, device='cuda'),
                                   torch.as_tensor(heavy_counts('C2H6O'), device='cuda')[None],
                                   torch.tensor([6], device='cuda'), torch.tensor([46], device='cuda'))
    rng = torch.Generator(device='cuda').manual_seed(20261011)
    atoms = torch.as_tensor(vocab.atoms(), device='cuda')
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        memory, mask = torch.compile(model.encode, fullgraph=True)(**vars(condition))
        state = workspace(model, vocab, memory, mask, atoms, 8, config.max_len, 'sample')
        assert state.cache.mask.untyped_storage().data_ptr() != mask.untyped_storage().data_ptr()
        assert all(k.dtype == v.dtype == torch.bfloat16 for k, v in zip(
            state.cache.keys, state.cache.values, strict=True))
        assert all(k.dtype == v.dtype == torch.bfloat16 for k, v in state.cache.cross)
        before = rng.get_state().clone()
        state.capture(condition.heavy)
        assert torch.equal(before, rng.get_state())
        ids, scores = state.run(condition.heavy, rng=rng)
        after = rng.get_state().clone()
        assert not torch.equal(before, after)
        results = validate_candidates(ids.cpu().tolist(), scores.cpu().tolist(), vocab, 'C2H6O', 'sample', 8)
        assert results
        second_rng = torch.Generator(device='cuda')
        second_rng.set_state(after)
        same = workspace(model, vocab, memory, mask, atoms, 8, config.max_len, 'sample')
        assert same is state
        same.run(condition.heavy, rng=second_rng)
        assert not torch.equal(after, second_rng.get_state())
        assert torch.equal(after, rng.get_state())
        assert len(model._denovo_decode_workspaces) == 1
        assert state.cache.position.item() == config.max_len - 1


@GPU
def test_sampling_a_b_a_resets_formula_memory_mask_and_rng():
    from casmi.denovo.fast_decode import workspace
    from casmi.denovo.sample import GeneratorCondition

    vocab = Vocab.build({'C', 'O'})
    config = GeneratorConfig(vocab=len(vocab.tokens), d=32, heads=4, enc_layers=1, dec_layers=1,
                             d_embed=16, cond_tokens=2, relatives=2, max_len=7, rel_len=7)
    model = Generator(config).cuda().eval()
    for block in model.decoder:
        for layer in (block.out, block.cross_out, block.ffn[-1]):
            torch.nn.init.normal_(layer.weight, std=0.08)
    relative = torch.full((1, 1, config.rel_len), vocab.pad, device='cuda', dtype=torch.long)
    relative[0, 0, :4] = torch.tensor([vocab.bos, vocab.index['C'], vocab.index['O'], vocab.eos], device='cuda')
    condition_a = GeneratorCondition(
        torch.randn(1, 16, device='cuda'),
        torch.as_tensor(heavy_counts('C2H6O'), device='cuda')[None],
        torch.tensor([6], device='cuda'), torch.tensor([46], device='cuda'),
        relative_tokens=relative, relative_embeddings=torch.randn(1, 1, 16, device='cuda'),
        relative_scores=torch.tensor([[0.7]], device='cuda'),
        relative_heavy=torch.as_tensor(heavy_counts('CH4O'), device='cuda')[None, None])
    relative_b = torch.cat([relative, torch.zeros_like(relative)], 1)
    relative_b[0, 0, :5] = torch.tensor(
        [vocab.bos, vocab.index['C'], vocab.index['C'], vocab.index['C'], vocab.eos], device='cuda')
    condition_b = GeneratorCondition(
        condition_a.embedding + 5, torch.as_tensor(heavy_counts('C3H8'), device='cuda')[None],
        torch.tensor([8], device='cuda'), torch.tensor([44], device='cuda'),
        relative_tokens=relative_b, relative_embeddings=(condition_a.relative_embeddings - 5).expand(-1, 2, -1),
        relative_scores=torch.tensor([[-0.5, 0.0]], device='cuda'),
        relative_heavy=torch.zeros(1, 2, len(HEAVY), device='cuda'))
    atoms = torch.as_tensor(vocab.atoms(), device='cuda')
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        encode = torch.compile(model.encode, fullgraph=True)

        def run(condition):
            memory, mask = encode(**vars(condition))
            state = workspace(model, vocab, memory, mask, atoms, 8, config.max_len, 'sample')
            rng = torch.Generator(device='cuda').manual_seed(20261011)
            ids, scores = state.run(condition.heavy, rng=rng)
            return state, ids.clone(), scores.clone(), mask.clone()

        state, a_ids, a_scores, a_mask = run(condition_a)
        a_cross = state.cache.cross[0][0][:1].clone()
        a_cross_mask = state.cache.mask[:1].clone()
        pointer = state.cache.keys[0].data_ptr()
        graph = state.graph
        other, b_ids, _, b_mask = run(condition_b)
        assert other is state
        assert a_mask[:, config.cond_tokens + 1:].any()
        expected_mask = torch.nn.functional.pad(b_mask, (0, state.cache.mask.shape[1] - b_mask.shape[1]), value=False)
        torch.testing.assert_close(state.cache.mask[:1], expected_mask, atol=0, rtol=0)
        assert not torch.equal(a_cross_mask, state.cache.mask[:1])
        assert not torch.equal(a_cross, state.cache.cross[0][0][:1])
        assert not b_mask[:, config.cond_tokens + 1 + config.rel_len + 1:].any()
        assert all(vocab.decode(ids) == 'CCC' for ids in b_ids.cpu().tolist())
        again, repeated_ids, repeated_scores, repeated_mask = run(condition_a)
        assert again is state and state.graph is graph
        assert state.cache.keys[0].data_ptr() == pointer
        torch.testing.assert_close(a_ids, repeated_ids, atol=0, rtol=0)
        torch.testing.assert_close(a_scores, repeated_scores, atol=0, rtol=0)
        torch.testing.assert_close(a_mask, repeated_mask, atol=0, rtol=0)

