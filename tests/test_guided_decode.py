"""Unit tests for PMI-guided autoregressive decoding (`GuidedDecodeWorkspace`)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from casmi.aligned.writer import Writer, WriterConfig
from casmi.denovo.fast_decode import DecodeWorkspace, GuidedDecodeWorkspace
from casmi.denovo.tokens import Vocab


def _tiny_writer():
    vocab = Vocab(("<pad>", "<bos>", "<eos>", "C", "N", "O", "(", ")", "1", "="))
    cfg = WriterConfig(
        vocab=len(vocab.tokens), pad=0, adducts=8, d=32, heads=4, enc_layers=2, dec_layers=2,
        ffn_mult=2, max_len=16, spectra=3, peaks=8, alts=2, d_alt=16, mass_bands=8,
        sources=2, energies=2, lossless=True,
    )
    torch.manual_seed(0)
    model = Writer(cfg, vocab).eval()
    return model, vocab


def test_guided_probs_no_nan_and_matches_formula():
    model, vocab = _tiny_writer()
    device = torch.device("cpu")
    mc = torch.randn(1, 12, 32)
    mkc = torch.ones(1, 12, dtype=torch.bool)
    mp = torch.randn(1, 1, 32)
    mkp = torch.ones(1, 1, dtype=torch.bool)

    gws = GuidedDecodeWorkspace(model, vocab, mc, mkc, mp, mkp, model.token_atoms, width=4, length=16, guidance=0.75)
    heavy = torch.zeros(1, model.token_atoms.shape[-1])
    heavy[0, 0] = 2.0  # C2
    gws.reset(heavy)

    lc = torch.randn(4, len(vocab.tokens))
    lp = torch.randn(4, len(vocab.tokens))
    logp_c, logp_p, probs = gws._guided_probs(lc, lp)
    assert torch.isfinite(probs).all()
    assert torch.allclose(probs.sum(-1), torch.ones(4), atol=1e-5)
    # pad, bos, eos, N, O are disallowed when remaining = C2
    for bad in (vocab.pad, vocab.bos, vocab.eos, vocab.tokens.index("N"), vocab.tokens.index("O")):
        assert (probs[:, bad] == 0).all()

    # Check exact PMI boost relative to w=0: higher (logp_c - logp_p) gets strictly higher probability ratio.
    gws.set_guidance(0.0)
    _, _, probs0 = gws._guided_probs(lc, lp)
    c_idx = vocab.tokens.index("C")
    eq_idx = vocab.tokens.index("=")
    pmi_diff = (logp_c[:, c_idx] - logp_p[:, c_idx]) - (logp_c[:, eq_idx] - logp_p[:, eq_idx])
    log_ratio_w = torch.log(probs[:, c_idx] / probs[:, eq_idx])
    log_ratio_0 = torch.log(probs0[:, c_idx] / probs0[:, eq_idx])
    assert torch.allclose(log_ratio_w - log_ratio_0, 0.75 * pmi_diff, atol=1e-5)


def test_guided_scores_match_exact_step_logprobs():
    model, vocab = _tiny_writer()
    mc = torch.randn(1, 12, 32)
    mkc = torch.ones(1, 12, dtype=torch.bool)
    mp = torch.randn(1, 1, 32)
    mkp = torch.ones(1, 1, dtype=torch.bool)

    gws = GuidedDecodeWorkspace(model, vocab, mc, mkc, mp, mkp, model.token_atoms, width=4, length=16, guidance=0.5)
    heavy = torch.zeros(1, model.token_atoms.shape[-1])
    heavy[0, 0] = 2.0
    gws.rng.manual_seed(123)
    gws.reset(heavy)
    with torch.inference_mode():
        for _ in range(6):
            gws._body()

    # Recompute exact teacher-forced logp under cond and prior memories for the drawn tokens!
    ids = gws.ids[:, :7]  # BOS + 6 tokens
    assert torch.isfinite(gws.score_cond).all()
    assert torch.isfinite(gws.score_prior).all()
    with torch.inference_mode():
        rem = heavy.expand(4, -1).clone()
        sc_ref = torch.zeros(4)
        sp_ref = torch.zeros(4)
        done = torch.zeros(4, dtype=torch.bool)
        # Re-step through fresh DecodeCache instances to verify exact parity (no compile on CPU)
        from casmi.denovo.model import DecodeCache
        def _fresh_cache(mem, mk):
            cross = [b.project_cached_memory(mem) for b in model.decoder]
            sh = (4, model.config.heads, 16, model.config.d // model.config.heads)
            return DecodeCache([k.new_zeros(sh) for k, _ in cross], [v.new_zeros(sh) for _, v in cross],
                               [(k.expand(4, *k.shape[1:]), v.expand(4, *v.shape[1:])) for k, v in cross],
                               mk.clone().expand(4, -1), torch.zeros((), dtype=torch.long))
        cc, cp = _fresh_cache(mc, mkc), _fresh_cache(mp, mkp)
        for t in range(6):
            tok_in = ids[:, t]
            lc = model.step(tok_in, rem, cc)
            lp = model.step(tok_in, rem, cp)
            allowed = (model.token_atoms[None] <= rem[:, None]).all(-1)
            allowed[:, vocab.pad] = False
            allowed[:, vocab.bos] = False
            allowed[:, vocab.eos] = (rem == 0).all(-1)
            inv = ~allowed | done[:, None]
            lc = lc.float().masked_fill(inv, -torch.inf)
            lp = lp.float().masked_fill(inv, -torch.inf)
            lc[:, vocab.eos] = torch.where(done, 0.0, lc[:, vocab.eos])
            lp[:, vocab.eos] = torch.where(done, 0.0, lp[:, vocab.eos])
            nxt = ids[:, t + 1]
            sc_ref += F.log_softmax(lc, -1).gather(1, nxt[:, None])[:, 0]
            sp_ref += F.log_softmax(lp, -1).gather(1, nxt[:, None])[:, 0]
            rem = rem - model.token_atoms[nxt]
            done = done | (nxt == vocab.eos)
    assert torch.allclose(gws.score_cond, sc_ref, atol=1e-4)
    assert torch.allclose(gws.score_prior, sp_ref, atol=1e-4)


def test_guided_q_batch_and_cond_only_and_context():
    vocab = Vocab(("<pad>", "<bos>", "<eos>", "C", "N", "O", "(", ")", "1", "="))
    cfg = WriterConfig(
        vocab=len(vocab.tokens), pad=0, adducts=8, d=32, heads=4, enc_layers=2, dec_layers=2,
        ffn_mult=2, max_len=16, spectra=3, peaks=8, alts=2, d_alt=16, mass_bands=8,
        sources=2, energies=2, lossless=True, context=2,
    )
    torch.manual_seed(1)
    model = Writer(cfg, vocab).eval()
    # Non-zero context projections so context actually changes logits
    with torch.no_grad():
        for attn in model.ctx_attn:
            attn.out.weight.normal_(0, 0.05)

    mc = torch.randn(2, 12, 32)
    mkc = torch.ones(2, 12, dtype=torch.bool)
    cm = torch.randn(2, 10, 32)
    cmk = torch.ones(2, 10, dtype=torch.bool)
    cmk[1] = False  # second query is blind (k=0)

    heavy = torch.zeros(2, model.token_atoms.shape[-1])
    heavy[0, 0] = 2.0
    heavy[1, 0] = 3.0

    # q_batch=2 with use_prior=False (fast w=0 path) and context enabled
    gws = GuidedDecodeWorkspace(
        model, vocab, mc, mkc, None, None, model.token_atoms,
        width=4, length=16, guidance=0.0, ctx_mem=cm, ctx_mask=cmk, use_prior=False,
    )
    gws.rng.manual_seed(7)
    gws.reset(heavy)
    with torch.inference_mode():
        for _ in range(5):
            gws._body()
    assert torch.isfinite(gws.score_cond).all()
    assert (gws.score_prior == 0).all()
    # Updating memory with new tensors must not crash and keeps shapes valid
    gws.update_memory(torch.randn(2, 12, 32), mkc, None, None, torch.randn(2, 10, 32), cmk)
    gws.reset(heavy)
    with torch.inference_mode():
        gws._body()
    assert torch.isfinite(gws.score_cond).all()


@pytest.mark.parametrize("use_prior", [False, True])
@torch.inference_mode()
def test_compact_per_query_cache_preserves_draws_and_rebound_context(use_prior):
    model, vocab = _tiny_writer()
    model = Writer(replace(model.config, context=2), vocab).eval()
    for block in model.decoder:
        block.cross_out.weight.normal_(0, 0.05)
    for attention in model.ctx_attn:
        attention.out.weight.normal_(0, 0.05)
        attention.out.bias.normal_(0, 0.05)

    def memories(blind_query):
        mc, cm = torch.randn(2, 12, 32), torch.randn(2, 10, 32)
        mkc, cmk = torch.ones(2, 12, dtype=torch.bool), torch.ones(2, 10, dtype=torch.bool)
        mkc[0, -3:] = False
        cmk[blind_query] = False
        mp = torch.randn(2, 1, 32) if use_prior else None
        mkp = torch.ones(2, 1, dtype=torch.bool) if use_prior else None
        return mc, mkc, mp, mkp, cm, cmk

    mc, mkc, mp, mkp, cm, cmk = memories(1)
    heavy = torch.zeros(2, model.token_atoms.shape[-1])
    heavy[:, 0] = torch.tensor([2., 3.])
    options = dict(width=4, length=16, guidance=0.3 if use_prior else 0.,
                   ctx_mem=cm, ctx_mask=cmk, use_prior=use_prior)
    dense = GuidedDecodeWorkspace(model, vocab, mc, mkc, mp, mkp, model.token_atoms, **options)
    compact = GuidedDecodeWorkspace(model, vocab, mc, mkc, mp, mkp, model.token_atoms, **options, compact_cross=True)
    grouped = GuidedDecodeWorkspace(model, vocab, mc, mkc, mp, mkp, model.token_atoms,
                                    **options, compact_cross=True, grouped_cross=True)
    assert grouped.cond_cache.cross[0][0].shape[2] == 16
    assert grouped.cond_cache.ctx[0][0].shape[2] == 16
    assert dense.cond_cache.cross[0][0].shape[0] == 8
    assert compact.cond_cache.cross[0][0].shape[0] == 2
    assert compact.cond_cache.ctx[0][0].shape[0] == 2
    with pytest.raises(ValueError, match="beam reordering"):
        compact.cond_cache.index_select(torch.arange(8))
    for ws in (dense, compact, grouped):
        ws.rng.manual_seed(7)

    for bound in (None, memories(0)):
        for ws in (dense, compact, grouped):
            if bound is not None:
                ws.update_memory(*bound)
            ws.reset(heavy)
        for _ in range(8):
            dense._body()
            compact._body()
            grouped._body()
            torch.testing.assert_close(grouped.ids, dense.ids)
            torch.testing.assert_close(grouped.score_cond, dense.score_cond, atol=1.e-5, rtol=1.e-5)
            torch.testing.assert_close(grouped.score_prior, dense.score_prior, atol=1.e-5, rtol=1.e-5)
            torch.testing.assert_close(grouped.done, dense.done)
            assert not grouped.cond_cache.mask[:, 12:].any()
            assert not grouped.cond_cache.ctx_mask[:, 10:].any()
            assert torch.equal(dense.ids, compact.ids)
            assert torch.equal(dense.score_cond.view(torch.int32), compact.score_cond.view(torch.int32))
            assert torch.equal(dense.score_prior.view(torch.int32), compact.score_prior.view(torch.int32))
            assert torch.equal(dense.done, compact.done)
        assert torch.equal(dense.rng.get_state(), compact.rng.get_state())


def test_flash_prefix_views_native_kv_and_passes_each_lane_length(monkeypatch):
    import torch.nn.attention.varlen

    from casmi.denovo.model import PrefixCache, prefix_attention

    batch, heads, length, dim = 2, 4, 7, 8
    key = torch.randn(batch * length, heads, dim)
    val = torch.randn_like(key)
    query = torch.randn(batch, heads, 1, dim)
    starts = torch.arange(batch + 1, dtype=torch.int32)
    used = torch.tensor([1, 4], dtype=torch.int32)
    prefix = PrefixCache(starts, starts * length, used, torch.tensor([True, False]))
    seen = []

    def read(queries, keys, values, q_offsets, k_offsets, max_q, max_k, *, seqused_k, num_splits):
        assert keys.untyped_storage().data_ptr() == key.untyped_storage().data_ptr()
        assert values.untyped_storage().data_ptr() == val.untyped_storage().data_ptr()
        assert (max_q, max_k, num_splits) == (1, length, 1)
        torch.testing.assert_close(q_offsets, starts)
        torch.testing.assert_close(k_offsets, starts * length)
        torch.testing.assert_close(seqused_k, used)
        seen.append(True)
        return queries

    monkeypatch.setattr(torch.nn.attention.varlen, "varlen_attn", read)
    result = prefix_attention(query, key, val, prefix)
    assert seen == [True]
    torch.testing.assert_close(result, query)


def test_cached_decoder_autocast_weights_leave_tied_embedding_fp32():
    from scripts.editsearch.c3_neural_writer import cache_decoder_weights

    model, vocab = _tiny_writer()
    model = Writer(replace(model.config, context=2), vocab).eval()
    embedded = model.token.weight.detach().clone()
    dense = model.decoder[0].qkv.weight.detach().clone()
    assert model.output.weight is model.token.weight
    cache_decoder_weights(model)
    assert model.token.weight.dtype == torch.float32
    torch.testing.assert_close(model.token.weight, embedded)
    torch.testing.assert_close(model.output.weight, embedded.bfloat16())
    torch.testing.assert_close(model.decoder[0].qkv.weight, dense.bfloat16())


def test_flat_flash_cache_survives_aot_functionalization(monkeypatch):
    import torch.nn.attention.varlen

    from casmi.denovo.model import DecodeCache, DecoderBlock, GeneratorConfig, PrefixCache

    batch, heads, length, dim = 2, 4, 7, 8
    starts = torch.arange(batch + 1, dtype=torch.int32)

    def read(_queries, _keys, values, _q_offsets, k_offsets, _max_q, _max_k, *, seqused_k, num_splits):
        return values.index_select(0, (k_offsets[:-1] + seqused_k - 1).long())

    monkeypatch.setattr(torch.nn.attention.varlen, "varlen_attn", read)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    block = DecoderBlock(GeneratorConfig(d=heads * dim, heads=heads)).eval()
    with torch.no_grad():
        block.out.weight.fill_(.05)
    flat = torch.zeros(batch * length, heads, dim)
    prefix = PrefixCache(starts, starts * length, starts[:-1].clone(), torch.tensor([False, True]))
    cross = torch.zeros(batch, heads, 3, dim)
    mask = torch.ones(batch, 3, dtype=torch.bool)
    state = DecodeCache([flat.clone()], [flat.clone()], [(cross, cross)], mask, torch.tensor(3), prefix=prefix)
    token = torch.randn(batch, 1, heads * dim)
    compiled = torch.compile(block, fullgraph=True, backend="aot_eager")
    with torch.inference_mode():
        assert compiled(token, (cross, cross), mask, state).isfinite().all()
    assert state.values[0].shape == flat.shape
    assert state.values[0].abs().sum((1, 2)).nonzero().ravel().tolist() == [3, 10]
    assert state.prefix.used.tolist() == [4, 1]
