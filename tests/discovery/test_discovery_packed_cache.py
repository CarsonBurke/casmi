"""Whole-owner KV movement at V5 EOS checks, using generated decoder inputs only."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from casmi.aligned.writer import Writer, WriterConfig
from casmi.denovo.fast_decode import GuidedDecodeWorkspace
from casmi.denovo.model import Generator, GeneratorConfig
from casmi.denovo.tokens import Vocab
from scripts.discovery.packed_cache import compact

CHUNK = 23
OWNERS = 12


def _workspace(context, width):
    vocab = Vocab(("<pad>", "<bos>", "<eos>", "C", "N", "O", "(", ")"))
    config = dict(vocab=len(vocab.tokens), d=16, heads=2, enc_layers=1, dec_layers=2, ffn_mult=2, max_len=70)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(334)
        if context:
            model = Writer(WriterConfig(**config, context=2), vocab).eval()
            for layer in model.ctx_attn:
                layer.out.weight.normal_(0, 0.1)
        else:
            model = Generator(GeneratorConfig(**config)).eval()
        # Activate the normally zero-initialized attention and feed-forward outputs.
        for layer in model.decoder:
            for out in (layer.out, layer.cross_out, layer.ffn[-1]):
                out.weight.normal_(0, 0.1)
        mask = torch.arange(8)[None] <= torch.arange(OWNERS)[:, None] % 8
        ctx_mask = torch.arange(5)[None] < torch.arange(OWNERS)[:, None] % 4
        return GuidedDecodeWorkspace(
            model,
            vocab,
            torch.randn(OWNERS, 8, config["d"]),
            mask,
            None,
            None,
            torch.tensor(vocab.atoms(), dtype=torch.float32),
            width,
            config["max_len"],
            graph_chunk=CHUNK,
            fp32=True,
            use_prior=False,
            compact_cross=True,
            grouped_cross=True,
            ctx_mem=torch.randn(OWNERS, 5, config["d"]) if context else None,
            ctx_mask=ctx_mask if context else None,
        )


def _conditioning(cache):
    yield cache.mask
    for k, v in cache.cross:
        yield k
        yield v
    if cache.ctx is not None:
        yield cache.ctx_some
        yield cache.ctx_mask
        for k, v in cache.ctx:
            yield k
            yield v


def _self(cache):
    return [*cache.keys, *cache.values]


@pytest.mark.parametrize("owners", [(0, 1, 4, 6, 7, 8, 10, 11), (0, 8, 9, 11), (0, 1, 2, 3)])
@torch.inference_mode()
def test_all_32_draws_and_layer_prefixes_with_untouched_future(owners, monkeypatch):
    cache = _workspace(context=True, width=32).cond_cache
    for i, t in enumerate(_self(cache)):
        t.copy_(torch.arange(t.numel()).reshape_as(t) + i * t.numel())
    cache.position.fill_(CHUNK)
    before = deepcopy(cache)
    selects = []
    sources = {t.data_ptr() for t in _self(cache)}
    select = torch.index_select

    def trace(t, axis, index, *, out):
        if t.untyped_storage().data_ptr() in sources:
            selects.append((t.shape[2], index.numel(), out.untyped_storage().data_ptr()))
        return select(t, axis, index, out=out)

    monkeypatch.setattr(torch, "index_select", trace)
    packed = compact(cache, owners, CHUNK)
    assert packed.cross_draws == 32 and packed.grouped_cross
    assert packed.position is cache.position
    moved = sum(a != b for a, b in enumerate(owners))
    assert len(selects) == (len(sources) if moved else 0)
    assert all(length == CHUNK and picked == moved for length, picked, _ in selects)
    assert len({ptr for _, _, ptr in selects} - sources) <= 1
    lanes = torch.arange(OWNERS * 32).view(OWNERS, 32)[list(owners)].flatten()
    for prev, master, now in zip(_self(before), _self(cache), _self(packed), strict=True):
        assert master.data_ptr() == now.data_ptr()
        assert torch.equal(now[:, :, :CHUNK], prev[lanes, :, :CHUNK])
        assert torch.equal(master[:, :, CHUNK:], prev[:, :, CHUNK:])
        assert torch.equal(master[len(lanes) :], prev[len(lanes) :])
    for prev, master, now in zip(
        _conditioning(before),
        _conditioning(cache),
        _conditioning(packed),
        strict=True,
    ):
        assert torch.equal(prev, master)
        assert torch.equal(now, prev[list(owners)])
        assert now.stride() == master.stride()


@pytest.mark.parametrize("context", [False, True], ids=["generator", "writer-context"])
@torch.inference_mode()
def test_real_decoder_steps_after_two_shrinks_with_partial_eos_and_fillers(context):
    ws = _workspace(context, width=4)
    master = ws.cond_cache
    dense = deepcopy(master)
    active = master
    lanes = torch.arange(ws.total)
    keep = lanes
    # Owner 0 has reached EOS before 23, but is retained to fill a bin.
    # Other retained owners include both EOS and live trajectories.
    stop = torch.where(lanes < 4, 6, torch.where(lanes % 4 == 1, 11, 68))
    for t in range(2 * CHUNK + 1):
        if t in (CHUNK, 2 * CHUNK):
            chosen = (0, 2, 3, 4, 7, 9, 10, 11) if t == CHUNK else (1, 3, 5, 7)
            active = compact(active, chosen, t)
            keep = keep.view(-1, ws.width)[list(chosen)].flatten()
            assert active.position is master.position
            assert (active.ctx is not None) == context
        token = torch.where(stop <= t, ws.vocab.eos, 3 + (lanes + t) % 5)
        remaining = (stop - t).clamp_min(0)[:, None].expand_as(ws.remaining)
        expected = ws.model.step(token, remaining, dense)
        actual = ws.model.step(token[keep], remaining[keep], active)
        assert torch.equal(actual, expected[keep])
        assert int(master.position) == int(dense.position) == t + 1
    for full, packed in zip(_self(dense), _self(active), strict=True):
        assert torch.equal(packed[:, :, : t + 1], full[keep, :, : t + 1])


@torch.inference_mode()
def test_bad_ancestry_fails_before_destructive_changes():
    cache = _workspace(context=True, width=2).cond_cache
    cache.position.fill_(CHUNK)
    cache.keys[0][:, :, 0] = torch.arange(24)[:, None, None]
    before = cache.keys[0].clone()
    for bad in [(), (3, 3), (5, 2), (-1, 2), (True, 3), (2, OWNERS), tuple(range(OWNERS))]:
        with pytest.raises(ValueError, match="owner"):
            compact(cache, bad, CHUNK)
    for prefix in (-1, 0, 22, 24, 80):
        with pytest.raises(ValueError, match="prefix"):
            compact(cache, (2, 4), prefix)
    for invalid in (
        replace(cache, grouped_cross=False),
        replace(cache, ctx_some=None),
        replace(cache, ctx_mask=cache.ctx_mask[:-1]),
        replace(cache, cross_draws=1),
    ):
        with pytest.raises(ValueError):
            compact(invalid, (2, 4), CHUNK)
    assert torch.equal(cache.keys[0], before)
