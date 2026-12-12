"""Independent paired V5 stream checks. Only the GPU graph replay is emulated."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from casmi.aligned.writer import Writer, WriterConfig
from casmi.denovo.tokens import HEAVY_INDEX, Vocab
from scripts.discovery import free_draw, packed_draw

Q = WIDTH = 32
CHUNK = 23
ALL = tuple(range(Q))


class _EagerGraph:
    """Run the frozen dense sampler, including its own EOS checks and output copies."""

    def __init__(self, inner):
        self.inner = inner

    def replay(self):
        for _ in range(CHUNK):
            self.inner._body()


def _sample(workspace, evidence, heavy, seed, rounds):
    workspace.rng.manual_seed(seed)
    workspace.update_memory(*evidence)
    if type(workspace) is free_draw.PairedWorkspace:
        assert workspace.inner.graph_chunk == CHUNK and (workspace.inner.length - 1) % CHUNK == 0
        workspace.inner.graph = _EagerGraph(workspace.inner)
    tape = workspace.sample_rounds(heavy, rounds)
    return tape, workspace.inner.rng.get_state()


def _equal(left, right):
    for name, a, b in zip(("ids", "conditional", "prior", "done"), left[0], right[0], strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), f"different {name} bytes"
    assert torch.equal(left[1], right[1]), "generator state differs"


def _heavy(model, counts):
    return torch.tensor(counts)[:, None] * model.token_atoms[3]


def _memories():
    generator = torch.Generator().manual_seed(241)
    memory = torch.randn(Q, 3, 8, generator=generator)
    context = torch.randn(Q, 2, 8, generator=generator)
    mask = torch.arange(3)[None, :] <= torch.arange(Q)[:, None] % 3
    context_mask = torch.arange(2)[None, :] < torch.arange(Q)[:, None] % 3
    return memory, mask, None, None, context, context_mask


@torch.inference_mode()
def test_real_cached_writer_noncontiguous_survivors_keep_every_score_bit():
    # All three atom tokens consume exactly one C. EOS therefore has known
    # boundaries, while sampled tokens and log probabilities vary per draw.
    vocab = Vocab(("<pad>", "<bos>", "<eos>", "C", "c", "[C]"))
    config = WriterConfig(
        vocab=len(vocab.tokens),
        max_len=70,
        d=8,
        heads=1,
        ffn_mult=1,
        enc_layers=1,
        dec_layers=2,
        context=2,
        context_layers=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(632)
        model = Writer(config, vocab).eval()
        # Exercise memory, prefix and context paths, which initialize at zero.
        model.token.weight.normal_(0, 0.25)
        for block in model.decoder:
            block.out.weight.normal_(0, 0.12)
            block.cross_out.weight.normal_(0, 0.15)
        model.ctx_attn[0].out.weight.normal_(0, 0.18)

    count = [2] * Q
    count[1], count[6], count[16], count[19], count[23], count[31] = 23, 22, 45, 46, 49, 70
    args = (_memories(), _heavy(model, count), free_draw.stream(2, 4), 1)
    dense = free_draw.PairedWorkspace(model, vocab)
    packed = packed_draw.PackedWorkspace(model, vocab)
    try:
        reference = _sample(dense, *args)
        observed = _sample(packed, *args)
        _equal(reference, observed)
        assert packed.trace == [ALL, (0, 1, 2, 3, 16, 19, 23, 31), (0, 19, 23, 31)]
        ids, score, prior, done = observed[0]
        assert done[:-1].all() and not done[-1].any()
        assert (ids[6, :, 23:] == vocab.eos).all() and (ids[1, :, 23] != vocab.eos).all()
        assert (ids[16, :, 46:] == vocab.eos).all() and (ids[19, :, 46] != vocab.eos).all()
        assert score[19].unique().numel() > 1 and not prior.any()
    finally:
        packed.close()
        dense.close()


class _Script:
    """Cheap owner-dependent logits for many rounds with a controlled rare delay."""

    config = SimpleNamespace(heads=1, d=8, max_len=70)
    vocab = Vocab(("<pad>", "<bos>", "<eos>", "C", "c", "-"))
    token_atoms = torch.as_tensor(vocab.atoms(), dtype=torch.float32)

    def __init__(self):
        self.decoder = [self]
        self.ctx_attn = [self]

    @staticmethod
    def project_cached_memory(memory):
        return memory[:, None], memory[:, None]

    project_context = project_cached_memory

    def step(self, token, remaining, cache):
        assert cache.grouped_cross and cache.cross_draws == WIDTH
        x = cache.cross[0][1][:, 0, 0, 0] + cache.ctx_some * cache.ctx[0][1][:, 0, 0, 0]
        signal = x.repeat_interleave(WIDTH) + token * 0.05
        logits = signal.new_zeros((len(token), 6))
        logits[:, 3] = signal
        logits[:, 4] = -signal + remaining[:, HEAVY_INDEX["C"]] * 0.02
        logits[:, 5] = -30 if int(cache.position) == 0 else -torch.inf
        cache.position.add_(1)
        return logits


@pytest.mark.parametrize(("route", "rounds", "prefix"), [(0, 5, 80), (1, 2, 32), (2, 1, 16)])
@torch.inference_mode()
def test_dummy_straggler_changes_stop_without_desynchronizing_arms(monkeypatch, route, rounds, prefix):
    model = _Script()
    dense = free_draw.PairedWorkspace(model, model.vocab)
    packed = packed_draw.PackedWorkspace(model, model.vocab)
    stream = free_draw.stream(route, 26)
    assert stream == 173 + 5 * (3 * 26 + route)
    # The actual final slab has 13 real owners and repeats the last
    # owner 19 times, preserving its conditioning but drawing independently.
    index = torch.arange(Q).clamp_max(12)
    memory, mask, _, _, context, _ = _memories()
    present = (index == 12)[:, None].expand(-1, 2)
    original = torch.multinomial
    log = []

    def observe(probs, n, *, generator):
        assert probs.shape == (1024, 6) and n == 1
        sampled = original(probs, n, generator=generator)
        log.append((generator.initial_seed(), generator.get_state().numpy().tobytes()))
        if probs[0, 5] > 0:
            # Force one legal low-probability first-step outcome *after* the
            # real full-size draw. A single hidden lane needs one more atom
            # step, triggering an extra chunk even though all real draws end.
            sampled.masked_fill_(sampled == 5, 3)
            sampled[-1, 0] = 5
        return sampled

    monkeypatch.setattr(torch, "multinomial", observe)

    def run(workspace, native, count):
        evidence = (memory[index], mask[index], None, None, context[index], present & native)
        heavy = _heavy(model, [4] * 12 + [22 if native else 4])[index]
        log.clear()
        tape = _sample(workspace, evidence, heavy, stream, count)
        steps = 46 if native else 23
        assert [s for s, _ in log] == [stream + r for r in range(count) for _ in range(steps)]
        return tape, tuple(log)

    try:
        arms = {}
        for native in (True, False):
            expected, before = run(dense, native, rounds)
            actual, after = run(packed, native, rounds)
            _equal(expected, actual)
            assert before == after
            arms[native] = actual[0]
        assert packed.trace == [ALL, (0, 1, 2, 31)] * rounds + [ALL] * rounds
        native, free = arms[True], arms[False]
        # The first twelve owners receive identical conditions. Each round
        # consumes an extra 23 native draws yet the next round must realign.
        assert torch.equal(native[0][:12, :, :24], free[0][:12, :, :24])
        assert torch.equal(native[1][:12].view(torch.uint8), free[1][:12].view(torch.uint8))
        assert (native[0][:13, :, 23:47] == model.vocab.eos).all()
        assert (native[0][31, WIDTH - 1 :: WIDTH, 23] != model.vocab.eos).all()
        assert (native[0][..., 47:] == model.vocab.pad).all()
        assert (free[0][..., 24:] == model.vocab.pad).all()
        # Reusing the workspace after the other arm must reproduce a smaller
        # allocation even when the requested prefix cuts a round in half.
        smaller, _ = run(packed, True, (prefix + WIDTH - 1) // WIDTH)
        for full, part in zip(native, smaller[0], strict=True):
            assert torch.equal(full[:, :prefix].view(torch.uint8), part[:, :prefix].view(torch.uint8))
    finally:
        dense.close()
        packed.close()


@torch.inference_mode()
def test_detects_packed_owner_number_substituted_for_logical_index(monkeypatch):
    model = _Script()
    dense = free_draw.PairedWorkspace(model, model.vocab)
    packed = packed_draw.PackedWorkspace(model, model.vocab)
    count = [2] * Q
    count[9], count[25] = 25, 27
    args = (_memories(), _heavy(model, count), free_draw.stream(0, 2), 1)
    try:
        reference = _sample(dense, *args)
        _equal(reference, _sample(packed, *args))
        # Common bug: use compacted offsets to gather and scatter. This has
        # valid shapes and consumes the same RNG but loses active rows 9,25.
        monkeypatch.setattr(
            packed_draw,
            "lane_indices",
            lambda owners, device: torch.arange(len(owners) * WIDTH, device=device),
        )
        mutant = _sample(packed, *args)
        assert torch.equal(reference[1], mutant[1])
        with pytest.raises(AssertionError, match="different (ids|conditional) bytes"):
            _equal(reference, mutant)
    finally:
        dense.close()
        packed.close()
