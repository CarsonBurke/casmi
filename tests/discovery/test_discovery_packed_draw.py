"""CPU parity of whole-owner packing against the original V5 conditional step."""

from statistics import median
from time import perf_counter, process_time

import pytest
import torch

from casmi import usage
from casmi.aligned.writer import Writer, WriterConfig
from casmi.denovo.tokens import HEAVY, HEAVY_INDEX, Vocab
from scripts.discovery.free_draw import BATCH, WIDTH, PairedWorkspace, stream
from scripts.discovery.packed_draw import ALL, CHUNK, PackedWorkspace, lane_indices, retained


def test_pack_noncontiguous_owners_by_local_offset_with_retired_fillers():
    current = ALL
    for active_count in range(BATCH, -1, -1):
        # A multiplicative permutation keeps active rows away from a contiguous prefix.
        active = {i * 19 % BATCH for i in range(active_count)}
        offsets = retained(current, [q not in active for q in ALL])
        chosen = tuple(current[i] for i in offsets)
        assert chosen == tuple(sorted(set(chosen)))
        assert active.issubset(chosen)
        assert len(chosen) == (active_count + 3) // 4 * 4
        if chosen:
            logical = torch.arange(BATCH * WIDTH).view(BATCH, WIDTH)[list(chosen)].flatten()
            assert torch.equal(lane_indices(chosen, torch.device("cpu")), logical)
        current = chosen


def fixture(length=70):
    vocab = Vocab.build({"C", "O", "N"})
    config = WriterConfig(
        vocab=len(vocab.tokens),
        d=8,
        heads=1,
        enc_layers=1,
        dec_layers=2,
        ffn_mult=1,
        max_len=length,
        spectra=1,
        peaks=2,
        d_alt=4,
        mass_bands=4,
        lossless=True,
        context=2,
        context_layers=1,
        context_v2=True,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(827)
        model = Writer(config, vocab).eval()
        # The fresh model zeros these branches. Exercise all of them in the comparison.
        model.token.weight.mul_(0.2)
        for block in model.decoder:
            for layer in (block.out, block.cross_out, block.ffn[-1]):
                layer.weight.normal_(std=0.13)
        for attn in model.ctx_attn:
            attn.out.weight.normal_(std=0.13)
        memory = torch.randn(BATCH, 3, config.d)
        context = torch.randn(BATCH, 5, config.d)
        mask = torch.rand(BATCH, 3) > 0.4
        mask[:, 0] = True
        ctx_mask = torch.rand(BATCH, 5) > 0.4
        ctx_mask[::3] = False
    # Only real atoms and EOS are legal. Each draw consumes n atoms in a
    # stochastic order, then either emits EOS or reaches the token limit.
    sizes = torch.arange(BATCH) % 19 + 2
    sizes[[2, 4, 9, 11, 14, 19, 22, 27, 29, 30, 31]] = torch.tensor(
        [23, 29, 34, 45, 46, 60, 23, 37, 45, 68, 72]
    )
    heavy = torch.zeros(BATCH, len(HEAVY), dtype=torch.long)
    heavy[:, HEAVY_INDEX["C"]] = sizes // 2
    heavy[:, HEAVY_INDEX["N"]] = 1
    heavy[:, HEAVY_INDEX["O"]] = sizes - 1 - sizes // 2
    return model, vocab, (memory, mask, None, None, context, ctx_mask), heavy


def dense_round(workspace, heavy):
    """The unmodified dense body at its original 23-token synchronization points."""
    inner = workspace.inner
    inner.rng.manual_seed(workspace.rng.initial_seed())
    inner.reset(heavy)
    for start in range(0, inner.length - 1, CHUNK):
        for _ in range(min(CHUNK, inner.length - 1 - start)):
            inner._body()
        if inner._all_finished():
            break
    return (
        inner.ids.view(BATCH, WIDTH, -1).byte(),
        inner.score_cond.view(BATCH, WIDTH).clone(),
        inner.score_prior.view(BATCH, WIDTH).clone(),
        inner.done.view(BATCH, WIDTH).clone(),
    )


def _equal(left, right):
    for a, b in zip(left, right, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@torch.inference_mode()
def test_model_only_shrinks_after_all_owner_lanes_finish():
    model, vocab, memory, heavy = fixture()
    dense, packed = PairedWorkspace(model, vocab), PackedWorkspace(model, vocab)
    actual = []
    handle = model.decoder[0].register_forward_pre_hook(lambda _module, args: actual.append(len(args[0])))
    try:
        for item in (dense, packed):
            item.update_memory(*memory)
            item.rng.manual_seed(stream(1, 3))
        expected = dense_round(dense, heavy)
        assert actual == [1024] * 69
        actual.clear()
        output = packed.sample_rounds(heavy, 1)
        _equal(expected, output)
        assert actual == [1024] * 23 + [384] * 23 + [128] * 23
        assert packed.trace == [ALL, (0, 2, 4, 9, 11, 14, 19, 22, 27, 29, 30, 31), (14, 19, 30, 31)]
        assert torch.equal(dense.inner.rng.get_state(), packed.inner.rng.get_state())
        assert torch.equal(dense.inner.remaining, packed.inner.remaining)
        ids, score, prior, done = output
        assert done[:-1].all() and not done[-1].any()
        assert (ids[0, :, 3:] == vocab.eos).all() and (ids[30, :, -1] == vocab.eos).all()
        assert not prior.any() and score[31].unique().numel() > 1
    finally:
        handle.remove()
        dense.close()
        packed.close()


@torch.inference_mode()
def test_early_stop_and_remainder_after_conditional_memory_update():
    model, vocab, memory, heavy = fixture(length=28)
    packed = PackedWorkspace(model, vocab)
    try:
        packed.update_memory(*memory)
        with pytest.raises(ValueError, match="conditional"):
            packed.update_memory(*memory[:2], *memory[:2], *memory[4:])
        packed.rng.manual_seed(stream(0, 0))
        ids, _, _, done = packed.sample_rounds(heavy * 0, 1)
        assert done.all() and (ids[:, :, 1:24] == vocab.eos).all() and (ids[:, :, 24:] == vocab.pad).all()
        assert packed.trace == [ALL]
        changed = (*memory[:-1], torch.zeros_like(memory[-1]))
        packed.update_memory(*changed)
        dense = PairedWorkspace(model, vocab)
        dense.update_memory(*changed)
        dense.rng.manual_seed(stream(0, 0))
        try:
            _equal(dense_round(dense, heavy), packed.sample_rounds(heavy, 1))
            assert torch.equal(dense.inner.rng.get_state(), packed.inner.rng.get_state())
            assert int(packed.inner.cond_cache.position) == 27
        finally:
            dense.close()
    finally:
        packed.close()


@torch.inference_mode()
def profile():
    model, vocab, memory, heavy = fixture()
    dense, packed = PairedWorkspace(model, vocab), PackedWorkspace(model, vocab)
    try:
        for item in (dense, packed):
            item.update_memory(*memory)
            item.rng.manual_seed(stream(1, 3))
        expected = dense_round(dense, heavy)
        _equal(expected, packed.sample_rounds(heavy, 1))
        print("positions", 69 * BATCH * WIDTH, "->", sum(map(len, packed.trace)) * CHUNK * WIDTH)
        samples = [[], []]
        for accelerated in (False, True, True, False) * 2:
            cpu, wall = process_time(), perf_counter()
            got = packed.sample_rounds(heavy, 1) if accelerated else dense_round(dense, heavy)
            samples[accelerated].append((process_time() - cpu, perf_counter() - wall))
            _equal(expected, got)
        for slot, clock in enumerate(("cpu", "wall")):
            a, b = (1000 * median(pair[slot] for pair in arm) for arm in samples)
            print(f"{clock} ms/round {a:.3f} -> {b:.3f} ({a / b:.3f}x)")
    finally:
        dense.close()
        packed.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    with usage.Scope() as scope:
        profile()
    print(scope.report(), usage.process())
