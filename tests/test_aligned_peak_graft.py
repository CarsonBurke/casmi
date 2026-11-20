"""All-peak reader tests on fixed-size CPU fixtures."""

import numpy as np
import torch
from torch import nn

from casmi.aligned.peak_graft import PeakGraft, _read_buckets, _read_peaks
from casmi.aligned.writer import ABSENT, N_ELEMENTS, Writer, WriterConfig
from casmi.denovo.tokens import Vocab
from casmi.inverse.annotate import formula_counts


def writer_fixture():
    vocab = Vocab.build({"C", "O"})
    config = WriterConfig(vocab=len(vocab.tokens), pad=vocab.pad, d=24, heads=4,
                          enc_layers=1, dec_layers=1, ffn_mult=2, spectra=2, peaks=3,
                          mass_bands=4, d_alt=8)
    writer = Writer(config, vocab).eval()
    # The checkpoint's cross branch has already learned to use evidence.
    nn.init.eye_(writer.decoder[0].cross_out.weight)
    writer.requires_grad_(False)
    formula = torch.as_tensor(formula_counts(["CH4O", "CH4O"]))
    precursor = torch.tensor([[80.0, 80.0], [80.0, 80.0]])
    memory, mask = writer.encode(
        formula, source=torch.zeros(2, dtype=torch.long),
        s_adduct=torch.tensor([[0, -1], [-1, -1]]), s_ce=torch.full((2, 2, 1), torch.nan),
        s_pmz=precursor, p_slot=torch.tensor([[0, ABSENT, ABSENT], [ABSENT, ABSENT, ABSENT]]),
        p_mz=torch.tensor([[31.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        p_w=torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        p_n=torch.zeros((2, 3), dtype=torch.long), p_alt=torch.zeros((2, 3, config.alts, N_ELEMENTS)),
        p_err=torch.zeros((2, 3, config.alts)), p_kind=torch.zeros((2, 3, config.alts), dtype=torch.long),
    )
    tokens = torch.tensor(vocab.encode("CO"), dtype=torch.long).repeat(2, 1)
    return writer, formula, precursor, memory, mask, tokens


def test_fresh_graft_reproduces_frozen_decoder_and_trains_through_it():
    writer, formula, precursor, memory, mask, tokens = writer_fixture()
    graft = PeakGraft(writer.config, width=16, heads=2, latents=4)
    evidence = dict(mz=torch.tensor([31.0, 14.0]), intensity=torch.tensor([1.0, .001]),
                    bag_offsets=(0, 2, 2), scan_slot=torch.zeros(2, dtype=torch.long),
                    mark_log_ratio=torch.tensor([1.0, .1]))
    owner = torch.arange(2)
    baseline = writer.read(tokens, owner, formula, memory, mask)
    updated, present = graft(memory, mask, precursor, **evidence)
    assert present is mask
    torch.testing.assert_close(updated, memory, rtol=0, atol=0)
    scores = writer.read(tokens, owner, formula, updated, present)
    torch.testing.assert_close(scores, baseline, rtol=0, atol=0)

    scores[0, 0].backward()
    assert all(p.grad is None for p in writer.parameters())
    assert graft.output.weight.grad.abs().max() > 0
    with torch.no_grad():
        graft.output.weight.add_(graft.output.weight.grad, alpha=-.01)
    graft.zero_grad(set_to_none=True)
    updated, _ = graft(memory, mask, precursor, **evidence)
    torch.testing.assert_close(updated[1], memory[1], rtol=0, atol=0)
    torch.testing.assert_close(updated[~mask], memory[~mask], rtol=0, atol=0)
    writer.read(tokens, owner, formula, updated, mask)[0, 0].backward()
    assert graft.peak_kv[-1].weight.grad.abs().max() > 0


def test_ragged_mark_bias_uses_last_peak_and_keeps_rows_separate():
    query = torch.zeros((3, 2, 1, 2))
    query[..., -1] = 8
    key = torch.zeros((514, 1, 2))
    key[512, 0, 1] = np.log(512)
    value = torch.zeros_like(key)
    value[512, 0, 0] = 1
    value[513, 0, 1] = 2
    offsets = np.array([0, 513, 513, 514])
    result = _read_peaks(query, key, value, offsets, np.array([0, 2]), scale=.125)
    expected = torch.tensor([[.5, 0.0], [0.0, 0.0], [0.0, 2.0]])
    torch.testing.assert_close(result[:, :, 0, :], expected[:, None, :].expand(-1, 2, -1))


def test_stable_read_matches_ragged_attention_with_odd_and_empty_bags():
    rng = torch.Generator().manual_seed(5)
    offsets = np.array([0, 3, 3, 516, 517, 535])
    active = np.flatnonzero(np.diff(offsets))
    q = torch.randn((5, 3, 4, 8), generator=rng)
    k = torch.randn((535, 4, 8), generator=rng)
    v = torch.randn(k.shape, generator=rng)
    reference = _read_peaks(q, k, v, offsets, active, scale=.25)
    robust = _read_buckets(q, k, v, offsets, active, scale=.25)
    torch.testing.assert_close(robust, reference, atol=1e-6, rtol=1e-5)
