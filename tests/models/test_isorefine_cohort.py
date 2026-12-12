"""CPU fixtures for IsoRefine's opt-in acquisition-owned random draws and termination."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.c3gen.isorefine_serve import (
    IsoRefineServeRunner,
    _acquisition_key,
    _AcquisitionWorkspace,
    _uniforms,
    build_acquired_from_bags,
)
from casmi.chem import parse_formula
from casmi.denovo.fast_decode import GuidedDecodeWorkspace
from casmi.denovo.tokens import Vocab, heavy_counts


def _bag(mass, name, intensity=1.0):
    return SimpleNamespace(
        molecule_id=name,
        scans=[
            SimpleNamespace(
                raw_mzs=[30.0, 42.0, 50.0],
                raw_ints=[0.2, intensity, 0.3],
                precursor_mz=mass,
                adduct="[M+H]+",
                ce_ev=[ce],
            )
            for ce in (10, 30)
        ],
    )


def _keys(bags):
    acquired, spectra = build_acquired_from_bags(bags, vocab=None)
    return [_acquisition_key(acquired, ids, 20261203) for ids in spectra]


def test_key_uses_observations_without_external_ids_offsets_or_query_order():
    first, second = _bag(61, "a"), _bag(70, "b")
    repeated = _bag(61, "renamed")
    repeated.scans.reverse()
    a, b = _keys([first, second])
    assert a != b
    assert [b, a] == _keys([second, repeated])
    assert _keys([first])[0] == a != _keys([_bag(61, "a", 0.4)])[0]


def test_independent_streams_for_padded_batches_temperature_and_rounds():
    a, b = _keys([_bag(61, "a"), _bag(75, "b")])
    draw = _uniforms([a], 0, 2, 15, 8)
    bigger = _uniforms([b, a, a], 0, 2, 15, 8)
    assert np.array_equal(draw, bigger[:, :, 8:16])
    assert np.array_equal(draw, bigger[:, :, 16:])
    assert not np.array_equal(draw[0], draw[1])
    assert not np.array_equal(draw, _uniforms([a], 1, 2, 15, 8))
    assert draw.min() >= 0 and draw.max() < 1


def test_sampling_boundaries_skip_zero_probability_tokens():
    ws = object.__new__(_AcquisitionWorkspace)
    ws.cond_cache = SimpleNamespace(position=torch.tensor(1))
    ws._draws = torch.tensor([[0.5] * 4, [0.0, 0.2499, 0.25, 0.99999994]])
    # A small normalization perturbation is valid, e.g. from the softmax reduction.
    p = torch.tensor([[0, 0.25, 0, 0.75, 0]], dtype=torch.float32).repeat(4, 1) * 0.999
    assert ws._sample_tokens(p).tolist() == [1, 1, 3, 3]


def test_early_stop_freezes_unfinished_lanes_without_stopping_other_queries():
    ws = object.__new__(_AcquisitionWorkspace)
    ws.width, ws.q_batch = 4, 3
    ws.done = torch.tensor([True, True, True, False] + [False] * 8)
    ws.score_cond = torch.zeros(12)
    ws._limits = torch.tensor([24, 16, 32])
    ws.cond_cache = SimpleNamespace(position=torch.tensor(16))
    assert not ws._enough_finished(0.75)
    assert ws.score_cond.isfinite().tolist() == [True] * 3 + [False] * 5 + [True] * 4
    ws.cond_cache.position.fill_(32)
    assert ws._enough_finished(0.75)
    assert ws.done.sum() == 3


@torch.no_grad()
def _sample(rows, graph_chunk=2):
    """Exercise the graph body and completion policy with fixed logits in place of inference."""
    vocab = Vocab.build(set("()=-#12CO"))
    width, length = 8, 17

    def step(tokens, remaining, cache):
        cache.position.add_(1)
        return torch.zeros((len(tokens), len(vocab.tokens)))

    model = SimpleNamespace(config=SimpleNamespace(d=8, heads=1), decoder=[], step=step)
    ws = _AcquisitionWorkspace(
        model,
        vocab,
        torch.zeros(len(rows), 2, 8),
        torch.ones(len(rows), 2, dtype=torch.bool),
        None,
        None,
        torch.as_tensor(vocab.atoms(), dtype=torch.float32),
        width=width,
        length=length,
        use_prior=False,
        strict_smiles="constrained",
        graph_chunk=graph_chunk,
    )

    def replay():
        for _ in range(graph_chunk):
            ws._body()

    # The production CUDA graph holds these exact steps. Replay them eagerly in the CPU fixture.
    ws.graph = SimpleNamespace(replay=replay)
    formulas = [f for f, _ in rows]
    heavy = torch.stack([torch.as_tensor(heavy_counts(f), dtype=torch.float32) for f in formulas])
    h = torch.tensor([parse_formula(f)["H"] for f in formulas], dtype=torch.int32)
    draws = _uniforms([k for _, k in rows], 0, 2, length, width)
    ids, scores, _, done = ws.sample_acquisitions(heavy, h, draws, 0.75)
    samples = []
    for seqs, prob, complete in zip(
        ids.view(len(rows), -1, length), scores.view(len(rows), -1), done.view(len(rows), -1), strict=True
    ):
        samples.append(
            [
                (vocab.decode(seq), float(score))
                for seq, score, ok in zip(seqs, prob, complete, strict=True)
                if ok
            ]
        )
    return samples


def test_actual_sampling_is_identical_alone_reordered_and_with_changed_neighbor():
    keys = _keys([_bag(61, "x"), _bag(62, "y"), _bag(63, "z")])
    a, b, c = zip(["C2H6O", "C2H4O", "C8H18O"], keys, strict=True)
    solo = _sample([a])[0]
    assert solo
    assert solo == _sample([b, a])[1]
    assert solo == _sample([a, c])[0]
    assert [solo, solo] == _sample([c, a, a])[1:]


def test_legacy_backend_and_invalid_policy():
    assert inspect.signature(IsoRefineServeRunner.decode_bags).parameters["sampling_policy"].default is None
    runner = object.__new__(IsoRefineServeRunner)
    with pytest.raises(ValueError, match="Unknown IsoRefine"):
        runner.decode_bags([], [], [], sampling_policy="other")
    ws = object.__new__(GuidedDecodeWorkspace)
    ws.rng = torch.Generator().manual_seed(123)
    expected = torch.Generator().manual_seed(123)
    probs = torch.full((12, 7), 1.0 / 7)
    for _ in range(3):
        assert torch.equal(ws._sample_tokens(probs), torch.multinomial(probs, 1, generator=expected)[:, 0])


def test_runner_binds_draws_after_size_sort_and_partial_chunk(monkeypatch):
    """Stub the encoder and inspect the exact draws delivered to the graph by decode_bags."""
    from casmi.c3gen import isorefine_serve as iso

    def context(*args, **kwargs):
        return dict.fromkeys(
            ("c_idx", "c_tok", "c_formula", "c_feat", "p_analog", "c_tok_err", "c_err_valid"), 0
        )

    def encode(counts, *_):
        n = len(counts)
        return torch.zeros(n, 1, 8), torch.ones(n, 1, dtype=torch.bool), None, None

    def model_step(*_):
        raise AssertionError("no learned CPU inference")

    def collect(self, heavy, hydrogens, draws, early_exit_frac):
        for i, row_id in enumerate(heavy[:, 0].tolist()):
            grouped.setdefault(row_id, []).append(draws[:, :, i * self.width : (i + 1) * self.width].copy())
        shape = self.q_batch, self.width
        return (
            torch.zeros((*shape, self.length), dtype=torch.uint8),
            torch.zeros(shape),
            torch.zeros(shape),
            torch.zeros(shape, dtype=torch.bool),
        )

    monkeypatch.setattr(iso, "hypothesis_rows", lambda *_: {})
    monkeypatch.setattr(iso, "fill_isorefine_context_chunk", context)
    monkeypatch.setattr(iso, "evidence_fields", lambda _: ())
    monkeypatch.setattr(iso, "metric_key", lambda _: "K" * 14)
    monkeypatch.setattr(iso, "_canonical_stereo_free", lambda x: x)
    monkeypatch.setattr(iso._AcquisitionWorkspace, "sample_acquisitions", collect)
    vocab = Vocab.build({"C", "O"})
    model = SimpleNamespace(
        config=SimpleNamespace(max_len=17, heads=1, d=8),
        step=model_step,
        decoder=[],
        token_atoms=torch.as_tensor(vocab.atoms(), dtype=torch.float32),
        heavy=lambda counts: counts,
        encode_v4=encode,
    )
    trunk = SimpleNamespace(encode_writer_evidence=lambda _: (None, None))
    runner = IsoRefineServeRunner(model, trunk, vocab, torch.device("cpu"))
    bags = [_bag(150, "a"), _bag(71, "b"), _bag(95, "c")]
    formulas = ["C9H20", "C4H10", "C6H14"]
    grouped = {}
    runner.decode_bags(
        bags,
        formulas,
        [["C"]] * 3,
        q_batch=2,
        width=4,
        draws_per_temp=4,
        temps=(1.0,),
        sampling_policy="acquisition-v1",
    )
    assert [len(grouped[k]) for k in (9, 4, 6)] == [2, 1, 1]
    for k, key in zip([9, 4, 6], _keys(bags), strict=True):
        for actual in grouped[k]:
            assert np.array_equal(actual, _uniforms([key], 0, 1, 17, 4))
    runner.close()
