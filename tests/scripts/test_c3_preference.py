import math

import numpy as np
import pytest
import torch

from casmi.aligned import writer
from casmi.aligned.preference import (
    BatchPlan,
    CanonicalReader,
    PreferencePack,
    QueryEncoder,
    dpo_loss,
    rwr_loss,
    sequence_score,
    shuffled_reward,
)
from casmi.aligned.wdata import Bucket
from scripts.editsearch.c3_preference import reference_scores


def test_rwr_normalises_independently_per_query():
    owner = torch.tensor([0, 0, 1, 1, 1, 0])
    valid = torch.tensor([True, True, True, True, True, False])
    scores = torch.tensor([-1.0, -2.0, -3.0, -4.0, -5.0, -99.0], requires_grad=True)
    reward = torch.tensor([0.0, math.log(3.0), 0.0, 0.0, 0.0, 900.0])
    loss = rwr_loss(scores, reward, owner, valid, groups=3, temperature=1.0)

    torch.testing.assert_close(loss, torch.tensor((0.25 + 0.75 * 2 + 4) / 2))
    torch.testing.assert_close(
        rwr_loss(scores, reward + torch.tensor([50.0, 50.0, -70.0, -70.0, -70.0, 0.0]),
                 owner, valid, groups=3, temperature=1.0), loss,
    )
    loss.backward()
    torch.testing.assert_close(scores.grad, -torch.tensor([0.25, 0.75, 1 / 3, 1 / 3, 1 / 3, 0.0]) / 2)


def test_dpo_uses_strict_same_query_reference_differences():
    owner = torch.tensor([0, 0, 1, 1, 1, 2, 2, 0])
    valid = torch.tensor([True, True, True, True, True, True, True, False])
    reference = torch.tensor([-1.0, -8.0, -3.0, -7.0, -4.0, -10.0, -12.0, 900.0])
    reward = torch.tensor([1.0, 0.0, -4.0, -4.0, -2.0, 2.0, 2.0, 99.0])
    scores = reference.clone().requires_grad_()
    loss = dpo_loss(scores, reference, reward, owner, valid, groups=3, beta=0.5, min_margin=0.0)
    torch.testing.assert_close(loss, torch.tensor(math.log(2)))
    loss.backward()
    assert scores.grad[0] < 0 and scores.grad[1] > 0
    assert scores.grad[4] < 0 and scores.grad[2] > 0 and scores.grad[3] > 0
    torch.testing.assert_close(scores.grad[[5, 6, 7]], torch.zeros(3))

    shifted = scores.detach() + torch.tensor([5.0, 4.0, 7.0, 8.0, 8.0, 1.0, 2.0, 0.0])
    expected = (torch.nn.functional.softplus(torch.tensor(-0.5)) + math.log(2)) / 2
    # Group one has deltas of 1 and 0, group zero has delta 1.
    wanted = (torch.nn.functional.softplus(torch.tensor(-0.5)) + expected) / 2
    torch.testing.assert_close(
        dpo_loss(shifted, reference, reward, owner, valid, groups=3, beta=0.5, min_margin=0.0), wanted,
    )


def test_canonical_normalization_keeps_eos_and_ignores_padding():
    logp = torch.tensor([-6.0, -12.0])
    targets = torch.tensor([3.0, 4.0])
    torch.testing.assert_close(sequence_score(logp, targets, "sum"), logp)
    torch.testing.assert_close(sequence_score(logp, targets, "mean"), torch.tensor([-2.0, -3.0]))


def test_reward_placebo_preserves_group_margins_and_ties():
    owner = np.repeat([0, 1, 2], [5, 3, 2])
    reward = np.array([1, 2, 2, 7, 10, -10, -8, -8, 2, 2], dtype=np.float32)
    original = reward.copy()
    shuffled = shuffled_reward(reward, owner)
    assert not np.array_equal(shuffled, original)
    np.testing.assert_array_equal(reward, original)
    np.testing.assert_array_equal(shuffled, shuffled_reward(reward, owner))
    for group in range(3):
        np.testing.assert_array_equal(np.sort(shuffled[owner == group]), np.sort(original[owner == group]))


@pytest.fixture()
def fit():
    vocab = writer.Vocab.build({"C", "O", "=", "(", ")"})
    config = writer.WriterConfig(
        vocab=len(vocab.tokens), d=16, heads=2, enc_layers=1, dec_layers=1,
        d_alt=8, spectra=2, peaks=4, alts=2, energies=6, lossless=True,
    )
    width = 7
    formulas = np.zeros((2, writer.N_ELEMENTS), dtype=np.int16)
    for element, count in (("C", 2), ("O", 1), ("H", 6)):
        formulas[:, writer.ELEMENTS.index(element)] = count
    tokens = np.full((5, width), vocab.pad, dtype=np.int16)
    for row, drawing in enumerate(("CCO", "COC", "OCC", "COC", "C(C)O")):
        spelling = [vocab.bos, *(vocab.index[c] for c in drawing), vocab.eos]
        tokens[row, :len(spelling)] = spelling
    payload = {"tokens": tokens, "owner": np.array([0, 0, 1, 1, 1], dtype=np.int32),
               "formula": formulas, "qid": np.array([114, 117], dtype=np.int64), "fit_dev": np.zeros(2, bool),
               "reward": np.array([2.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)}
    for name, (dtype, shape) in Bucket(width, 2, 0).fields(config).items():
        if name not in payload:
            payload[name] = np.zeros(shape, dtype=dtype)
    payload["s_adduct"][:, 1] = -1
    payload["s_ce"][:] = np.nan
    payload["p_slot"][:, 1:] = writer.ABSENT
    payload["s_pmz"][:, 0] = [47.0, 48.0]
    payload["p_mz"][:, 0] = [28.0, 29.0]
    payload["p_w"][:, 0] = 0.85
    payload["p_sw"][:, 0, 0] = 0.85
    return config, vocab, payload


def test_pack_batches_keep_query_candidates_together(fit, tmp_path):
    config, vocab, payload = fit
    path = tmp_path / "packed.npz"
    np.savez(path, **payload)
    pack = PreferencePack.read(path, config, vocab)
    plan = BatchPlan.pack(pack, max_queries=2, max_candidates=4, min_margin=0.0)

    np.testing.assert_array_equal(np.sort(plan.rows[plan.valid]), np.arange(5))
    np.testing.assert_array_equal(plan.queries[np.arange(len(plan.rows))[:, None], plan.owners][plan.valid],
                                  pack.owner[plan.rows[plan.valid]])
    assert plan.informative.tolist() == [False, True]
    with pytest.raises(ValueError, match="largest intact query"):
        BatchPlan.pack(pack, max_queries=2, max_candidates=2, min_margin=0.0)


def test_pack_refuses_wrong_formula_and_noncanonical_token_bounds(fit, tmp_path):
    config, vocab, payload = fit
    path = tmp_path / "packed.npz"
    changed = payload["tokens"].copy()
    changed[0, 1] = vocab.index["O"]
    np.savez(path, **(payload | {"tokens": changed}))
    with pytest.raises(ValueError, match="heavy-element formula"):
        PreferencePack.read(path, config, vocab)
    changed[0, 2] = vocab.pad
    np.savez(path, **(payload | {"tokens": changed}))
    with pytest.raises(ValueError, match="suffix padding"):
        PreferencePack.read(path, config, vocab)


def test_canonical_reader_and_query_cache_match_writer(fit):
    config, vocab, payload = fit
    model = writer.Writer(config, vocab).eval()
    with torch.no_grad():
        model.decoder[0].cross_out.weight.uniform_(-0.15, 0.15)
    formula = torch.from_numpy(payload["formula"])
    tokens = torch.from_numpy(payload["tokens"]).long()
    owner = torch.from_numpy(payload["owner"]).long()
    evidence = {k: torch.from_numpy(payload[k]) for k in writer.evidence_fields(config)}
    expanded = {k: v[owner] for k, v in evidence.items()}
    direct = writer.teacher_sums(model(tokens[:, :-1], formula[owner], expanded), tokens[:, 1:], vocab.pad)

    encoded = QueryEncoder(model)(formula, evidence)
    cached = CanonicalReader(model, encoded=True)(tokens, owner, formula, encoded)
    live = CanonicalReader(model, encoded=False)(tokens, owner, formula, evidence)
    torch.testing.assert_close(cached, live)
    torch.testing.assert_close(cached[:, 0], -direct[:, 0])
    torch.testing.assert_close(cached[:, 1], direct[:, 1])


def test_frozen_reference_is_written_once_and_rejects_mismatched_token_denominator(tmp_path):
    path = tmp_path / "reference.npz"
    tokens = np.array([[1, 3, 3, 2, 0], [1, 3, 2, 0, 0]], dtype=np.int16)
    bound = {"pack": "fixture", "score": "sum"}
    expected = np.array([[-7.5, 3], [-5.0, 2]], dtype=np.float32)
    written, _ = reference_scores(path, bound, 2, 0, tokens, compute=lambda: expected, external=False)
    cached, _ = reference_scores(path, bound, 2, 0, tokens, compute=None, external=True)
    np.testing.assert_array_equal(written, expected)
    np.testing.assert_array_equal(cached, expected)
    with pytest.raises(ValueError, match="different inputs"):
        reference_scores(path, bound | {"score": "mean"}, 2, 0, tokens, compute=None, external=True)
    changed = tokens.copy()
    changed[1, 3] = 3
    with pytest.raises(ValueError, match="different canonical token denominator"):
        reference_scores(path, bound, 2, 0, changed, compute=None, external=True)


def test_native_analog_reader_matches_cached_prompt_and_trains_cross_attention(fit, tmp_path):
    from dataclasses import replace

    config, vocab, payload = fit
    config = replace(config, context=4, dec_layers=2)
    n, k = len(payload["qid"]), config.context
    c = np.full((n, k, writer.context_len(config.max_len)), vocab.pad, np.uint8)
    parent = vocab.encode("CCO")
    c[:, -1, :len(parent)] = parent
    context_formula = np.zeros((n, k, writer.N_ELEMENTS), np.int16)
    context_formula[:, -1] = payload["formula"]
    payload.update(c_tok=c, c_formula=context_formula, c_feat=np.zeros((n, k, 4), np.float32),
                   p_analog=np.zeros((n, config.peaks, k, 4), np.float32))
    path = tmp_path / "native_analog.npz"
    np.savez(path, **payload)
    fit_pack = PreferencePack.read(path, config, vocab)
    model = writer.Writer(config, vocab).eval()
    reader = CanonicalReader(model, encoded=False)
    cached = CanonicalReader(model, encoded=True)
    tokens, owner, formula = [torch.as_tensor(value) for value in (fit_pack.tokens, fit_pack.owner, fit_pack.formula)]
    evidence = {key: torch.as_tensor(value) for key, value in fit_pack.evidence.items()}
    row = reader(tokens, owner, formula, evidence)
    memory = cached.encoder(formula, evidence)
    torch.testing.assert_close(row, cached(tokens, owner, formula, memory))
    (-row[:, 0].mean()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.ctx_attn.parameters())

    from casmi.aligned.preference import QueryEncoder

    # The last slot carries no measured spectrum, including the learned
    # peak-slot bias. It still reaches the context-attention path.
    with torch.no_grad():
        model.peak_analog_out.weight.fill_(0.1)
        model.peak_analog_slot.weight.fill_(0.2)
        encode = QueryEncoder(model, measured_slots=3)
        control = evidence | {"c_tok": torch.zeros_like(evidence["c_tok"])}
        plain = encode(formula, control)
        feedback = encode(formula, evidence)
    torch.testing.assert_close(plain[0], feedback[0], atol=0, rtol=0)
    assert not plain[3].any() and feedback[3].any()



def test_fit_packer_never_mixes_development_groups(fit, tmp_path):
    config, vocab, payload = fit
    payload["fit_dev"][:] = [True, False]
    path = tmp_path / "packed.npz"
    np.savez(path, **payload)
    pack = PreferencePack.read(path, config, vocab)
    plan = BatchPlan.pack(pack, max_queries=2, max_candidates=8, min_margin=0.0)
    np.testing.assert_array_equal(plan.development, [False, True])
    assert set(pack.owner[plan.rows[0, plan.valid[0]]]) == {1}
    assert set(pack.owner[plan.rows[1, plan.valid[1]]]) == {0}
