"""Focused unit tests for `C3-Writer-DPO` (`casmi.writer.dpo` and `casmi.writer.specuni_score`)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import torch

from casmi.aligned import writer
from casmi.writer.dpo import (
    DECODER_DPO_PREFIXES,
    assert_zero_exposure,
    dpo_nll_loss,
    pad_canonical_sequences,
)
from casmi.writer.specuni_score import eval_goodhart_audit, eval_rerank_metrics


def test_assert_zero_exposure_passes_and_rejects_overlap() -> None:
    counts = assert_zero_exposure(
        ["KEY_A", "KEY_B", "KEY_C"],
        {"z_np": ["KEY_X", "KEY_Y"], "np500": ["KEY_Z"]},
    )
    assert counts == {"z_np": 0, "np500": 0}

    with pytest.raises(ValueError, match="V4 zero-exposure violation"):
        assert_zero_exposure(
            ["KEY_A", "KEY_B", "KEY_X"],
            {"z_np": ["KEY_X", "KEY_Y"]},
        )


def test_dpo_nll_loss_gradients_and_positive_guard() -> None:
    # 2 queries: q0 has truth + 2 decoys, q1 has truth + 1 decoy + 1 pad row
    scores = torch.tensor([-20.0, -5.0, -6.0, -15.0, -8.0, -99.0], requires_grad=True)
    ref = torch.tensor([-20.0, -5.0, -6.0, -15.0, -8.0, -99.0])
    counts = torch.tensor([40.0, 40.0, 40.0, 30.0, 30.0, 1.0])
    is_truth = torch.tensor([True, False, False, True, False, False])
    owner = torch.tensor([0, 0, 0, 1, 1, 1])
    valid = torch.tensor([True, True, True, True, True, False])

    loss, met = dpo_nll_loss(scores, ref, counts, is_truth, owner, valid, groups=2, beta=0.05, sft_weight=0.5, pos_weight=1.0)
    assert torch.isfinite(loss)
    assert abs(float(met["margin_gain"])) < 1e-6
    assert abs(float(met["l_pos"])) < 1e-6

    loss.backward()
    assert scores.grad is not None
    # Truth rows must have negative gradient (pushing score UP); decoy rows positive (pushing score DOWN); pad zero
    assert scores.grad[0].item() < 0.0
    assert scores.grad[3].item() < 0.0
    assert scores.grad[1].item() > 0.0
    assert scores.grad[2].item() > 0.0
    assert scores.grad[4].item() > 0.0
    assert scores.grad[5].item() == 0.0

    # DPO-Positive guard activates when truth score drops below reference
    scores_drop = torch.tensor([-24.0, -10.0, -11.0, -17.0, -12.0, -99.0])
    _, met_drop = dpo_nll_loss(scores_drop, ref, counts, is_truth, owner, valid, groups=2, beta=0.05, sft_weight=0.5, pos_weight=1.0)
    assert float(met_drop["l_pos"]) > 0.0


def test_pad_canonical_sequences_strips_and_wraps() -> None:
    vocab = writer.Vocab(("<pad>", "<bos>", "<eos>", "C", "O"))
    seqs = [
        np.array([3, 3, 4], dtype=np.int64),
        np.array([1, 3, 4, 2, 0], dtype=np.int64),
    ]
    padded = pad_canonical_sequences(seqs, vocab, max_len=8)
    assert padded.shape == (2, 8)
    assert padded[0].tolist() == [1, 3, 3, 4, 2, 0, 0, 0]
    assert padded[1].tolist() == [1, 3, 4, 2, 0, 0, 0, 0]


def test_eval_rerank_and_goodhart_metrics() -> None:
    df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2, 2],
            "ik14": ["T1", "D1", "D2", "T2", "D3", "D4"],
            "smiles": ["CCO", "CCC", "CCN", "c1ccccc1", "C1CCCCC1", "CCCC"],
            "is_true": [True, False, False, True, False, False],
            "sc": [10.0, 8.0, 7.0, 5.0, 9.0, 4.0],
        }
    )
    rr = eval_rerank_metrics(df, n_queries=2, score_col="sc")
    assert rr["reach"] == 2
    assert rr["top1"] == 1
    assert rr["top5"] == 2
    assert rr["mrr25"] == pytest.approx(0.75, abs=1e-5)

    gh = eval_goodhart_audit(df, score_col="sc", compute_tanimoto_rho=False)
    assert gh["n_misses"] == 2
    assert gh["goodhart_count"] == 1
    assert gh["goodhart_rate"] == pytest.approx(0.5, abs=1e-4)
    assert gh["truth_top1"] == pytest.approx(0.5, abs=1e-4)
    assert gh["truth_mrr"] == pytest.approx(0.75, abs=1e-5)


def test_decoder_prefixes_exclude_encoder_and_formula_head() -> None:
    assert "decoder." in DECODER_DPO_PREFIXES
    assert "output." in DECODER_DPO_PREFIXES
    assert all(not p.startswith("encoder") for p in DECODER_DPO_PREFIXES)
    assert all(not p.startswith("formula_head") for p in DECODER_DPO_PREFIXES)
