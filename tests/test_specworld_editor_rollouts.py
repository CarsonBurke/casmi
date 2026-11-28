"""Checks for V4 rollout labelling and explicit shared confidence targets."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.chem import metric_key, morgan_fingerprints, tanimoto
from casmi.specworld.contracts import EditProposal, JudgeOut, SpecAnalogState, SpecWorldConfig
from casmi.specworld.editor_graph import pack_proposal
from casmi.specworld.model import SpecWorld, structural_confidence_loss
from casmi.specworld.physics import N_ELEMENTS, PhysicsChemistry
from scripts.specworld.editor_rollouts import _restore_offers, confidence_batch, offer_labels
from scripts.specworld.train_editor import EditorQuery


def test_offer_labels_verify_owner_identity_and_apply_v4_key_veto() -> None:
    query = EditorQuery(10, "fit", (91, 92), ("C3H8O",), (42,), ((89,),), owner=100)
    truth, wrong, blocked = "CCCO", "CC(C)O", "CCOC"
    true_key = metric_key(truth)
    blocked_key = metric_key(blocked)
    proposal = EditProposal(
        [[truth, blocked, wrong, ""]],
        torch.tensor([[0, 0, 0, -1]]),
        torch.tensor([[-1., -2., -3., -torch.inf]], requires_grad=True),
        torch.tensor([[True, True, True, False]]),
    )
    episodes = [(query, true_key)]
    labelled, vetoed = offer_labels(proposal, episodes, {100: truth}, {blocked_key})
    expected = tanimoto(morgan_fingerprints([truth, wrong]), morgan_fingerprints([truth])).ravel()
    assert vetoed == 1
    assert labelled["offer"].to_list() == [0, 2]
    assert labelled["exact"].to_list() == [True, False]
    np.testing.assert_allclose(labelled["tanimoto"].to_numpy(), expected)
    read_q, _, read, keys, sim, exact = _restore_offers(labelled, {10: episodes[0]}, {blocked_key}, "cpu")
    assert read_q == (query,)
    assert read.smiles == [[truth, "", wrong]]
    assert keys == [[true_key, "", metric_key(wrong)]]
    assert read.valid.tolist() == [[True, False, True]]
    assert exact.tolist() == [[True, False, False]]
    assert not read.log_probs.requires_grad
    assert sim[0, 0] == 1
    with pytest.raises(ValueError, match="signed truth"):
        offer_labels(proposal, episodes, {100: wrong}, set())
    with pytest.raises(ValueError, match="V4 owner"):
        _restore_offers(labelled.with_columns(pl.lit(999, dtype=pl.Int64).alias("owner")),
                        {10: episodes[0]}, set(), "cpu")


def test_confidence_morgan_and_exact_losses_are_independent_and_masked() -> None:
    present = torch.tensor([[True, True, False]])
    exact = torch.tensor([[True, False, True]])
    sim = torch.tensor([[1., .25, torch.nan]])
    confidence = torch.tensor([[.7, .1, .4]], requires_grad=True)
    logits = torch.tensor([[.2, -.5, 7.]], requires_grad=True)
    out = JudgeOut(
        torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1), torch.zeros(1),
        torch.zeros(1, 2, 2), torch.zeros(1, 2, dtype=torch.long), confidence, logits,
    )
    tan_loss, exact_loss = structural_confidence_loss(out, sim, exact, present)
    torch.testing.assert_close(tan_loss, torch.tensor((.3**2 + .15**2) / 2))
    torch.testing.assert_close(exact_loss, torch.nn.functional.softplus(torch.tensor([-.2, -.5])).mean())
    (tan_loss + exact_loss).backward()
    assert confidence.grad[0, 2] == logits.grad[0, 2] == 0
    assert logits.grad[0, 0] < 0 < logits.grad[0, 1]
    assert confidence.grad[0, 0] < 0 and confidence.grad[0, 1] < 0


def test_exact_head_augments_existing_joint_checkpoint() -> None:
    cfg = SpecWorldConfig(d_model=16, mol_layers=1, spec_layers=1, judge_layers=1, n_heads=2)
    model = SpecWorld(cfg)
    base = {name: value.clone() for name, value in model.state_dict().items()}
    model.enable_exact_confidence()
    model.enable_exact_confidence()
    keys = model.state_dict().keys() - base.keys()
    assert keys == {"exact_confidence.weight", "exact_confidence.bias"}
    for name, value in base.items():
        torch.testing.assert_close(model.state_dict()[name], value)
    SpecWorld(cfg, use_exact_confidence=True).load_state_dict(model.state_dict(), strict=True)


def test_confidence_gradients_flow_through_joint_bag_from_detached_offers() -> None:
    cfg = SpecWorldConfig(d_model=16, mol_layers=1, spec_layers=1, judge_layers=1, n_heads=2)
    model = SpecWorld(cfg, use_exact_confidence=True)
    query = EditorQuery(10, "fit", (91,), ("C3H8O",), (42,), ((89,),), owner=100)

    def proposal(*smiles):
        shape = (1, len(smiles))
        return EditProposal([list(smiles)], torch.zeros(shape, dtype=torch.long),
                            torch.zeros(shape), torch.ones(shape, dtype=torch.bool))

    truth, other, decoy = "CC(C)O", "CCOC", "CCCO"
    db, fragments = pack_proposal(proposal(truth, other), [query.formulas], fragments=True)
    db = replace(db, source_feat=torch.tensor([[[1., 1., 1.], [1., 1., 1.]]]))
    peaks = torch.tensor([[27., 42., 59.]])
    spec = SpecAnalogState(
        torch.zeros(1, 3, cfg.d_model), torch.zeros(1, cfg.d_model), torch.zeros(1, 3, cfg.d_slot),
        torch.zeros(1, 3, 4), torch.ones(1, 3, dtype=torch.bool), peaks, torch.full((1, 3), 1 / 3),
        torch.tensor([61.]),
    )
    chemistry = PhysicsChemistry(
        fragments, torch.zeros(1, 3, dtype=torch.long), torch.ones(1, 1, dtype=torch.long),
        torch.tensor([[61.]], dtype=torch.float64), torch.zeros(1, 1, N_ELEMENTS, dtype=torch.int16),
    )
    key = metric_key(truth)
    frontier = SimpleNamespace(batch=db, state=model.mol_trunk(db), chemistry=chemistry, keys=[[key, metric_key(other)]])
    detached = proposal(truth, decoy)
    losses = confidence_batch(
        model, SimpleNamespace(frontier=frontier, spec=spec), (query,), (key,), detached,
        [[key, metric_key(decoy)]], torch.tensor([[1., .4]]), torch.tensor([[True, False]]),
    )
    assert len(losses) == 3 and all(v.isfinite() for v in losses)
    sum(losses).backward()
    assert model.fidelity_head[2].weight.grad.abs().sum() > 0
    assert model.exact_confidence.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.judge.parameters())
    assert detached.log_probs.grad is None
