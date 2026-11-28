"""Exact-key rewards and source-prior-free ComplexJudge feedback for editor rollouts."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from casmi.aligned.specrefine.objective import exact_rewards
from casmi.specworld.contracts import JudgeOut

Key = str | bytes | None
KeyRows = Sequence[Sequence[Key]] | np.ndarray


def _key_array(keys: Sequence[Key] | KeyRows, shape: tuple[int, ...]) -> np.ndarray:
    values = np.asarray(keys, dtype=object)
    if values.shape != shape:
        raise ValueError(f"metric keys must have shape {shape}, got {values.shape}")
    values = np.where(np.equal(values, None), "", values)
    if not all(isinstance(key, (str, bytes)) for key in values.flat):
        raise ValueError("metric keys must be strings, bytes, or missing")
    # Keep the input width. Truncation could equate a malformed key with another key.
    return values.astype("S")


def asymmetric_rewards(
    draw_keys: KeyRows,
    valid: torch.Tensor,
    exact_formula: torch.Tensor,
    truth_keys: Sequence[Key] | np.ndarray,
) -> torch.Tensor:
    """Return one chemical reward per raw draw, preserving rollout order within each query.

    Canonicalize metric keys before calling. Each chemically valid, exact-formula truth receives
    +1 even when repeated. A wrong key's first admissible occurrence gets zero, and each subsequent
    occurrence gets -.25. Invalid, wrong-formula, or unresolved-key draws receive -.5.
    """
    if valid.ndim != 2 or not all(valid.shape):
        raise ValueError("valid must have nonempty shape (B, G)")
    if (exact_formula.shape != valid.shape or exact_formula.device != valid.device
            or valid.dtype != torch.bool or exact_formula.dtype != torch.bool):
        raise ValueError("valid and exact_formula must be aligned boolean rollout masks")
    keys = _key_array(draw_keys, tuple(valid.shape))
    truths = _key_array(truth_keys, (valid.shape[0],))
    if np.any(truths == b""):
        raise ValueError("each training query needs a resolved truth key")
    correct_formula = exact_formula.detach().cpu().numpy()
    admissible = valid.detach().cpu().numpy() & correct_formula & (keys != b"")
    values = np.stack([
        exact_rewards(row, ok, formula, truth, exact_bonus=1.0, duplicate_penalty=-0.25)
        for row, ok, formula, truth in zip(keys, admissible, correct_formula, truths, strict=True)
    ])
    return torch.from_numpy(values).to(valid.device)


@torch.no_grad()
def judge_draw_posterior(
    judge: JudgeOut,
    draw_to_bag: torch.Tensor,
    draw_keys: KeyRows,
    bag_keys: KeyRows,
    candidate_valid: torch.Tensor,
) -> torch.Tensor:
    """Read the exact keys' source-prior-free probabilities from a unified judged bag.

    Map each draw to the same query's matching candidate row or to -1 if no row was judged.
    Repeated draws may map to the same candidate. Unmapped draws get zero probability.
    The normalizer includes every valid DB or generated rival and the judge's absent logit.
    """
    logits = judge.spec_logits.detach().float()
    if logits.ndim != 2 or not all(logits.shape):
        raise ValueError("judge spectral logits must have nonempty shape (B, K)")
    batches, candidates = logits.shape
    if judge.absent_logit.shape != (batches,) or judge.absent_logit.device != logits.device:
        raise ValueError("judge absent logits must align with the unified bags")
    if (candidate_valid.shape != logits.shape or candidate_valid.dtype != torch.bool
            or candidate_valid.device != logits.device):
        raise ValueError("candidate_valid must be a boolean mask aligned with the judged bags")
    if (draw_to_bag.ndim != 2 or draw_to_bag.shape[0] != batches or draw_to_bag.dtype != torch.long
            or draw_to_bag.device != logits.device):
        raise ValueError("draw_to_bag must be int64 with shape (B, G) on the judge's device")
    indices = draw_to_bag.cpu().numpy()
    mapped = indices != -1
    if np.any((indices < -1) | (indices >= candidates)):
        raise ValueError("a rollout references a candidate outside its judged bag")
    rows = np.maximum(indices, 0)
    keys = _key_array(draw_keys, indices.shape)
    bag = _key_array(bag_keys, tuple(logits.shape))
    selected = np.take_along_axis(bag, rows, axis=-1)
    mask = np.take_along_axis(candidate_valid.cpu().numpy(), rows, axis=-1)
    if np.any(mapped & (~mask | (keys == b"") | (keys != selected))):
        raise ValueError("a rollout references a padded or different metric key in the judged bag")
    logits = logits.masked_fill(~candidate_valid, -torch.inf)
    partition = torch.logaddexp(logits.logsumexp(-1), judge.absent_logit.detach().float())
    posterior = (logits - partition[:, None]).exp()
    return posterior.gather(-1, draw_to_bag.clamp_min(0)).masked_fill(draw_to_bag < 0, 0.0)


def editor_policy_loss(
    log_probs: torch.Tensor,
    rewards: torch.Tensor,
    *,
    active: torch.Tensor | None = None,
    judge: JudgeOut | None = None,
    draw_to_bag: torch.Tensor | None = None,
    draw_keys: KeyRows | None = None,
    bag_keys: KeyRows | None = None,
    candidate_valid: torch.Tensor | None = None,
    judge_weight: float = 0.0,
) -> torch.Tensor:
    """On-policy normalized group REINFORCE plus optional exact-hit judge preference.

    Use live trajectory log probabilities and fixed chemical rewards from the same sampled group.
    Reserve `active=False` for padding, leaving sampled invalid draws active. The auxiliary term
    weights each eligible exact hit individually by its detached judge posterior. It provides
    no positive score to wrong decoys and preserves the raw chemistry reward for every draw.
    """
    if log_probs.ndim != 2 or log_probs.shape != rewards.shape or not all(log_probs.shape):
        raise ValueError("log_probs and rewards must share nonempty shape (B, G)")
    if rewards.device != log_probs.device:
        raise ValueError("log_probs and rewards must be on the same device")
    if not 0.0 <= judge_weight <= 1.0:
        raise ValueError("judge_weight must be in [0, 1]")
    if active is None:
        active = torch.ones_like(log_probs, dtype=torch.bool)
    elif active.shape != log_probs.shape or active.device != log_probs.device or active.dtype != torch.bool:
        raise ValueError("active must align with the rollout tensor as a boolean mask")

    weights = active.sum(-1, keepdim=True).clamp_min(1)
    reward = rewards.detach().float().masked_fill(~active, 0.0)
    centered = (reward - reward.sum(-1, keepdim=True) / weights).masked_fill(~active, 0.0)
    advantage = centered / ((centered.square().sum(-1, keepdim=True) / weights).sqrt() + 1e-6)
    if judge_weight:
        if judge is None or draw_to_bag is None or draw_keys is None or bag_keys is None or candidate_valid is None:
            raise ValueError("judge weighting requires the joint output, candidate mask, keys, and rollout mapping")
        if draw_to_bag.shape != log_probs.shape or draw_to_bag.device != log_probs.device:
            raise ValueError("judge rollout indices must align with trajectory log probabilities")
        posterior = judge_draw_posterior(judge, draw_to_bag, draw_keys, bag_keys, candidate_valid)
        verified_truth = (reward == 1.0) & active
        advantage = advantage + judge_weight * posterior.masked_fill(~verified_truth, 0.0)
    safe_log_probs = log_probs.float().masked_fill(~active, 0.0)
    return -(safe_log_probs * advantage).sum() / active.sum().clamp_min(1)
