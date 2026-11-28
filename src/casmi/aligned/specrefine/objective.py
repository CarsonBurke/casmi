"""Unique-key trajectory rewards and group-relative policy updates."""

from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi.chem import tanimoto


def group_rewards(
    keys: np.ndarray,
    fingerprints: np.ndarray,
    valid: np.ndarray,
    exact_formula: np.ndarray,
    truth_key: bytes,
    truth_fp: np.ndarray,
) -> np.ndarray:
    """Divide positive credit by each nonempty metric key's group multiplicity."""
    if not truth_key:
        raise ValueError("group reward requires a keyed training truth")
    multiplicity = Counter(key for key in keys if key)
    similarity = tanimoto(fingerprints, truth_fp[None])[:, 0]
    positive = 0.5 * exact_formula + 3.0 * (keys == truth_key) + similarity
    divisor = np.array([multiplicity[key] if key else 1 for key in keys], dtype=np.float32)
    return np.where(valid, positive / divisor, -0.5).astype(np.float32)


def exact_rewards(
    keys: np.ndarray, valid: np.ndarray, exact_formula: np.ndarray, truth_key: bytes, *,
    exact_bonus: float = 3.0, duplicate_penalty: float = -0.3,
) -> np.ndarray:
    """Reward every exact hit and penalize repeated wrong keys among admissible draws."""
    if not truth_key:
        raise ValueError("group reward requires a keyed training truth")
    admissible = valid & exact_formula
    truth = valid & (keys == truth_key)
    reward = np.where(admissible, 0.0, -0.5).astype(np.float32)
    reward[truth] = exact_bonus
    seen = set()
    for i in np.flatnonzero(admissible & ~truth):
        key = keys[i]
        if key:
            if key in seen:
                reward[i] = duplicate_penalty
            seen.add(key)
    return reward


def advantages(reward: torch.Tensor) -> torch.Tensor:
    centered = reward - reward.mean(dim=-1, keepdim=True)
    return centered / (centered.square().mean(dim=-1, keepdim=True).sqrt() + 1e-6)


def nucleus_logits(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Include the token crossing top_p, with stable vocabulary-order tie breaking."""
    if top_p == 1:
        return logits
    ordered, indices = logits.sort(dim=-1, descending=True, stable=True)
    mass = ordered.softmax(dim=-1)
    outside = (mass.cumsum(dim=-1) - mass) >= top_p
    support = torch.zeros_like(outside).scatter(-1, indices, ~outside)
    return logits.masked_fill(~support, -torch.inf)


def legal_reverse_kl(logits, reference_logp, allowed, active):
    logp = F.log_softmax(logits.float().masked_fill(~allowed, -torch.inf), dim=-1)
    safe_logp = logp.masked_fill(~allowed, 0.0)
    divergence = (logp.exp() * (safe_logp - reference_logp)).sum(-1)
    count = active.sum(-1).clamp_min(1)
    return (divergence.masked_fill(~active, 0.0).sum(-1) / count).mean()


def policy_loss(
    logits: torch.Tensor,
    reference_logp: torch.Tensor,
    allowed: torch.Tensor,
    nucleus: torch.Tensor,
    actions: torch.Tensor,
    active: torch.Tensor,
    old_logp: torch.Tensor,
    advantage: torch.Tensor,
    *,
    temperature: float,
    beta: float,
    clip: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Token PPO over the rollout nucleus and exact reverse KL over the legal vocabulary.

    EOS is included once. Each completion contributes the mean over its sampled tokens.
    """
    behavior = F.log_softmax((logits.float() / temperature).masked_fill(~nucleus, -torch.inf), dim=-1)
    chosen = behavior.gather(-1, actions[..., None]).squeeze(-1)
    ratio = torch.where(active, chosen - old_logp, 0.0).exp()
    score = ratio * advantage[..., None]
    clipped = ratio.clamp(1 - clip, 1 + clip) * advantage[..., None]

    count = active.sum(-1).clamp_min(1)
    surrogate = (torch.minimum(score, clipped).masked_fill(~active, 0.0).sum(-1) / count).mean()
    kl = legal_reverse_kl(logits, reference_logp, allowed, active)
    return -surrogate + beta * kl, surrogate.detach(), kl.detach()
