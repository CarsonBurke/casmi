"""Same-query offline preference objectives for the aligned writer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from casmi.aligned import writer
from casmi.aligned.wdata import Bucket

CONTEXT_FIELDS = ("p_analog", "c_tok", "c_formula", "c_feat")


def sequence_score(log_probability: torch.Tensor, target_count: torch.Tensor, mode: str) -> torch.Tensor:
    """Convert the writer's canonical EOS-inclusive log probability into the registered score."""
    if mode == "sum":
        return log_probability.float()
    if mode == "mean":
        return log_probability.float() / target_count.float().clamp_min(1)
    raise ValueError(f"unknown writer score {mode!r}")


def rwr_loss(scores: torch.Tensor, reward: torch.Tensor, owner: torch.Tensor, valid: torch.Tensor,
             groups: int, temperature: float) -> torch.Tensor:
    """Query-balanced negative log likelihood under the within-query exponential reward weights."""
    reward = reward.float()
    maxima = reward.new_full((groups,), -torch.inf)
    maxima.scatter_reduce_(0, owner, reward.masked_fill(~valid, -torch.inf), reduce="amax")
    scaled = torch.where(valid, (reward - maxima[owner]) / temperature, -torch.inf)
    weights = scaled.exp()
    denominator = reward.new_zeros(groups).scatter_add_(0, owner, weights)
    normalised = weights / denominator[owner].clamp_min(1)
    return -(normalised * scores.float()).sum() / (denominator > 0).sum().clamp_min(1)


def dpo_loss(scores: torch.Tensor, reference: torch.Tensor, reward: torch.Tensor, owner: torch.Tensor,
             valid: torch.Tensor, groups: int, beta: float, min_margin: float) -> torch.Tensor:
    """Average strict preference pairs within each query, then average queries with a preference."""
    reward = reward.float()
    relative = scores.float() - reference.float()
    use = (owner[:, None] == owner[None, :]) & valid[:, None] & valid[None, :]
    use = use & ((reward[:, None] - reward[None, :]) > min_margin)
    pair_loss = F.softplus(-beta * (relative[:, None] - relative[None, :]))
    losses = pair_loss.masked_fill(~use, 0).sum(1)
    count = pair_loss.new_zeros(groups).scatter_add_(0, owner, use.sum(1).to(pair_loss.dtype))
    totals = pair_loss.new_zeros(groups).scatter_add_(0, owner, losses)
    return (totals / count.clamp_min(1)).sum() / (count > 0).sum().clamp_min(1)


def shuffled_reward(reward: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """A deterministic placebo preserving every query's reward multiset."""
    result = reward.copy()
    rng = np.random.default_rng(0)
    ends = np.r_[0, np.flatnonzero(owner[1:] != owner[:-1]) + 1, len(owner)]
    for start, stop in zip(ends[:-1], ends[1:], strict=True):
        rng.shuffle(result[start:stop])
    return result


@dataclass(frozen=True)
class PreferencePack:
    tokens: np.ndarray
    owner: np.ndarray
    reward: np.ndarray
    formula: np.ndarray
    fit_dev: np.ndarray
    evidence: dict[str, np.ndarray]

    @classmethod
    def read(cls, path: Path, config: writer.WriterConfig, vocab: writer.Vocab) -> PreferencePack:
        with np.load(path, allow_pickle=False) as pack:
            qid, formula, fit_dev = pack["qid"], pack["formula"], pack["fit_dev"]
            tokens, owner, reward = pack["tokens"], pack["owner"], pack["reward"]
            fields = writer.evidence_fields(config)
            evidence = {key: pack[key] for key in fields}
            context = getattr(config, "context", 0)
            if context:
                if not hasattr(writer.Writer, "encode_context"):
                    raise ValueError("this Writer runtime has no analog-context encoder")
                evidence.update({key: pack[key] for key in CONTEXT_FIELDS})

        queries = len(qid)
        if not queries or qid.shape != (queries,) or len(np.unique(qid)) != queries:
            raise ValueError("fit queries must have distinct identifiers")
        if fit_dev.dtype != np.dtype(bool) or fit_dev.shape != (queries,):
            raise ValueError("Fit and development roles must address the exact query order")
        if formula.shape != (queries, writer.N_ELEMENTS) or formula.dtype.kind not in "iu" or (formula < 0).any():
            raise ValueError("fit formulas must be a row per query of nonnegative elemental counts")
        if tokens.ndim != 2 or not 3 <= tokens.shape[1] <= config.max_len or not len(tokens):
            raise ValueError("invalid canonical token shape")
        rows = len(tokens)
        if (owner.shape != (rows,) or owner.dtype.kind not in "iu" or owner.min() != 0 or
                owner.max() != queries - 1 or np.any(owner[1:] < owner[:-1])):
            raise ValueError("candidate owners must be grouped in dense query order")
        if np.any(np.bincount(owner.astype(np.int64), minlength=queries) < 2):
            raise ValueError("each query needs at least two fit candidates")
        if reward.shape != (rows,) or reward.dtype.kind != "f" or not np.isfinite(reward).all():
            raise ValueError("reward must contain a finite verifier score per candidate")
        if tokens.dtype.kind not in "iu" or tokens.min() < 0 or tokens.max() >= config.vocab:
            raise ValueError("candidate tokens do not address the writer vocabulary")

        expected = Bucket(tokens.shape[1], queries, 0).fields(config)
        for key in fields:
            dtype, shape = expected[key]
            if evidence[key].shape != shape or evidence[key].dtype != np.dtype(dtype):
                raise ValueError(f"{key} does not match the Writer evidence layout: expected {shape} {np.dtype(dtype)}")
        if context:
            ctx_tokens = evidence["c_tok"]
            shapes = {
                "p_analog": (queries, config.peaks, context, 4), "c_formula": (queries, context, writer.N_ELEMENTS),
                "c_feat": (queries, context, 4),
            }
            if (ctx_tokens.ndim != 3 or ctx_tokens.shape[:2] != (queries, context) or
                    not 1 <= ctx_tokens.shape[2] <= config.max_len or ctx_tokens.dtype.kind not in "iu" or
                    ctx_tokens.min() < 0 or ctx_tokens.max() >= config.vocab):
                raise ValueError("analog tokens do not match the Writer context layout")
            for key, shape in shapes.items():
                value = evidence[key]
                if value.shape != shape or value.dtype.kind not in "iuf" or not np.isfinite(value).all():
                    raise ValueError(f"{key} does not match the finite Writer context layout: expected {shape}")

        atoms = vocab.atoms()
        heavy = np.asarray(writer.HEAVY_COLUMNS)
        for start in range(0, rows, 1024):
            at = slice(start, start + 1024)
            batch = tokens[at]
            lengths = (batch != vocab.pad).sum(1)
            if (np.any(lengths < 3) or np.any(batch[:, 0] != vocab.bos) or
                    np.any((batch == vocab.bos).sum(1) != 1) or np.any((batch == vocab.eos).sum(1) != 1) or
                    np.any(batch[np.arange(len(batch)), lengths - 1] != vocab.eos) or
                    np.any((batch != vocab.pad) != (np.arange(batch.shape[1]) < lengths[:, None]))):
                raise ValueError("candidate tokens must hold one BOS, canonical tokens, one EOS and suffix padding")
            if not np.array_equal(atoms[batch].sum(1), formula[owner[at]][:, heavy]):
                raise ValueError("candidate tokens disagree with their query's heavy-element formula")
        return cls(tokens, owner, reward.astype(np.float32), formula, fit_dev, evidence)


@dataclass(frozen=True)
class BatchPlan:
    queries: np.ndarray
    rows: np.ndarray
    owners: np.ndarray
    valid: np.ndarray
    informative: np.ndarray
    development: np.ndarray

    @classmethod
    def pack(cls, pack: PreferencePack, max_queries: int, max_candidates: int,
             min_margin: float) -> BatchPlan:
        sizes = np.bincount(pack.owner.astype(np.int64))
        if sizes.max() > max_candidates:
            raise ValueError("batch candidate capacity is below the largest intact query")
        starts = np.r_[0, sizes.cumsum()]
        # Largest groups first, with stable query-order ties. Closing each batch
        # preserves group integrity and bounds every compiled call by one shape.
        order = np.lexsort((np.arange(len(sizes)), -sizes, pack.fit_dev))
        batches = []
        group = []
        used = 0
        for q in order:
            if group and (len(group) == max_queries or used + sizes[q] > max_candidates
                          or pack.fit_dev[group[0]] != pack.fit_dev[q]):
                batches.append(group)
                group, used = [], 0
            group.append(q)
            used += sizes[q]
        if group:
            batches.append(group)

        queries = np.empty((len(batches), max_queries), dtype=np.int64)
        rows = np.empty((len(batches), max_candidates), dtype=np.int64)
        owners = np.zeros_like(rows)
        valid = np.zeros_like(rows, dtype=bool)
        informative = np.zeros(len(batches), dtype=bool)
        for i, qs in enumerate(batches):
            queries[i].fill(qs[0])
            queries[i, :len(qs)] = qs
            rows[i].fill(starts[qs[0]])
            offset = 0
            for local, q in enumerate(qs):
                a, b = starts[q:q + 2]
                n = b - a
                rows[i, offset:offset + n] = np.arange(a, b)
                owners[i, offset:offset + n] = local
                valid[i, offset:offset + n] = True
                informative[i] |= np.ptp(pack.reward[a:b]) > min_margin
                offset += n
        return cls(queries, rows, owners, valid, informative, pack.fit_dev[queries[:, 0]])


class QueryEncoder(nn.Module):
    """Encode evidence once per query, with the native dense analog context API where present."""

    def __init__(self, model: writer.Writer, *, measured_slots: int | None = None):
        super().__init__()
        self.model = model
        self.measured_slots = measured_slots
        self.fields = writer.evidence_fields(model.config)
        self.context = bool(getattr(model.config, "context", 0))

    def forward(self, formula: torch.Tensor, evidence: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        model = self.model
        ordinary = {name: evidence[name] for name in self.fields}
        if not self.context:
            return model.encode(formula, **ordinary)
        context_tokens, alignment = evidence["c_tok"], evidence["p_analog"]
        present = (context_tokens != model.config.pad).any(-1)
        if self.measured_slots is not None:
            # An unmeasured scaffold reaches the context encoder only. The
            # peak encoder adds a learned slot embedding even to zero inputs.
            measured = torch.arange(context_tokens.shape[1], device=formula.device) < self.measured_slots
            present = present & measured[None]
        memory, mask = model.encode(formula, **ordinary, p_analog=alignment, c_present=present)
        context, context_mask = model.encode_context(
            formula, memory[:, 1 + model.config.spectra:], context_tokens, evidence["c_formula"],
            evidence["c_feat"], alignment, p_w=ordinary["p_w"],
        )
        return memory, mask, context, context_mask


class CanonicalReader(nn.Module):
    """The sum of log probabilities and exact token count for each canonical drawing."""

    def __init__(self, model: writer.Writer, *, encoded: bool):
        super().__init__()
        self.encoder = QueryEncoder(model)
        self.encoded = encoded

    def forward(self, tokens: torch.Tensor, owner: torch.Tensor, formula: torch.Tensor,
                evidence: dict[str, torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
        memory = evidence if self.encoded else self.encoder(formula, evidence)
        terms = self.encoder.model.read(tokens.long(), owner, formula, *memory).float()
        return torch.stack((-terms[:, 0], terms[:, 1]), dim=1)
