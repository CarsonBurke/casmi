"""Cached formula-constrained sampling and beam search for one query/formula.

Heavy-atom constraints apply before every draw. RDKit validates finished SMILES and
checks the full elemental formula, including hydrogen; candidates deduplicate by
competition metric key, retaining the highest sequence log probability.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from casmi.chem import parse_formula
from casmi.cuda_graph import compiled
from casmi.denovo.chemistry import select_valid
from casmi.denovo.model import Generator
from casmi.denovo.tokens import Vocab
from casmi.device import cuda_autocast


@dataclass
class GeneratorCondition:
    embedding: torch.Tensor
    heavy: torch.Tensor
    hydrogen: torch.Tensor
    mass: torch.Tensor
    relative_tokens: torch.Tensor | None = None
    relative_embeddings: torch.Tensor | None = None
    relative_scores: torch.Tensor | None = None
    relative_heavy: torch.Tensor | None = None
    noise: torch.Tensor | None = None

    def expand(self, batch: int) -> GeneratorCondition:
        values = {name: None if value is None else value.expand(batch, *value.shape[1:])
                  for name, value in vars(self).items()}
        return GeneratorCondition(**values)


@dataclass(frozen=True)
class GeneratedCandidate:
    smiles: str
    key: str
    log_probability: float
    rank: int
    method: str


@dataclass(frozen=True)
class DecodeResult:
    """Outcomes before chemistry or metric selection; beam exposes archived EOS continuations.

    Sample multiplicities are preserved. Scores are constrained-model sequence
    log probabilities before temperature scaling, rather than molecular masses.
    """
    sequences: tuple[tuple[int, ...], ...]
    log_probabilities: tuple[float, ...]
    method: str

    def __post_init__(self):
        if len(self.sequences) != len(self.log_probabilities):
            raise ValueError('decoded sequences and scores differ in length')
        if self.method not in ('sample', 'beam'):
            raise ValueError('unknown decoding method')

    def select(self, vocab: Vocab, formula: str, limit: int = 512) -> list[GeneratedCandidate]:
        return validate_candidates(self.sequences, self.log_probabilities, vocab, formula,
                                   self.method, limit)


def constrain_logits(logits: torch.Tensor, remaining: torch.Tensor, atoms: torch.Tensor,
                     vocab: Vocab) -> torch.Tensor:
    """Mask atom overdraw, BOS/PAD, and EOS before all target heavy atoms are written."""
    allowed = (atoms[None] <= remaining[:, None]).all(-1)
    allowed[:, vocab.pad] = False
    allowed[:, vocab.bos] = False
    allowed[:, vocab.eos] = (remaining == 0).all(-1)
    return logits.masked_fill(~allowed, -torch.inf)


def validate_candidates(sequences: Sequence[Sequence[int]], scores: Sequence[float], vocab: Vocab,
                        formula: str, method: str, limit: int) -> list[GeneratedCandidate]:
    """CPU chemistry validation; incomplete sequences and formula mismatches are discarded."""
    unique: dict[str, float] = {}
    for ids, score in zip(sequences, scores, strict=True):
        if vocab.eos in ids:
            smiles = vocab.decode(ids)
            unique[smiles] = max(score, unique.get(smiles, -float('inf')))
    return [GeneratedCandidate(smiles, key, score, i + 1, method)
            for i, (smiles, key, score) in enumerate(select_valid(unique, formula, limit))]


def _prepare(model: Generator, condition: GeneratorCondition, vocab: Vocab, batch: int,
             formula: str) -> tuple[GeneratorCondition, torch.Tensor]:
    if model.training:
        raise ValueError('generation requires model.eval()')
    if not torch.cuda.is_bf16_supported():
        raise ValueError('generator inference requires native BF16 CUDA')
    if condition.embedding.device.type != 'cuda':
        raise ValueError('generator inference requires CUDA')
    if condition.embedding.shape[0] != 1:
        raise ValueError('sampling API accepts one query/formula at a time')
    from casmi.denovo.tokens import heavy_counts
    expected = torch.as_tensor(heavy_counts(formula), device=condition.heavy.device)
    if not torch.equal(condition.heavy[0], expected):
        raise ValueError('condition heavy counts disagree with requested formula')
    if condition.hydrogen.reshape(-1)[0].item() != parse_formula(formula).get('H', 0):
        raise ValueError('condition hydrogen count disagrees with requested formula')
    return condition.expand(batch), torch.as_tensor(vocab.atoms(), device=condition.embedding.device)


@torch.inference_mode()
def sample_decode(model: Generator, vocab: Vocab, condition: GeneratorCondition, formula: str,
           *, draws: int = 2048, batch_size: int = 256, temperature: float = 1.0,
           max_len: int | None = None, rng: torch.Generator | None = None,
           graph_chunk: int = 1) -> DecodeResult:
    """Draw a bounded number of sequences without chemistry or metric selection.

    Sequence scores are probabilities under the constrained model, before temperature
    scaling. Incomplete and repeated outcomes are retained without validation.
    """
    with cuda_autocast(condition.embedding.device, torch.bfloat16):
        if draws < 1 or batch_size < 1 or temperature <= 0:
            raise ValueError('sample budgets and temperature must be positive')
        length = model.config.max_len if max_len is None else max_len
        if not 2 <= length <= model.config.max_len:
            raise ValueError('decode length must fit BOS/EOS and configured position capacity')
        from casmi.denovo.fast_decode import workspace
        # The workspaces reuse their buffers. Copy each batch into one persistent
        # result allocation, then cross the host/device boundary once per result
        # tensor instead of synchronizing twice after every draw batch.
        all_ids = torch.empty((draws, length), device=condition.embedding.device, dtype=torch.long)
        all_scores = torch.empty(draws, device=condition.embedding.device)
        _, atoms = _prepare(model, condition, vocab, 1, formula)
        encode = compiled(model.encode, variants=8, fullgraph=True, dynamic=None)
        memory, mask = encode(**vars(condition))
        draw_workspaces = {}
        source = rng if rng is not None else torch.cuda.default_generators[condition.embedding.device.index]
        active = None
        for offset in range(0, draws, batch_size):
            b = min(batch_size, draws - offset)
            if b not in draw_workspaces:
                draw_workspaces[b] = workspace(model, vocab, memory, mask, atoms, b, length, 'sample',
                                               temperature, graph_chunk)
            decode = draw_workspaces[b]
            if active is not decode:
                if active is not None:
                    active.export_rng(source)
                decode.import_rng(source)
                active = decode
            ids, scores = decode.run(condition.heavy, manage_rng=False)
            all_ids[offset:offset + b].copy_(ids)
            all_scores[offset:offset + b].copy_(scores)
        active.export_rng(source)
        return DecodeResult(tuple(map(tuple, all_ids.cpu().tolist())),
                            tuple(all_scores.cpu().tolist()), 'sample')


@torch.inference_mode()
def beam_decode(model: Generator, vocab: Vocab, condition: GeneratorCondition, formula: str,
                *, width: int = 512, max_len: int | None = None, graph_chunk: int = 1
                ) -> DecodeResult:
    """Raw-log-probability beam search, retaining completed hypotheses for chemistry checks."""
    with cuda_autocast(condition.embedding.device, torch.bfloat16):
        if width < 1:
            raise ValueError('beam width must be positive')
        from casmi.denovo.fast_decode import workspace
        _, atoms = _prepare(model, condition, vocab, 1, formula)
        length = model.config.max_len if max_len is None else max_len
        if not 2 <= length <= model.config.max_len:
            raise ValueError('decode length must fit BOS/EOS and configured position capacity')
        encode = compiled(model.encode, variants=8, fullgraph=True, dynamic=None)
        memory, mask = encode(**vars(condition))
        decode = workspace(model, vocab, memory, mask, atoms, width, length, 'beam', graph_chunk=graph_chunk)
        sequences, scores = decode.run(condition.heavy)
        return DecodeResult(tuple(map(tuple, sequences.cpu().tolist())), tuple(scores.cpu().tolist()), 'beam')


def sample(model: Generator, vocab: Vocab, condition: GeneratorCondition, formula: str,
           *, n: int = 512, draws: int = 2048, batch_size: int = 256,
           temperature: float = 1.0, max_len: int | None = None,
           rng: torch.Generator | None = None, graph_chunk: int = 1) -> list[GeneratedCandidate]:
    """Legacy score-ordered selection, using the same raw decoder execution."""
    if n < 1:
        raise ValueError('sample result limit must be positive')
    return sample_decode(model, vocab, condition, formula, draws=draws,
                         batch_size=batch_size, temperature=temperature,
                         max_len=max_len, rng=rng, graph_chunk=graph_chunk).select(vocab, formula, n)


def beam_search(model: Generator, vocab: Vocab, condition: GeneratorCondition, formula: str,
                *, n: int = 512, width: int = 512, max_len: int | None = None, graph_chunk: int = 1
                ) -> list[GeneratedCandidate]:
    """Legacy score-ordered selection from finite archived beam completions."""
    if n < 1:
        raise ValueError('beam result limit must be positive')
    return beam_decode(model, vocab, condition, formula, width=width,
                       max_len=max_len, graph_chunk=graph_chunk).select(vocab, formula, n)
