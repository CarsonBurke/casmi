"""The writer: an evidence encoder and a formula-constrained SMILES decoder (`docs/history/aligned-design-2026-11-16.md`).

The memory the decoder attends to is one row of tokens per query:

  formula   the hypothesised neutral formula F (element counts, mass)
  spectrum  one per spectrum of the query (at most `spectra`): adduct, collision energy, precursor m/z
  peak      one per kept peak (at most `peaks` over the query): its m/z, the neutral loss from its precursor, its
            weight, how many ion subformulas of F fit it and the `alts` nearest of them (`casmi.aligned.annotate`),
            each as the fragment's element counts f, the complementary loss F - f, the mass error and the ion kind;
            plus its spectrum's token, so a peak carries its acquisition

A structure without spectra (a prior row, or a query read formula-only) has the formula token alone. With
`sources` 2 a row's spectrum tokens also carry whether its spectra were measured or synthesised
(`casmi.aligned.wdata`), so what is particular to simulated peaks need not be read into measured ones. The decoder is
`casmi.denovo`'s block (self-attention, cross-attention to the memory, KV-cached steps), fed the heavy atoms still to
be written, so `casmi.denovo.fast_decode.DecodeWorkspace` decodes from it unchanged.

With `judge` the same network also scores a structure as a candidate of a memory row (`Writer.read`,
`Writer.judge_score`): the decoder reads the structure against the evidence annotated under the structure's own
formula, and a head over its states adds to the likelihood what a likelihood cannot hold: how the structure compares
with rivals, of its formula or another (`casmi.aligned.wdata.Lists`, the listwise loss of `casmi.aligned.wtrain`).

Exact-mass arithmetic is the annotator's; nothing here learns it. Masses enter as Fourier features computed in fp32.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.aligned.annotate import ALTS
from casmi.chem import ELEMENT_MASSES, ELEMENTS
from casmi.denovo.model import DecodeCache, DecoderBlock, count_features
from casmi.denovo.tokens import HEAVY, Vocab
from casmi.inverse.annotate import MAX_MATCHES
from casmi.transformer import ReLU2, TransformerBlock

N_ELEMENTS = len(ELEMENTS)
HEAVY_COLUMNS = tuple(ELEMENTS.index(e) for e in HEAVY)  # a formula's heavy-atom counts in decoding order
ABSENT = 255  # `p_slot` of a padding peak
EVIDENCE = ("source", "s_adduct", "s_ce", "s_pmz", "p_slot", "p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind")


@dataclass
class WriterConfig:
    vocab: int = 52
    pad: int = 0
    adducts: int = 32
    d: int = 512
    heads: int = 8
    enc_layers: int = 6
    dec_layers: int = 8
    ffn_mult: int = 4
    dropout: float = 0.0
    max_len: int = 162  # tokens of a structure, BOS and EOS included
    spectra: int = 9
    peaks: int = 118
    alts: int = ALTS
    d_alt: int = 128
    mass_bands: int = 32
    sources: int = 1  # 2: rows are flagged measured (0) or synthesised (1)
    annotated: bool = True  # False: a peak is its m/z, loss from the precursor and weight alone (the m/z-only arm)
    judge: bool = False  # a head that scores a structure as a candidate of its memory row

    @property
    def memory(self) -> int:
        """Tokens of a query's memory row: formula, spectra, peaks."""
        return 1 + self.spectra + self.peaks


class MassFeatures(nn.Module):
    """sin and cos of a mass (Da) at `bands` periods spaced geometrically from 0.02 to 2000 Da, in fp32: a bf16
    phase would lose the mass below ~1 Da."""

    def __init__(self, bands: int):
        super().__init__()
        periods = torch.logspace(math.log10(0.02), math.log10(2000.0), bands)
        self.register_buffer("omega", 2 * math.pi / periods, persistent=False)

    def forward(self, mass: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            phase = mass.double()[..., None] * self.omega.double()
            return torch.cat([phase.sin(), phase.cos()], -1).float()


class Writer(nn.Module):
    def __init__(self, config: WriterConfig, vocab: Vocab):
        super().__init__()
        c = self.config = config
        if c.d % c.heads:
            raise ValueError("model width must be divisible by attention heads")
        if (c.vocab, c.pad) != (len(vocab.tokens), vocab.pad):
            raise ValueError("config and vocabulary disagree")
        self.register_buffer("token_atoms", torch.as_tensor(vocab.atoms(), dtype=torch.float32), persistent=False)
        self.register_buffer("element_mass", torch.as_tensor(np.asarray(ELEMENT_MASSES), dtype=torch.float64), persistent=False)
        self.register_buffer("heavy_columns", torch.as_tensor(HEAVY_COLUMNS), persistent=False)
        self.mass = MassFeatures(c.mass_bands)
        m = 2 * c.mass_bands
        # Evidence.
        self.formula = nn.Linear(2 * N_ELEMENTS + m, c.d)
        self.adduct = nn.Embedding(c.adducts, c.d)
        self.slot = nn.Embedding(c.spectra, c.d)
        self.acquisition = nn.Linear(2 + m, c.d)
        self.source = nn.Embedding(c.sources, c.d) if c.sources > 1 else None
        if self.source is not None:
            nn.init.zeros_(self.source.weight)
        self.alt = nn.Sequential(nn.Linear(4 * N_ELEMENTS + 3, c.d_alt), ReLU2())
        self.alt_rank = nn.Parameter(torch.zeros(c.alts, c.d_alt))
        self.peak = nn.Linear(c.alts * c.d_alt + 2 * m + 2, c.d)
        self.fits = nn.Embedding(MAX_MATCHES + 1, c.d)
        for table in (self.adduct, self.slot, self.fits):  # of the size of the projections they are summed with
            nn.init.normal_(table.weight, std=c.d ** -0.5)
        self.encoder = nn.ModuleList(TransformerBlock(c.d, c.heads, c.ffn_mult, c.dropout) for _ in range(c.enc_layers))
        self.encoder_norm = nn.LayerNorm(c.d)
        # Structure.
        self.token = nn.Embedding(c.vocab, c.d, padding_idx=c.pad)
        self.position = nn.Embedding(c.max_len, c.d)
        self.remaining = nn.Linear(2 * len(HEAVY), c.d)
        self.decoder = nn.ModuleList(DecoderBlock(c) for _ in range(c.dec_layers))
        self.decoder_norm = nn.LayerNorm(c.d)
        self.output = nn.Linear(c.d, c.vocab, bias=False)
        self.output.weight = self.token.weight
        if c.judge:
            # Starts as the likelihood's ranking: scale 1 on the log likelihood, a head that outputs 0.
            self.judge_scale = nn.Parameter(torch.ones(()))
            self.judge = nn.Sequential(nn.Linear(3 * c.d + 2, c.d), ReLU2(), nn.Linear(c.d, 1))
            nn.init.zeros_(self.judge[-1].weight)
            nn.init.zeros_(self.judge[-1].bias)

    def hidden_matrices(self) -> list[nn.Parameter]:
        """The weight matrices NorMuon takes: every Linear inside the encoder and decoder blocks."""
        return [m.weight for stack in (self.encoder, self.decoder) for m in stack.modules() if isinstance(m, nn.Linear)]

    def heavy(self, formula: torch.Tensor) -> torch.Tensor:
        return formula.float().index_select(-1, self.heavy_columns)

    def _formula_token(self, formula: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):  # a bf16 product would round the mass to three digits
            mass = (formula.double() * self.element_mass).sum(-1)
        return self.formula(torch.cat([count_features(formula.float()), self.mass(mass)], -1))

    def _run(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for block in self.encoder:
            x = block(x, mask[:, None, None, :])
        return self.encoder_norm(x)

    def encode_formula(self, formula: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The memory of structures without spectra: (B, 1, d) and its all-true mask."""
        x = self._formula_token(formula)[:, None]
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        return self._run(x, mask), mask

    def encode(self, formula: torch.Tensor, source: torch.Tensor, s_adduct: torch.Tensor, s_ce: torch.Tensor, s_pmz: torch.Tensor,
               p_slot: torch.Tensor, p_mz: torch.Tensor, p_w: torch.Tensor, p_n: torch.Tensor, p_alt: torch.Tensor,
               p_err: torch.Tensor, p_kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The memory (B, `config.memory`, d) and its mask. formula (B, E) counts; source (B,) of the row's spectra
        (0 measured, 1 synthesised; read only under `config.sources` > 1); per spectrum slot (B, S): adduct id
        (-1: no spectrum), first collision energy (NaN: unknown), precursor m/z; per peak (B, T): its spectrum's slot
        (`ABSENT`: padding), m/z, weight, subformulas that fit, and the `alts` nearest (B, T, A[, E])."""
        c = self.config
        total = formula.float()
        spectrum = s_adduct >= 0
        known = s_ce.isfinite()
        ce = torch.where(known, s_ce, 0.0).float()
        spec = self.acquisition(torch.cat([torch.log1p(ce.clamp(min=0))[..., None] / 5, known[..., None].float(),
                                           self.mass(s_pmz)], -1))
        spec = spec + self.adduct(s_adduct.clamp(min=0).long()) + self.slot.weight
        if self.source is not None:
            spec = spec + self.source(source.long())[:, None]

        peak = p_slot != ABSENT
        slot = torch.where(peak, p_slot, 0).long()
        fits = p_n.long() if c.annotated else torch.zeros_like(p_n, dtype=torch.long)
        present = torch.arange(c.alts, device=p_n.device) < fits[..., None]  # (B, T, A)
        ion = p_alt.float()
        loss = total[:, None, None, :] - ion
        alt = self.alt(torch.cat([count_features(ion), count_features(loss), p_err.float()[..., None] / 100,
                                  F.one_hot(p_kind.long(), 2).float()], -1))
        alt = (alt + self.alt_rank) * present[..., None]
        pmz = s_pmz.gather(1, slot)
        weight = p_w.float()
        x = self.peak(torch.cat([alt.flatten(2), self.mass(p_mz), self.mass(pmz - p_mz), weight[..., None],
                                 torch.log(weight.clamp(min=1e-3))[..., None] / 4], -1))
        x = x + self.fits(fits) + spec.gather(1, slot[..., None].expand(-1, -1, c.d))

        memory = torch.cat([self._formula_token(formula)[:, None], spec, x], 1)
        mask = torch.cat([torch.ones_like(spectrum[:, :1]), spectrum, peak], 1)
        return self._run(memory, mask), mask

    def states(self, tokens: torch.Tensor, remaining: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The decoder's state after each input token, (B, L, d): what `output` reads the next token from."""
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.token(tokens) + self.position(positions) + self.remaining(count_features(remaining))
        for block in self.decoder:
            x = block(x, block.project_memory(memory), mask)
        return self.decoder_norm(x)

    def decode(self, tokens: torch.Tensor, remaining: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.output(self.states(tokens, remaining, memory, mask))

    def judge_score(self, states: torch.Tensor, targets: torch.Tensor, sums: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        """(B,) fp32 scores of structures as candidates, higher the likelier the truth; comparable between
        candidates of one query, of any formula. states (B, L, d) and targets (B, L) of a teacher-forced read, its
        `teacher_sums`, and each structure's memory row pooled (`pool_memory`). The likelihood enters as a number
        (no gradient: the listwise loss shapes the states the head reads, not the writer's distribution)."""
        real = targets != self.config.pad
        n = real.sum(1).clamp(min=1)
        mean = (states * real[..., None]).sum(1) / n[:, None]
        last = states.gather(1, (n - 1)[:, None, None].expand(-1, 1, states.shape[-1]))[:, 0]
        nll = sums[:, 0].detach()
        scalars = torch.stack([nll / n, torch.log(n.float())], 1)
        head = self.judge(torch.cat([mean, last, evidence, scalars.to(mean.dtype)], 1))[:, 0]
        return head.float() - self.judge_scale * nll

    @staticmethod
    def pool_memory(memory: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """A memory row's mean over its real tokens, (B, d)."""
        return (memory * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)

    def read(self, tokens: torch.Tensor, owner: torch.Tensor, formula: torch.Tensor, memory: torch.Tensor,
             mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Structures (R, L; BOS..EOS) each read against memory row `owner[r]`, whose hypothesised formula
        `formula[owner[r]]` is the structure's: their `teacher_sums` (R, 2) and, under `config.judge`, their
        `judge_score` (R,)."""
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        remaining = self.heavy(formula)[owner][:, None] - self.token_atoms[inputs].cumsum(1)
        states = self.states(inputs, remaining, memory[owner], mask[owner])
        sums = teacher_sums(self.output(states), targets, self.config.pad)
        if not self.config.judge:
            return sums, None
        return sums, self.judge_score(states, targets, sums, self.pool_memory(memory, mask)[owner])

    def forward(self, tokens: torch.Tensor, formula: torch.Tensor, evidence: dict[str, torch.Tensor]) -> torch.Tensor:
        """Teacher-forced logits after each input token for (B, L) structures. The first rows are queries with
        spectra (`evidence`'s B_c rows, formula[:B_c] theirs); the rest have their formula alone."""
        queries = evidence["p_slot"].shape[0]
        tokens = tokens.long()
        memory, mask = self.encode(formula[:queries], **evidence)
        if queries < tokens.shape[0]:
            alone, _ = self.encode_formula(formula[queries:])
            pad = memory.shape[1] - 1
            memory = torch.cat([memory, F.pad(alone, (0, 0, 0, pad))], 0)
            mask = torch.cat([mask, F.pad(mask.new_ones(alone.shape[0], 1), (0, pad))], 0)
        remaining = self.heavy(formula)[:, None] - self.token_atoms[tokens].cumsum(1)
        return self.decode(tokens, remaining, memory, mask)

    def step(self, token: torch.Tensor, remaining: torch.Tensor, cache: DecodeCache) -> torch.Tensor:
        """Consume one token per sequence and return (B, V) next-token logits (`casmi.denovo.model.Generator.step`)."""
        x = self.token(token[:, None]) + self.position(cache.position)
        x = x + self.remaining(count_features(remaining))[:, None]
        for i, block in enumerate(self.decoder):
            x = block(x, cache.cross[i], cache.mask, cache, i)
        cache.position.add_(1)
        return self.output(self.decoder_norm(x))[:, 0]


class Reader(nn.Module):
    """`Writer.read` of structures against evidence rows encoded once: (R, L) tokens, each row's evidence row
    `owner`, and the evidence rows' formula and fields."""

    def __init__(self, model: Writer):
        super().__init__()
        self.model = model

    def forward(self, tokens: torch.Tensor, owner: torch.Tensor, formula: torch.Tensor,
                evidence: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        memory, mask = self.model.encode(formula, **evidence)
        return self.model.read(tokens.long(), owner.long(), formula, memory, mask)


def list_loss(score: torch.Tensor, real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per list of (lists, cands) scores whose first column is the truth and `real` marks the rows that hold a
    structure: the truth's negative log share of the softmax over the list, and whether it scores highest."""
    score = score.masked_fill(~real, -torch.inf)
    return -F.log_softmax(score, 1)[:, 0], score[:, 0] >= score.max(1).values


def teacher_sums(logits: torch.Tensor, targets: torch.Tensor, pad: int) -> torch.Tensor:
    """Per row: summed next-token negative log likelihood and target count, (B, 2) fp32."""
    nll = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=pad, reduction="none")
    return torch.stack([nll.view(targets.shape).sum(1), (targets != pad).sum(1).float()], 1)
