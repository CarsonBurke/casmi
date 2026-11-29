"""SpecReader B: a fragment-free deep cross-encoder over peak tokens and molecular-graph tokens.

One sequence per (spectrum unit, candidate): `[CLS | peaks | atoms, bonds]`. Peaks carry m/z, the neutral loss
to the precursor, per-acquisition intensity with collision energy, and every exact subformula of the precursor ion
within tolerance (decoded to element counts on the device). Atoms and bonds carry their graph features; their
pairwise attention bias is indexed by shortest-path distance, so ring and branch geometry are positional, not
enumerated. A short spectrum stem runs once per unit and a short molecule stem once per candidate; then many joint
layers of full attention let any peak attend to any atom or bond and back. Nothing enumerates a fragment: whether
a subformula is a piece of the graph is for the joint layers to learn.

The score `f(x, m)` is a log-likelihood-ratio reader. Training adds a frozen, cross-fitted structure-only prior
`b(m)` to it inside the listwise softmax (`PriorNet`, one per family fold, never trained on the owner), so the
reader is never paid for knowing which structures are usually right. Ranking uses `f` alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import flex_attention

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.specworld.specreader_data import MASSES, RDBE_WEIGHTS, SLOTS

N_EL = len(ELEMENTS)
MAX_DIST = 15
REPLICAS = 64  # copies of each attention bias table (see Block.forward)


@torch.library.custom_op("specreader::realize", mutates_args=())
def realize(x: torch.Tensor) -> torch.Tensor:
    """Materialise a tensor captured by a flex `score_mod`.

    Inductor otherwise inlines the producer of a captured buffer into the attention template, and on graphs where
    that producer broadcasts across loads (pair codes from validity masks) the template's shape propagation fails
    (`BLOCK_N != XBLOCK`). An opaque op is a hard materialisation point; the copy is a few hundred KB."""
    return x.clone()


@realize.register_fake
def _(x):
    return torch.empty_like(x)
# pair codes
AA, AB, BB = 0, 16, 32  # molecule-molecule distance codes (+min(d, MAX_DIST))
SS, CLS_CODE, SM, MS, PAD = 48, 49, 50, 51, 52
N_CODES = 53
ATOM_VOCAB = (16, 7, 5, 5, 2, 4, 10, 5, 7)  # molstore.atom_features columns
BOND_VOCAB = (5, 2, 2)


@dataclass(frozen=True)
class ReaderConfig:
    d: int = 256
    heads: int = 8
    spec_layers: int = 2
    mol_layers: int = 2
    joint_layers: int = 12
    ffn: int = 704
    n_adducts: int = 32
    fourier: int = 24
    dropout: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.w, 1e-6)


class Block(nn.Module):
    """Pre-norm attention with a learned per-head bias per pair code, and a SwiGLU feed-forward."""

    def __init__(self, cfg: ReaderConfig):
        super().__init__()
        self.h = cfg.heads
        self.n1, self.n2 = RMSNorm(cfg.d), RMSNorm(cfg.d)
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d, bias=False)
        self.o = nn.Linear(cfg.d, cfg.d, bias=False)
        self.up = nn.Linear(cfg.d, 2 * cfg.ffn, bias=False)
        self.down = nn.Linear(cfg.ffn, cfg.d, bias=False)
        self.bias = nn.Parameter(torch.zeros(cfg.heads, N_CODES))
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.down.weight)

    def forward(self, x, codes):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        # The bias gradient is accumulated by atomics into the captured table. One shared (heads, codes) table
        # makes every score element of the batch hit 8 x 53 addresses (~9x slower than the attention itself);
        # REPLICAS identical copies addressed by position spread them out. fp32: atomics in bf16 lose the sum.
        table = self.bias.float().masked_fill(torch.arange(N_CODES, device=x.device) == PAD, -1e4)
        table = table[:, :, None].expand(-1, -1, REPLICAS).contiguous()

        def score_mod(score, bi, hi, qi, ki):
            return score + table[hi, codes[bi, qi, ki].to(torch.int32), (qi * 7 + ki) % REPLICAS]

        a = flex_attention(q, k, v, score_mod=score_mod)
        x = x + self.o(a.transpose(1, 2).reshape(b, n, d))
        u, g = self.up(self.n2(x)).chunk(2, -1)
        return x + self.down(F.silu(g) * u)


def fourier(x: torch.Tensor, n: int, lo: float, hi: float) -> torch.Tensor:
    """sin/cos features of `x` at `n` wavelengths geometric between `lo` and `hi`."""
    freq = 2 * math.pi / torch.logspace(math.log10(lo), math.log10(hi), n, device=x.device, dtype=torch.float32)
    ang = x.float()[..., None] * freq
    return torch.cat([ang.sin(), ang.cos()], -1)


def decode_counts(index: torch.Tensor, ion: torch.Tensor) -> torch.Tensor:
    """Element counts (..., N_EL) of lattice indices `index` (...) under ion formulas broadcast to `index`."""
    ion = ion.long()
    place = torch.cumprod(torch.cat([torch.ones_like(ion[..., :1]), ion[..., :-1] + 1], -1), -1)
    return (index.clamp_min(0)[..., None] // place) % (ion + 1)


def formula_features(counts: torch.Tensor) -> torch.Tensor:
    """Scaled counts, sqrt counts, RDBE and its half-integer parity (electron parity of an ion)."""
    c = counts.float()
    rdbe = 1 + (c * c.new_tensor(RDBE_WEIGHTS)).sum(-1, keepdim=True)
    parity = torch.remainder(rdbe * 2, 2)
    return torch.cat([c / 10, c.sqrt() / 3, rdbe / 10, parity], -1)


class SpectrumEncoder(nn.Module):
    """Peak tokens and a CLS token holding the precursor."""

    def __init__(self, cfg: ReaderConfig):
        super().__init__()
        d, nf = cfg.d, cfg.fourier
        f_dim = 2 * N_EL + 2
        self.ann = nn.Sequential(nn.Linear(2 * f_dim + 2, d), nn.SiLU(), nn.Linear(d, d))
        self.ann_gate = nn.Linear(d, 1)
        self.peak = nn.Sequential(nn.Linear(4 * nf + 4 + SLOTS * 5 + 2, d), nn.SiLU(), nn.Linear(d, d))
        self.mask_tok = nn.Parameter(torch.zeros(SLOTS * 5))
        self.cls = nn.Sequential(nn.Linear(f_dim + 2 * nf + 2, d), nn.SiLU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(cfg.n_adducts, d)
        self.nf = nf

    def forward(self, u: dict, masked: torch.Tensor | None = None):
        """`u`: unit tensors (B, P, ...). `masked` (B, P) hides intensity (real hidden peaks and absent decoy ions
        alike: nothing tells them apart but the structure and the visible peaks)."""
        mz, pmz, ion = u["mz"].float(), u["pmz"].float(), u["ion"]
        valid = u["valid"]
        counts = decode_counts(u["ann_index"], ion[:, None, None, :])  # B P A E
        loss = ion[:, None, None, :].long() - counts
        a_valid = (u["ann_index"] >= 0) & valid[..., None]
        feats = torch.cat([formula_features(counts), formula_features(loss),
                           u["ann_err"].float()[..., None] / 10, a_valid[..., None].float()], -1)
        a = self.ann(feats)
        w = self.ann_gate(a).squeeze(-1).masked_fill(~a_valid, -1e4).softmax(-1) * a_valid.any(-1, keepdim=True)
        ann = (w[..., None] * a).sum(-2)
        inten = u["intensity"].float()
        present = (inten > 0).float()
        ce = u["slot_ce"].float()  # B S 3
        ce = torch.nan_to_num(ce / ce.new_tensor([100.0, 100.0, 4.0]), nan=-1.0)
        slot = torch.cat([inten.sqrt()[..., None], present[..., None], ce[:, None].expand(-1, mz.shape[1], -1, -1)],
                         -1).flatten(-2)
        if masked is not None:
            slot = torch.where(masked[..., None], self.mask_tok.to(slot.dtype), slot)
        defect = mz - mz.round()
        lossmz = (pmz[:, None] - mz).clamp_min(0)
        x = torch.cat([fourier(mz, self.nf, 0.02, 2000.0), fourier(lossmz, self.nf, 0.02, 2000.0),
                       defect[..., None], (mz / pmz[:, None])[..., None], torch.log1p(lossmz)[..., None] / 7,
                       torch.log1p(u["ann_count"].float())[..., None] / 3, slot,
                       u["high_res"].float()[:, None, None].expand(-1, mz.shape[1], 1),
                       a_valid.any(-1, keepdim=True).float()], -1)
        tok = self.peak(x) + ann
        cls_x = torch.cat([formula_features(ion), fourier(pmz, self.nf, 0.02, 2000.0),
                           u["charge"].float()[:, None], u["n_slots"].float()[:, None] / SLOTS], -1)
        cls = self.cls(cls_x) + self.adduct(u["adduct"].clamp(0, self.adduct.num_embeddings - 1).long())
        return torch.cat([cls[:, None], tok], 1), torch.cat([valid.new_ones(valid.shape[0], 1), valid], 1)


class MoleculeEncoder(nn.Module):
    """Atom and bond token embeddings; bonds also see their endpoint elements."""

    def __init__(self, cfg: ReaderConfig):
        super().__init__()
        self.atom = nn.ModuleList(nn.Embedding(n, cfg.d) for n in ATOM_VOCAB)
        self.bond = nn.ModuleList(nn.Embedding(n, cfg.d) for n in BOND_VOCAB)
        self.end = nn.Embedding(ATOM_VOCAB[0], cfg.d)
        self.kind = nn.Embedding(2, cfg.d)

    def forward(self, m: dict):
        af, bf, is_bond = m["atom_feat"].long(), m["bond_feat"].long(), m["is_bond"]
        a = sum(emb(af[..., i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.atom))
        b = sum(emb(bf[..., i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.bond))
        b = b + self.end(m["end_el"][..., 0].long()) + self.end(m["end_el"][..., 1].long())
        return torch.where(is_bond[..., None], b, a) + self.kind(is_bond.long())


def mol_codes(m: dict) -> torch.Tensor:
    """Pair codes among molecule tokens from shortest-path distances between their endpoint atoms."""
    adj = m["adj"]  # (N, L, L) bool over atom positions (bond tokens have none)
    n, length, _ = adj.shape
    eye = torch.eye(length, dtype=torch.bool, device=adj.device).expand(n, -1, -1)
    dist = torch.full((n, length, length), MAX_DIST, dtype=torch.int16, device=adj.device)
    reach = eye.clone()
    dist = dist.masked_fill(eye, 0)
    a = adj.to(torch.bfloat16)
    for h in range(1, MAX_DIST):
        reach_next = (torch.bmm(reach.to(torch.bfloat16), a) > 0) | reach
        dist = dist.masked_fill(reach_next & ~reach, h)
        reach = reach_next
    ends = m["ends"].long()  # (N, L, 2): endpoint atom positions (atoms: (i, i))
    e0, e1 = ends[..., 0], ends[..., 1]

    def rows(e):
        return torch.gather(dist, 1, e[..., None].expand(-1, -1, length))

    d0, d1 = rows(e0), rows(e1)  # (N, L, L) distance from token's endpoint to every atom position
    best = torch.minimum(torch.minimum(torch.gather(d0, 2, e0[:, None, :].expand(-1, length, -1)),
                                       torch.gather(d0, 2, e1[:, None, :].expand(-1, length, -1))),
                         torch.minimum(torch.gather(d1, 2, e0[:, None, :].expand(-1, length, -1)),
                                       torch.gather(d1, 2, e1[:, None, :].expand(-1, length, -1))))
    bq, bk = m["is_bond"][:, :, None], m["is_bond"][:, None, :]
    offset = (bq.to(torch.uint8) + bk.to(torch.uint8)) * (AB - AA)  # AA 0, AB 16, BB 32
    codes = offset + best.clamp_max(MAX_DIST).to(torch.uint8)
    return codes.masked_fill(~m["valid"][:, None, :], PAD)


def joint_codes(n_spec: int, mcodes: torch.Tensor, spec_valid: torch.Tensor, mol_valid: torch.Tensor):
    """Codes over `[CLS | peaks | mol]` for N sequences; `spec_valid` (N, 1+P) includes the CLS."""
    n, lm, _ = mcodes.shape
    length = n_spec + lm
    codes = torch.full((n, length, length), SS, dtype=torch.uint8, device=mcodes.device)
    codes[:, n_spec:, n_spec:] = mcodes
    codes[:, :n_spec, n_spec:] = SM
    codes[:, n_spec:, :n_spec] = MS
    codes[:, 0, :] = CLS_CODE
    codes[:, :, 0] = CLS_CODE
    key_valid = torch.cat([spec_valid, mol_valid], 1)
    return codes.masked_fill(~key_valid[:, None, :], PAD)


class SpecReader(nn.Module):
    def __init__(self, cfg: ReaderConfig | None = None):
        super().__init__()
        cfg = cfg or ReaderConfig()
        self.cfg = cfg
        self.spec = SpectrumEncoder(cfg)
        self.mol = MoleculeEncoder(cfg)
        self.spec_blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.spec_layers))
        self.mol_blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.mol_layers))
        self.joint = nn.ModuleList(Block(cfg) for _ in range(cfg.joint_layers))
        self.norm = RMSNorm(cfg.d)
        self.score = nn.Sequential(nn.Linear(cfg.d, cfg.d), nn.SiLU(), nn.Linear(cfg.d, 1))
        self.peak_head = nn.Sequential(nn.Linear(cfg.d, cfg.d), nn.SiLU(), nn.Linear(cfg.d, 1 + SLOTS))
        # scale on the frozen prior inside the training softmax: absorbs b's calibration so f need not carry
        # (1 - scale) * b; ranking uses f alone
        self.prior_scale = nn.Parameter(torch.ones(()))

    def forward(self, u: dict, m: dict, k: int, masked=None):
        """Score B units against K candidates each (`m` holds B*K sequences, unit-major).

        Returns (scores (B, K), peak outputs (B*K, P, 1+SLOTS))."""
        s, s_valid = self.spec(u, masked)
        b, ns, _ = s.shape
        s_codes = torch.where(s_valid[:, None, :], SS, PAD).expand(-1, ns, -1).clone()
        s_codes[:, 0, :] = torch.where(s_valid[:, 0, None], CLS_CODE, PAD)
        s_codes[:, :, 0] = CLS_CODE
        s_codes = realize(s_codes.to(torch.uint8))
        for blk in self.spec_blocks:
            s = blk(s, s_codes)
        mc = mol_codes(m)
        x = self.mol(m)
        mc8 = realize(mc.to(torch.uint8))
        for blk in self.mol_blocks:
            x = blk(x, mc8)
        s = s[:, None].expand(-1, k, -1, -1).reshape(b * k, ns, -1)
        sv = s_valid[:, None].expand(-1, k, -1).reshape(b * k, ns)
        codes = realize(joint_codes(ns, mc, sv, m["valid"]))
        h = torch.cat([s, x], 1)
        for blk in self.joint:
            h = blk(h, codes)
        h = self.norm(h)
        score = self.score(h[:, 0]).view(b, k)
        return score, self.peak_head(h[:, 1:ns])


class PriorNet(nn.Module):
    """Structure-only scorer b(m): the molecule stem, more layers, and a pooled head."""

    def __init__(self, cfg: ReaderConfig | None = None, layers: int = 6):
        super().__init__()
        cfg = cfg or ReaderConfig()
        self.mol = MoleculeEncoder(cfg)
        self.cls = nn.Parameter(torch.zeros(cfg.d))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(layers))
        self.norm = RMSNorm(cfg.d)
        self.head = nn.Sequential(nn.Linear(cfg.d, cfg.d), nn.SiLU(), nn.Linear(cfg.d, 1))

    def forward(self, m: dict):
        mc = mol_codes(m)
        n, lm, _ = mc.shape
        codes = torch.full((n, lm + 1, lm + 1), CLS_CODE, dtype=torch.uint8, device=mc.device)
        codes[:, 1:, 1:] = mc
        codes = codes.masked_fill(~torch.cat([m["valid"].new_ones(n, 1), m["valid"]], 1)[:, None, :], PAD)
        codes = realize(codes.to(torch.uint8))
        x = self.mol(m)
        x = torch.cat([self.cls.to(x.dtype).expand(n, 1, -1), x], 1)
        for blk in self.blocks:
            x = blk(x, codes)
        return self.head(self.norm(x[:, 0])).squeeze(-1)


def listwise_loss(scores: torch.Tensor, prior: torch.Tensor, valid: torch.Tensor,
                  offset: torch.Tensor | None = None) -> torch.Tensor:
    """Softmax cross-entropy with the truth in column 0 over `f + b + offset`.

    `prior` is the frozen cross-fitted b (scaled by the caller), `offset` the sampling correction of each drawn
    negative (zero for the truth), so the sampled normaliser estimates the owner's full pool."""
    logits = scores.float() + prior.float()
    if offset is not None:
        logits = logits + offset.float()
    logits = logits.masked_fill(~valid, -1e4)
    return -(logits[:, 0] - logits.logsumexp(-1))


__all__ = ["ReaderConfig", "SpecReader", "PriorNet", "listwise_loss", "decode_counts", "ELEMENT_INDEX", "MASSES"]
