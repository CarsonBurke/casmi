"""Fragment-grounded forward model: log P(spectrum | molecule, conditions)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from casmi.chem import ELEMENTS
from casmi.data.domains import DOMAINS
from casmi.forward.data import (
    ITEMS,
    MAX_SPD,
    N_BOND_CODES,
    N_PEAK_FEATURES,
    N_SPD_CODES,
    SPD_MASKED,
    SPD_SELF,
)
from casmi.forward.fragset import FragmentContext, FragmentSetBlock, atom_counts, runs
from casmi.forward.pooling import fragment_attention
from casmi.forward.reductions import check_pair_lse_backend, dense_segment_lse, require_segment_inference
from casmi.kernels.frag_mlp import fragment_mlp
from casmi.kernels.frag_pool import fragment_pool
from casmi.kernels.gather import gather
from casmi.spectra import LIBS, MAX_CE_VALUES
from casmi.transformer import TransformerBlock

ATOM_VOCAB = (len(ELEMENTS), 7, 5, 5, 2, 4, 10, 5, 7)


@dataclass
class ForwardConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    ffn_mult: int = 4
    dropout: float = 0.0
    n_adducts: int = 64
    attn_pool_heads: int = 4
    fragment_query_pooling: bool = False
    fragment_query_dim: int = 32
    d_pair: int = 128
    # Transformer recipe (modded-nanogpt): RMS-normalised queries and keys, zero-initialised residual
    # output projections (each block starts as the identity), and ReLU^2 MLPs.
    qk_norm: bool = True
    zero_init: bool = True
    relu2: bool = True
    # Historical checkpoint fields are explicit. Only the source-bound inactive
    # optional recipes below are supported; no config filtering or false feature support.
    film_centre: bool = False
    film_centre_decay: float = 0.99
    lib_dropout: float = 0.0
    disc: bool = False
    disc_hidden: int = 64
    frag_layers: int = 0
    frag_heads: int = 4
    # The likelihood's noise component (`NOISE_GATES`). "molecule" (fwd-v2): one noise share per (spectrum,
    # candidate) from the candidate's global state and the conditions, so each candidate hypothesis sets
    # how much of the observed spectrum it writes off as noise. "peak": a noise probability per observed peak
    # from the measured spectrum and its acquisition alone (`PeakNoise`); the candidate enters the
    # likelihood only through its item distribution. noise_dim/noise_layers size `PeakNoise`.
    noise_gate: str = "molecule"
    noise_dim: int = 128
    noise_layers: int = 2

    def __post_init__(self):
        inactive = {"film_centre": False, "film_centre_decay": 0.99,
                    "lib_dropout": 0.0, "disc": False, "disc_hidden": 64}
        for name, accepted in inactive.items():
            if getattr(self, name) != accepted:
                raise ValueError(f"unsupported historical recipe {name}={getattr(self, name)!r}; "
                                 f"only {accepted!r} is source-qualified by this restoration")
        if (not isinstance(self.frag_layers, int) or isinstance(self.frag_layers, bool)
                or self.frag_layers < 0):
            raise ValueError("frag_layers must be a nonnegative integer")
        if (not isinstance(self.frag_heads, int) or isinstance(self.frag_heads, bool)
                or self.frag_heads <= 0 or (self.frag_layers and self.d_pair % self.frag_heads)):
            raise ValueError("frag_heads must divide d_pair")
        if self.noise_gate not in NOISE_GATES:
            raise ValueError(f"noise_gate must be one of {sorted(NOISE_GATES)}")


# Integer batch fields used as indices (sent as narrow integers, widened on the GPU).
INDEX_FIELDS = frozenset({
    "tok_feat", "tok_kind", "tok_mol", "pair_code", "mol_tok", "mol_atoms", "chunk_row", "frag_base", "frag_mol",
    "frag_cuts", "frag_cut_bonds", "frag_formula", "bond_tok", "bond_u", "bond_feat", "spec_mol", "adduct_id",
    "lib_id", "domain_id", "mode", "row_spec", "pair_frag", "pair_row", "peak_spec", "e_peak", "e_item",
})
NOISE_GATE_BOUND = 6.0  # noise share within sigmoid(+-6) = 0.25 % .. 99.75 %
# Each gate's own parameters (top-level module names): what a model of another gate drops or initialises.
NOISE_GATES = {"molecule": "noise_head", "peak": "peak_noise"}
# PeakNoise's initial logit everywhere: fwd-v2's mean spectrum gate on its training data (about -1.2, a noise
# share near .23), so fine-tuning from fwd-v2 starts at a fixed gate near its own. This is the bounded logit; the
# output bias is its preimage under NOISE_GATE_BOUND * tanh(raw / NOISE_GATE_BOUND).
PEAK_NOISE_INIT = -1.2
# Item logits are soft-capped (cap * tanh(z / cap), as in modded-nanogpt), bounding how far relative
# logit gaps can grow; uncapped, the largest raw logit drifted past 30 and kept rising.
LOGIT_CAP = 30.0


def scatter_lse(src: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    """log-sum-exp of `src` rows grouped by `index` (dim 0); empty groups give -inf."""
    shape = (size, *src.shape[1:])
    idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
    m = torch.full(shape, -torch.inf, device=src.device, dtype=src.dtype)
    m = m.scatter_reduce(0, idx, src, reduce="amax", include_self=True)
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m)).detach()
    s = torch.zeros(shape, device=src.device, dtype=src.dtype).index_add_(0, index, torch.exp(src - m_safe[index]))
    return torch.log(s) + m_safe


class _RowsToChunks(torch.autograd.Function):
    """`x[chunk_row]` (rows to their chunks), with the backward of the one-hot product `onehot(chunk_row) @ x`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, chunk_row: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(chunk_row)
        ctx.rows = x.shape[0]
        return x.index_select(0, chunk_row)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (chunk_row,) = ctx.saved_tensors
        onehot = (chunk_row[:, None] == torch.arange(ctx.rows, device=grad.device)).to(grad.dtype)  # (C, rows)
        return onehot.T @ grad, None


def rows_to_chunks(x: torch.Tensor, chunk_row: torch.Tensor) -> torch.Tensor:
    """Each chunk's copy of its token row's columns: (rows, F) -> (C, F). The forward is a gather, bitwise the
    one-hot product `onehot(chunk_row) @ x` it replaces (a one-hot row times x adds exact zeros) at a fraction of its
    cost; the backward is that product's backward, one small GEMM, because a gather's backward would be tens of
    millions of atomic adds (a row has dozens of chunks). Like the product's, it runs at the autocast precision
    the compiled backward is traced under (bf16 in a bf16 step)."""
    return _RowsToChunks.apply(x, chunk_row)


def multi_hot(idx: torch.Tensor, sizes) -> torch.Tensor:
    """(..., k) indices into k vocabularies of these sizes -> (..., sum(sizes)) indicator over their
    concatenation. Multiplied by a table it is an embedding lookup whose backward is one small GEMM: an
    embedding's backward scatters with atomic adds, which serialise when a few rows receive many indices. For
    one index into one table over many rows, `casmi.kernels.gather` is cheaper: a lookup whose backward is a
    deterministic segmented sum, with no (rows, sum(sizes)) indicator."""
    return torch.cat([idx[..., i, None] == torch.arange(n, device=idx.device) for i, n in enumerate(sizes)], -1)


def embed_sum(idx: torch.Tensor, tables, hide: torch.Tensor | None = None,
              unknown: torch.Tensor | None = None) -> torch.Tensor:
    """sum_i tables[i](idx[..., i]), exactly (float32), through `multi_hot`; where `hide` (..., k bool)
    is set, `unknown[i]` (k, d) stands in for feature i's embedding."""
    sizes = [t.num_embeddings for t in tables]
    weight = torch.cat([t.weight for t in tables])
    with torch.autocast(idx.device.type, enabled=False):
        onehot = multi_hot(idx, sizes)
        if hide is None:
            return onehot.to(weight.dtype) @ weight
        feature = torch.tensor([i for i, n in enumerate(sizes) for _ in range(n)], device=idx.device)  # per column
        onehot = torch.cat([onehot & ~hide[..., feature], hide], -1)
        return onehot.to(weight.dtype) @ torch.cat([weight, unknown.to(weight.dtype)])


class MoleculeEncoder(nn.Module):
    """Graph transformer over heavy atoms with shortest-path and bond-type attention biases, plus a
    global token per molecule. Molecules are packed into token rows (see BatchShape); attention is
    block-diagonal within a row.

    The global tokens start as one learned vector, or, with `global_input`, as a per-molecule input
    (`forward`'s `glob`: a summary of the molecule computed elsewhere, e.g. from its fingerprint)."""

    def __init__(self, cfg: ForwardConfig, global_input: bool = False):
        super().__init__()
        d, h = cfg.d_model, cfg.n_heads
        self.atom_emb = nn.ModuleList(nn.Embedding(v, d) for v in ATOM_VOCAB)
        self.spd_bias = nn.Embedding(MAX_SPD + 2, h)  # 0..MAX_SPD, unreachable
        self.bond_bias = nn.Embedding(5, h)
        self.virtual_bias = nn.Parameter(torch.zeros(2, h))  # global token to atoms, atoms to global token
        self.global_tok = None if global_input else nn.Parameter(torch.zeros(1, 1, d))
        self.layers = nn.ModuleList(
            TransformerBlock(d, h, cfg.ffn_mult, cfg.dropout, cfg.qk_norm, cfg.zero_init, cfg.relu2)
            for _ in range(cfg.n_layers))
        self.ln = nn.LayerNorm(d)
        self.heads = h

    def attention_bias(self, pair_code: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """(rows, heads, L, L) bias from the pair codes. A one-hot matmul rather than an embedding lookup:
        its backward is one small GEMM instead of millions of atomic adds into a few dozen rows.

        The GEMM is batched head-major, so the bias comes out in the layout attention reads. Computed
        position-major and permuted, Inductor (torch 2.14) hands the permuted buffer to the first layer's
        efficient attention, which needs a dense last dimension, whenever the bias is not needed for the
        backward (a run that trains none of the encoder: `casmi.forward.train.train_only_lib_row`)."""
        rows, L, _ = pair_code.shape
        spd, bond = pair_code // N_BOND_CODES, pair_code % N_BOND_CODES
        zero = self.virtual_bias.new_zeros(1, self.heads)
        table = torch.cat([self.spd_bias.weight, self.virtual_bias, zero, self.bond_bias.weight, zero])
        codes = torch.arange(N_SPD_CODES + N_BOND_CODES, device=pair_code.device)[:, None, None]
        masked = spd == SPD_MASKED
        spd = torch.where(masked, SPD_SELF, spd)  # masked below; the zero row meanwhile
        onehot = ((spd[:, None] == codes) | (bond[:, None] + N_SPD_CODES == codes)).to(dtype)  # (rows, codes, L, L)
        bias = torch.bmm(table.T.to(dtype).expand(rows, -1, -1), onehot.flatten(2)).view(rows, self.heads, L, L)
        return bias.masked_fill(masked[:, None], -torch.inf)

    def forward(self, tok_feat: torch.Tensor, tok_kind: torch.Tensor, pair_code: torch.Tensor, mol_tok: torch.Tensor,
                glob: torch.Tensor | None = None, tok_mol: torch.Tensor | None = None,
                hide: torch.Tensor | None = None, unknown: torch.Tensor | None = None,
                extra: torch.Tensor | None = None):
        """Token states (flat) and each molecule's global-token state. With `global_input`, `glob`
        (molecules, d) holds the global tokens' inputs and `tok_mol` each token's molecule. Where `hide`
        (flat tokens, atom features; bool) is set, the learned `unknown` (atom features, d) stands in for
        that feature's embedding (masked-atom pretraining). `extra` (flat tokens, d) is added to the token
        embeddings (per-atom conditioning, e.g. `casmi.forward.rag`'s reference correspondence)."""
        rows, L, _ = pair_code.shape
        x = embed_sum(tok_feat, self.atom_emb, hide, unknown)
        if extra is not None:
            x = x + extra.to(x.dtype)
        g = self.global_tok.view(1, -1) if glob is None else glob[tok_mol]
        x = torch.where((tok_kind == 1)[:, None], g.to(x.dtype), x).view(rows, L, -1)
        bias = self.attention_bias(pair_code, x.dtype)
        for layer in self.layers:
            x = layer(x, bias)
        x = self.ln(x).view(rows * L, -1)
        return x, x[mol_tok]


def mixture_likelihood(batch: dict[str, torch.Tensor], row_logits: torch.Tensor, t: torch.Tensor,
                       offset_ppm: torch.Tensor, log_sigma_ppm: torch.Tensor, log_sigma_abs: torch.Tensor,
                       *, per_peak: bool = False) -> dict:
    """Per-spectrum weighted peak log-likelihood under the item/noise mixture and the measurement model.

    `row_logits` (rows, ITEMS) are each (spectrum, fragment formula) row's item logits; `t` the bounded
    noise-gate logit: per spectrum (spectra,), or with `per_peak` per observed peak (peaks,). Two-component
    mixture: a noise share sigmoid(t) and the item distribution (a softmax over the spectrum's valid items).
    The gate logit is bounded, so neither component's share can underflow and starve the other of gradient,
    and item logits are shift-invariant.

    Per spectrum, `log_item` carries the item share log sigmoid(-t) and `log_noise` (spectra,) is the noise
    share. Per peak, `log_item` is the gate-free item distribution and `peak_log_noise` (peaks,) each peak's
    noise share: peak p's density is sigmoid(t_p) / range + sigmoid(-t_p) * item density at p.
    """
    item_valid = ((batch["item_valid"][:, None] >> torch.arange(ITEMS, device=row_logits.device)) & 1) == 1
    row_logits = row_logits.masked_fill(~item_valid, -torch.inf)
    row_spec = batch["row_spec"]
    S = batch["spec_valid"].shape[0] if per_peak else t.shape[0]
    spec_lse = scatter_lse(torch.logsumexp(row_logits, -1), row_spec, S)
    spec_lse = torch.where(torch.isfinite(spec_lse), spec_lse, torch.zeros_like(spec_lse))  # spectra without items
    if per_peak:
        log_item = row_logits - spec_lse[row_spec, None]  # (R, ITEMS), gate-free
        log_noise = F.logsigmoid(t)  # (Q,)
    else:
        log_item = row_logits - spec_lse[row_spec, None] + F.logsigmoid(-t)[row_spec, None]  # (R, ITEMS)
        log_noise = F.logsigmoid(t)  # (S,)

    # Peak likelihoods under the measurement model.
    peak_spec = batch["peak_spec"]
    Q = peak_spec.shape[0]
    e_peak = batch["e_peak"]
    e_spec = peak_spec[e_peak]
    dom = batch["domain_id"][e_spec]
    mode = batch["mode"][e_spec]
    mz = batch["e_mz"]
    d = batch["e_dmz"] - offset_ppm[dom, mode] * mz * 1e-6
    var = (torch.exp(log_sigma_ppm[dom]) * mz * 1e-6) ** 2 + torch.exp(log_sigma_abs) ** 2
    log_gauss = -0.5 * d * d / var - 0.5 * torch.log(2 * math.pi * var)
    e_lp = log_item.view(-1)[batch["e_item"]] + log_gauss
    peak_items = scatter_lse(e_lp, e_peak, Q)
    if per_peak:
        peak_items = peak_items + F.logsigmoid(-t)
        peak_noise = log_noise - batch["log_range"][peak_spec]
    else:
        peak_noise = log_noise[peak_spec] - batch["log_range"][peak_spec]
    peak_ll = torch.logaddexp(peak_items, peak_noise)
    w = batch["peak_w"]
    spec_ll = torch.zeros(S, device=w.device).index_add_(0, peak_spec, w * peak_ll)
    explained = torch.zeros(S, device=w.device).index_add_(0, peak_spec, w * torch.sigmoid(peak_items - peak_noise))
    noise = "peak_log_noise" if per_peak else "log_noise"
    return {"spec_ll": spec_ll, "explained": explained, noise: log_noise, "log_item": log_item, "noise_gate": t.detach()}


class ConditionEncoder(nn.Module):
    def __init__(self, cfg: ForwardConfig):
        super().__init__()
        d = cfg.d_model
        self.adduct = nn.Embedding(cfg.n_adducts + 1, d)
        self.lib = nn.Embedding(len(LIBS), d)
        self.domain = nn.Embedding(len(DOMAINS), d)
        self.mode = nn.Embedding(2, d)
        self.ce = nn.Sequential(nn.Linear(6 + 16, d), nn.GELU(), nn.Linear(d, d))
        # Normalised output: the condition scales FiLM and the noise gate, so its magnitude must not drift.
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))

    def forward(self, adduct_id, lib_id, domain_id, mode, ce, precursor_mz, extra=None):
        """The normalised condition per spectrum; `extra` (spectra, d) joins the summed embeddings."""
        known = torch.isfinite(ce)
        n = known.sum(1, keepdim=True).clamp(min=1)
        vals = torch.where(known, ce, torch.zeros_like(ce))
        has = (known.sum(1, keepdim=True) > 0).float()
        mean = vals.sum(1, keepdim=True) / n
        lo = torch.where(known, ce, torch.full_like(ce, 1e4)).amin(1, keepdim=True) * has
        hi = torch.where(known, ce, torch.full_like(ce, -1e4)).amax(1, keepdim=True) * has
        freqs = torch.exp(torch.linspace(0, math.log(100.0), 8, device=ce.device))
        ang = mean / 100.0 * freqs * math.pi
        feats = torch.cat([has, mean / 100, lo / 100, hi / 100, n.float() / MAX_CE_VALUES, precursor_mz[:, None] / 1000,
                           torch.sin(ang) * has, torch.cos(ang) * has], 1)
        adduct = torch.where(adduct_id >= 0, adduct_id, torch.full_like(adduct_id, self.adduct.num_embeddings - 1))
        h = self.adduct(adduct) + self.lib(lib_id) + self.domain(domain_id) + self.mode(mode) + self.ce(feats)
        return self.out(h if extra is None else h + extra)


class PeakNoise(nn.Module):
    """Noise logit of every observed peak from the measured spectrum and its acquisition alone.

    Whether a peak is noise is a property of the measurement, not of a structure hypothesis: every candidate
    for a spectrum is scored under the same per-peak noise probabilities and differs only in its item
    distribution. Inputs are the peak's `casmi.forward.data.peak_features` (position, intensity and rank,
    isotope relations, mass defects) and the acquisition condition, which must not carry candidate
    information. Peaks see their spectrum through `layers` rounds of set pooling (mean and max over the
    spectrum's peaks), cheap next to the (spectrum, fragment) pairs; pairwise mass relations beyond the 13C
    isotope features are left out. Starts as the constant logit PEAK_NOISE_INIT (zero output weights, zero
    residual branches)."""

    def __init__(self, cfg: ForwardConfig):
        super().__init__()
        d = cfg.noise_dim
        self.peak_in = nn.Linear(N_PEAK_FEATURES, d)
        self.cond_in = nn.Linear(cfg.d_model, d)
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(cfg.noise_layers))
        self.mlps = nn.ModuleList(
            nn.Sequential(nn.Linear(3 * d, cfg.ffn_mult * d), nn.GELU(), nn.Linear(cfg.ffn_mult * d, d))
            for _ in range(cfg.noise_layers))
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)
        for lin in [m[-1] for m in self.mlps] + [self.out]:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        nn.init.constant_(self.out.bias, NOISE_GATE_BOUND * math.atanh(PEAK_NOISE_INIT / NOISE_GATE_BOUND))

    def forward(self, peak_feat: torch.Tensor, peak_spec: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """(peaks,) float32 raw logits; `cond` (spectra, d_model) the acquisition condition.

        Runs in float32 under any autocast. Every candidate of a spectrum must get the same gate, but packing places
        a spectrum's peaks at different batch positions and among different neighbours. Low-precision matmul
        tiling and atomic pooling then perturb the logits (about 1e-3 in BF16), which is a small
        candidate-dependent term. The module costs O(peaks), negligible next to the (spectrum, fragment) pairs."""
        with torch.autocast(peak_feat.device.type, enabled=False):
            S = cond.shape[0]
            h = self.peak_in(peak_feat.float()) + self.cond_in(cond.float())[peak_spec]
            count = h.new_zeros(S).index_add_(0, peak_spec, h.new_ones(peak_spec.shape))
            for norm, mlp in zip(self.norms, self.mlps, strict=True):
                x = norm(h)
                mean = x.new_zeros(S, x.shape[1]).index_add_(0, peak_spec, x) / count.clamp(min=1)[:, None]
                top = x.new_full((S, x.shape[1]), -torch.inf).scatter_reduce(
                    0, peak_spec[:, None].expand_as(x), x, reduce="amax", include_self=True)
                top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))  # spectra without peaks
                h = h + mlp(torch.cat([x, mean[peak_spec], top[peak_spec]], -1))
            return self.out(self.ln(h)).squeeze(-1)


class ForwardModel(nn.Module):
    def __init__(self, cfg: ForwardConfig, *, pair_lse_backend: str = "scatter"):
        super().__init__()
        self.cfg = cfg
        self.pair_lse_backend = check_pair_lse_backend(pair_lse_backend)
        d = cfg.d_model
        self.mol = MoleculeEncoder(cfg)
        self.cond = ConditionEncoder(cfg)
        self.pool_q = nn.Linear(d, cfg.attn_pool_heads)
        self.pool_v = nn.Linear(d, d)
        self.bond_feat_emb = nn.ModuleList(nn.Embedding(v, d) for v in (5, 2, 2))
        self.cut_mlp = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))
        self.formula_lin = nn.Linear(len(ELEMENTS) * 2, d)
        self.cuts_emb = nn.Embedding(4, d)
        self.frag_mlp = nn.Sequential(nn.Linear(7 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.LayerNorm(d))
        # Per (spectrum, fragment) pairs dominate the cost, so the condition-dependent head is narrow:
        # fragment features are projected once, modulated per spectrum (FiLM) and decoded to item logits.
        dp = cfg.d_pair
        self.frag_proj = nn.Linear(d, dp)
        if cfg.frag_layers:
            # Match the existing query-pooling variant's initialization discipline:
            # added blocks do not alter shared module initialization/sampling streams.
            with torch.random.fork_rng(devices=[]):
                self.frag_set = nn.ModuleList(
                    FragmentSetBlock(dp, cfg.frag_heads, cfg.ffn_mult, cfg.qk_norm, cfg.zero_init, cfg.relu2)
                    for _ in range(cfg.frag_layers))
        else:
            self.frag_set = nn.ModuleList()
        self.film = nn.Linear(d, 2 * dp)  # bounded scale 1 + tanh(gamma); zero-init = identity modulation
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.item_hidden = nn.Sequential(nn.GELU(), nn.Linear(dp, dp), nn.LayerNorm(dp), nn.GELU())
        # Final projection in float32: bf16 logits are quantised at ~0.05 nats, comparable to the
        # likelihood gaps between close isomers.
        self.item_out = nn.Linear(dp, ITEMS)
        if cfg.noise_gate == "molecule":
            self.noise_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        else:
            with torch.random.fork_rng(devices=[]):
                self.peak_noise = PeakNoise(cfg)
        # Measurement model: per (domain, mode) calibration offset and per-domain accuracy.
        self.offset_ppm = nn.Parameter(torch.zeros(len(DOMAINS), 2))
        self.log_sigma_ppm = nn.Parameter(torch.full((len(DOMAINS),), math.log(4.0)))
        self.log_sigma_abs = nn.Parameter(torch.tensor(math.log(5e-4)))
        if cfg.fragment_query_pooling:
            if d % cfg.attn_pool_heads:
                raise ValueError("d_model must be divisible by attn_pool_heads")
            # New modules must not shift any shared parameter's initialization or
            # the subsequent sampler/dropout stream in the matched experiment.
            with torch.random.fork_rng(devices=[]):
                self.fragment_key = nn.Linear(d, cfg.attn_pool_heads * cfg.fragment_query_dim)
                self.fragment_query = nn.Sequential(nn.Linear(6 * d, d), nn.GELU(),
                                                    nn.Linear(d, cfg.attn_pool_heads * cfg.fragment_query_dim))
                nn.init.zeros_(self.fragment_query[-1].weight)
                nn.init.zeros_(self.fragment_query[-1].bias)

    def fragment_states(self, batch: dict[str, torch.Tensor],
                        tok_extra: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """States of every fragment slot (padding slots included) and of every molecule; `tok_extra` is
        `MoleculeEncoder`'s per-token `extra`."""
        atom = batch["tok_kind"] == 2
        atom_h, glob = self.mol(batch["tok_feat"], batch["tok_kind"], batch["pair_code"], batch["mol_tok"],
                                extra=tok_extra)
        # Zero the global and padding tokens' states, so pooling sees atoms only.
        atom_h = atom_h * atom[:, None].to(atom_h.dtype)
        T, d = atom_h.shape
        rows, L = batch["pair_code"].shape[:2]
        C = batch["chunk_row"].shape[0]
        lo, hi = batch["frag_lo"], batch["frag_hi"]
        SL = lo.shape[0]
        fm = batch["frag_mol"]
        chunk_row = batch["chunk_row"]
        # The per-slot MLPs below run at the autocast precision; their inputs are cast before concatenation.
        dev = atom_h.device.type
        act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else atom_h.dtype
        # Pooling in float32: complements of large fragments cancel badly in bf16.
        with torch.autocast(dev, enabled=False):
            h32 = atom_h.float()
            # Multi-head attention pooling over the fragment's atoms. Scores are bounded (|s| <= 10), so the
            # weights exp(s) neither overflow nor underflow in float32 and need no per-molecule max.
            base = 10 * torch.tanh(self.pool_q(h32) / 10)
            P = base.shape[-1]
            value = self.pool_v(h32).view(T, P, d // P)
            if self.cfg.fragment_query_pooling:
                # Fragment membership over the chunk's token row: bit j - frag_base of the fragment's atom mask.
                j = torch.arange(L, device=lo.device) - batch["frag_base"].view(C, -1, 1)
                word = torch.where(j < 64, lo.view(C, -1, 1), hi.view(C, -1, 1))
                member = (((word >> (j & 63)) & 1) == 1) & (j >= 0) & (j < 128)
                dense = member.float()
                cols = rows_to_chunks(h32.view(rows, -1), chunk_row).view(C, L, d)
                sum_in = torch.bmm(dense, cols).view(SL, d)
                n_in = dense.sum(-1).view(SL, 1)
                mol_sum = h32.new_zeros(glob.shape[0], d).index_add_(0, batch["tok_mol"], h32)
                n_out = batch["mol_atoms"][fm, None] - n_in
                mean_in = sum_in / n_in.clamp(min=1)
                mean_out = (mol_sum[fm] - sum_in) / n_out.clamp(min=1)
            else:
                # Means inside and outside the fragment and attention over its atoms, straight from the token rows
                # and the fragments' bit masks (`fragment_pool`: no membership matrix, no per-chunk row copies;
                # fp32 sums, deterministic backward), written side by side as frag_mlp's first layer reads them.
                w = torch.exp(base) * atom[:, None]  # (T,P), 0 off atoms
                wv = (w[..., None] * value).view(T, d)
                pooled = fragment_pool(
                    h32.view(rows, L, d), w.view(rows, L, P), wv.view(rows, L, d), lo, hi, batch["frag_base"],
                    chunk_row, fm, batch["tok_mol"], batch["mol_atoms"], output_dtype=act)
        # Cleaved bonds. A slot's cut feature is cut_mlp summed over its cut bonds, each read as (endpoint inside the
        # fragment, endpoint outside, bond type): a function of the bond and of which endpoint is inside, nothing
        # else. So it is computed once per directed bond (2 a bond; a directed bond is cut in ~36 slots), with
        # cut_mlp's first layer per token and per bond-feature code. The second layer, and frag_mlp's first layer's
        # cut block below, are linear: applied per directed bond too and summed per slot (`gather`, a slot reading
        # its <= 3 directed bonds, a dummy zero row where a cut is absent). The same function of the same
        # parameters.
        first, second = self.cut_mlp[0], self.cut_mlp[2]
        w_in, w_out, w_bond = first.weight.split(d, 1)
        bond_tok = batch["bond_tok"]
        B = bond_tok.shape[0]
        a_in, a_out = bond_tok.flatten(), bond_tok.flip(1).flatten()  # directed bond 2b: u inside; 2b + 1: v inside
        bond_table = torch.cat([e.weight for e in self.bond_feat_emb]) @ w_bond.T  # (9, d)
        bond = multi_hot(batch["bond_feat"], [e.num_embeddings for e in self.bond_feat_emb]).to(act) @ bond_table.to(act)
        ends = F.linear(gather(atom_h.to(act), a_in), w_in.to(act)) + F.linear(gather(atom_h.to(act), a_out), w_out.to(act))
        g = self.cut_mlp[1](ends + bond.repeat_interleave(2, 0) + first.bias.to(act))  # (2B, d)
        with torch.autocast(dev, enabled=False):
            cut_db = F.linear(g.float(), second.weight, second.bias)  # (2B, d): one cut's contribution
        cb = batch["frag_cut_bonds"]
        valid = cb >= 0
        cbs = cb.clamp(min=0)
        bu = batch["bond_u"][cbs]
        u_in = ((torch.where(bu < 64, lo[:, None], hi[:, None]) >> (bu & 63)) & 1) == 1
        directed = torch.where(valid, 2 * cbs + (~u_in).long(), 2 * B)  # (SL, 3); 2B: the dummy zero row
        # The formula block per formula row, not per slot (a formula is shared by the slots of its fragments).
        fv = batch["formula_vec"].float()
        form_rows = self.formula_lin(torch.cat([torch.log1p(fv), (fv > 0).float()], -1))  # (formulas, d)
        if self.cfg.fragment_query_pooling:
            # The same six chemistry blocks used downstream supply the query.
            # Acquisition conditioning remains exclusively in downstream FiLM.
            # Apply the first affine layer blockwise: concatenating six blocks
            # would retain another ~1.95 GB BF16 tensor at the production shape.
            # Cut-count/global projections also need only 4/molecule rows.
            first_query = self.fragment_query[0]
            wi, wo, wc, wf, wn, wg = first_query.weight.split(d, 1)
            query_hidden = F.linear(mean_in.to(act), wi.to(act), first_query.bias.to(act))
            query_hidden = query_hidden + F.linear(mean_out.to(act), wo.to(act))
            cut = gather(torch.cat([cut_db, cut_db.new_zeros(1, d)]), directed)
            query_hidden = query_hidden + F.linear(cut.to(act), wc.to(act))
            query_hidden = query_hidden + F.linear(form_rows.to(act), wf.to(act))[batch["frag_formula"]]
            query_cuts = self.cuts_emb.weight.to(act) @ wn.to(act).T
            query_hidden = query_hidden + gather(query_cuts, batch["frag_cuts"])
            # Gather in FP32 so repeated fragment rows accumulate gradients into
            # molecule rows in FP32, rather than rounded BF16 atomic additions.
            query_hidden = query_hidden + F.linear(glob.to(act), wg.to(act)).float()[fm].to(act)
            query = self.fragment_query[1:](query_hidden)
            key = self.fragment_key(atom_h.to(act))
            # Pack keys and values once per chunk, never per fragment (`rows_to_chunks`:
            # a gather whose backward avoids high-contention atomics).
            with torch.autocast(dev, enabled=False):
                packed = rows_to_chunks(torch.cat([key.float(), value.reshape(T, d), base], -1).view(rows, -1), chunk_row).view(C, L, -1)
            ck, cv, cb = packed.split([P * self.cfg.fragment_query_dim, d, P], -1)
            attn_in = fragment_attention(query.view(C, -1, P, self.cfg.fragment_query_dim),
                                         ck.to(act).view(C, L, P, self.cfg.fragment_query_dim),
                                         cv.to(act).view(C, L, P, d // P), cb,
                                         member & atom.view(rows, L)[batch["chunk_row"]][:, None]).view(SL, d)
            pooled = torch.cat([v.to(act) for v in (mean_in, attn_in, mean_out)], -1)
        # frag_mlp's first layer, blockwise by what each block varies with: the three pooled blocks per slot in one
        # GEMM; the cut block per directed bond, summed per slot; the formula block per formula row; the molecule
        # block per molecule; the cut-count block per count (4 rows). Each is gathered to the slots with `gather`
        # (its backward sums a molecule's ~650 slots, or a directed bond's ~36, without atomics). The same function
        # as one GEMM over the seven concatenated blocks; the small tables and the sum are float32.
        first, second, norm = self.frag_mlp[0], self.frag_mlp[2], self.frag_mlp[3]
        w_mean_in, w_attn_in, w_mean_out, w_cut, w_form, w_cuts, w_glob = first.weight.split(d, 1)
        per_form = F.linear(form_rows.to(act), w_form.to(act))  # (formulas, 2d)
        with torch.autocast(dev, enabled=False):
            per_cut = torch.cat([F.linear(cut_db, w_cut), cut_db.new_zeros(1, 2 * d)])  # (2B + 1, 2d); 2B: dummy
            per_mol = F.linear(glob.float(), w_glob.float())  # (mols, 2d)
            cuts_table = self.cuts_emb.weight @ w_cuts.T  # (4, 2d)
        if pooled.is_cuda and act in (torch.bfloat16, torch.float32):
            # `fragment_mlp`: the pooled GEMM with the four table reads and GELU in its epilogue, the second affine
            # and LayerNorm, and a backward that fuses the second affine's input adjoint with GELU's derivative. The
            # same function at the same rounding boundaries (bf16 before GELU), without the (slots, 2d) fp32 sum.
            frag = fragment_mlp(pooled, first.weight, first.bias, per_cut, per_form, per_mol, cuts_table,
                                second.weight, second.bias, norm.weight, norm.bias, directed,
                                batch["frag_formula"], fm, batch["frag_cuts"], eps=norm.eps)
            return frag, glob
        # The same function on the CPU and in fp16 (a T4 has no bf16), which the fused kernel does not cover.
        h = F.linear(pooled, torch.cat([w_mean_in, w_attn_in, w_mean_out], 1).to(act), first.bias.to(act))
        with torch.autocast(dev, enabled=False):
            # A lookup, not a one-hot GEMM: inductor folds the running sum into such a GEMM as addmm's (slots, 2d)
            # bias, which cuBLAS copies into the output before a K=4 SIMT GEMM (~2.5 ms a 450k-slot batch).
            h = (h.float() + gather(per_cut, directed) + gather(per_form, batch["frag_formula"]).float()
                 + gather(per_mol, fm) + gather(cuts_table, batch["frag_cuts"]))
        frag = self.frag_mlp[1:](h.to(act))
        return frag, glob

    def _validate_forward(self, batch, *, amp_dtype=None):
        """Host admission on every direct/compiled invocation and public replay.

        A replay validates its declared capture AMP policy outside autocast; a
        direct invocation must actually be inside native BF16 autocast. The CPU
        descriptor validation contract is enforced on each scoring host buffer.
        """
        backend = check_pair_lse_backend(self.pair_lse_backend)
        if backend != "scatter":
            require_segment_inference(self.training, batch["pair_row"].device)
            if not all(k in batch for k in ("pair_segment_order", "pair_segment_lengths")):
                raise ValueError("missing CPU-validated segment batch metadata")
            if amp_dtype is None:
                if not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16:
                    raise RuntimeError("experimental segments require actual BF16 autocast")
            elif amp_dtype != torch.bfloat16:
                raise RuntimeError("experimental segments require declared BF16 graph AMP")
        return backend

    def _static_forward(self):
        """Internal compilation protocol; public compile_static retains host checks."""
        return self._forward_tensor, self._validate_forward

    def fragment_context(self, x: torch.Tensor, batch: dict[str, torch.Tensor], glob: torch.Tensor) -> torch.Tensor:
        """Projected fragment states with molecule-local set attention, before FiLM.

        The context/block body matches the archived v3 source. Main's fragment-query
        pooling, formula projection, likelihood law and operational reduction stay intact.
        """
        x = x.float()
        fm, lo, hi = (batch['frag_mol'], batch['frag_lo'], batch['frag_hi'])
        n_in = atom_counts(lo, hi)
        chunk_len = lo.shape[0] // batch['chunk_row'].shape[0]
        ctx = FragmentContext(runs(fm, n_in, chunk_len, glob.shape[0]), lo, hi, n_in, batch['mol_atoms'][fm], batch['frag_formula'])
        for block in self.frag_set:
            x = block(x, ctx)
        return x

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Public direct entrypoint, including host admission before tensor execution."""
        self._validate_forward(batch)
        return self._forward_tensor(batch)

    def _forward_tensor(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Internal tensor body: caller must use forward/compile_static/GraphedForward.

        Host policy/hardware checks do not belong in this compiled/captured body.
        This private method is not an independent public inference API.
        """
        batch = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
        frag, glob = self.fragment_states(batch)
        # The condition and its FiLM in float32 whatever the caller's autocast: one row per spectrum, but every pair
        # of the spectrum is shifted by beta, and the item head's LayerNorm does not remove that shift per item.
        # Against fp32, bf16 rounding here moved spec_ll by up to .46 nats; with these two in float32, .12 (fp16
        # autocast: .055 -> .010), for +0.3 % step time (docs/history/fragment-kinetics-trainer-2026-11-12.md).
        with torch.autocast(frag.device.type, enabled=False):
            cond = self.cond(batch["adduct_id"], batch["lib_id"], batch["domain_id"], batch["mode"], batch["ce"],
                             batch["precursor_mz"])
            gamma, beta = self.film(cond).chunk(2, -1)
        row_spec = batch["row_spec"]
        pair_spec = row_spec[batch["pair_row"]]
        # With zero blocks this is the unchanged main projection/order; do not
        # replace the baseline by the archived factorization/likelihood recipe.
        projected = self.frag_proj(frag)
        if self.cfg.frag_layers:
            projected = self.fragment_context(projected, batch, glob)
        h = projected[batch["pair_frag"]] * (1 + torch.tanh(gamma[pair_spec])) + beta[pair_spec]
        hidden = self.item_hidden(h)
        with torch.autocast(h.device.type, enabled=False):
            raw_logits = self.item_out(hidden.float())  # (P, ITEMS), float32 logits
            logits = LOGIT_CAP * torch.tanh(raw_logits / LOGIT_CAP)
        R = row_spec.shape[0]
        if self.pair_lse_backend == "scatter":
            row_logits = scatter_lse(logits, batch["pair_row"], R)  # (R, ITEMS)
        else:
            row_logits = dense_segment_lse(logits, batch["pair_row"], batch["pair_segment_order"],
                                           batch["pair_segment_lengths"])
        t = self.noise_logits(batch, glob, cond)
        return mixture_likelihood(batch, row_logits, t, self.offset_ppm, self.log_sigma_ppm, self.log_sigma_abs,
                                  per_peak=self.per_peak_noise) | {"logit_absmax": raw_logits.detach().abs().amax()}

    @property
    def per_peak_noise(self) -> bool:
        return self.cfg.noise_gate == "peak"

    def noise_logits(self, batch: dict[str, torch.Tensor], glob: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Bounded noise-gate logits, `mixture_likelihood`'s `t`: per spectrum from each spectrum's molecule
        (`glob`) and `cond` ("molecule"), or per peak from the spectrum alone ("peak", `PeakNoise`).

        "peak" ignores `glob` and `cond`. It re-encodes the acquisition condition from the batch's acquisition
        fields, in float32 like `PeakNoise`. A condition that carries candidate information, such as a reference
        retrieved for the candidate (`casmi.forward.rag`), would reopen the per-candidate noise loophole.
        Low-precision batch-shape-dependent rounding would also let packing reach the gate."""
        if self.per_peak_noise:
            with torch.autocast(batch["peak_feat"].device.type, enabled=False):
                acquisition = self.cond(batch["adduct_id"], batch["lib_id"], batch["domain_id"], batch["mode"],
                                        batch["ce"], batch["precursor_mz"])
            raw = self.peak_noise(batch["peak_feat"], batch["peak_spec"], acquisition)
        else:
            raw = self.noise_head(torch.cat([glob[batch["spec_mol"]], cond], -1)).float().squeeze(-1)
        return NOISE_GATE_BOUND * torch.tanh(raw / NOISE_GATE_BOUND)
