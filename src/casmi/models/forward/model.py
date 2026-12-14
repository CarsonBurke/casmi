from __future__ import annotations

import math
from dataclasses import MISSING, dataclass, fields

import torch
import torch.nn.functional as F
from torch import nn

from casmi.core.chem import ELEMENTS
from casmi.core.data.domains import DOMAINS
from casmi.core.spectra import LIBS, MAX_CE_VALUES
from casmi.models.forward.cascade import (
    ION_MODES,
    CascadeContext,
    FragmentCascadeBlock,
    IonModeCascadeHead,
    _build_byte_table,
    adduct_ion_modes,
)
from casmi.models.forward.data import (
    ITEMS,
    MAX_SPD,
    N_PEAK_FEATURES,
)
from casmi.models.forward.fragset import FragmentContext, FragmentSetBlock, atom_counts, runs
from casmi.models.forward.likelihood import mixture_likelihood, scatter_lse  # noqa: F401  (re-exported)
from casmi.models.forward.pooling import fragment_attention
from casmi.models.forward.reductions import (
    check_pair_lse_backend,
    dense_segment_lse,
    require_segment_inference,
)
from casmi.models.kernels.attn_bias import fused_attention_bias
from casmi.models.kernels.frag_mlp import fragment_mlp
from casmi.models.kernels.frag_pool import fragment_pool
from casmi.models.kernels.gather import gather, segment_pool
from casmi.nn.transformer import AttnRes, TransformerBlock

ATOM_VOCAB = (len(ELEMENTS), 7, 5, 5, 2, 4, 10, 5, 7)


@dataclass
class ForwardConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    ffn_mult: int = 4
    dropout: float = 0.0
    attn_dropout: float | None = None
    n_adducts: int = 64
    attn_pool_heads: int = 4
    fragment_query_pooling: bool = False
    fragment_query_dim: int = 32
    d_pair: int = 128
    qk_norm: bool = True
    zero_init: bool = True
    relu2: bool = True
    attn_res: bool = False
    attn_gate: bool = False
    resid_lambdas: bool = False
    v_res: bool = False
    film_centre: bool = False
    film_centre_decay: float = 0.99
    lib_dropout: float = 0.0
    disc: bool = False
    disc_hidden: int = 64
    frag_layers: int = 0
    frag_heads: int = 4
    frag_cascade: bool = False
    frag_cascade_scale: bool = False
    frag_cascade_asym: bool = False
    frag_cascade_dag: bool | str = False
    frag_cascade_modes: int = 0
    noise_gate: str = "molecule"
    noise_dim: int = 128
    noise_layers: int = 2
    noise_ffn: int = 4
    library: bool = True
    rearrangement_terms: int = 0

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
        if not isinstance(self.frag_cascade, bool):
            raise ValueError("frag_cascade must be a bool")
        if self.frag_cascade and not self.frag_layers:
            raise ValueError("frag_cascade requires frag_layers > 0")
        if not isinstance(self.frag_cascade_scale, bool):
            raise ValueError("frag_cascade_scale must be a bool")
        if self.frag_cascade_scale and not self.frag_cascade:
            raise ValueError("frag_cascade_scale requires frag_cascade=True")
        if not isinstance(self.frag_cascade_asym, bool):
            raise ValueError("frag_cascade_asym must be a bool")
        if self.frag_cascade_asym and not self.frag_cascade_scale:
            raise ValueError("frag_cascade_asym requires frag_cascade_scale=True")
        if not (isinstance(self.frag_cascade_dag, bool) or self.frag_cascade_dag == "hybrid"):
            raise ValueError("frag_cascade_dag must be False, True, or 'hybrid'")
        if self.frag_cascade_dag and not self.frag_cascade:
            raise ValueError("frag_cascade_dag requires frag_cascade=True")
        if self.frag_cascade_dag and self.frag_cascade_scale:
            raise ValueError("frag_cascade_dag and frag_cascade_scale are mutually exclusive")
        if (
            not isinstance(self.frag_cascade_modes, int)
            or isinstance(self.frag_cascade_modes, bool)
            or self.frag_cascade_modes not in (0, ION_MODES)
        ):
            raise ValueError(f"frag_cascade_modes must be 0 or {ION_MODES}")
        if self.frag_cascade_modes and not self.frag_cascade:
            raise ValueError("frag_cascade_modes requires frag_cascade=True")
        if self.noise_gate not in NOISE_GATES:
            raise ValueError(f"noise_gate must be one of {sorted(NOISE_GATES)}")
        if not isinstance(self.rearrangement_terms, int) or self.rearrangement_terms < 0:
            raise ValueError("rearrangement_terms must be a nonnegative integer")


def recorded_model(rec: dict, cls: type = ForwardConfig) -> dict:
    return {f.name: f.default for f in fields(cls) if f.default is not MISSING} | rec

INDEX_FIELDS = frozenset({
    "tok_feat", "tok_kind", "tok_mol", "pair_code", "mol_tok", "mol_atoms", "chunk_row", "frag_base", "frag_mol",
    "frag_cuts", "frag_cut_bonds", "frag_formula", "bond_tok", "bond_u", "bond_feat", "spec_mol", "adduct_id",
    "lib_id", "domain_id", "mode", "row_spec", "pair_frag", "pair_row", "peak_spec", "e_peak", "e_item",
})
NOISE_GATE_BOUND = 6.0
NOISE_GATES = {"molecule": "noise_head", "peak": "peak_noise"}
PEAK_NOISE_INIT = -1.2
LOGIT_CAP = 30.0
CAP_STATS = ("n", "near", "over", "near_abs", "over_abs", "max", "min")
CAP_EXTREMES = {"max": torch.maximum, "min": torch.minimum}
CAP_NEAR = 0.8
_CAP_SUMS = len(CAP_STATS) - len(CAP_EXTREMES)


def cap_stats(raw: torch.Tensor, cap: float, valid: torch.Tensor | None = None) -> torch.Tensor:
    x = raw.detach().float()
    if not x.numel():
        return cap_empty(x.device)
    a = x.abs()
    on = torch.ones_like(a, dtype=torch.bool) if valid is None else valid.expand_as(a)
    near, over = on & (a > CAP_NEAR * cap), on & (a > cap)
    counts = torch.stack([on.sum(), near.sum(), over.sum()]).double()
    sums = torch.stack([torch.where(near, a, 0.0).sum(), torch.where(over, a, 0.0).sum()]).double()
    ends = torch.stack([torch.where(on, x, -torch.inf).amax(), torch.where(on, x, torch.inf).amin()]).double()
    return torch.cat([counts, sums, ends])


def cap_empty(device: torch.device | str) -> torch.Tensor:
    e = torch.zeros(len(CAP_STATS), dtype=torch.float64, device=device)
    e[_CAP_SUMS], e[_CAP_SUMS + 1] = -math.inf, math.inf
    return e


def merge_cap(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ends = [f(a[..., i], b[..., i]) for i, f in enumerate(CAP_EXTREMES.values(), _CAP_SUMS)]
    return torch.cat([a[..., :_CAP_SUMS] + b[..., :_CAP_SUMS], torch.stack(ends, -1)], -1)


class _RowsToChunks(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, chunk_row: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(chunk_row)
        ctx.rows = x.shape[0]
        return x.index_select(0, chunk_row)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (chunk_row,) = ctx.saved_tensors
        onehot = (chunk_row[:, None] == torch.arange(ctx.rows, device=grad.device)).to(grad.dtype)
        return onehot.T @ grad, None


def rows_to_chunks(x: torch.Tensor, chunk_row: torch.Tensor) -> torch.Tensor:
    return _RowsToChunks.apply(x, chunk_row)


def multi_hot(idx: torch.Tensor, sizes) -> torch.Tensor:
    return torch.cat([idx[..., i, None] == torch.arange(n, device=idx.device) for i, n in enumerate(sizes)], -1)


def embed_sum(idx: torch.Tensor, tables, hide: torch.Tensor | None = None,
              unknown: torch.Tensor | None = None) -> torch.Tensor:
    sizes = [t.num_embeddings for t in tables]
    weight = torch.cat([t.weight for t in tables])
    with torch.autocast(idx.device.type, enabled=False):
        onehot = multi_hot(idx, sizes)
        if hide is None:
            return onehot.to(weight.dtype) @ weight
        feature = torch.tensor([i for i, n in enumerate(sizes) for _ in range(n)], device=idx.device)
        onehot = torch.cat([onehot & ~hide[..., feature], hide], -1)
        return onehot.to(weight.dtype) @ torch.cat([weight, unknown.to(weight.dtype)])


class MoleculeEncoder(nn.Module):
    def __init__(self, cfg: ForwardConfig, global_input: bool = False):
        super().__init__()
        d, h = cfg.d_model, cfg.n_heads
        self.atom_emb = nn.ModuleList(nn.Embedding(v, d) for v in ATOM_VOCAB)
        self.spd_bias = nn.Embedding(MAX_SPD + 2, h)
        self.bond_bias = nn.Embedding(5, h)
        self.virtual_bias = nn.Parameter(torch.zeros(2, h))
        self.global_tok = None if global_input else nn.Parameter(torch.zeros(1, 1, d))
        self.v_res = bool(cfg.v_res)
        self.layers = nn.ModuleList(
            TransformerBlock(
                d,
                h,
                cfg.ffn_mult,
                cfg.dropout,
                cfg.qk_norm,
                cfg.zero_init,
                cfg.relu2,
                attn_dropout=cfg.attn_dropout,
                attn_gate=cfg.attn_gate,
                resid_lambdas=cfg.resid_lambdas,
                v_res=(cfg.v_res and i > 0),
            )
            for i in range(cfg.n_layers)
        )
        self.attn_res = AttnRes(d, cfg.n_layers) if cfg.attn_res else None
        self.ln = nn.LayerNorm(d)
        self.heads = h

    def attention_bias(self, pair_code: torch.Tensor, dtype: torch.dtype,
                       bond_extra_weight: torch.Tensor | None = None,
                       bond_extra_code: torch.Tensor | None = None) -> torch.Tensor:
        zero = self.virtual_bias.new_zeros(1, self.heads)
        parts = [self.spd_bias.weight, self.virtual_bias, zero, self.bond_bias.weight, zero]
        if bond_extra_weight is not None and bond_extra_code is not None:
            parts.extend([zero, bond_extra_weight[1:]])
            extra = bond_extra_code
        else:
            extra = None
        table = torch.cat(parts).to(dtype)
        return fused_attention_bias(pair_code, table, extra)

    def forward(self, tok_feat: torch.Tensor, tok_kind: torch.Tensor, pair_code: torch.Tensor, mol_tok: torch.Tensor,
                glob: torch.Tensor | None = None, tok_mol: torch.Tensor | None = None,
                hide: torch.Tensor | None = None, unknown: torch.Tensor | None = None,
                extra: torch.Tensor | None = None, pair_bias: torch.Tensor | None = None,
                bond_extra_weight: torch.Tensor | None = None, bond_extra_code: torch.Tensor | None = None):
        rows, L, _ = pair_code.shape
        x = embed_sum(tok_feat, self.atom_emb, hide, unknown)
        if extra is not None:
            x = x + extra.to(x.dtype)
        g = self.global_tok.view(1, -1) if glob is None else glob[tok_mol]
        x = torch.where((tok_kind == 1)[:, None], g.to(x.dtype), x).view(rows, L, -1)
        dev_type = pair_code.device.type
        bias_dtype = torch.get_autocast_dtype(dev_type) if torch.is_autocast_enabled(dev_type) else x.dtype
        bias = self.attention_bias(pair_code, bias_dtype, bond_extra_weight=bond_extra_weight,
                                   bond_extra_code=bond_extra_code)
        if pair_bias is not None:
            bias = bias + pair_bias.to(bias.dtype)
        if self.attn_res is None:
            v0 = None
            for i, layer in enumerate(self.layers):
                if self.v_res and i == 0:
                    x, v0 = layer(x, bias, return_v=True)
                elif self.v_res:
                    x = layer(x, bias, v0=v0)
                else:
                    x = layer(x, bias)
        else:
            valid = (tok_kind > 0).view(rows, L) if self.attn_res.trace is not None else None
            x = self.attn_res(self.layers, x, bias, valid)
        x = self.ln(x).view(rows * L, -1)
        return x, x[mol_tok]


class ConditionEncoder(nn.Module):
    def __init__(self, cfg: ForwardConfig, domain: bool = True):
        super().__init__()
        d = cfg.d_model
        self.adduct = nn.Embedding(cfg.n_adducts + 1, d)
        self.lib = nn.Embedding(len(LIBS), d) if cfg.library else None
        self.domain = nn.Embedding(len(DOMAINS), d) if domain else None
        self.mode = nn.Embedding(2, d)
        self.ce = nn.Sequential(nn.Linear(6 + 16, d), nn.GELU(), nn.Linear(d, d))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))

    def forward(self, adduct_id, lib_id, domain_id, mode, ce, precursor_mz, extra=None):
        known = torch.isfinite(ce) & (ce > 0.0)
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
        unk_ad = self.adduct.num_embeddings - 1
        adduct = torch.where((adduct_id >= 0) & (adduct_id < self.adduct.num_embeddings), adduct_id, torch.full_like(adduct_id, unk_ad))
        h = self.adduct(adduct)
        if self.lib is not None:
            lib_c = lib_id.clamp(0, self.lib.num_embeddings - 1)
            h = h + self.lib(lib_c)
        if self.domain is not None:
            dom_c = domain_id.clamp(0, self.domain.num_embeddings - 1)
            h = h + self.domain(dom_c)
        mode_c = mode.clamp(0, self.mode.num_embeddings - 1)
        h = h + self.mode(mode_c) + self.ce(feats)
        return self.out(h if extra is None else h + extra)


class PeakNoise(nn.Module):
    def __init__(self, cfg: ForwardConfig):
        super().__init__()
        d = cfg.noise_dim
        self.peak_in = nn.Linear(N_PEAK_FEATURES, d)
        self.cond_in = nn.Linear(cfg.d_model, d)
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(cfg.noise_layers))
        self.mlps = nn.ModuleList(
            nn.Sequential(nn.Linear(3 * d, cfg.noise_ffn * d), nn.GELU(), nn.Linear(cfg.noise_ffn * d, d))
            for _ in range(cfg.noise_layers))
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)
        for lin in [m[-1] for m in self.mlps] + [self.out]:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        nn.init.constant_(self.out.bias, NOISE_GATE_BOUND * math.atanh(PEAK_NOISE_INIT / NOISE_GATE_BOUND))

    def forward(
        self,
        peak_feat: torch.Tensor,
        peak_spec: torch.Tensor,
        cond: torch.Tensor,
        *,
        peak_valid: torch.Tensor | None = None,
        presorted: bool = False,
    ) -> torch.Tensor:
        with torch.autocast(peak_feat.device.type, enabled=False):
            S = cond.shape[0]
            h = self.peak_in(peak_feat.float()) + gather(self.cond_in(cond.float()), peak_spec, presorted=presorted)
            if peak_valid is None:
                count = segment_pool(h.new_ones(peak_spec.shape[0], 1), peak_spec, S, presorted=presorted)[:, 0]
            else:
                pv = peak_valid.bool()
                count = segment_pool(pv.to(h.dtype)[:, None], peak_spec, S, presorted=presorted)[:, 0]
            for norm, mlp in zip(self.norms, self.mlps, strict=True):
                x = norm(h)
                if peak_valid is None:
                    mean = segment_pool(x, peak_spec, S, presorted=presorted) / count.clamp(min=1)[:, None]
                    x_top = x
                else:
                    pv = peak_valid.bool()[:, None]
                    mean = segment_pool(torch.where(pv, x, torch.zeros_like(x)), peak_spec, S, presorted=presorted) / count.clamp(min=1)[:, None]
                    x_top = torch.where(pv, x, torch.full_like(x, -torch.inf))
                top = x.new_full((S, x.shape[1]), -torch.inf).scatter_reduce(
                    0, peak_spec[:, None].expand_as(x_top), x_top, reduce="amax", include_self=True)
                top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
                h = h + mlp(torch.cat([x, gather(mean, peak_spec, presorted=presorted), gather(top, peak_spec, presorted=presorted)], -1))
            return self.out(self.ln(h)).squeeze(-1)


_FP16_FRAGMENT_HIDDEN_TILE_BYTES = 64 << 20


def _bounded_fragment_sum(h, per_cut, directed, per_form, formula, per_mol, molecule, cuts_table, cuts,
                          *, max_cut_bytes: int = 256 << 20) -> torch.Tensor:
    result = h.float()
    cut_bytes = per_cut.element_size() * per_cut.shape[1] * directed.shape[1]
    chunk = max(1, max_cut_bytes // cut_bytes)
    for start in range(0, len(directed), chunk):
        rows = slice(start, start + chunk)
        result[rows].add_(gather(per_cut, directed[rows]))
        result[rows].add_(gather(per_form, formula[rows]).float())
        result[rows].add_(gather(per_mol, molecule[rows]))
        result[rows].add_(gather(cuts_table, cuts[rows]))
    return result


class FragmentEncoding:
    def _build_pooling(self, cfg: ForwardConfig) -> None:
        d = cfg.d_model
        self.pool_q = nn.Linear(d, cfg.attn_pool_heads)
        self.pool_v = nn.Linear(d, d)
        self.bond_feat_emb = nn.ModuleList(nn.Embedding(v, d) for v in (5, 2, 2))
        self.cut_mlp = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))
        self.formula_lin = nn.Linear(len(ELEMENTS) * 2, d)
        self.cuts_emb = nn.Embedding(4, d)
        self.frag_mlp = nn.Sequential(nn.Linear(7 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.LayerNorm(d))

    def _build_query_pooling(self, cfg: ForwardConfig) -> None:
        if not cfg.fragment_query_pooling:
            return
        d = cfg.d_model
        if d % cfg.attn_pool_heads:
            raise ValueError("d_model must be divisible by attn_pool_heads")
        with torch.random.fork_rng(devices=[]):
            self.fragment_key = nn.Linear(d, cfg.attn_pool_heads * cfg.fragment_query_dim)
            self.fragment_query = nn.Sequential(nn.Linear(6 * d, d), nn.GELU(),
                                                nn.Linear(d, cfg.attn_pool_heads * cfg.fragment_query_dim))
            nn.init.zeros_(self.fragment_query[-1].weight)
            nn.init.zeros_(self.fragment_query[-1].bias)

    def fragment_states(self, batch: dict[str, torch.Tensor],
                        tok_extra: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        atom = batch["tok_kind"] == 2
        atom_h, glob = self.mol(batch["tok_feat"], batch["tok_kind"], batch["pair_code"], batch["mol_tok"],
                                extra=tok_extra)
        atom_h = atom_h * atom[:, None].to(atom_h.dtype)
        T, d = atom_h.shape
        rows, L = batch["pair_code"].shape[:2]
        C = batch["chunk_row"].shape[0]
        lo, hi = batch["frag_lo"], batch["frag_hi"]
        SL = lo.shape[0]
        fm = batch["frag_mol"]
        chunk_row = batch["chunk_row"]
        dev = atom_h.device.type
        act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else atom_h.dtype
        with torch.autocast(dev, enabled=False):
            h32 = atom_h.float()
            base = 10 * torch.tanh(self.pool_q(h32) / 10)
            P = base.shape[-1]
            value = self.pool_v(h32).view(T, P, d // P)
            if self.cfg.fragment_query_pooling:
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
                w = torch.exp(base) * atom[:, None]
                wv = (w[..., None] * value).view(T, d)
                pooled = fragment_pool(
                    h32.view(rows, L, d), w.view(rows, L, P), wv.view(rows, L, d), lo, hi, batch["frag_base"],
                    chunk_row, fm, batch["tok_mol"], batch["mol_atoms"], output_dtype=act)
        first, second = self.cut_mlp[0], self.cut_mlp[2]
        w_in, w_out, w_bond = first.weight.split(d, 1)
        bond_tok = batch["bond_tok"]
        B = bond_tok.shape[0]
        a_in, a_out = bond_tok.flatten(), bond_tok.flip(1).flatten()
        bond_table = torch.cat([e.weight for e in self.bond_feat_emb]) @ w_bond.T
        bond = multi_hot(batch["bond_feat"], [e.num_embeddings for e in self.bond_feat_emb]).to(act) @ bond_table.to(act)
        ends = F.linear(gather(atom_h.to(act), a_in), w_in.to(act)) + F.linear(gather(atom_h.to(act), a_out), w_out.to(act))
        g = self.cut_mlp[1](ends + bond.repeat_interleave(2, 0) + first.bias.to(act))
        with torch.autocast(dev, enabled=False):
            cut_db = F.linear(g.float(), second.weight, second.bias)
        cb = batch["frag_cut_bonds"]
        if B == 0:
            directed = torch.zeros_like(cb)
        else:
            valid = cb >= 0
            cbs = cb.clamp(min=0)
            bu = batch["bond_u"][cbs]
            u_in = ((torch.where(bu < 64, lo[:, None], hi[:, None]) >> (bu & 63)) & 1) == 1
            directed = torch.where(valid, 2 * cbs + (~u_in).long(), 2 * B)
        fv = batch["formula_vec"].float()
        form_rows = self.formula_lin(torch.cat([torch.log1p(fv), (fv > 0).float()], -1))
        if self.cfg.fragment_query_pooling:
            first_query = self.fragment_query[0]
            wi, wo, wc, wf, wn, wg = first_query.weight.split(d, 1)
            query_hidden = F.linear(mean_in.to(act), wi.to(act), first_query.bias.to(act))
            query_hidden = query_hidden + F.linear(mean_out.to(act), wo.to(act))
            cut = gather(torch.cat([cut_db, cut_db.new_zeros(1, d)]), directed)
            query_hidden = query_hidden + F.linear(cut.to(act), wc.to(act))
            query_hidden = query_hidden + F.linear(form_rows.to(act), wf.to(act))[batch["frag_formula"]]
            query_cuts = self.cuts_emb.weight.to(act) @ wn.to(act).T
            query_hidden = query_hidden + gather(query_cuts, batch["frag_cuts"])
            query_hidden = query_hidden + F.linear(glob.to(act), wg.to(act)).float()[fm].to(act)
            query = self.fragment_query[1:](query_hidden)
            key = self.fragment_key(atom_h.to(act))
            with torch.autocast(dev, enabled=False):
                packed = rows_to_chunks(torch.cat([key.float(), value.reshape(T, d), base], -1).view(rows, -1), chunk_row).view(C, L, -1)
            ck, cv, cb = packed.split([P * self.cfg.fragment_query_dim, d, P], -1)
            attn_in = fragment_attention(query.view(C, -1, P, self.cfg.fragment_query_dim),
                                         ck.to(act).view(C, L, P, self.cfg.fragment_query_dim),
                                         cv.to(act).view(C, L, P, d // P), cb,
                                         member & atom.view(rows, L)[batch["chunk_row"]][:, None]).view(SL, d)
            pooled = torch.cat([v.to(act) for v in (mean_in, attn_in, mean_out)], -1)
        first, second, norm = self.frag_mlp[0], self.frag_mlp[2], self.frag_mlp[3]
        w_mean_in, w_attn_in, w_mean_out, w_cut, w_form, w_cuts, w_glob = first.weight.split(d, 1)
        per_form = F.linear(form_rows.to(act), w_form.to(act))
        with torch.autocast(dev, enabled=False):
            per_cut = torch.cat([F.linear(cut_db, w_cut), cut_db.new_zeros(1, 2 * d)])
            per_mol = F.linear(glob.float(), w_glob.float())
            cuts_table = self.cuts_emb.weight @ w_cuts.T
        if pooled.is_cuda and act in (torch.bfloat16, torch.float32):
            frag = fragment_mlp(pooled, first.weight, first.bias, per_cut, per_form, per_mol, cuts_table,
                                second.weight, second.bias, norm.weight, norm.bias, directed,
                                batch["frag_formula"], fm, batch["frag_cuts"], eps=norm.eps)
            return frag, glob
        weight = torch.cat([w_mean_in, w_attn_in, w_mean_out], 1).to(act)
        bias = first.bias.to(act)
        tail = self.frag_mlp[1:]
        formula, cuts = batch["frag_formula"], batch["frag_cuts"]
        if pooled.is_cuda and act == torch.float16 and not torch.is_grad_enabled() and not torch.compiler.is_compiling():
            rows_per_tile = max(1, _FP16_FRAGMENT_HIDDEN_TILE_BYTES // (first.out_features * pooled.element_size()))
            frag = None
            for start in range(0, SL, rows_per_tile):
                rows = slice(start, start + rows_per_tile)
                h = F.linear(pooled[rows], weight, bias)
                with torch.autocast(dev, enabled=False):
                    summed = _bounded_fragment_sum(h, per_cut, directed[rows], per_form, formula[rows],
                                                   per_mol, fm[rows], cuts_table, cuts[rows])
                out = tail(summed.to(act))
                if frag is None:
                    frag = out.new_empty((SL, out.shape[-1]))
                frag[rows] = out
                del h, summed, out
            assert frag is not None
            return frag, glob
        h = F.linear(pooled, weight, bias)
        with torch.autocast(dev, enabled=False):
            h = (h.float() + gather(per_cut, directed) + gather(per_form, formula).float()
                 + gather(per_mol, fm) + gather(cuts_table, cuts))
        frag = tail(h.to(act))
        return frag, glob


class PairHeading:
    def _build_pair(self, cfg: ForwardConfig) -> None:
        d = cfg.d_model
        dp = cfg.d_pair
        self.frag_proj = nn.Linear(d, dp)
        if cfg.frag_layers:
            with torch.random.fork_rng(devices=[]):
                if cfg.frag_cascade:
                    self.frag_set = nn.ModuleList(
                        FragmentCascadeBlock(
                            dp, cfg.frag_heads, cfg.ffn_mult, cfg.qk_norm, cfg.zero_init, cfg.relu2,
                            ssmax=cfg.frag_cascade_scale,
                            exact_dag=cfg.frag_cascade_dag,
                        )
                        for _ in range(cfg.frag_layers))
                    if cfg.frag_cascade_modes:
                        self.frag_mode_head = IonModeCascadeHead(dp, cfg.frag_cascade_modes, cfg.zero_init)
                else:
                    self.frag_set = nn.ModuleList(
                        FragmentSetBlock(dp, cfg.frag_heads, cfg.ffn_mult, cfg.qk_norm, cfg.zero_init, cfg.relu2)
                        for _ in range(cfg.frag_layers))
            if cfg.frag_cascade and cfg.frag_cascade_dag is not True:
                self.register_buffer("cascade_byte_table", _build_byte_table(), persistent=True)
            if cfg.frag_cascade_modes:
                self.register_buffer("adduct_ion_mode", torch.zeros(cfg.n_adducts, dtype=torch.long), persistent=True)
        else:
            self.frag_set = nn.ModuleList()
        self.film = nn.Linear(d, 2 * dp)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.item_hidden = nn.Sequential(nn.GELU(), nn.Linear(dp, dp), nn.LayerNorm(dp), nn.GELU())
        self.item_out = nn.Linear(dp, ITEMS)
        if cfg.noise_gate == "molecule":
            self.noise_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        else:
            with torch.random.fork_rng(devices=[]):
                self.peak_noise = PeakNoise(cfg)
        self.offset_ppm = nn.Parameter(torch.zeros(len(DOMAINS), 2))
        self.log_sigma_ppm = nn.Parameter(torch.full((len(DOMAINS),), math.log(4.0)))
        self.log_sigma_abs = nn.Parameter(torch.tensor(math.log(5e-4)))

    def set_adduct_modes(self, adducts: tuple[str, ...] | list[str]) -> None:
        if not self.cfg.frag_cascade_modes:
            return
        if len(adducts) != self.cfg.n_adducts:
            raise ValueError(f"adduct vocabulary length {len(adducts)} != n_adducts {self.cfg.n_adducts}")
        modes = torch.tensor(adduct_ion_modes(adducts), dtype=torch.long, device=self.adduct_ion_mode.device)
        self.adduct_ion_mode.copy_(modes)

    def fragment_context(self, x: torch.Tensor, batch: dict[str, torch.Tensor], glob: torch.Tensor) -> torch.Tensor:
        fm, lo, hi = (batch['frag_mol'], batch['frag_lo'], batch['frag_hi'])
        chunk_len = lo.shape[0] // batch['chunk_row'].shape[0]
        if self.cfg.frag_cascade:
            x = x.float()
            ctx = CascadeContext.build(
                fm, lo, hi, batch['mol_atoms'], batch['frag_formula'], batch['frag_cuts'],
                chunk_len, glob.shape[0], batch['formula_vec'].shape[0],
                None if self.cfg.frag_cascade_dag is True else self.cascade_byte_table,
                scale_invariant=self.cfg.frag_cascade_scale,
                asymmetric=self.cfg.frag_cascade_asym,
                exact_dag=self.cfg.frag_cascade_dag,
                head_dim=self.cfg.d_pair // self.cfg.frag_heads,
            )
            for block in self.frag_set:
                x = block(x, ctx)
            if self.cfg.frag_cascade_modes:
                return self.frag_mode_head(x, ctx)
            return x
        x = x.float()
        n_in = atom_counts(lo, hi)
        ctx = FragmentContext(runs(fm, n_in, chunk_len, glob.shape[0]), lo, hi, n_in, batch['mol_atoms'][fm], batch['frag_formula'])
        for block in self.frag_set:
            x = block(x, ctx)
        return x

    @property
    def per_peak_noise(self) -> bool:
        return self.cfg.noise_gate == "peak"

    def noise_logits(self, batch: dict[str, torch.Tensor], glob: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if self.per_peak_noise:
            with torch.autocast(batch["peak_feat"].device.type, enabled=False):
                acquisition = self.cond(batch["adduct_id"], batch["lib_id"], batch["domain_id"], batch["mode"],
                                        batch["ce"], batch["precursor_mz"])
            raw = self.peak_noise(batch["peak_feat"], batch["peak_spec"], acquisition)
        else:
            raw = self.noise_head(torch.cat([glob[batch["spec_mol"]], cond], -1)).float().squeeze(-1)
        return NOISE_GATE_BOUND * torch.tanh(raw / NOISE_GATE_BOUND)


def build_forward(
    cfg: ForwardConfig, trunk: FragmentEncoding, head: PairHeading, *,
    molecule_encoder=MoleculeEncoder, condition_encoder=ConditionEncoder,
) -> None:
    trunk.mol = molecule_encoder(cfg)
    head.cond = condition_encoder(cfg)
    trunk._build_pooling(cfg)
    head._build_pair(cfg)
    trunk._build_query_pooling(cfg)


class ForwardModel(FragmentEncoding, PairHeading, nn.Module):
    molecule_encoder = MoleculeEncoder
    condition_encoder = ConditionEncoder

    def __init__(self, cfg: ForwardConfig, *, pair_lse_backend: str = "scatter"):
        super().__init__()
        self.cfg = cfg
        self.pair_lse_backend = check_pair_lse_backend(pair_lse_backend)
        build_forward(cfg, self, self, molecule_encoder=self.molecule_encoder, condition_encoder=self.condition_encoder)
        self.residual = None
        if cfg.rearrangement_terms:
            from casmi.models.forward.rearrangement import RearrangementHead

            with torch.random.fork_rng(devices=[]):
                self.residual = RearrangementHead(cfg.d_model, cfg.rearrangement_terms)

    @property
    def output_layers(self):
        return (self.item_out,) if self.residual is None else (self.item_out, self.residual.terms, self.residual.share)

    def _validate_forward(self, batch, *, amp_dtype=None):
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
        return self._forward_tensor, self._validate_forward

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self._validate_forward(batch)
        return self._forward_tensor(batch)

    def _ion_logits(self, batch: dict[str, torch.Tensor]):
        frag, glob = self.fragment_states(batch)
        with torch.autocast(frag.device.type, enabled=False):
            cond = self.cond(batch["adduct_id"], batch["lib_id"], batch["domain_id"], batch["mode"], batch["ce"],
                             batch["precursor_mz"])
            gamma, beta = self.film(cond).chunk(2, -1)
        row_spec = batch["row_spec"]
        pair_spec = row_spec[batch["pair_row"]]
        projected = self.frag_proj(frag)
        if self.cfg.frag_layers:
            projected = self.fragment_context(projected, batch, glob)
        if self.cfg.frag_cascade_modes:
            aid = batch["adduct_id"][pair_spec]
            n_add = self.adduct_ion_mode.shape[0]
            fallback = torch.where(batch["mode"][pair_spec] > 0, 0, self.cfg.frag_cascade_modes - 1)
            pair_mode = torch.where(
                (aid >= 0) & (aid < n_add), self.adduct_ion_mode[aid.clamp(0, n_add - 1)], fallback
            )
            pair_x = projected.reshape(-1, projected.shape[-1])[batch["pair_frag"] * self.cfg.frag_cascade_modes + pair_mode]
        else:
            pair_x = projected[batch["pair_frag"]]
        h = pair_x * (1 + torch.tanh(gamma[pair_spec])) + beta[pair_spec]
        hidden = self.item_hidden(h)
        with torch.autocast(h.device.type, enabled=False):
            raw_logits = self.item_out(hidden.float())
            logits = LOGIT_CAP * torch.tanh(raw_logits / LOGIT_CAP)
        R = row_spec.shape[0]
        if self.pair_lse_backend == "scatter":
            row_logits = scatter_lse(logits, batch["pair_row"], R)
        else:
            row_logits = dense_segment_lse(logits, batch["pair_row"], batch["pair_segment_order"],
                                           batch["pair_segment_lengths"])
        return row_logits, glob, cond, raw_logits.detach().abs().amax()

    def _forward_tensor(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
        row_logits, glob, cond, logit_absmax = self._ion_logits(batch)
        t = self.noise_logits(batch, glob, cond)
        residual = None if self.residual is None else self.residual(glob[batch["spec_mol"]], cond, batch["res_term"].long())
        return mixture_likelihood(batch, row_logits, t, self.offset_ppm, self.log_sigma_ppm, self.log_sigma_abs,
                                  per_peak=self.per_peak_noise, residual=residual) | {"logit_absmax": logit_absmax}
