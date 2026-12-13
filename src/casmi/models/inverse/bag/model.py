"""Bag inverse model: a joint encoder over all scans of a bag, a graph molecule tower, and a pair score

    stage1 = scale * cos(bag, molecule) + bit_scale * cos(bit logits, molecule bits) + formula log-likelihood + mass
    joint  = stage1 + cross head logit

The bit channel is the Structure model's scoring channel: the bag's 9,216 predicted bit log-odds (Morgan2-2048,
Morgan3-4096, atom pairs 2048, torsions 1024) against the candidate's bits. The formula head predicts heteroatom
presence and element counts with their spread (Spec2FP v3), and scores a candidate formula by its likelihood.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask

from casmi.models.inverse.model import CrossHead, Fourier, GraphTower, InverseConfig, fragment_atoms
from casmi.nn.transformer import TransformerBlock

from .molecules import BITS, WORDS
from .spectra import KIND_BAG, KIND_PEAK, KIND_SCAN, MAX_SCANS, N_ISO

ELEMENTS11 = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
HETERO = (2, 3, 4, 5, 6, 7, 8)
N_FORMULA = len(HETERO) + 2 * (len(ELEMENTS11) + 1)
NOMINAL = 2048
PEAK_OUT = NOMINAL + 2
RDBE = torch.tensor([1.0, -0.5, 0.5, 0.0, 0.5, 0.0, -0.5, -0.5, -0.5, -0.5])


@dataclass
class BagConfig:
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    ffn_mult: int = 4
    d_embed: int = 512
    dropout: float = 0.1
    attn_dropout: float | None = None
    bit_dropout: float = 0.0
    bit_scale_max: float = 0.0
    use_ret: bool = True
    formula_laplace: bool = False
    n_fourier: int = 64
    n_adducts: int = 22
    multi: bool = True
    mol_hidden: int = 2048
    graph_d: int = 256
    graph_layers: int = 6
    graph_heads: int = 8
    cross_layers: int = 2
    cross_heads: int = 8
    cross_tokens: int = 129
    fragment_cuts: int = 2
    bits: bool = True
    formula: bool = True
    pretrain: bool = False

    def inverse(self) -> InverseConfig:
        return InverseConfig(d_model=self.d_model, n_layers=self.n_layers, n_heads=self.n_heads, ffn_mult=self.ffn_mult,
                             d_embed=self.d_embed, mol_hidden=self.mol_hidden, dropout=self.dropout, condition="physics",
                             lib_dropout=0.0, n_adducts=self.n_adducts, n_fourier=self.n_fourier, mol_tower="graph",
                             graph_d=self.graph_d, graph_layers=self.graph_layers, graph_heads=self.graph_heads,
                             cross_layers=self.cross_layers, cross_heads=self.cross_heads,
                             fragment_cuts=self.fragment_cuts if self.cross_layers else 0)

    def record(self) -> dict:
        return asdict(self)


class BagEncoder(nn.Module):
    def __init__(self, cfg: BagConfig):
        super().__init__()
        d, nf = cfg.d_model, cfg.n_fourier
        self.multi = cfg.multi
        self.fourier = Fourier(nf)
        self.peak_in = nn.Sequential(nn.Linear(4 * nf + 2, d), nn.GELU(), nn.Linear(d, d))
        self.scan_in = nn.Sequential(nn.Linear(2 * nf + 4 + N_ISO + 1, d), nn.GELU(), nn.Linear(d, d))
        self.bag_in = nn.Sequential(nn.Linear(2 * nf + 1, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(cfg.n_adducts + 1, d)
        self.scan_index = nn.Embedding(MAX_SCANS, d)
        self.scan_ce = nn.Linear(4, d)
        self.attn_dropout = cfg.dropout if cfg.attn_dropout is None else cfg.attn_dropout
        self.layers = nn.ModuleList(
            TransformerBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout, True, True, True, self.attn_dropout)
            for _ in range(cfg.n_layers)
        )
        self.ln = nn.LayerNorm(d)
        if cfg.pretrain:
            self.mask_token = nn.Parameter(torch.zeros(d))

    @staticmethod
    def ce_features(ce: torch.Tensor) -> torch.Tensor:
        return torch.cat([ce[:, :3] / 100, ce[:, 3:]], -1)

    def forward(self, v: dict[str, torch.Tensor], masked: torch.Tensor | None = None) -> torch.Tensor:
        """Final states (tokens, d) of every packed token; peaks `masked` read as the mask token in their scan's
        context."""
        mz, inten, kind = v["tok_mz"], v["tok_int"], v["tok_kind"].long()
        scan = v["tok_scan"].long()
        own = scan.clamp(min=0)
        prec = v["sc_prec"]
        ce = self.ce_features(v["sc_ce"])
        adduct = torch.where(v["sc_valid"], v["sc_adduct"].long(), self.adduct.num_embeddings - 1)
        context = self.scan_index(v["sc_index"].long()) + self.scan_ce(ce) + self.adduct(adduct)
        peak = self.peak_in(torch.cat([self.fourier(mz), self.fourier(prec[own] - mz), inten[:, None],
                                       torch.log(inten.clamp(min=1e-4))[:, None] / 10], -1))
        cond = self.scan_in(torch.cat([self.fourier(prec), ce, v["sc_iso"], (prec / 1000)[:, None]], -1))
        unit = v["tok_unit"].long().clamp(max=v["u_mass"].shape[0] - 1)
        bag = self.bag_in(torch.cat([self.fourier(v["u_mass"]), (v["u_scans"] / MAX_SCANS)[:, None]], -1))
        if masked is not None:
            peak = torch.where(masked[:, None], self.mask_token.to(peak.dtype).expand_as(peak), peak)
        x = torch.where((kind == KIND_PEAK)[:, None], peak + context[own], torch.zeros_like(peak))
        x = torch.where((kind == KIND_SCAN)[:, None], (cond + context)[own], x)
        x = torch.where((kind == KIND_BAG)[:, None], bag[unit], x)
        R = v["rows"].shape[0]
        x = x.view(R, -1, x.shape[-1])
        seg = (v["tok_unit"] if self.multi else v["tok_scan"]).view(R, -1)
        L = x.shape[1]
        use_flex = (
            x.is_cuda
            and L >= 128
            and (not self.training or self.attn_dropout == 0.0)
            and torch.compiler.is_compiling()
            and torch.cuda.get_device_capability(x.device)[0] >= 8
        )
        if use_flex:
            def _same_seg(b, h, q_idx, kv_idx):
                return seg[b, q_idx] == seg[b, kv_idx]
            allowed = create_block_mask(_same_seg, B=R, H=None, Q_LEN=L, KV_LEN=L, device=x.device, BLOCK_SIZE=64)
        else:
            allowed = (seg[:, :, None] == seg[:, None, :])[:, None]
        for layer in self.layers:
            x = layer(x, allowed)
        return self.ln(x).flatten(0, 1)


class FormulaHead(nn.Module):
    def __init__(self, d: int, laplace: bool = False):
        super().__init__()
        self.laplace = laplace
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_FORMULA))
        self.register_buffer("rdbe", RDBE, persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).float()

    def loglik(self, out: torch.Tensor, formula: torch.Tensor) -> torch.Tensor:
        nh = len(HETERO)
        f = formula.float()
        shape = torch.broadcast_shapes(out.shape[:-1], f.shape[:-1])
        out, f = out.expand(*shape, out.shape[-1]), f.expand(*shape, f.shape[-1])
        lo = -2.0
        hetero, mu, log_sigma = out[..., :nh], out[..., nh:nh + 11], out[..., nh + 11:].clamp(lo, 4.0)
        counts = f[..., list(ELEMENTS11)]
        rdbe = 1 + (counts * self.rdbe).sum(-1, keepdim=True)
        x = torch.cat([torch.log1p(counts), rdbe / 10], -1)
        present = (f[..., list(HETERO)] > 0).float()
        bern = -F.binary_cross_entropy_with_logits(hetero, present, reduction="none").sum(-1)
        z = (x - mu) * torch.exp(-log_sigma)
        tail = (-z.abs() - log_sigma).sum(-1) if self.laplace else (-0.5 * z * z - log_sigma).sum(-1)
        return bern + tail


class BagModel(nn.Module):
    def __init__(self, cfg: BagConfig):
        super().__init__()
        self.cfg = cfg
        icfg = cfg.inverse()
        self.spec = BagEncoder(cfg)
        self.out = nn.Linear(cfg.d_model, cfg.d_embed) if cfg.use_ret else None
        self.mol = GraphTower(icfg)
        if not cfg.use_ret:
            self.mol.out = nn.Identity()
        self.cross = CrossHead(icfg) if cfg.cross_layers else None
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0))) if cfg.use_ret else None
        if cfg.bits:
            self.bit_head = nn.Linear(cfg.d_model, BITS)
            self.bit_prior = nn.Parameter(torch.full((BITS,), -3.0))
            self.log_bit_scale = nn.Parameter(torch.tensor(math.log(40.0)))
        if cfg.formula:
            self.formula = FormulaHead(cfg.d_model, laplace=cfg.formula_laplace)
            self.formula_weight = nn.Parameter(torch.tensor(-2.25 if cfg.formula_laplace else 0.1))
            self.mass_weight = nn.Parameter(torch.tensor(-3.0))
        if cfg.pretrain:
            self.peak_head = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(), nn.Linear(cfg.d_model, PEAK_OUT))
        scalars = [*([] if self.log_scale is None else [self.log_scale]),
                   *((self.log_bit_scale,) if cfg.bits else ()),
                   *((self.formula_weight, self.mass_weight) if cfg.formula else ())]
        for p in scalars:
            p.scalar = True

    def units(self, v: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        x = self.spec(v)
        out = {}
        if self.cfg.multi:
            h = x[v["u_tok"].long()]
            if self.cfg.use_ret:
                out["emb"] = F.normalize(self.out(h).float(), dim=-1)
            if self.cfg.bits:
                hb = F.dropout(h, p=self.cfg.bit_dropout, training=self.training) if self.cfg.bit_dropout > 0 else h
                evidence = self.bit_head(hb).float()
                out["bit_query"] = evidence
                out["bits"] = evidence + self.bit_prior
            if self.cfg.formula:
                out["formula"] = self.formula(h)
            return out, x
        U = v["u_tok"].shape[0]
        hs = x[v["sc_tok"].long()]
        w = v["sc_valid"].float().view(U, MAX_SCANS, 1)
        n = w.sum(1).clamp(min=1)

        def mean(t):
            return (t.view(U, MAX_SCANS, -1) * w).sum(1) / n

        if self.cfg.use_ret:
            out["emb"] = mean(F.normalize(self.out(hs).float(), dim=-1))
        if self.cfg.bits:
            hb = F.dropout(hs, p=self.cfg.bit_dropout, training=self.training) if self.cfg.bit_dropout > 0 else hs
            evidence = mean(self.bit_head(hb).float())
            out["bit_query"] = evidence
            out["bits"] = evidence + self.bit_prior
        if self.cfg.formula:
            out["formula"] = mean(self.formula(hs))
        return out, x

    def molecules(self, v: dict[str, torch.Tensor]) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        if self.cfg.use_ret:
            return self.mol(v, v["mol_valid"].shape[0])
        x, _ = self.mol.tokens(v, v["mol_valid"].shape[0])
        states = x[v["g_tok"].long()]
        valid = torch.arange(states.shape[1], device=states.device) < v["g_len"][:, None]
        return None, states, valid

    def scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(max=100.0)

    def bit_scale(self) -> torch.Tensor:
        s = self.log_bit_scale.exp()
        m = self.cfg.bit_scale_max
        return (m - F.softplus(m - s)) if m > 0 else s

    def formula_w(self) -> torch.Tensor:
        return F.softplus(self.formula_weight) if self.cfg.formula_laplace else self.formula_weight

    def stage1(self, u: dict[str, torch.Tensor], mol: torch.Tensor | None, words: torch.Tensor | None,
               formula: torch.Tensor | None, ppm: torch.Tensor | None) -> dict[str, torch.Tensor]:
        if mol is not None:
            shared = mol.dim() == 2
        elif words is not None:
            shared = words.dim() == 2
        else:
            shared = formula is not None and formula.dim() == 2
        terms = {}
        if self.cfg.use_ret:
            emb = u["emb"]
            if shared:
                terms["ret"] = self.scale() * (emb @ mol.float().T)
            else:
                terms["ret"] = self.scale() * torch.einsum("ue,uce->uc", emb, mol.float())
        if self.cfg.bits:
            bits = unpack_bits(words)
            logits = F.normalize(u.get("bit_query", u["bits"]), dim=-1)
            norm = bits.sum(-1).clamp(min=1).rsqrt()
            scale = self.bit_scale()
            if shared:
                terms["bit"] = scale * (logits.to(bits.dtype) @ bits.T).float() * norm[None]
            else:
                terms["bit"] = scale * torch.einsum("ub,ucb->uc", logits.to(bits.dtype), bits).float() * norm
        if self.cfg.formula and formula is not None:
            f = formula[None] if shared else formula
            terms["formula"] = self.formula_w() * self.formula.loglik(u["formula"][:, None], f)
            p = ppm.float()
            terms["mass"] = -self.mass_weight.exp() * p * p
        return terms

    def cross_logits(self, x: torch.Tensor, v: dict[str, torch.Tensor], states: torch.Tensor, valid: torch.Tensor,
                     pair_unit: torch.Tensor, pair_mol: torch.Tensor) -> torch.Tensor:
        """Cross-head logits of pairs (unit pair_unit[p], molecule slot pair_mol[p]) with per-pair annotations
        `x_ann`, fragment codes `x_frag`, statistics `x_fstat` and atom masks `x_fmask` (P, Q, ...)."""
        q = x[v["x_tok"].long()][pair_unit]
        frag = v["x_frag"] if self.cfg.fragment_cuts else None
        fstat = v["x_fstat"].float() if self.cfg.fragment_cuts else None
        queries = self.cross.queries(q, v["x_ann"], frag, fstat)
        Lq = queries.shape[1]
        x_valid = torch.arange(Lq, device=q.device) < v["x_len"].long()[pair_unit][:, None]
        atoms = fragment_atoms(v["x_fmask"]) if self.cfg.fragment_cuts else None
        st = states[pair_mol]
        va = valid[pair_mol]
        kt = self.cfg.cross_tokens
        if self.training and kt < st.shape[1]:
            st = st[:, :kt]
            va = va[:, :kt]
            if atoms is not None:
                atoms = atoms[:, :, : kt - 1]
        return self.cross(queries, x_valid, st, va, atoms)


def unpack_bits(words: torch.Tensor) -> torch.Tensor:
    """(..., WORDS) int64 packed bits to (..., BITS) bfloat16 0/1."""
    shift = torch.arange(64, device=words.device)
    bits = torch.bitwise_right_shift(words[..., None], shift) & 1
    return bits.flatten(-2).to(torch.bfloat16)


assert WORDS * 64 == BITS
