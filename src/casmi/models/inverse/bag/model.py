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

from casmi.core import device as casmi_device
from casmi.core.isotopes import (
    ISO_EPS,
    M2_UNOBSERVED_WEIGHT,
    R1_VEC,
    R1SQ_VEC,
    R2_HEAVY_VEC,
    R2_LIGHT_VEC,
    SIGMA_M1,
    SIGMA_M2_C13,
    SIGMA_M2_HEAVY,
)
from casmi.models.inverse.annotate import A_MATCHED
from casmi.models.inverse.model import CrossHead, Fourier, GraphTower, InverseConfig, fragment_atoms
from casmi.nn.transformer import TransformerBlock

from .molecules import BITS, BITS_COUNT, WORDS, WORDS_COUNT
from .spectra import KIND_BAG, KIND_PEAK, KIND_SCAN, MAX_SCANS, N_ISO, N_PEAK_PHYS

ELEMENTS11 = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
HETERO = (2, 3, 4, 5, 6, 7, 8)
ELEMENTS16 = tuple(range(16))
HETERO14 = tuple(range(2, 16))
N_FORMULA = len(HETERO) + 2 * (len(ELEMENTS11) + 1)
N_FORMULA16 = len(HETERO14) + 2 * (len(ELEMENTS16) + 1)
NOMINAL = 2048
PEAK_OUT = NOMINAL + 2
RDBE = torch.tensor([1.0, -0.5, 0.5, 0.0, 0.5, 0.0, -0.5, -0.5, -0.5, -0.5])
RDBE16 = torch.tensor([1.0, -0.5, 0.5, 0.0, 0.5, 0.0, -0.5, -0.5, -0.5, -0.5, 1.0, 0.5, 0.0, -0.5, -0.5, 0.5])
BANKS = ((0, 2048), (2048, 6144), (6144, 8192), (8192, 9216))
BANKS7 = ((0, 2048), (2048, 6144), (6144, 8192), (8192, 9216), (9216, 13312), (13312, 15360), (15360, 16384))
BANK7_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5)
NB_LOGIT_CLAMP = 9.21


class BitResidualEncoder(nn.Module):
    def __init__(self, bits: int, d: int, dropout: float = 0.1):
        super().__init__()
        self.fc_in = nn.Linear(bits, d)
        self.ln1 = nn.LayerNorm(d)
        self.res = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 2 * d),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d, d),
        )
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)
        self.ln2 = nn.LayerNorm(d)

    def forward(self, bits: torch.Tensor) -> torch.Tensor:
        h = self.ln1(self.fc_in(bits))
        return F.normalize(self.ln2(h + self.res(h)).float(), dim=-1)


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
    cross_peaks: int = 64
    cross_buckets: tuple[tuple[int, int], ...] = ()
    graph_attn_dropout: float | None = None
    fragment_cuts: int = 2
    cross_physics: bool = False
    cross_attn_gate: bool = False
    cross_curve: bool = False
    cross_logit_cap: float = 0.0
    cross_bit_summary: bool = False
    cross_kv_ffn: bool = False
    balanced_cross_pool: bool = False
    graph_fp_dropout: float = 0.0
    n_pool_queries: int = 0
    bit_mlp_hidden: int = 0
    bit_joint_d: int = 0
    bit_bank_gate: bool = False
    bit_bank_norm: bool = False
    bit_bank_weights: bool = False
    count_bits: bool = False
    mass_student_t: bool = False
    mz_rope: bool = False
    attn_gate: bool = False
    v0_res: bool = False
    raw_iso: bool = False
    raw_iso_m2: bool = False
    peak_iso: bool = False
    peak_physics: bool = False
    iso_physics: bool = False
    formula_all_elements: bool = False
    rich_bonds: bool = False
    bits: bool = True
    formula: bool = True
    pretrain: bool = False

    def __post_init__(self):
        self.cross_buckets = tuple(tuple(int(x) for x in b) for b in self.cross_buckets)
        assert self.multi or not (self.n_pool_queries or self.bit_bank_gate or self.bit_joint_d)
        assert not self.bit_bank_weights or (self.bits and self.bit_bank_norm and not self.bit_bank_gate)
        assert not self.count_bits or (self.bits and not self.bit_bank_gate)
        assert not (self.peak_iso and self.peak_physics)
        assert not (self.pretrain and (self.peak_iso or self.peak_physics))
        assert not self.iso_physics or self.formula
        assert not self.cross_bit_summary or (self.bits and self.cross_layers and self.cross_physics)
        assert not self.cross_kv_ffn or (self.cross_layers and self.cross_physics)

    def inverse(self) -> InverseConfig:
        n_banks = len(BANKS7) if self.count_bits else len(BANKS)
        return InverseConfig(d_model=self.d_model, n_layers=self.n_layers, n_heads=self.n_heads, ffn_mult=self.ffn_mult,
                             d_embed=self.d_embed, mol_hidden=self.mol_hidden, dropout=self.dropout,
                             attn_dropout=self.graph_attn_dropout, condition="physics",
                             lib_dropout=0.0, n_adducts=self.n_adducts, n_fourier=self.n_fourier, mol_tower="graph",
                             graph_d=self.graph_d, graph_layers=self.graph_layers, graph_heads=self.graph_heads,
                             cross_layers=self.cross_layers, cross_peaks=self.cross_peaks, cross_heads=self.cross_heads,
                             fragment_cuts=self.fragment_cuts if self.cross_layers else 0,
                             cross_physics=self.cross_physics if self.cross_layers else False,
                             cross_attn_gate=self.cross_attn_gate if self.cross_layers else False,
                             cross_curve=self.cross_curve if self.cross_layers else False,
                             cross_logit_cap=self.cross_logit_cap if self.cross_layers else 0.0,
                             cross_bit_dim=(4 * n_banks + 2) if (self.cross_layers and self.cross_bit_summary) else 0,
                             cross_kv_ffn=self.cross_kv_ffn if self.cross_layers else False,
                             graph_fp_dropout=self.graph_fp_dropout,
                             rich_bonds=self.rich_bonds)

    def record(self) -> dict:
        return asdict(self)


class BagEncoder(nn.Module):
    def __init__(self, cfg: BagConfig):
        super().__init__()
        d, nf = cfg.d_model, cfg.n_fourier
        self.multi = cfg.multi
        self.fourier = Fourier(nf)
        self.peak_in = nn.Sequential(nn.Linear(4 * nf + 2, d), nn.GELU(), nn.Linear(d, d))
        self.peak_iso = nn.Linear(3, d) if cfg.peak_iso else None
        if self.peak_iso is not None:
            nn.init.zeros_(self.peak_iso.weight)
            nn.init.zeros_(self.peak_iso.bias)
        self.peak_phys = nn.Linear(N_PEAK_PHYS, d) if cfg.peak_physics else None
        if self.peak_phys is not None:
            nn.init.zeros_(self.peak_phys.weight)
            nn.init.zeros_(self.peak_phys.bias)
        self.scan_in = nn.Sequential(nn.Linear(2 * nf + 4 + N_ISO + 1, d), nn.GELU(), nn.Linear(d, d))
        self.bag_in = nn.Sequential(nn.Linear(2 * nf + 1, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(cfg.n_adducts + 1, d)
        self.scan_index = nn.Embedding(MAX_SCANS, d)
        self.scan_ce = nn.Linear(4, d)
        self.attn_dropout = cfg.dropout if cfg.attn_dropout is None else cfg.attn_dropout
        self.mz_rope = cfg.mz_rope
        self.v0_res = cfg.v0_res
        if cfg.mz_rope:
            n_freq = (d // cfg.n_heads) // 4
            lambdas = torch.logspace(math.log10(0.02), math.log10(1000.0), n_freq, dtype=torch.float32)
            self.register_buffer("rope_omega", (2.0 * math.pi) / lambdas, persistent=False)
        self.layers = nn.ModuleList(
            TransformerBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout, True, True, True, self.attn_dropout,
                             attn_gate=cfg.attn_gate, v_res=(cfg.v0_res and i > 0))
            for i in range(cfg.n_layers)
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
        if self.peak_iso is not None and "tok_iso" in v:
            peak = peak + self.peak_iso(v["tok_iso"].to(peak.dtype))
        if self.peak_phys is not None and "tok_phys" in v:
            peak = peak + self.peak_phys(v["tok_phys"].to(peak.dtype))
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
        rope = None
        if self.mz_rope:
            unmasked_peak = (kind == KIND_PEAK) if masked is None else ((kind == KIND_PEAK) & ~masked)
            pos_mz = torch.where(unmasked_peak | (kind == KIND_SCAN), mz.float(), torch.zeros_like(mz.float()))
            frac = pos_mz.view(R, L, 1).double() * (self.rope_omega[None, None, :].double() * (0.5 / math.pi))
            ang = ((frac - frac.floor()) * (2.0 * math.pi)).float()
            rope = (torch.cos(ang), torch.sin(ang))
        v0 = None
        for i, layer in enumerate(self.layers):
            if i == 0 and self.v0_res:
                x, v0 = layer(x, allowed, rope=rope, return_v=True)
            else:
                x = layer(x, allowed, v0=v0, rope=rope)
        return self.ln(x).flatten(0, 1)


class FormulaHead(nn.Module):
    def __init__(self, d: int, laplace: bool = False, hidden: int = 0, dropout: float = 0.0, all_elements: bool = False):
        super().__init__()
        self.laplace = laplace
        self.all_elements = all_elements
        self.elems = ELEMENTS16 if all_elements else ELEMENTS11
        self.hetero_idx = HETERO14 if all_elements else HETERO
        n_out = N_FORMULA16 if all_elements else N_FORMULA
        if hidden:
            self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, n_out))
        else:
            self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_out))
        self.register_buffer("rdbe", RDBE16 if all_elements else RDBE, persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).float()

    def loglik(self, out: torch.Tensor, formula: torch.Tensor) -> torch.Tensor:
        nh = len(self.hetero_idx)
        ne = len(self.elems) + 1
        f = formula.float()
        shape = torch.broadcast_shapes(out.shape[:-1], f.shape[:-1])
        out, f = out.expand(*shape, out.shape[-1]), f.expand(*shape, f.shape[-1])
        lo = -2.0
        hetero, mu, log_sigma = out[..., :nh], out[..., nh:nh + ne], out[..., nh + ne:].clamp(lo, 4.0)
        counts = f[..., list(self.elems)]
        rdbe = 1 + (counts * self.rdbe).sum(-1, keepdim=True)
        x = torch.cat([torch.log1p(counts), rdbe / 10], -1)
        present = (f[..., list(self.hetero_idx)] > 0).float()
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
        rep_d = cfg.d_model * (1 + cfg.n_pool_queries)
        self.n_bits = BITS_COUNT if cfg.count_bits else BITS
        self.banks = BANKS7 if cfg.count_bits else BANKS
        if cfg.count_bits:
            w = torch.tensor(BANK7_WEIGHTS, dtype=torch.float32)
            self.register_buffer("fixed_bank_w", w / w.mean(), persistent=False)
        else:
            self.fixed_bank_w = None
        if cfg.bits:
            if cfg.bit_mlp_hidden:
                self.bit_head = nn.Sequential(
                    nn.LayerNorm(rep_d),
                    nn.Linear(rep_d, cfg.bit_mlp_hidden),
                    nn.GELU(),
                    nn.Dropout(cfg.bit_dropout or cfg.dropout),
                    nn.Linear(cfg.bit_mlp_hidden, self.n_bits),
                )
            else:
                self.bit_head = nn.Linear(rep_d, self.n_bits)
            self.bit_prior = nn.Parameter(torch.full((self.n_bits,), -3.0))
            self.log_bit_scale = nn.Parameter(torch.tensor(math.log(40.0)))
        if cfg.formula:
            f_hidden = 512 if cfg.n_pool_queries else 0
            self.formula = FormulaHead(rep_d, laplace=cfg.formula_laplace, hidden=f_hidden, dropout=cfg.dropout,
                                       all_elements=cfg.formula_all_elements)
            self.formula_weight = nn.Parameter(torch.tensor(-2.25 if cfg.formula_laplace else 0.1))
            self.mass_weight = nn.Parameter(torch.tensor(-3.0))
        if cfg.iso_physics:
            self.register_buffer("iso_r1", torch.tensor(R1_VEC, dtype=torch.float32), persistent=False)
            self.register_buffer("iso_r1sq", torch.tensor(R1SQ_VEC, dtype=torch.float32), persistent=False)
            self.register_buffer("iso_r2h", torch.tensor(R2_HEAVY_VEC, dtype=torch.float32), persistent=False)
            self.register_buffer("iso_r2l", torch.tensor(R2_LIGHT_VEC, dtype=torch.float32), persistent=False)
            self.iso_weight = nn.Parameter(torch.tensor(-1.5))
        if cfg.pretrain:
            self.peak_head = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(), nn.Linear(cfg.d_model, PEAK_OUT))
        if cfg.n_pool_queries:
            self.pool_ln = nn.LayerNorm(cfg.d_model)
            self.pool_gate = nn.Linear(cfg.d_model, cfg.n_pool_queries)
            self.pool_proj = nn.Linear(cfg.d_model, cfg.d_model)
        if cfg.bit_bank_gate:
            self.bank_gate = nn.Sequential(nn.LayerNorm(rep_d), nn.Linear(rep_d, len(self.banks)))
            nn.init.zeros_(self.bank_gate[-1].weight)
            nn.init.zeros_(self.bank_gate[-1].bias)
        if cfg.bit_bank_weights:
            self.bank_logits = nn.Parameter(torch.zeros(len(self.banks)))
        if cfg.bit_joint_d:
            self.spec_joint = nn.Sequential(
                nn.LayerNorm(rep_d),
                nn.Linear(rep_d, 1024),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(1024, cfg.bit_joint_d),
            )
            self.mol_joint = BitResidualEncoder(self.n_bits, cfg.bit_joint_d, cfg.dropout)
            self.log_jcov_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        scalars = [*([] if self.log_scale is None else [self.log_scale]),
                   *((self.log_bit_scale,) if cfg.bits else ()),
                   *((self.formula_weight, self.mass_weight) if cfg.formula else ()),
                   *((self.iso_weight,) if cfg.iso_physics else ()),
                   *((self.log_jcov_scale,) if cfg.bit_joint_d else ()),
                   *((self.bank_logits,) if cfg.bit_bank_weights else ())]
        for p in scalars:
            p.scalar = True

    def _segment_pool(self, x: torch.Tensor, tok_unit: torch.Tensor, tok_kind: torch.Tensor, U: int) -> torch.Tensor:
        Q = self.cfg.n_pool_queries
        h = self.pool_ln(x)
        logits = self.pool_gate(h).float()
        valid = (tok_kind != 0) & (tok_unit >= 0) & (tok_unit < U)
        u = tok_unit.long().clamp(0, U)
        logits = torch.where(valid[:, None], logits, torch.full_like(logits, -1e4))
        m = torch.full((U + 1, Q), -1e4, device=x.device, dtype=torch.float32)
        m.scatter_reduce_(0, u[:, None].expand(-1, Q), logits.detach(), reduce="amax", include_self=True)
        w = torch.where(valid[:, None], torch.exp(logits - m[u]), torch.zeros_like(logits))
        den = torch.zeros((U + 1, Q), device=x.device, dtype=torch.float32)
        den.index_add_(0, u, w)
        w = w / den[u].clamp(min=1e-6)
        vals = self.pool_proj(h).float()
        z = torch.zeros((U + 1, x.shape[-1]), device=x.device, dtype=torch.float32)
        return torch.cat([z.index_add(0, u, vals * w[:, q : q + 1])[:U] for q in range(Q)], dim=-1)

    def _bag_obs_iso(self, v: dict[str, torch.Tensor], U: int) -> torch.Tensor:
        sc_iso = v["sc_iso"][: U * MAX_SCANS].view(U, MAX_SCANS, N_ISO).float()
        sc_valid = v["sc_valid"][: U * MAX_SCANS].view(U, MAX_SCANS)
        if "sc_iso_ok" in v:
            sc_valid = sc_valid & v["sc_iso_ok"][: U * MAX_SCANS].view(U, MAX_SCANS)
        ok = sc_valid & (sc_iso[..., 3] > 0.5) & (sc_iso[..., 4] > 0.5)
        w1 = ok.float()
        m1 = (sc_iso[..., 0] * w1).sum(1, keepdim=True) / w1.sum(1, keepdim=True).clamp(min=1.0)
        ok_m2 = ok & ((sc_iso[..., 1] > 0.0) | (sc_iso[..., 2] > 0.0))
        w2 = ok_m2.float().unsqueeze(-1)
        m2 = (sc_iso[..., 1:3] * w2).sum(1) / w2.sum(1).clamp(min=1.0)
        active = ok.any(dim=1, keepdim=True).float()
        if "sc_iso_delta" in v:
            d_all = v["sc_iso_delta"][: U * MAX_SCANS].view(U, MAX_SCANS, 4).float()
            d_r1_m1 = (d_all[..., 0] * w1).sum(1, keepdim=True) / w1.sum(1, keepdim=True).clamp(min=1.0)
            w_d2 = torch.where(ok_m2.any(dim=1, keepdim=True), ok_m2.float(), w1).unsqueeze(-1)
            d_m2 = (d_all * w_d2).sum(1) / w_d2.sum(1).clamp(min=1.0)
            return torch.cat([m1, m2, active, d_r1_m1, d_m2], dim=-1)
        return torch.cat([m1, m2, active], dim=-1)

    def units(self, v: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        x = self.spec(v)
        out = {}
        if self.cfg.multi:
            h = x[v["u_tok"].long()]
            U = h.shape[0]
            rep = torch.cat([h.float(), self._segment_pool(x, v["tok_unit"], v["tok_kind"], U)], dim=-1) if self.cfg.n_pool_queries else h
            if self.cfg.use_ret:
                out["emb"] = F.normalize(self.out(h).float(), dim=-1)
            if self.cfg.bits:
                hb = F.dropout(rep, p=self.cfg.bit_dropout, training=self.training) if self.cfg.bit_dropout > 0 else rep
                evidence = self.bit_head(hb.to(h.dtype) if self.cfg.bit_mlp_hidden else hb).float()
                out["bit_query"] = evidence
                out["bits"] = evidence + self.bit_prior
            if self.cfg.bit_bank_gate:
                out["bank_w"] = F.softmax(self.bank_gate(rep.to(h.dtype)).float(), dim=-1) * len(self.banks)
            if self.cfg.bit_joint_d:
                out["jcov"] = F.normalize(self.spec_joint(rep.to(h.dtype)).float(), dim=-1)
            if self.cfg.formula:
                out["formula"] = self.formula(rep.to(h.dtype) if self.cfg.n_pool_queries else h)
            if getattr(self.cfg, "iso_physics", False):
                out["obs_iso"] = self._bag_obs_iso(v, U)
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
        if getattr(self.cfg, "iso_physics", False):
            out["obs_iso"] = self._bag_obs_iso(v, U)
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

    def iso_w(self) -> torch.Tensor:
        return F.softplus(self.iso_weight)

    def iso_loglik(self, obs_iso: torch.Tensor, formula: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(formula.device.type, enabled=False):
            f = formula.float()
            obs = obs_iso.float()
            obs_m1, obs_m2c, obs_m2h, active = obs[..., 0], obs[..., 1], obs[..., 2], obs[..., 3]
            if obs.shape[-1] >= 9:
                add_r1_m1, add_r1_m2, add_r1sq, add_r2l, add_r2h = (
                    obs[..., 4], obs[..., 5], obs[..., 6], obs[..., 7], obs[..., 8]
                )
                r1_m1 = ((f @ self.iso_r1) + add_r1_m1).clamp(min=0.0)
                r1_m2 = ((f @ self.iso_r1) + add_r1_m2).clamp(min=0.0)
                r1sq = (f @ self.iso_r1sq) + add_r1sq
                r2c = (0.5 * (r1_m2 * r1_m2 - r1sq)).clamp(min=0.0) + ((f @ self.iso_r2l) + add_r2l).clamp(min=0.0)
                r2h = ((f @ self.iso_r2h) + add_r2h).clamp(min=0.0)
            else:
                r1_m1 = (f @ self.iso_r1).clamp(min=0.0)
                r1sq = f @ self.iso_r1sq
                r2c = (0.5 * (r1_m1 * r1_m1 - r1sq)).clamp(min=0.0) + (f @ self.iso_r2l).clamp(min=0.0)
                r2h = (f @ self.iso_r2h).clamp(min=0.0)
                add_r2h = None
            has_m2 = (obs_m2c > 0.0) | (obs_m2h > 0.0)
            m2w = torch.where(has_m2, 1.0, M2_UNOBSERVED_WEIGHT)
            m2h_w = (
                torch.where((obs_m2h <= 0.0) & (add_r2h >= 0.05), torch.zeros_like(m2w), m2w)
                if add_r2h is not None
                else m2w
            )
            res_m1 = torch.log((obs_m1.clamp(min=0.0) + ISO_EPS) / (r1_m1 + ISO_EPS))
            res_m2c = torch.log((obs_m2c.clamp(min=0.0) + ISO_EPS) / (r2c + ISO_EPS))
            res_m2h = torch.log((obs_m2h.clamp(min=0.0) + ISO_EPS) / (r2h + ISO_EPS))
            ll = (
                -0.5 * (res_m1 / SIGMA_M1).square()
                - 0.5 * m2w * (res_m2c / SIGMA_M2_C13).square()
                - 0.5 * m2h_w * (res_m2h / SIGMA_M2_HEAVY).square()
            )
            return torch.where(active > 0.5, ll, torch.zeros_like(ll))

    def jcov_scale(self) -> torch.Tensor:
        s = self.log_jcov_scale.exp()
        return 50.0 - F.softplus(50.0 - s)

    def mass_term(self, ppm: torch.Tensor) -> torch.Tensor:
        p = ppm.float()
        if getattr(self.cfg, "mass_student_t", False):
            return -self.mass_weight.exp() * 2.5 * torch.log1p((p / 4.0).square() / 4.0)
        return -self.mass_weight.exp() * p * p

    def stage1_bits_and_jcov(self, u: dict[str, torch.Tensor], words: torch.Tensor | None,
                             bags: slice | torch.Tensor | None = None,
                             pairs: bool = False, *,
                             bits_in: torch.Tensor | None = None,
                             zm_in: torch.Tensor | None = None,
                             cache_out: dict[str, torch.Tensor] | None = None,
                             return_banks: bool = False) -> dict[str, torch.Tensor]:
        terms = {}
        bits = unpack_bits(words) if bits_in is None else bits_in
        if cache_out is not None:
            cache_out["bits"] = bits
        shared = (bits.dim() == 2) and not pairs
        if self.cfg.bits:
            ev = u.get("bit_query", u["bits"])
            if bags is not None:
                ev = ev[bags]
            scale = self.bit_scale()
            if getattr(self.cfg, "bit_bank_gate", False) or getattr(self.cfg, "bit_bank_norm", False):
                use_gate = getattr(self.cfg, "bit_bank_gate", False)
                use_bw = getattr(self.cfg, "bit_bank_weights", False) and not use_gate
                ev_c = ev.float().clamp(-NB_LOGIT_CLAMP, NB_LOGIT_CLAMP) if use_gate else ev.float()
                bw = (u["bank_w"][bags] if bags is not None else u["bank_w"]) if use_gate else None
                gw = None
                if use_bw:
                    raw_w = 0.5 + 1.5 * torch.sigmoid(self.bank_logits.float())
                    gw = raw_w / raw_w.mean()
                elif self.fixed_bank_w is not None:
                    gw = self.fixed_bank_w
                acc = None
                inv_nb = 1.0 / len(self.banks)
                bank_dots: list[torch.Tensor] | None = [] if return_banks else None
                for b_idx, (a, e) in enumerate(self.banks):
                    qb = F.normalize(ev_c[..., a:e], dim=-1)
                    bb = bits[..., a:e]
                    nb = bb.sum(-1, dtype=torch.float32).clamp(min=1).rsqrt()
                    if pairs:
                        dot = (qb.to(bb.dtype) * bb).sum(-1).float() * nb
                        contrib = bw[:, b_idx] * dot if bw is not None else (gw[b_idx] * dot if gw is not None else dot)
                    elif shared:
                        dot = (qb.to(bb.dtype) @ bb.T).float() * nb[None]
                        contrib = bw[:, b_idx : b_idx + 1] * dot if bw is not None else (gw[b_idx] * dot if gw is not None else dot)
                    else:
                        dot = torch.einsum("ub,ucb->uc", qb.to(bb.dtype), bb).float() * nb
                        contrib = bw[:, b_idx : b_idx + 1] * dot if bw is not None else (gw[b_idx] * dot if gw is not None else dot)
                    if bank_dots is not None:
                        bank_dots.append(dot)
                    acc = contrib if acc is None else (acc + contrib)
                terms["bit"] = scale * inv_nb * acc
                if bank_dots is not None:
                    while len(bank_dots) < len(BANKS7):
                        bank_dots.append(torch.zeros_like(bank_dots[0]))
                    terms["bit_banks"] = torch.stack(bank_dots, dim=-1)
            else:
                logits = F.normalize(ev, dim=-1)
                norm = bits.sum(-1, dtype=torch.float32).clamp(min=1).rsqrt()
                if pairs:
                    terms["bit"] = scale * (logits.to(bits.dtype) * bits).sum(-1).float() * norm
                elif shared:
                    terms["bit"] = scale * (logits.to(bits.dtype) @ bits.T).float() * norm[None]
                else:
                    terms["bit"] = scale * torch.einsum("ub,ucb->uc", logits.to(bits.dtype), bits).float() * norm
                if return_banks:
                    terms["bit_banks"] = torch.zeros((*terms["bit"].shape, len(BANKS7)), device=bits.device, dtype=torch.float32)
        if getattr(self.cfg, "bit_joint_d", 0):
            z_s = u["jcov"][bags] if bags is not None else u["jcov"]
            if zm_in is None:
                b_in = bits if torch.is_autocast_enabled(bits.device.type) else bits.to(self.mol_joint.fc_in.weight.dtype)
                z_m = self.mol_joint(b_in)
            else:
                z_m = zm_in
            if cache_out is not None:
                cache_out["zm"] = z_m
            js = self.jcov_scale()
            if pairs:
                terms["jcov"] = js * (z_s.float() * z_m).sum(-1)
            elif shared:
                terms["jcov"] = js * (z_s.float() @ z_m.T)
            else:
                terms["jcov"] = js * torch.einsum("ud,ucd->uc", z_s.float(), z_m)
        return terms

    def stage1(self, u: dict[str, torch.Tensor], mol: torch.Tensor | None, words: torch.Tensor | None,
               formula: torch.Tensor | None, ppm: torch.Tensor | None,
               cache_out: dict[str, torch.Tensor] | None = None,
               bits_in: torch.Tensor | None = None,
               zm_in: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if mol is not None:
            shared = mol.dim() == 2
        elif bits_in is not None:
            shared = bits_in.dim() == 2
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
        if (self.cfg.bits or getattr(self.cfg, "bit_joint_d", 0)) and (words is not None or bits_in is not None):
            terms |= self.stage1_bits_and_jcov(u, words, bits_in=bits_in, zm_in=zm_in, cache_out=cache_out)
        if self.cfg.formula and formula is not None:
            f = formula[None] if shared else formula
            terms["formula"] = self.formula_w() * self.formula.loglik(u["formula"][:, None], f)
            if getattr(self.cfg, "iso_physics", False):
                terms["iso"] = self.iso_w() * self.iso_loglik(u["obs_iso"][:, None], f)
            terms["mass"] = self.mass_term(ppm)
        return terms

    def _cross_bit_summary(self, u: dict[str, torch.Tensor], pair_bits: torch.Tensor,
                           pair_unit: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(pair_bits.device.type, enabled=False):
            ev_u = u.get("bit_query", u["bits"]).detach()
            bits_u = u["bits"].detach()
            feats: list[torch.Tensor] = []
            tot_c = torch.zeros(pair_bits.shape[0], device=pair_bits.device, dtype=torch.float32)
            tot_p = torch.zeros(pair_bits.shape[0], device=pair_bits.device, dtype=torch.float32)
            for a, e in self.banks:
                ev_b = ev_u[:, a:e][pair_unit].float()
                pr_b = torch.sigmoid(bits_u[:, a:e][pair_unit].float())
                cb = pair_bits[:, a:e].float()
                c_sum = cb.sum(-1)
                p_sum = pr_b.sum(-1)
                tot_c = tot_c + c_sum
                tot_p = tot_p + p_sum
                qb = F.normalize(ev_b, dim=-1)
                cos_b = (qb * cb).sum(-1) * c_sum.clamp(min=1.0).rsqrt()
                nb_b = ((ev_b.clamp(-NB_LOGIT_CLAMP, NB_LOGIT_CLAMP) * cb).sum(-1) / c_sum.clamp(min=1.0)) * 0.25
                pc = (pr_b * cb).sum(-1)
                prec_b = pc / c_sum.clamp(min=1.0)
                rec_b = pc / p_sum.clamp(min=1e-3)
                feats.extend((cos_b, nb_b, prec_b, rec_b))
            feats.append(torch.log1p(tot_c) / 7.0)
            feats.append(torch.log1p(tot_p) / 7.0)
            return torch.stack(feats, dim=-1)

    def cross_logits(
        self,
        x: torch.Tensor,
        v: dict[str, torch.Tensor],
        states: torch.Tensor,
        valid: torch.Tensor,
        pair_unit: torch.Tensor,
        pair_mol: torch.Tensor,
        u: dict[str, torch.Tensor] | None = None,
        pair_bits: torch.Tensor | None = None,
        *,
        return_physics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        q = x[v["x_tok"].long()][pair_unit]
        frag = v["x_frag"] if self.cfg.fragment_cuts else None
        fstat = v["x_fstat"].float() if self.cfg.fragment_cuts else None
        curve = v["x_curve"][pair_unit] if getattr(self.cfg, "cross_curve", False) else None
        queries = self.cross.queries(q, v["x_ann"], frag, fstat, curve=curve)
        del q
        Lq = queries.shape[1]
        x_valid = torch.arange(Lq, device=queries.device) < v["x_len"].long()[pair_unit][:, None]
        atoms = fragment_atoms(v["x_fmask"]) if self.cfg.fragment_cuts else None
        core = fragment_atoms(v["x_fcore"]) if (self.cfg.fragment_cuts and self.cfg.cross_physics) else None
        st = states[pair_mol]
        va = valid[pair_mol]
        physics = None
        if self.cfg.cross_physics:
            physics = {
                "core": core,
                "frag": v["x_frag"],
                "fstat": fstat,
                "ann_matched": v["x_ann"][..., A_MATCHED] > 0,
                "inten": v["tok_int"][v["x_tok"].long()][pair_unit],
            }
            if getattr(self.cfg, "cross_bit_summary", False):
                assert u is not None
                assert pair_bits is not None or v["words"].shape[0] == states.shape[0]
                pb = unpack_bits(v["words"][pair_mol]) if pair_bits is None else pair_bits
                physics["bit_summary"] = self._cross_bit_summary(u, pb, pair_unit)
        buckets = getattr(self.cfg, "cross_buckets", ())
        if self.training and buckets and sum(b[0] for b in buckets) == queries.shape[0]:
            parts = []
            off = 0
            for count, kt_b in buckets:
                end = off + count
                sl = slice(off, end)
                kt_c = min(kt_b, st.shape[1])
                p_sub = None
                if physics is not None:
                    p_sub = {
                        "core": None if physics["core"] is None else physics["core"][sl, :, : kt_c - 1],
                        "frag": physics["frag"][sl],
                        "fstat": physics["fstat"][sl],
                        "ann_matched": physics["ann_matched"][sl],
                        "inten": physics["inten"][sl],
                    }
                    if "bit_summary" in physics:
                        p_sub["bit_summary"] = physics["bit_summary"][sl]
                parts.append(
                    self.cross(
                        queries[sl], x_valid[sl], st[sl, :kt_c], va[sl, :kt_c],
                        None if atoms is None else atoms[sl, :, : kt_c - 1],
                        physics=p_sub,
                    )
                )
                off = end
            return torch.cat(parts, dim=0)
        kt = self.cfg.cross_tokens
        if self.training and kt < st.shape[1]:
            st = st[:, :kt]
            va = va[:, :kt]
            if atoms is not None:
                atoms = atoms[:, :, : kt - 1]
            if physics is not None and physics["core"] is not None:
                physics["core"] = physics["core"][:, :, : kt - 1]
        elif not self.training and not torch.compiler.is_compiling() and va.numel() > 0:
            max_k = int(va.sum(-1).max().item())
            kt_d = min(st.shape[1], max(2, ((max_k + 7) // 8) * 8))
            if kt_d < st.shape[1]:
                st = st[:, :kt_d]
                va = va[:, :kt_d]
                if atoms is not None:
                    atoms = atoms[:, :, : kt_d - 1]
                if physics is not None and physics["core"] is not None:
                    physics["core"] = physics["core"][:, :, : kt_d - 1]
        return self.cross(queries, x_valid, st, va, atoms, physics=physics, return_physics=return_physics)


def unpack_bits(words: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    b = words.contiguous().view(torch.uint8)
    shift = torch.arange(8, device=words.device, dtype=torch.uint8)
    bits = (b[..., None] >> shift) & 1
    if dtype is None:
        if torch.is_autocast_enabled(words.device.type):
            dtype = torch.get_autocast_dtype(words.device.type)
        elif words.device.type == "cuda":
            dtype = casmi_device.amp_dtype(words.device)
        else:
            dtype = torch.float32
    return bits.flatten(-2).to(dtype)


assert WORDS * 64 == BITS
assert WORDS_COUNT * 64 == BITS_COUNT
