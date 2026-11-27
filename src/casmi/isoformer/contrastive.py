"""Donor-centred contrastive Spectrum <-> Structure Dual-Encoder head for `IsoFormer-E2E`.

Gives `IsoFormer-E2E` a native cleavage-free (zero `MAX_K=3` / `MAX_FRAGMENTS` cliff!) global & substructure
similarity channel directly coupling `Q_bag` peak representations (`z_spec`) with live `MoleculeEncoder`
atom + global representations (`z_mol`):
  - Multi-head attention pooling over `q_peak` `(B_q, P, d)` -> L2-normalized `z_spec (B_q, d_con)`.
  - Multi-head attention pooling over heavy atoms `mol_tokens[:, 1:, :]` + `glob` -> L2-normalized `z_mol (M, d_con)`.
  - Cosine similarity `s_con(q, c) = <z_spec(q), z_mol(c)> in [-1, 1]`, plus `ctx_mask`-only relative gaps
    (`ctx_gap`, same-formula `ctx_fgap`) projected zero-init into `pooled`, a zero-init scaled direct logit skip
    `r_con`, and a zero-init C3 absence delta into `absent_head`.
  - Supervised via S2 donor-centred `isoformer_loss` (+ `truth_gauge`) and S3 present-bag CE with decoupled
    temperature `tau_con = exp(log_tau_con)` (init `10.0`), eliminating both `ll_weighted` gradient starvation
    and per-bit `Spec2FP` structural-prior drift.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

CON_FEAT_DIM = 4  # cos_sim, ctx_gap, ctx_fgap, top1_ctx_sim
CON_ABSENT_DIM = 3  # top1_ctx_sim, top3_mean_ctx_sim, ctx_sim_gap_top1_vs_top2


class MolContrastiveOut(NamedTuple):
    pooled_delta: torch.Tensor  # (B_q, K, d_model) zero-init residual into pooled
    s_con: torch.Tensor  # (B_q, K) float32 raw cosine similarity in [-1, 1] (for aux CE + S2 donor-centred loss)
    r_con: torch.Tensor  # (B_q, K) float32 zero-init scaled direct logit skip into r_iso
    absent_delta: torch.Tensor | None  # optional (B_q,) zero-init C3 delta on z_absent
    s_con_perm: torch.Tensor | None = None  # optional (B_q, K) training-only cross-bag rolled-spectrum cosine


class MolContrastiveHead(nn.Module):
    """Cleavage-free contrastive Spectrum <-> Graph dual-encoder head with zero-init outputs."""

    def __init__(
        self,
        d_model: int,
        d_mol: int,
        d_con: int = 256,
        pool_heads: int = 4,
        *,
        d_spec: int = 0,
        use_absent: bool = True,
        use_count_fp: bool = False,
        fp_dim: int = 7168,
        fp_dropout: float = 0.25,
        fp_hidden: int = 0,
        fp_mlp_dropout: float = 0.0,
        con_zero_init_mol: bool = False,
        con_init_scale: float = 0.0,
    ):
        super().__init__()
        ds = d_spec if d_spec > 0 else d_model
        self.d_spec = ds
        self.d_con = d_con
        self.pool_heads = pool_heads
        self.use_count_fp = use_count_fp
        self.fp_dim = fp_dim
        self.fp_dropout = float(fp_dropout)
        self.fp_hidden = int(fp_hidden)
        self.fp_mlp_dropout = float(fp_mlp_dropout)

        # Spectrum multi-head attention pooling over q_peak + q_sum -> z_spec
        self.spec_pool_q = nn.Linear(ds, pool_heads)
        self.spec_pool_v = nn.Linear(ds, ds)
        self.spec_proj = nn.Sequential(
            nn.LayerNorm(2 * ds),
            nn.Linear(2 * ds, d_con),
            nn.GELU(),
            nn.Linear(d_con, d_con, bias=False),
        )

        # Molecule multi-head attention pooling over heavy atoms + glob -> z_mol
        self.mol_pool_q = nn.Linear(d_mol, pool_heads)
        self.mol_pool_v = nn.Linear(d_mol, d_mol)
        self.mol_proj = nn.Sequential(
            nn.LayerNorm(2 * d_mol),
            nn.Linear(2 * d_mol, d_con),
            nn.GELU(),
            nn.Linear(d_con, d_con, bias=False),
        )
        if con_zero_init_mol:
            nn.init.zeros_(self.mol_proj[-1].weight)

        # Optional 7,168-dim CountFP (Morgan r<=3 + AtomPair + TopologicalTorsion) tower
        # Fused directly into z_mol before L2-normalization; regularized via feature dropout + S2 donor-centring!
        self.fp_emb: nn.Embedding | None = None
        self.fp_proj: nn.Sequential | None = None
        self.fp_mlp: nn.Sequential | None = None
        if use_count_fp:
            with torch.random.fork_rng(devices=[]):
                if self.fp_hidden > 0:
                    # High-capacity deterministic bf16 dense-GEMM MLP matching S1-P capacity (zero atomic scatter!)
                    h_fp = self.fp_hidden
                    layers: list[nn.Module] = [nn.Linear(fp_dim, h_fp), nn.LayerNorm(h_fp), nn.GELU()]
                    if self.fp_mlp_dropout > 0.0:
                        layers.append(nn.Dropout(self.fp_mlp_dropout))
                    layers.extend([nn.Linear(h_fp, h_fp), nn.LayerNorm(h_fp), nn.GELU()])
                    if self.fp_mlp_dropout > 0.0:
                        layers.append(nn.Dropout(self.fp_mlp_dropout))
                    layers.append(nn.Linear(h_fp, d_con, bias=False))
                    self.fp_mlp = nn.Sequential(*layers)
                else:
                    self.fp_emb = nn.Embedding(fp_dim, d_con)
                    nn.init.normal_(self.fp_emb.weight, mean=0.0, std=0.02)
                    self.fp_proj = nn.Sequential(
                        nn.LayerNorm(d_con),
                        nn.Linear(d_con, d_con),
                        nn.GELU(),
                        nn.Linear(d_con, d_con, bias=False),
                    )
                    nn.init.normal_(self.fp_proj[-1].weight, mean=0.0, std=0.02)

        # Zero-init injection into pooled
        self.feat_to_pooled = nn.Sequential(
            nn.Linear(CON_FEAT_DIM, 64),
            nn.GELU(),
            nn.Linear(64, d_model, bias=False),
        )
        nn.init.zeros_(self.feat_to_pooled[-1].weight)

        # Scaled direct skip + decoupled contrastive temperature (init tau = 10.0), tagged scalar for 10x LR group
        self.direct_con_scale = nn.Parameter(torch.full((), float(con_init_scale)))
        self.direct_con_scale.scalar = True
        self.log_tau_con = nn.Parameter(torch.full((), math.log(10.0)))
        self.log_tau_con.scalar = True

        # Zero-init C3 absence delta from best-in-ctx contrastive fit
        self.absent_con_head = (
            nn.Sequential(nn.Linear(CON_ABSENT_DIM, 32), nn.GELU(), nn.Linear(32, 1)) if use_absent else None
        )
        if self.absent_con_head is not None:
            nn.init.zeros_(self.absent_con_head[-1].weight)
            nn.init.zeros_(self.absent_con_head[-1].bias)

        outs: list[nn.Linear] = [self.feat_to_pooled[-1]]
        if self.absent_con_head is not None:
            outs.append(self.absent_con_head[-1])
        self.output_layers: tuple[nn.Linear, ...] = tuple(outs)

    def _pool_tokens(
        self, x: torch.Tensor, valid: torch.Tensor, q_lin: nn.Linear, v_lin: nn.Linear
    ) -> torch.Tensor:
        """Multi-head attention pool `(N, L, D)` over `valid (N, L)` -> `(N, D)` in fp32."""
        N, L, D = x.shape
        H = self.pool_heads
        hd = D // H
        logits = q_lin(x).float().masked_fill(~valid[..., None], -1e9)  # (N, L, H)
        attn = torch.softmax(logits, dim=1) * valid[..., None].float()
        val = v_lin(x).float().view(N, L, H, hd)
        return (attn[..., None] * val).sum(dim=1).reshape(N, D)

    def encode_spec(
        self, q_peak: torch.Tensor, q_sum: torch.Tensor, peak_valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode query peak states -> `(z_spec_unit, raw_spec)` in fp32."""
        with torch.autocast(q_peak.device.type, enabled=False):
            q_pf = q_peak.float()
            spec_pool = self._pool_tokens(q_pf, peak_valid, self.spec_pool_q, self.spec_pool_v)
            raw = self.spec_proj(torch.cat([spec_pool, q_sum.float()], dim=-1))
            return F.normalize(raw, dim=-1, eps=1e-6), raw

    def encode_fp(
        self,
        fp_idx: torch.Tensor,
        fp_val: torch.Tensor,
        fp_off: torch.Tensor,
        n_mols: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode CSR CountFP `(n_fp_mols,)` -> `(fp_delta, has_fp)` (supports both dense-GEMM MLP & legacy embedding_bag)."""
        dev = fp_off.device
        n_fp_mols = min(n_mols, fp_off.shape[0] - 1)
        if n_fp_mols <= 0 or fp_idx.numel() == 0:
            return torch.zeros((max(n_fp_mols, 0), self.d_con), device=dev, dtype=torch.float32), torch.zeros(
                (max(n_fp_mols, 0),), device=dev, dtype=torch.bool
            )
        w_fp = torch.log1p(fp_val.float())
        if self.training and self.fp_dropout > 0.0:
            keep = (torch.rand_like(w_fp) >= self.fp_dropout).float() / (1.0 - self.fp_dropout)
            w_fp = w_fp * keep
        nnz_m = (fp_off[1 : n_fp_mols + 1] - fp_off[:n_fp_mols]).clamp(min=0)
        has_fp = nnz_m > 0
        if self.fp_mlp is not None:
            # Build compact dense (n_fp_mols, fp_dim) matrix with zero GPU->CPU sync when full CSR is passed
            exact_full = n_fp_mols == fp_off.shape[0] - 1
            out_sz = int(fp_idx.shape[0]) if exact_full else None
            row_ids = torch.repeat_interleave(
                torch.arange(n_fp_mols, device=dev, dtype=torch.long), nnz_m, output_size=out_sz
            )
            n_use = row_ids.shape[0]
            dense = torch.zeros((n_fp_mols, self.fp_dim), device=dev, dtype=torch.float32)
            dense.index_put_(
                (row_ids, fp_idx[:n_use].long().clamp(0, self.fp_dim - 1)), w_fp[:n_use], accumulate=True
            )
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                fp_delta = self.fp_mlp(dense).float() * has_fp[:, None].float()
            return fp_delta, has_fp
        assert self.fp_emb is not None and self.fp_proj is not None
        offsets = fp_off[:n_fp_mols].long()
        x_fp = F.embedding_bag(
            fp_idx.long().clamp(0, self.fp_dim - 1),
            self.fp_emb.weight.float(),
            offsets=offsets,
            mode="sum",
            per_sample_weights=w_fp,
        )
        # Normalize by sqrt(nnz) so heavy NPs and small molecules enter LayerNorm at matched variance
        x_fp = x_fp / nnz_m.float().clamp(min=1.0).sqrt()[:, None]
        fp_delta = self.fp_proj(x_fp) * has_fp[:, None].float()
        return fp_delta, has_fp

    def forward(
        self,
        q_peak: torch.Tensor,  # (B_q, P, d_spec)
        q_sum: torch.Tensor,  # (B_q, d_spec)
        peak_valid: torch.Tensor,  # (B_q, P) bool
        mol_tokens: torch.Tensor,  # (M, A_batch, d_mol) [glob, atom_1..atom_A]
        mol_valid: torch.Tensor,  # (M, A_batch) bool
        cand_mol: torch.Tensor,  # (B_q, K) int64
        cand_valid: torch.Tensor,  # (B_q, K) bool
        ctx_mask: torch.Tensor,  # (B_q, K) bool
        cand_formula_id: torch.Tensor | None = None,  # optional (B_q, K) int64
        fp_idx: torch.Tensor | None = None,  # optional (nnz,) int32/int64 CountFP feature indices
        fp_val: torch.Tensor | None = None,  # optional (nnz,) uint8/float32 CountFP counts
        fp_off: torch.Tensor | None = None,  # optional (M + 1,) int64 CSR offsets
    ) -> MolContrastiveOut:
        dev = q_peak.device
        B_q, K = cand_mol.shape
        M = mol_tokens.shape[0]
        with torch.autocast(dev.type, enabled=False):
            # 1. Spectrum embedding z_spec: (B_q, d_con)
            z_spec, _ = self.encode_spec(q_peak, q_sum, peak_valid)

            # 2. O(M) Molecule embedding z_mol: (M, d_con)
            mt_f = mol_tokens.float()
            glob_m = mt_f[:, 0, :]
            if mt_f.shape[1] > 1:
                atom_m = mt_f[:, 1:, :]
                atom_v = mol_valid[:, 1:]
                # Fallback to glob if a degenerate molecule has 0 valid heavy atoms
                has_atom = atom_v.any(dim=1)
                mol_pool = self._pool_tokens(atom_m, atom_v, self.mol_pool_q, self.mol_pool_v)
                mol_pool = torch.where(has_atom[:, None], mol_pool, glob_m)
            else:
                mol_pool = glob_m
            mol_raw = self.mol_proj(torch.cat([mol_pool, glob_m], dim=-1))
            if (self.fp_mlp is not None or self.fp_emb is not None) and fp_idx is not None and fp_val is not None and fp_off is not None:
                n_fp_mols = min(M, fp_off.shape[0] - 1)
                if n_fp_mols > 0 and fp_idx.numel() > 0:
                    fp_delta, _ = self.encode_fp(fp_idx, fp_val, fp_off, n_fp_mols)
                    if n_fp_mols < M:
                        mol_raw = mol_raw.clone()
                        mol_raw[:n_fp_mols] = mol_raw[:n_fp_mols] + fp_delta
                    else:
                        mol_raw = mol_raw + fp_delta
            z_mol = F.normalize(mol_raw, dim=-1, eps=1e-6)

            # 3. Cosine similarity (B_q, K) + training-only cross-bag permuted-spectrum cosine (0.02ms anti-prior probe)
            cm = cand_mol.clamp(0, M - 1)
            z_cand = F.embedding(cm, z_mol)  # (B_q, K, d_con)
            cv_f = cand_valid.float()
            s_con = (z_spec[:, None, :] * z_cand).sum(dim=-1).clamp(-1.0, 1.0) * cv_f
            s_con_perm = (
                (torch.roll(z_spec, shifts=1, dims=0)[:, None, :] * z_cand).sum(dim=-1).clamp(-1.0, 1.0) * cv_f
                if self.training and B_q >= 2
                else None
            )

            # 4. Context-only relative margins (K-equivariant, tail-decoy immune!)
            ctx_ok = ctx_mask & cand_valid
            has_ctx = ctx_ok.any(dim=1, keepdim=True)
            ctx_best = torch.where(ctx_ok, s_con, torch.full_like(s_con, -2.0)).amax(dim=1, keepdim=True)
            ctx_gap = torch.where(cand_valid & has_ctx, s_con - ctx_best, 0.0)

            if cand_formula_id is not None:
                vf = cand_formula_id >= 0
                same_f = (cand_formula_id[:, :, None] == cand_formula_id[:, None, :]) & vf[:, :, None] & vf[:, None, :]
                sf_ctx = same_f & ctx_ok[:, None, :]
                has_sf = sf_ctx.any(dim=2)
                sf_best = torch.where(sf_ctx, s_con[:, None, :], torch.full((1, 1, 1), -2.0, device=dev)).amax(dim=2)
                ctx_fgap = torch.where(cand_valid & has_sf, s_con - sf_best, 0.0)
            else:
                ctx_fgap = ctx_gap

            top_sim_exp = torch.where(has_ctx, ctx_best, torch.zeros_like(ctx_best)).expand(B_q, K) * cv_f
            feat = torch.stack([s_con, ctx_gap, ctx_fgap, top_sim_exp], dim=-1) * cv_f[..., None]
            pooled_delta = self.feat_to_pooled(feat) * cv_f[..., None]

            tau_det = torch.exp(self.log_tau_con.detach().float().clamp(0.0, 3.5))
            # `tau_det` (~10) already sets logit units; avoid 5x double-multiplication (`50x-165x`) on AdamW scalar!
            r_con = (self.direct_con_scale.float() * tau_det * s_con) * cv_f

            absent_delta = None
            if self.absent_con_head is not None:
                masked_s = torch.where(ctx_ok, s_con, torch.full_like(s_con, -2.0))
                k3 = min(3, K)
                top3 = masked_s.topk(k3, dim=1).values
                top1 = top3[:, 0]
                n_ctx = ctx_ok.sum(dim=1).clamp(min=1)
                valid_k = torch.arange(k3, device=dev)[None, :] < n_ctx[:, None]
                top3_mean = torch.where(valid_k, top3, 0.0).sum(dim=1) / valid_k.float().sum(dim=1).clamp(min=1.0)
                gap12 = (top3[:, 0] - top3[:, 1]) if k3 >= 2 else torch.zeros_like(top1)
                gap12 = torch.where(n_ctx >= 2, gap12, torch.zeros_like(gap12))
                abs_in = torch.stack([top1, top3_mean, gap12], dim=-1)
                has_q = ctx_ok.any(dim=1)
                absent_delta = torch.where(has_q, self.absent_con_head(abs_in).squeeze(-1), torch.zeros(B_q, device=dev))

        return MolContrastiveOut(
            pooled_delta=pooled_delta, s_con=s_con, r_con=r_con, absent_delta=absent_delta, s_con_perm=s_con_perm
        )
