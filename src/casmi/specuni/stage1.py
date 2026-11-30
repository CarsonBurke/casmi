"""SpecUni-Stage1: 0%-CE-hardened, multi-scan (s_max=12) pure-graph Stage-1 retrieval bi-encoder.

Warm-starts directly from domain-free `SpecUni v3` (`runs/specuni/v3_rag6ep/ema_stage2b.pt`):
  - Query encoder: `MultiScanBagEncoder` (6L d=384, s_max=12, p_max=160, stepped flag, soft <1% grass,
    candidate-independent dead-scan veto, 50% CE dropout during training) -> L2-normalized `z_q (D=256)`.
  - Molecule encoder: pure-graph 6L `MoleculeEncoder` (d=256, 8 heads, ZERO CountFP, ZERO pc_sids,
    ZERO domain_id/lib_id) with global + heavy-atom mean readout -> L2-normalized `z_m (D=256)`.

Trains on strictly V4 zero-exposure 10-ppm DB hard negatives (`mined + foreign + hard + same-formula DB`)
with instrument-rebalanced sampling (`1.4x QTOF / 1.25x Orbitrap & ITFT / 0.85x timsTOF/E180`) and
explicit SwapGuard regularization (within-candidate-set permuted-spectrum variance penalty + batch
zero-mean `z_q` centering) so `NP500 table_perm <= 0.100` and `median_rho <= 0.25`.

Subcommands:
  prepare : Build V4-clean graph-only compact store + CSR plan (CPU via cpujob, ~1 min).
  train   : Profile (`--profile-steps 30`) or train `SpecUni-Stage1` (GPU via snap_submit/gpuscope).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import mmap
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

from casmi.cache import release_random
from casmi.forward.model import ForwardConfig
from casmi.forward.model import MoleculeEncoder as GraphEncoder
from casmi.inverse.data import pack_first_fit
from casmi.inverse.store import MoleculePart, SpectrumPart, _NpyStream
from casmi.molgraph import (
    GraphStore,
    graph_cache,
    graph_fields,
    graph_pairs,
    pack_graphs,
    reset_graphs,
)
from casmi.optim import Muon
from casmi.spectra import MAX_CE_VALUES, SpectrumStore
from casmi.training import EMA, device_lrs, set_lr_scale
from casmi.treecross.bienc import _build_strict_v4_blocked
from casmi.treecross.data import (
    DEFAULT_MOLS0,
    DEFAULT_SPECTRA_PART,
    _scan_energy_features,
    _str_hashes,
)
from casmi.treecross.model import (
    MultiScanBagEncoder,
    TreeCrossConfig,
    _apply_soft_grass_and_energy,
)
from casmi.usage import Scope

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SPECUNI_WARM_CKPT = ROOT / "runs/specuni/v3_rag6ep/ema_stage2b.pt"

# Instrument sampling weights (applied ONLY to training sampling probabilities; ZERO domain_id inputs to model!)
STAGE1_DOMAIN_WEIGHTS: dict[str, float] = {
    "qtof": 1.40,
    "orbitrap": 1.25,
    "itft": 1.25,
    "timstof": 0.85,
}


@dataclass
class SpecUniStage1Config:
    """Architecture configuration for SpecUni-Stage1 pure-graph bi-encoder (~17M params)."""

    # Query encoder (matches SpecUni v3 MultiScanBagEncoder)
    d_spec: int = 384
    spec_layers: int = 6
    spec_heads: int = 8
    spec_ffn_mult: int = 4
    n_fourier: int = 64
    n_adducts: int = 32
    p_max: int = 160
    s_max: int = 12
    use_stepped_flag: bool = True
    use_dead_scan_veto: bool = True
    cross_grass_tau: float = 0.01

    # Molecule encoder (matches SpecUni v3 pure-graph forward_v5.mol)
    d_mol: int = 256
    mol_layers: int = 6
    mol_heads: int = 8
    mol_ffn_mult: int = 4

    # Shared L2-normalized retrieval embedding dimension
    d_embed: int = 256
    dropout: float = 0.10
    init_tau: float = 16.0
    max_tau: float = 32.0

    def to_treecross_config(self) -> TreeCrossConfig:
        return TreeCrossConfig(
            d_spec=self.d_spec,
            spec_layers=self.spec_layers,
            spec_heads=self.spec_heads,
            spec_ffn_mult=self.spec_ffn_mult,
            n_fourier=self.n_fourier,
            n_adducts=self.n_adducts,
            p_max=self.p_max,
            s_max=self.s_max,
            use_stepped_flag=self.use_stepped_flag,
            d_mol=self.d_mol,
            mol_layers=self.mol_layers,
            mol_heads=self.mol_heads,
            mol_ffn_mult=self.mol_ffn_mult,
            d_embed=512,  # matches SpecUni v3's spec.embed_out (512, 1536) for 100% weight reuse
            dropout=self.dropout,
        )


def _apply_stage1_dead_scan_veto(
    w: torch.Tensor,
    peak_valid: torch.Tensor,
    scan_idx: torch.Tensor,
    s_valid: torch.Tensor,
    s_energy: torch.Tensor,
    *,
    min_peaks: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Candidate-independent dead-scan veto: drop empty/1-peak scans when >=1 richer scan exists."""
    S = s_valid.shape[1]
    dev = w.device
    si = scan_idx.clamp(0, S - 1)
    ar_s = torch.arange(S, device=dev)
    in_s = peak_valid[:, :, None] & (si[:, :, None] == ar_s[None, None, :])
    pk_cnt = (in_s & (w[:, :, None] > 0.0)).sum(dim=1)  # (B, S)
    good = s_valid & (pk_cnt >= int(min_peaks))
    has_good = good.any(dim=1, keepdim=True)  # (B, 1)
    keep_s = torch.where(has_good, good, s_valid)
    keep_p = peak_valid & keep_s.gather(1, si)
    s_energy_out = s_energy * keep_s[..., None].to(s_energy.dtype)
    return keep_p, keep_s, s_energy_out


class SpecUniStage1BiEncoder(nn.Module):
    """Pure-graph, multi-scan (s_max=12), 0%-CE-hardened Stage-1 retrieval bi-encoder."""

    def __init__(self, cfg: SpecUniStage1Config):
        super().__init__()
        self.cfg = cfg
        self.spec = MultiScanBagEncoder(cfg.to_treecross_config())
        self.spec_proj = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, cfg.d_embed),
        )
        self.mol = GraphEncoder(
            ForwardConfig(
                d_model=cfg.d_mol,
                n_layers=cfg.mol_layers,
                n_heads=cfg.mol_heads,
                ffn_mult=cfg.mol_ffn_mult,
                dropout=cfg.dropout,
                qk_norm=True,
                zero_init=True,
                relu2=True,
            ),
            global_input=False,
        )
        self.mol_readout = nn.Sequential(
            nn.LayerNorm(2 * cfg.d_mol),
            nn.Linear(2 * cfg.d_mol, cfg.d_mol),
            nn.SiLU(),
            nn.Linear(cfg.d_mol, cfg.d_embed),
        )
        nn.init.normal_(self.mol_readout[-1].weight, std=0.02)
        nn.init.zeros_(self.mol_readout[-1].bias)
        self.mol_glob_proj = nn.Linear(cfg.d_mol, cfg.d_embed)
        if cfg.d_mol == cfg.d_embed:
            nn.init.eye_(self.mol_glob_proj.weight)
            nn.init.zeros_(self.mol_glob_proj.bias)
        self.log_tau = nn.Parameter(torch.tensor(math.log(cfg.init_tau), dtype=torch.float32))

    def load_from_specuni_state(self, state_dict: dict[str, torch.Tensor]) -> dict[str, int]:
        """Warm-start `spec.*` and `mol.*` strictly from a `SpecUni` checkpoint (`ema_stage2b.pt`)."""
        mapped: dict[str, torch.Tensor] = {}
        n_spec = 0
        n_mol = 0
        for k, v in state_dict.items():
            if k.startswith("spec."):
                mapped[k] = v
                n_spec += 1
            elif k.startswith("forward_v5.mol."):
                mapped["mol." + k[len("forward_v5.mol.") :]] = v
                n_mol += 1
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        allowed_missing_prefixes = ("spec_proj.", "mol_readout.", "mol_glob_proj.", "log_tau")
        bad_missing = [k for k in missing if not k.startswith(allowed_missing_prefixes)]
        if bad_missing or unexpected or n_spec == 0 or n_mol == 0:
            raise RuntimeError(
                f"SpecUni warm-start mismatch: n_spec={n_spec} n_mol={n_mol} "
                f"bad_missing={bad_missing} unexpected={unexpected}"
            )
        return {"n_spec_tensors": n_spec, "n_mol_tensors": n_mol}

    def encode_spec(
        self,
        mz: torch.Tensor,
        pmz: torch.Tensor,
        w: torch.Tensor,
        valid: torch.Tensor,
        scan_idx: torch.Tensor,
        adduct: torch.Tensor,
        polarity: torch.Tensor,
        ce: torch.Tensor,
        s_valid: torch.Tensor,
        s_add: torch.Tensor,
        s_pol: torch.Tensor,
        s_ce: torch.Tensor,
        s_energy: torch.Tensor,
    ) -> torch.Tensor:
        w_in = w
        pv_in = valid
        sv_in = s_valid
        se_in = s_energy
        if self.cfg.cross_grass_tau > 0.0:
            w_in, se_in = _apply_soft_grass_and_energy(
                mz, pmz, w_in, pv_in, scan_idx, sv_in, self.cfg.cross_grass_tau
            )
        if self.cfg.use_dead_scan_veto:
            pv_in, sv_in, se_in = _apply_stage1_dead_scan_veto(w_in, pv_in, scan_idx, sv_in, se_in)
        _, z512, _, _, _ = self.spec(
            mz, pmz, w_in, pv_in, scan_idx, adduct, polarity, ce, sv_in, s_add, s_pol, s_ce, se_in
        )
        with torch.autocast(mz.device.type, enabled=False):
            return F.normalize(self.spec_proj(z512.float()), dim=-1, eps=1e-6)

    def encode_mol_graph(
        self,
        g_feat: torch.Tensor,
        g_kind: torch.Tensor,
        g_mol: torch.Tensor,
        g_bond_pos: torch.Tensor,
        g_bond: torch.Tensor,
        g_mol_tok: torch.Tensor,
    ) -> torch.Tensor:
        """Static-shape pure-graph encoder pass (`torch.compile(fullgraph=True)` compatible)."""
        pair = graph_pairs({"g_bond_pos": g_bond_pos, "g_bond": g_bond, "g_kind": g_kind, "g_mol": g_mol}).long()
        M_cap = g_mol_tok.shape[0]
        tok_h, glob = self.mol(g_feat.long(), g_kind.long(), pair, g_mol_tok.long())
        # Mean-pool heavy-atom states (g_kind == 2) per molecule slot
        is_atom = (g_kind == 2).to(tok_h.dtype)
        mol_idx = g_mol.long().clamp(0, M_cap - 1)
        atom_sum = torch.zeros((M_cap, tok_h.shape[-1]), dtype=tok_h.dtype, device=tok_h.device)
        atom_sum.index_add_(0, mol_idx, tok_h * is_atom[:, None])
        atom_cnt = torch.zeros((M_cap,), dtype=tok_h.dtype, device=tok_h.device)
        atom_cnt.index_add_(0, mol_idx, is_atom)
        atom_mean = atom_sum / atom_cnt.clamp(min=1.0)[:, None]
        fused = self.mol_glob_proj(glob) + self.mol_readout(torch.cat([glob, atom_mean], dim=-1))
        return fused

    def encode_mol(
        self,
        g_feat: torch.Tensor,
        g_kind: torch.Tensor,
        g_mol: torch.Tensor,
        g_bond_pos: torch.Tensor,
        g_bond: torch.Tensor,
        g_mol_tok: torch.Tensor,
        n_mols: int,
        *,
        graph_fn=None,
    ) -> torch.Tensor:
        fn = self.encode_mol_graph if graph_fn is None else graph_fn
        h_full = fn(g_feat, g_kind, g_mol, g_bond_pos, g_bond, g_mol_tok)
        h_act = h_full[:n_mols]
        with torch.autocast(g_feat.device.type, enabled=False):
            return F.normalize(h_act.float(), dim=-1, eps=1e-6)

    def tau(self) -> torch.Tensor:
        return torch.exp(self.log_tau.float().clamp(math.log(2.0), math.log(self.cfg.max_tau)))


def compute_stage1_loss(
    z_spec: torch.Tensor,
    z_mol: torch.Tensor,
    cand_slot: torch.Tensor,
    cand_valid: torch.Tensor,
    cand_hash: torch.Tensor,
    mol_hash: torch.Tensor,
    truth_hash: torch.Tensor,
    tau: torch.Tensor,
    *,
    bag_pmz: torch.Tensor | None = None,
    w_local: float = 0.55,
    w_global: float = 0.45,
    w_perm_var: float = 0.20,
    w_spec_mean: float = 2.0,
    w_local_mean: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined 10-ppm hard-DB local CE + global in-batch InfoNCE + mass-conditioned SwapGuard penalties.

    - `w_perm_var`: minimizes within-candidate-set logit variance `Var_k(z_spec_near · c_emb_k * tau)` under
      **same-mass** permuted spectra (neighbors in `bag_pmz`-sorted order when `bag_pmz` is provided),
      directly eliminating mass-conditioned corpus-vs-DB shortcuts (`NP500 table_perm <= 0.100`, `med_rho <= 0.25`).
    - `w_spec_mean`: minimizes `||mean_b(z_spec[b])||^2` globally.
    - `w_local_mean`: minimizes `mean(||mean_{8 mass-neighbors}(z_spec)||^2)` so `E[z_spec | mass] = 0`.
    """
    with torch.autocast(z_spec.device.type, enabled=False):
        zs = z_spec.float()
        zm = z_mol.float()
        B = zs.shape[0]
        N = zm.shape[0]
        t = tau.float()

        # 1. Local (B, 1+K) 10-ppm hard-DB InfoNCE
        c_emb = zm[cand_slot]  # (B, 1+K, D)
        local_cos = torch.einsum("bd,bkd->bk", zs, c_emb)
        local_logits = local_cos * t
        neg_coll = (cand_hash[:, 1:] == truth_hash[:, None]) | (~cand_valid[:, 1:])
        local_mask = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=zs.device), neg_coll], dim=1)
        local_logits_m = local_logits.masked_fill(local_mask, -1e9)
        target_zero = torch.zeros(B, dtype=torch.long, device=zs.device)
        loss_local = F.cross_entropy(local_logits_m, target_zero)
        local_top1 = float((local_logits_m.argmax(dim=-1) == 0).float().mean().item())

        # 2. Global (B, N) in-batch InfoNCE over all unique batch molecules
        glob_cos = zs @ zm.T
        glob_logits = glob_cos * t
        ar_b = torch.arange(B, device=zs.device)
        ar_n = torch.arange(N, device=zs.device)
        is_pos = ar_b[:, None] == ar_n[None, :]
        glob_coll = (mol_hash[None, :] == truth_hash[:, None]) & (~is_pos)
        glob_logits_m = glob_logits.masked_fill(glob_coll, -1e9)
        loss_global = F.cross_entropy(glob_logits_m, ar_b)
        glob_top1 = float((glob_logits_m.argmax(dim=-1) == ar_b).float().mean().item())

        # 3. Mass-conditioned SwapGuard within-candidate-set permuted-spectrum variance penalty
        loss_perm_var = zs.new_zeros(())
        perm_margin = 0.0
        perm_std = 0.0
        order = torch.argsort(bag_pmz.float()) if (bag_pmz is not None and B >= 2) else None
        if w_perm_var > 0.0 and B >= 2:
            if order is not None:
                inv_order = torch.empty_like(order)
                inv_order[order] = ar_b
                shifts = (1, -1) if B >= 4 else (1,)
                pair_specs = [zs[order[torch.roll(ar_b, shifts=sh, dims=0)][inv_order]] for sh in shifts]
                pair_hashes = [truth_hash[order[torch.roll(ar_b, shifts=sh, dims=0)][inv_order]] for sh in shifts]
            else:
                pair_specs = [torch.roll(zs, shifts=1, dims=0)]
                pair_hashes = [torch.roll(truth_hash, shifts=1, dims=0)]

            var_terms = []
            margin_vals = []
            all_valid = ~local_mask
            vf = all_valid.float()
            cnt = vf.sum(dim=-1)
            neg_vf = (~neg_coll).float()
            neg_cnt = neg_vf.sum(dim=-1).clamp(min=1.0)
            for zs_p, th_p in zip(pair_specs, pair_hashes, strict=True):
                roll_ok = (truth_hash != th_p) & (cnt >= 2.0)
                if roll_ok.any():
                    perm_cos = torch.einsum("bd,bkd->bk", zs_p, c_emb)
                    perm_logits = perm_cos * t
                    mean_k = (perm_logits * vf).sum(dim=-1, keepdim=True) / cnt.clamp(min=1.0)[:, None]
                    centered = (perm_logits - mean_k) * vf
                    var_k = (centered * centered).sum(dim=-1) / cnt.clamp(min=1.0)
                    var_terms.append(var_k[roll_ok].mean())
                    neg_mean = (perm_cos[:, 1:] * neg_vf).sum(dim=-1) / neg_cnt
                    margin_vals.append(float((perm_cos[:, 0] - neg_mean)[roll_ok].mean().item()))
            if var_terms:
                loss_perm_var = sum(var_terms) / len(var_terms)
                perm_std = float(torch.sqrt(loss_perm_var.clamp(min=0.0)).item())
                perm_margin = float(sum(margin_vals) / len(margin_vals))

        # 4. Global + local-mass-window spectrum-embedding zero-mean centering
        z_mean = zs.mean(dim=0)
        loss_spec_mean = (z_mean * z_mean).sum()
        loss_local_mean = zs.new_zeros(())
        if w_local_mean > 0.0 and order is not None and B >= 8:
            g_sz = 8
            n_g = B // g_sz
            z_grp = zs[order[: n_g * g_sz]].view(n_g, g_sz, -1).mean(dim=1)
            loss_local_mean = (z_grp * z_grp).sum(dim=-1).mean()

        total = (
            float(w_local) * loss_local
            + float(w_global) * loss_global
            + float(w_perm_var) * loss_perm_var
            + float(w_spec_mean) * loss_spec_mean
            + float(w_local_mean) * loss_local_mean
        )
        off_cos = float(glob_cos[~is_pos].mean().item()) if N > 1 else 0.0
        pos_cos = float(local_cos[:, 0].mean().item())
        metrics = {
            "loss": float(total.item()),
            "l_local": float(loss_local.item()),
            "l_global": float(loss_global.item()),
            "l_perm_var": float(loss_perm_var.item()),
            "l_spec_mean": float(loss_spec_mean.item()),
            "l_local_mean": float(loss_local_mean.item()),
            "top1_loc": local_top1,
            "top1_glob": glob_top1,
            "tau": float(t.item()),
            "pos_cos": pos_cos,
            "off_cos": off_cos,
            "perm_margin": perm_margin,
            "perm_std": perm_std,
            "spec_mean_norm": float(torch.sqrt(loss_spec_mean.clamp(min=0.0)).item()),
        }
        return total, metrics


def _madvise_random(arr: np.ndarray) -> None:
    mm = getattr(arr, "_mmap", None)
    if mm is not None and hasattr(mm, "madvise"):
        with contextlib.suppress(OSError):
            mm.madvise(mmap.MADV_RANDOM)


def prepare_stage1_plan(
    out_dir: Path,
    *,
    root: Path = ROOT,
    spectra_part_dir: Path = DEFAULT_SPECTRA_PART,
    mols0_dir: Path = DEFAULT_MOLS0,
    max_mined: int = 12,
    max_foreign: int = 10,
    max_hard: int = 10,
    max_db_fallback: int = 10,
    heavy_550_boost: float = 1.8,
    heavy_650_boost: float = 2.2,
    minor_owner_boost: float = 1.4,
    minor_adduct_scan_boost: float = 2.0,
    chunk_mols: int = 250_000,
) -> dict:
    """Build V4-clean graph-only compact store + CSR plan with instrument rebalancing (zero RDKit, ~1 min CPU)."""
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gr_dir = out_dir / "graph"
    gr_dir.mkdir(exist_ok=True)

    blocked_keys, blocked_owners, cs_spec_mask, v4_copy_scans, excl_rec = _build_strict_v4_blocked(root)
    blk_df = pl.DataFrame({"key": list(blocked_keys)})
    print(
        f"[prepare] V4 closure: {excl_rec['total_blocked_keys']:,} blocked keys, "
        f"{excl_rec['total_blocked_owners']:,} blocked owners ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    # 1. Clean corpus structures with >=1 clean eligible spectrum
    struct = pl.read_parquet(
        root / "data/corpus/structures.parquet",
        columns=["mol_id", "key", "smiles", "formula", "mass", "libs"],
    )
    n_corpus = struct.height
    m0_rows = np.asarray(MoleculePart.open(Path(mols0_dir)).rows, dtype=np.int64)
    in_m0 = np.zeros(n_corpus, dtype=np.bool_)
    in_m0[m0_rows[(m0_rows >= 0) & (m0_rows < n_corpus)]] = True
    st_clean = struct.filter(
        pl.Series(in_m0) & (~pl.col("mol_id").is_in(list(blocked_owners)))
    ).join(blk_df, on="key", how="anti")
    clean_mids_set = np.sort(st_clean["mol_id"].to_numpy().astype(np.int64))

    sp_part = SpectrumPart.open(spectra_part_dir)
    el_spec = np.asarray(sp_part.spec, dtype=np.int64)
    sp_store = SpectrumStore(root / "data/corpus/spectra_store")
    meta = pl.read_parquet(
        root / "data/corpus/spectra_store/meta.parquet",
        columns=["mol_id", "precursor_mz", "adduct_id", "domain"],
    )
    meta_mol = meta["mol_id"].to_numpy().astype(np.int64)
    el_mol = meta_mol[el_spec]

    in_clean = np.isin(el_mol, clean_mids_set)
    if cs_spec_mask is not None:
        in_clean &= ~cs_spec_mask[el_spec]
    if v4_copy_scans is not None:
        in_clean &= ~np.isin(el_spec, v4_copy_scans)

    p_clean = np.flatnonzero(in_clean).astype(np.int64)
    m_clean = el_mol[p_clean]
    ord_s = np.argsort(m_clean, kind="mergesort")
    p_sorted = p_clean[ord_s]
    m_sorted = m_clean[ord_s]
    sp_counts = np.bincount(m_sorted, minlength=n_corpus)

    active_mids = np.flatnonzero(sp_counts > 0).astype(np.uint32)
    st_act = st_clean.join(pl.DataFrame({"mol_id": active_mids}), on="mol_id", how="inner").sort("mol_id")
    n_owners = st_act.height
    act_mids = st_act["mol_id"].to_numpy().astype(np.int64)
    mid_to_oid = np.full(n_corpus, -1, dtype=np.int32)
    mid_to_oid[act_mids] = np.arange(n_owners, dtype=np.int32)

    oid_clean = mid_to_oid[m_sorted]
    assert (oid_clean >= 0).all()
    o_sp_cnt = np.bincount(oid_clean, minlength=n_owners)
    owner_spec_off = np.zeros(n_owners + 1, dtype=np.int64)
    np.cumsum(o_sp_cnt, out=owner_spec_off[1:])

    sp_pmz = meta["precursor_mz"].to_numpy().astype(np.float64)[el_spec]
    sp_add = meta["adduct_id"].to_numpy().astype(np.int32)[el_spec]
    add_chg = np.asarray(sp_store.adducts.charge, dtype=np.int8)
    sp_chg = np.where((sp_add >= 0) & (sp_add < len(add_chg)), add_chg[np.clip(sp_add, 0, len(add_chg) - 1)], 0)
    sp_pol = np.where(sp_chg > 0, 1, np.where(sp_chg < 0, 0, 2)).astype(np.int8)
    sp_ce = np.asarray(sp_store.ce[el_spec], dtype=np.float32)

    # Instrument domain weights (sampling ONLY; never fed into model!)
    dom_all = meta["domain"].to_list()
    sp_dom_w = np.fromiter(
        (STAGE1_DOMAIN_WEIGHTS.get(dom_all[int(s)], 1.0) for s in el_spec.tolist()),
        dtype=np.float32,
        count=len(el_spec),
    )

    add_names = list(sp_store.adducts.names)
    add_w_lut = np.full(len(add_names) + 1, float(minor_adduct_scan_boost), dtype=np.float32)
    is_minor_lut = np.ones(len(add_names) + 1, dtype=np.bool_)
    for a_i, nm in enumerate(add_names):
        if nm == "[M+H]+":
            add_w_lut[a_i] = 1.0
            is_minor_lut[a_i] = False
        elif nm == "[M-H]-":
            add_w_lut[a_i] = 1.4
            is_minor_lut[a_i] = False
    sp_add_w = add_w_lut[np.clip(sp_add, 0, len(add_names))] * sp_dom_w
    sp_is_minor = is_minor_lut[np.clip(sp_add, 0, len(add_names))]

    # Per-owner domain weight = mean domain weight across owner's clean spectra
    owner_dom_sum = np.bincount(oid_clean, weights=sp_dom_w[p_sorted], minlength=n_owners)
    owner_dom_w = owner_dom_sum / np.maximum(o_sp_cnt, 1)

    owner_mass = st_act["mass"].fill_null(0.0).to_numpy().astype(np.float64)
    has_minor = np.zeros(n_owners, dtype=np.bool_)
    minor_oids = np.unique(oid_clean[sp_is_minor[p_sorted]])
    has_minor[minor_oids] = True

    owner_w = owner_dom_w.astype(np.float64)
    owner_w *= np.where(
        owner_mass >= 650.0, float(heavy_650_boost), np.where(owner_mass >= 550.0, float(heavy_550_boost), 1.0)
    )
    owner_w *= np.where(has_minor, float(minor_owner_boost), 1.0)
    owner_w = owner_w / owner_w.sum()

    print(
        f"[prepare] Clean owners={n_owners:,} (>=550={int((owner_mass >= 550).sum()):,}, "
        f"minor_adduct={int(has_minor.sum()):,}), clean_spectra={len(p_sorted):,} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    # 2. Load & filter 10-ppm DB hard negatives (strictly excluding blocked keys & owner self-key)
    owner_key_df = st_act.select(pl.col("mol_id"), pl.col("key").alias("_owner_key"))

    def _load_owned_decoys(rel: str, limit: int, *, rank_filter: bool = False) -> pl.DataFrame:
        lf = pl.scan_parquet(root / rel)
        if rank_filter:
            lf = lf.filter(pl.col("rank") < limit)
        df = (
            lf.select(["mol_id", "key", "smiles"])
            .join(owner_key_df.lazy(), on="mol_id", how="inner")
            .filter(pl.col("key").is_not_null() & (pl.col("key") != pl.col("_owner_key")))
            .join(blk_df.lazy(), on="key", how="anti")
            .select(["mol_id", "key", "smiles"])
            .unique(subset=["mol_id", "key"], maintain_order=True)
        )
        if not rank_filter:
            df = df.group_by("mol_id", maintain_order=True).head(limit)
        return df.collect()

    df_mined = _load_owned_decoys("data/decoys/mined.parquet", max_mined, rank_filter=True)
    df_foreign = _load_owned_decoys("data/decoys/foreign.parquet", max_foreign)
    df_hard = _load_owned_decoys("data/decoys/hard.parquet", max_hard)

    # Supplement owners with few (<6) hard decoys using same-formula DB decoys
    h_cnt = df_hard.group_by("mol_id").len()
    need_fb = (
        st_act.select(["mol_id", "formula", "key"])
        .join(h_cnt, on="mol_id", how="left")
        .filter(pl.col("len").fill_null(0) < 6)
    )
    if need_fb.height > 0:
        dec_db = (
            pl.scan_parquet(root / "data/decoys/decoys.parquet")
            .filter(pl.col("source") == "db")
            .select(["formula", "key", "smiles"])
            .join(blk_df.lazy(), on="key", how="anti")
            .group_by("formula")
            .head(max_db_fallback)
            .collect()
        )
        df_fb = (
            need_fb.select(["mol_id", "formula", pl.col("key").alias("_owner_key")])
            .join(dec_db, on="formula", how="inner")
            .filter(pl.col("key") != pl.col("_owner_key"))
            .select(["mol_id", "key", "smiles"])
        )
        df_hard = pl.concat([df_hard, df_fb]).unique(subset=["mol_id", "key"], maintain_order=True)

    print(
        f"[prepare] Clean 10-ppm DB decoys: mined={df_mined.height:,}, foreign={df_foreign.height:,}, "
        f"hard+fb={df_hard.height:,} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    # 3. Map ALL unique SMILES once via Polars Rust join in graph_cache (NO fp_cache needed!)
    uniq_df = (
        pl.concat(
            [
                st_act.select("smiles"),
                df_mined.select("smiles"),
                df_foreign.select("smiles"),
                df_hard.select("smiles"),
            ]
        )
        .unique()
    )
    uniq_s = uniq_df["smiles"]
    gc = graph_cache()
    smi_map = gc.found(uniq_s).rename({"row": "g_row"}).sort("g_row")
    n_uniq = smi_map.height
    n_miss = len(uniq_s) - n_uniq
    print(
        f"[prepare] Unique SMILES={len(uniq_s):,}, cached_in_graph={n_uniq:,}, missing={n_miss:,} "
        f"({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    gr_ok = smi_map["g_row"].to_numpy().astype(np.int64)
    sm_lut = smi_map.select("smiles").with_columns(pl.Series("_uid", np.arange(n_uniq, dtype=np.int32)))

    st_uid = st_act.join(sm_lut, on="smiles", how="left")
    n_owner_miss = int(st_uid["_uid"].null_count())
    if n_owner_miss > 0:
        miss_mask = st_uid["_uid"].is_null().to_numpy()
        print(f"[prepare] Excluding {n_owner_miss} clean owner(s) absent from graph_cache", flush=True)
        owner_w[miss_mask] = 0.0
        owner_w /= owner_w.sum()
    owner_uid = st_uid["_uid"].fill_null(0).to_numpy().astype(np.int32)
    owner_hash = _str_hashes(st_act["key"])

    # Verify ZERO overlap with blocked keys
    all_keys_check = pl.concat(
        [st_act.select("key"), df_mined.select("key"), df_foreign.select("key"), df_hard.select("key")]
    ).unique()
    overlap_n = all_keys_check.join(blk_df, on="key", how="inner").height
    if overlap_n != 0:
        raise RuntimeError(f"EXPOSURE VIOLATION: {overlap_n} keys overlapped with blocked_keys!")

    def _build_decoy_csr(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        j = df.join(sm_lut, on="smiles", how="inner")
        oids = mid_to_oid[j["mol_id"].to_numpy().astype(np.int64)]
        uids = j["_uid"].to_numpy().astype(np.int32)
        hashes = _str_hashes(j["key"])
        ord_d = np.argsort(oids, kind="mergesort")
        oids_s = oids[ord_d]
        uids_s = uids[ord_d]
        hashes_s = hashes[ord_d]
        cnt = np.bincount(oids_s, minlength=n_owners)
        off = np.zeros(n_owners + 1, dtype=np.int64)
        np.cumsum(cnt, out=off[1:])
        return off, uids_s, hashes_s

    mined_off, mined_uid, mined_hash = _build_decoy_csr(df_mined)
    foreign_off, foreign_uid, foreign_hash = _build_decoy_csr(df_foreign)
    hard_off, hard_uid, hard_hash = _build_decoy_csr(df_hard)

    # 4. Stream compact contiguous graph store in sorted chunks (~2.0 GB, sequential reads!)
    t_pack = time.monotonic()
    graphs = GraphStore.cached(gc)
    g_data_s = _NpyStream(gr_dir / "data.npy", np.uint8)
    g_off_arr = np.empty(n_uniq + 1, dtype=np.int64)
    g_off_arr[0] = 0
    g_cur = 0

    for a in range(0, n_uniq, chunk_mols):
        b = min(a + chunk_mols, n_uniq)
        g_sub_data, g_sub_off = graphs.gather(gr_ok[a:b])
        g_data_s.append(g_sub_data.astype(np.uint8, copy=False))
        g_lens = np.diff(g_sub_off)
        np.cumsum(g_lens, out=g_off_arr[a + 1 : b + 1])
        g_off_arr[a + 1 : b + 1] += g_cur
        g_cur = int(g_off_arr[b])
        release_random()

    g_data_s.close()
    np.save(gr_dir / "off.npy", g_off_arr)

    np.save(out_dir / "owner_uid.npy", owner_uid)
    np.save(out_dir / "owner_hash.npy", owner_hash)
    np.save(out_dir / "owner_weight.npy", owner_w)
    np.save(out_dir / "owner_spec_off.npy", owner_spec_off)
    np.save(out_dir / "owner_spec_rows.npy", p_sorted)
    np.save(out_dir / "sp_pmz.npy", sp_pmz)
    np.save(out_dir / "sp_add.npy", sp_add)
    np.save(out_dir / "sp_pol.npy", sp_pol)
    np.save(out_dir / "sp_ce.npy", sp_ce)
    np.save(out_dir / "sp_add_w.npy", sp_add_w)
    np.save(out_dir / "mined_off.npy", mined_off)
    np.save(out_dir / "mined_uid.npy", mined_uid)
    np.save(out_dir / "mined_hash.npy", mined_hash)
    np.save(out_dir / "foreign_off.npy", foreign_off)
    np.save(out_dir / "foreign_uid.npy", foreign_uid)
    np.save(out_dir / "foreign_hash.npy", foreign_hash)
    np.save(out_dir / "hard_off.npy", hard_off)
    np.save(out_dir / "hard_uid.npy", hard_uid)
    np.save(out_dir / "hard_hash.npy", hard_hash)

    manifest = {
        "n_owners": int(n_owners),
        "n_heavy_550_owners": int((owner_mass >= 550.0).sum()),
        "n_minor_adduct_owners": int(has_minor.sum()),
        "n_clean_spectra": int(len(p_sorted)),
        "n_unique_mols": int(n_uniq),
        "n_missing_cache": int(n_miss),
        "n_mined_edges": int(len(mined_uid)),
        "n_foreign_edges": int(len(foreign_uid)),
        "n_hard_edges": int(len(hard_uid)),
        "zero_overlap_verified": True,
        "g_bytes_total": int(g_cur),
        "domain_weights": STAGE1_DOMAIN_WEIGHTS,
        "pack_seconds": round(time.monotonic() - t_pack, 2),
        "total_seconds": round(time.monotonic() - t0, 2),
        "spectra_part_dir": str(spectra_part_dir),
        "exclusion": excl_rec,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[prepare] DONE in {manifest['total_seconds']}s (pack={manifest['pack_seconds']}s): "
        f"owners={n_owners:,}, uniq_mols={n_uniq:,}, g_GB={g_cur / 1e9:.2f}",
        flush=True,
    )
    return manifest


def pack_stage1_molecules(
    uids: np.ndarray,
    graphs: GraphStore,
    *,
    mols_cap: int,
    graph_rows: int,
    graph_row_len: int = 136,
    tower_tokens: int = 2,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Pack `<= mols_cap - 1` unique molecule `uids` into fixed-shape GraphEncoder arrays."""
    n = len(uids)
    assert n <= mols_cap - 1, f"n={n} exceeds mols_cap-1={mols_cap - 1}"
    fields = graph_fields(graph_rows, graph_row_len, mols_cap, tower_tokens)
    out = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in fields.items()}
    reset_graphs(out, dummy=mols_cap - 1)

    uids_i64 = uids.astype(np.int64, copy=False)
    ord_u = np.argsort(uids_i64, kind="mergesort")
    uids_s = uids_i64[ord_u]
    fitted_s = pack_graphs(graphs, uids_s, ord_u.astype(np.int64), out, pack_first_fit)
    fitted = np.zeros(n, dtype=np.bool_)
    fitted[ord_u] = fitted_s
    return out, fitted


class Stage1BatchDataset(IterableDataset):
    """Multi-scan (s_max=12, ce_dropout=0.50) + 10-ppm hard-DB pure-graph batch generator."""

    def __init__(
        self,
        plan_dir: Path,
        spectra_part_dir: Path = DEFAULT_SPECTRA_PART,
        *,
        batch_size: int = 256,
        k_neg: int = 12,
        n_mined: int = 4,
        n_foreign: int = 4,
        n_hard: int = 4,
        p_max: int = 160,
        s_max: int = 12,
        mols_cap: int = 3392,
        graph_rows: int = 832,
        graph_row_len: int = 136,
        single_scan_prob: float = 0.30,
        ce_dropout: float = 0.50,
        trunc_prob: float = 0.25,
        seed: int = 0,
    ):
        super().__init__()
        self.plan_dir = Path(plan_dir)
        self.spectra_part_dir = Path(spectra_part_dir)
        self.batch_size = int(batch_size)
        self.k_neg = int(k_neg)
        self.n_mined = int(n_mined)
        self.n_foreign = int(n_foreign)
        self.n_hard = int(n_hard)
        self.p_max = int(p_max)
        self.s_max = int(s_max)
        self.mols_cap = int(mols_cap)
        self.graph_rows = int(graph_rows)
        self.graph_row_len = int(graph_row_len)
        self.single_scan_prob = float(single_scan_prob)
        self.ce_dropout = float(ce_dropout)
        self.trunc_prob = float(trunc_prob)
        self.seed = int(seed)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng(self.seed + 10007 * (wid + 1))

        pd = self.plan_dir
        owner_uid = np.load(pd / "owner_uid.npy")
        owner_hash = np.load(pd / "owner_hash.npy")
        owner_w = np.load(pd / "owner_weight.npy")
        owner_spec_off = np.load(pd / "owner_spec_off.npy")
        owner_spec_rows = np.load(pd / "owner_spec_rows.npy")
        sp_pmz = np.load(pd / "sp_pmz.npy")
        sp_add = np.load(pd / "sp_add.npy")
        sp_pol = np.load(pd / "sp_pol.npy")
        sp_ce = np.load(pd / "sp_ce.npy")
        sp_add_w = np.load(pd / "sp_add_w.npy")

        mined_off = np.load(pd / "mined_off.npy")
        mined_uid = np.load(pd / "mined_uid.npy", mmap_mode="r")
        mined_hash = np.load(pd / "mined_hash.npy", mmap_mode="r")
        foreign_off = np.load(pd / "foreign_off.npy")
        foreign_uid = np.load(pd / "foreign_uid.npy", mmap_mode="r")
        foreign_hash = np.load(pd / "foreign_hash.npy", mmap_mode="r")
        hard_off = np.load(pd / "hard_off.npy")
        hard_uid = np.load(pd / "hard_uid.npy", mmap_mode="r")
        hard_hash = np.load(pd / "hard_hash.npy", mmap_mode="r")

        g_data_mm = np.load(pd / "graph/data.npy", mmap_mode="r")
        graphs = GraphStore(g_data_mm, np.load(pd / "graph/off.npy"))
        sp_part = SpectrumPart.open(self.spectra_part_dir)
        for arr_mm in (
            mined_uid,
            mined_hash,
            foreign_uid,
            foreign_hash,
            hard_uid,
            hard_hash,
            g_data_mm,
            sp_part.mz,
            sp_part.inten,
        ):
            _madvise_random(arr_mm)

        n_owners = len(owner_uid)
        owner_cdf = np.cumsum(owner_w, dtype=np.float64)
        owner_cdf[-1] = 1.0
        B, K, P, S = self.batch_size, self.k_neg, self.p_max, self.s_max

        def _sample_unique_owners() -> np.ndarray:
            oids = np.searchsorted(owner_cdf, rng.random(B))
            oids = np.clip(oids, 0, n_owners - 1)
            if len(np.unique(oids)) == B:
                return oids
            seen: set[int] = set()
            out_o = np.empty(B, dtype=np.int64)
            for i in range(B):
                o = int(oids[i])
                while o in seen:
                    o = min(int(np.searchsorted(owner_cdf, rng.random())), n_owners - 1)
                seen.add(o)
                out_o[i] = o
            return out_o

        def _pick_from_pool(
            off: np.ndarray, uid_arr: np.ndarray, h_arr: np.ndarray, oid: int, take: int
        ) -> tuple[np.ndarray, np.ndarray]:
            lo, hi = int(off[oid]), int(off[oid + 1])
            n_av = hi - lo
            if n_av <= 0 or take <= 0:
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64)
            if n_av <= take:
                return np.asarray(uid_arr[lo:hi], dtype=np.int32), np.asarray(h_arr[lo:hi], dtype=np.int64)
            sel = rng.permutation(n_av)[:take]
            return np.asarray(uid_arr[lo + sel], dtype=np.int32), np.asarray(h_arr[lo + sel], dtype=np.int64)

        while True:
            oids = _sample_unique_owners()
            mol_uids: list[int] = [int(owner_uid[o]) for o in oids]
            mol_hashes: list[int] = [int(owner_hash[o]) for o in oids]
            uid_to_slot: dict[int, int] = {}
            for bi, u in enumerate(mol_uids):
                uid_to_slot.setdefault(u, bi)

            cand_slot = np.zeros((B, 1 + K), dtype=np.int64)
            cand_valid = np.zeros((B, 1 + K), dtype=np.bool_)
            cand_hash = np.zeros((B, 1 + K), dtype=np.int64)
            truth_hash = np.asarray(mol_hashes, dtype=np.int64)

            for bi, oid in enumerate(oids.tolist()):
                cand_slot[bi, 0] = bi
                cand_valid[bi, 0] = True
                cand_hash[bi, 0] = truth_hash[bi]

                um, hm = _pick_from_pool(mined_off, mined_uid, mined_hash, oid, self.n_mined)
                uf, hf = _pick_from_pool(foreign_off, foreign_uid, foreign_hash, oid, self.n_foreign)
                uh, hh = _pick_from_pool(hard_off, hard_uid, hard_hash, oid, self.n_hard)

                picked_u = list(um.tolist()) + list(uf.tolist()) + list(uh.tolist())
                picked_h = list(hm.tolist()) + list(hf.tolist()) + list(hh.tolist())

                if len(picked_u) < K:
                    seen_h = set(picked_h)
                    seen_h.add(int(truth_hash[bi]))
                    for off_x, uid_x, h_x in (
                        (hard_off, hard_uid, hard_hash),
                        (mined_off, mined_uid, mined_hash),
                        (foreign_off, foreign_uid, foreign_hash),
                    ):
                        if len(picked_u) >= K:
                            break
                        lo, hi = int(off_x[oid]), int(off_x[oid + 1])
                        if hi <= lo:
                            continue
                        au = np.asarray(uid_x[lo:hi], dtype=np.int32)
                        ah = np.asarray(h_x[lo:hi], dtype=np.int64)
                        for uu, hh_v in zip(au.tolist(), ah.tolist(), strict=True):
                            if hh_v not in seen_h:
                                picked_u.append(uu)
                                picked_h.append(hh_v)
                                seen_h.add(hh_v)
                                if len(picked_u) >= K:
                                    break

                seen_local_h = {int(truth_hash[bi])}
                c_pos = 1
                for uu, hh_v in zip(picked_u, picked_h, strict=True):
                    if c_pos > K:
                        break
                    if hh_v in seen_local_h:
                        continue
                    slot = uid_to_slot.get(uu)
                    if slot is None:
                        if len(mol_uids) >= self.mols_cap - 1:
                            continue
                        slot = len(mol_uids)
                        uid_to_slot[uu] = slot
                        mol_uids.append(uu)
                        mol_hashes.append(hh_v)
                    cand_slot[bi, c_pos] = slot
                    cand_valid[bi, c_pos] = True
                    cand_hash[bi, c_pos] = hh_v
                    seen_local_h.add(hh_v)
                    c_pos += 1

            mz = np.zeros((B, P), dtype=np.float64)
            pmz = np.zeros((B, P), dtype=np.float32)
            w = np.zeros((B, P), dtype=np.float32)
            peak_valid = np.zeros((B, P), dtype=np.bool_)
            scan_idx = np.zeros((B, P), dtype=np.int64)
            adduct = np.zeros((B, P), dtype=np.int64)
            polarity = np.zeros((B, P), dtype=np.int64)
            ce = np.full((B, P, MAX_CE_VALUES), np.nan, dtype=np.float32)

            s_valid = np.zeros((B, S), dtype=np.bool_)
            s_add = np.zeros((B, S), dtype=np.int64)
            s_pol = np.zeros((B, S), dtype=np.int64)
            s_ce = np.full((B, S, MAX_CE_VALUES), np.nan, dtype=np.float32)
            s_energy = np.zeros((B, S, 4), dtype=np.float32)

            for bi, oid in enumerate(oids.tolist()):
                s0, s1 = int(owner_spec_off[oid]), int(owner_spec_off[oid + 1])
                avail_p = owner_spec_rows[s0:s1]
                n_av = len(avail_p)
                if n_av == 1 or rng.random() < self.single_scan_prob:
                    n_sc = 1
                else:
                    n_sc = int(rng.integers(2, min(S, n_av) + 1))
                if n_sc >= n_av:
                    picked_p = avail_p
                else:
                    aw = sp_add_w[avail_p].astype(np.float64)
                    sw = float(aw.sum())
                    picked_p = rng.choice(avail_p, size=n_sc, replace=False, p=aw / sw if sw > 0 else None)

                drop_ce = rng.random() < self.ce_dropout
                trunc_bag = rng.random() < self.trunc_prob
                p_cur = 0
                n_sel = len(picked_p)
                for s_i, p_row in enumerate(picked_p.tolist()):
                    o_s, e_s = int(sp_part.peak_off[p_row]), int(sp_part.peak_off[p_row + 1])
                    p_mz = np.asarray(sp_part.mz[o_s:e_s], dtype=np.float64)
                    p_sqrt = np.maximum(np.asarray(sp_part.inten[o_s:e_s], dtype=np.float32), 0.0)
                    if len(p_sqrt) == 0 or float(p_sqrt.sum()) <= 0.0:
                        continue
                    if trunc_bag and len(p_sqrt) > 30:
                        top_idx = np.argpartition(p_sqrt, -30)[-30:]
                        keep = top_idx[p_sqrt[top_idx] >= 0.10 * p_sqrt.max()]
                        if len(keep) < 2:
                            keep = top_idx
                        keep.sort()
                        p_mz, p_sqrt = p_mz[keep], p_sqrt[keep]
                    rem_sc = max(1, n_sel - s_i)
                    quota = (P - p_cur) // rem_sc if s_i < n_sel - 1 else (P - p_cur)
                    take = min(len(p_sqrt), quota)
                    if len(p_sqrt) > take:
                        sel = np.argpartition(p_sqrt, -take)[-take:]
                        sel.sort()
                        p_mz, p_sqrt = p_mz[sel], p_sqrt[sel]
                    n_take = len(p_sqrt)
                    if n_take == 0 or p_cur + n_take > P:
                        continue
                    p_w = p_sqrt / max(float(p_sqrt.sum()), 1e-8)
                    pmz_s = float(sp_pmz[p_row])
                    add_s = max(int(sp_add[p_row]), 0)
                    pol_s = int(sp_pol[p_row])
                    ce_s = sp_ce[p_row].copy()
                    if drop_ce:
                        ce_s[:] = np.nan

                    s_valid[bi, s_i] = True
                    s_add[bi, s_i] = add_s
                    s_pol[bi, s_i] = pol_s
                    s_ce[bi, s_i] = ce_s
                    s_energy[bi, s_i] = _scan_energy_features(p_mz, p_w, pmz_s)

                    sl = slice(p_cur, p_cur + n_take)
                    mz[bi, sl] = p_mz
                    pmz[bi, sl] = pmz_s
                    w[bi, sl] = p_w
                    peak_valid[bi, sl] = True
                    scan_idx[bi, sl] = s_i
                    adduct[bi, sl] = add_s
                    polarity[bi, sl] = pol_s
                    ce[bi, sl] = ce_s
                    p_cur += n_take

            mol_uids_arr = np.asarray(mol_uids, dtype=np.int64)
            mol_packed, fitted = pack_stage1_molecules(
                mol_uids_arr,
                graphs,
                mols_cap=self.mols_cap,
                graph_rows=self.graph_rows,
                graph_row_len=self.graph_row_len,
            )
            if not fitted.all():
                cand_valid[:, 1:] &= fitted[cand_slot[:, 1:]]

            yield {
                "n_mols": len(mol_uids),
                "mol_hash": np.asarray(mol_hashes, dtype=np.int64),
                "cand_slot": cand_slot,
                "cand_valid": cand_valid,
                "cand_hash": cand_hash,
                "truth_hash": truth_hash,
                "mz": mz,
                "pmz": pmz,
                "w": w,
                "peak_valid": peak_valid,
                "scan_idx": scan_idx,
                "adduct": adduct,
                "polarity": polarity,
                "ce": ce,
                "s_valid": s_valid,
                "s_add": s_add,
                "s_pol": s_pol,
                "s_ce": s_ce,
                "s_energy": s_energy,
                "g_feat": mol_packed["g_feat"],
                "g_kind": mol_packed["g_kind"],
                "g_mol": mol_packed["g_mol"],
                "g_bond_pos": mol_packed["g_bond_pos"],
                "g_bond": mol_packed["g_bond"],
                "g_mol_tok": mol_packed["g_mol_tok"],
            }


@dataclass
class SpecUniStage1TrainConfig:
    plan_dir: str = "data/tmp/specuni_stage1_20261130/plan"
    run_dir: str = "runs/specuni/stage1-v1"
    warm_ckpt: str = str(DEFAULT_SPECUNI_WARM_CKPT)
    spectra_part_dir: str = str(DEFAULT_SPECTRA_PART)
    batch_size: int = 256
    k_neg: int = 12
    n_mined: int = 4
    n_foreign: int = 4
    n_hard: int = 4
    p_max: int = 160
    s_max: int = 12
    mols_cap: int = 3392
    graph_rows: int = 832
    graph_row_len: int = 136
    single_scan_prob: float = 0.30
    ce_dropout: float = 0.50
    trunc_prob: float = 0.25
    dropout: float = 0.10
    w_local: float = 0.55
    w_global: float = 0.45
    w_perm_var: float = 0.20
    w_spec_mean: float = 2.0
    w_local_mean: float = 2.0
    resume_stage1: str = ""
    init_tau: float = 16.0
    max_tau: float = 32.0
    steps: int = 8000
    warmup_steps: int = 400
    lr: float = 3.0e-4
    muon_lr: float = 1.5e-3
    weight_decay: float = 0.02
    muon_wd: float = 0.02
    min_lr_frac: float = 0.05
    max_grad_norm: float = 1.0
    ema_decay: float = 0.997
    workers: int = 4
    log_every: int = 100
    save_every: int = 2000
    profile_steps: int = 0
    compile: bool = True
    seed: int = 0


def _build_optimizers(model: SpecUniStage1BiEncoder, cfg: SpecUniStage1TrainConfig) -> list[torch.optim.Optimizer]:
    muon_p: list[torch.nn.Parameter] = []
    adam_decay: list[torch.nn.Parameter] = []
    adam_nodecay: list[torch.nn.Parameter] = []
    skip_sub = ("emb", "embed_out", "pool_q", "spec_proj", "mol_glob_proj")
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and min(p.shape) >= 32 and not any(s in name for s in skip_sub):
            muon_p.append(p)
        elif p.ndim >= 2 and not any(t in name for t in ("emb", "bond_bias", "spd_bias")):
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)
    opts: list[torch.optim.Optimizer] = []
    if muon_p:
        opts.append(
            Muon(
                muon_p,
                lr=cfg.muon_lr,
                momentum=0.95,
                normuon=True,
                weight_decay=cfg.muon_wd,
                stacked=torch.cuda.is_available(),
            )
        )
    groups = []
    if adam_decay:
        groups.append({"params": adam_decay, "lr": cfg.lr, "weight_decay": cfg.weight_decay})
    if adam_nodecay:
        groups.append({"params": adam_nodecay, "lr": cfg.lr, "weight_decay": 0.0})
    if groups:
        use_cuda = torch.cuda.is_available()
        opts.append(torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.98), fused=use_cuda, capturable=use_cuda))
    device_lrs(opts)
    return opts


def _lr_scale(step: int, cfg: SpecUniStage1TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return float(step + 1) / float(max(1, cfg.warmup_steps))
    prog = float(step - cfg.warmup_steps) / float(max(1, cfg.steps - cfg.warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return cfg.min_lr_frac + 0.5 * (1.0 - cfg.min_lr_frac) * (1.0 + math.cos(math.pi * prog))


def _save_ckpt(
    path: Path,
    model_cfg: SpecUniStage1Config,
    train_cfg: SpecUniStage1TrainConfig,
    state: dict[str, torch.Tensor],
    step: int,
    metrics: dict[str, float],
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_config": asdict(model_cfg),
            "train_config": asdict(train_cfg),
            "step": int(step),
            "metrics": metrics,
            "model": state,
        },
        tmp,
    )
    tmp.replace(path)


def train_stage1(cfg: SpecUniStage1TrainConfig) -> dict:
    """Profile or train SpecUni-Stage1 pure-graph multi-scan bi-encoder."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    plan_dir = Path(cfg.plan_dir)
    manifest = json.loads((plan_dir / "manifest.json").read_text())
    if not manifest.get("zero_overlap_verified", False):
        raise RuntimeError(f"Plan at {plan_dir} lacks zero_overlap_verified=True!")

    mcfg = SpecUniStage1Config(
        p_max=cfg.p_max,
        s_max=cfg.s_max,
        dropout=cfg.dropout,
        init_tau=cfg.init_tau,
        max_tau=cfg.max_tau,
    )
    model = SpecUniStage1BiEncoder(mcfg)
    if cfg.resume_stage1:
        st_res = torch.load(cfg.resume_stage1, map_location="cpu", weights_only=False)
        model.load_state_dict(st_res["model"], strict=True)
        warm_info = {"resumed_from": cfg.resume_stage1, "prev_step": st_res.get("step", -1)}
        del st_res
    else:
        warm = torch.load(cfg.warm_ckpt, map_location="cpu", weights_only=False)
        warm_info = model.load_from_specuni_state(warm["model"])
        del warm
    model = model.to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[train] SpecUniStage1BiEncoder ({n_params:,} params) warm-started from {cfg.warm_ckpt} "
        f"({warm_info}) on {dev}",
        flush=True,
    )

    ema = EMA(list(model.parameters()), decay=cfg.ema_decay)
    opts = _build_optimizers(model, cfg)

    spec_fn = model.encode_spec
    graph_fn = model.encode_mol_graph
    if cfg.compile and dev.type == "cuda":
        spec_fn = torch.compile(model.encode_spec, mode="default", fullgraph=True)
        graph_fn = torch.compile(model.encode_mol_graph, mode="default", fullgraph=True)

    ds = Stage1BatchDataset(
        plan_dir,
        Path(cfg.spectra_part_dir),
        batch_size=cfg.batch_size,
        k_neg=cfg.k_neg,
        n_mined=cfg.n_mined,
        n_foreign=cfg.n_foreign,
        n_hard=cfg.n_hard,
        p_max=cfg.p_max,
        s_max=cfg.s_max,
        mols_cap=cfg.mols_cap,
        graph_rows=cfg.graph_rows,
        graph_row_len=cfg.graph_row_len,
        single_scan_prob=cfg.single_scan_prob,
        ce_dropout=cfg.ce_dropout,
        trunc_prob=cfg.trunc_prob,
        seed=cfg.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=cfg.workers,
        pin_memory=(dev.type == "cuda"),
        prefetch_factor=2 if cfg.workers > 0 else None,
        persistent_workers=cfg.workers > 0,
    )
    it = iter(loader)

    total_steps = cfg.profile_steps if cfg.profile_steps > 0 else cfg.steps
    scope = Scope()
    t_run0 = time.monotonic()
    t_win = t_run0
    win_steps = 0
    win_mols = 0
    win_load_s = 0.0
    win_metrics: dict[str, float] = {}
    last_metrics: dict[str, float] = {}

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    model.train()
    for step in range(1, total_steps + 1):
        tl0 = time.monotonic()
        batch = next(it)
        win_load_s += time.monotonic() - tl0

        n_mols = int(batch["n_mols"])
        win_mols += n_mols

        def _t(k: str, _b: dict = batch) -> torch.Tensor:
            v = _b[k]
            ten = v if isinstance(v, torch.Tensor) else torch.from_numpy(v)
            return ten.to(dev, non_blocking=True)

        scale = _lr_scale(step - 1, cfg)
        set_lr_scale(opts, scale)
        for o in opts:
            o.zero_grad(set_to_none=True)

        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pmz_t = _t("pmz")
            z_spec = spec_fn(
                _t("mz"),
                pmz_t,
                _t("w"),
                _t("peak_valid"),
                _t("scan_idx"),
                _t("adduct"),
                _t("polarity"),
                _t("ce"),
                _t("s_valid"),
                _t("s_add"),
                _t("s_pol"),
                _t("s_ce"),
                _t("s_energy"),
            )
            z_mol = model.encode_mol(
                _t("g_feat"),
                _t("g_kind"),
                _t("g_mol"),
                _t("g_bond_pos"),
                _t("g_bond"),
                _t("g_mol_tok"),
                n_mols,
                graph_fn=graph_fn,
            )
            loss, metrics = compute_stage1_loss(
                z_spec,
                z_mol,
                _t("cand_slot"),
                _t("cand_valid"),
                _t("cand_hash"),
                _t("mol_hash"),
                _t("truth_hash"),
                model.tau(),
                bag_pmz=pmz_t[:, 0],
                w_local=cfg.w_local,
                w_global=cfg.w_global,
                w_perm_var=cfg.w_perm_var,
                w_spec_mean=cfg.w_spec_mean,
                w_local_mean=cfg.w_local_mean,
            )

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item())
        for o in opts:
            o.step()
        ema.update()

        metrics["grad_norm"] = grad_norm
        last_metrics = metrics
        for k, v in metrics.items():
            win_metrics[k] = win_metrics.get(k, 0.0) + v
        win_steps += 1

        # Reset timing window right after warm-up compile step
        if step == 5 and total_steps >= 15:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_win = time.monotonic()
            win_steps = 0
            win_mols = 0
            win_load_s = 0.0
            win_metrics = {}
            continue

        if step % cfg.log_every == 0 or step == total_steps:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt = max(time.monotonic() - t_win, 1e-6)
            n_w = max(win_steps, 1)
            ms_step = 1000.0 * dt / n_w
            mols_s = win_mols / dt
            ld_pct = 100.0 * win_load_s / dt
            avg = {k: v / n_w for k, v in win_metrics.items()}
            vram_gb = torch.cuda.max_memory_allocated(dev) / (1024**3) if dev.type == "cuda" else 0.0
            print(
                f"[step {step:5d}/{total_steps}] loss={avg.get('loss', 0):.4f} "
                f"(loc={avg.get('l_local', 0):.3f} glob={avg.get('l_global', 0):.3f} "
                f"pvar={avg.get('l_perm_var', 0):.3f} pstd={avg.get('perm_std', 0):.2f} "
                f"smean={avg.get('spec_mean_norm', 0):.3f}) "
                f"top1={100*avg.get('top1_loc', 0):.1f}%/{100*avg.get('top1_glob', 0):.1f}% "
                f"tau={avg.get('tau', 0):.2f} pos={avg.get('pos_cos', 0):.3f} off={avg.get('off_cos', 0):.3f} "
                f"| {ms_step:.1f}ms/st ({mols_s:,.0f} mol/s, ld={ld_pct:.1f}%) vram={vram_gb:.2f}G",
                flush=True,
            )
            t_win = time.monotonic()
            win_steps = 0
            win_mols = 0
            win_load_s = 0.0
            win_metrics = {}

        if cfg.profile_steps == 0 and cfg.save_every > 0 and step % cfg.save_every == 0 and step < total_steps:
            with ema.applied():
                ema_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            _save_ckpt(run_dir / f"ema_step{step}.pt", mcfg, cfg, ema_sd, step, last_metrics)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_s = time.monotonic() - t_run0
    vram_peak = torch.cuda.max_memory_allocated(dev) / (1024**3) if dev.type == "cuda" else 0.0
    sc_rep = scope.report()

    if cfg.profile_steps == 0:
        with ema.applied():
            ema_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        _save_ckpt(run_dir / "ema_final.pt", mcfg, cfg, ema_sd, total_steps, last_metrics)
        raw_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        _save_ckpt(run_dir / "raw_final.pt", mcfg, cfg, raw_sd, total_steps, last_metrics)

    summary = {
        "mode": "profile" if cfg.profile_steps > 0 else "train",
        "steps": total_steps,
        "wall_s": round(wall_s, 2),
        "vram_peak_gib": round(vram_peak, 2),
        "scope": sc_rep,
        "last_metrics": last_metrics,
        "n_params": n_params,
        "warm_ckpt": cfg.warm_ckpt,
        "plan_dir": str(plan_dir),
    }
    (run_dir / ("profile_summary.json" if cfg.profile_steps > 0 else "train_summary.json")).write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(f"[train] DONE ({summary['mode']}): {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="SpecUni-Stage1 pure-graph multi-scan bi-encoder")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Build V4-clean graph-only compact store + CSR plan")
    p_prep.add_argument("--out-dir", type=Path, default=ROOT / "data/tmp/specuni_stage1_20261130/plan")

    p_tr = sub.add_parser("train", help="Profile or train SpecUni-Stage1")
    p_tr.add_argument("--plan-dir", type=str, default="data/tmp/specuni_stage1_20261130/plan")
    p_tr.add_argument("--run-dir", type=str, default="runs/specuni/stage1-v1")
    p_tr.add_argument("--warm-ckpt", type=str, default=str(DEFAULT_SPECUNI_WARM_CKPT))
    p_tr.add_argument("--batch-size", type=int, default=256)
    p_tr.add_argument("--k-neg", type=int, default=12)
    p_tr.add_argument("--n-mined", type=int, default=4)
    p_tr.add_argument("--n-foreign", type=int, default=4)
    p_tr.add_argument("--n-hard", type=int, default=4)
    p_tr.add_argument("--mols-cap", type=int, default=3392)
    p_tr.add_argument("--graph-rows", type=int, default=832)
    p_tr.add_argument("--ce-dropout", type=float, default=0.50)
    p_tr.add_argument("--w-local", type=float, default=0.55)
    p_tr.add_argument("--w-global", type=float, default=0.45)
    p_tr.add_argument("--w-perm-var", type=float, default=0.20)
    p_tr.add_argument("--w-spec-mean", type=float, default=2.0)
    p_tr.add_argument("--w-local-mean", type=float, default=2.0)
    p_tr.add_argument("--resume-stage1", type=str, default="")
    p_tr.add_argument("--steps", type=int, default=8000)
    p_tr.add_argument("--warmup-steps", type=int, default=400)
    p_tr.add_argument("--lr", type=float, default=3.0e-4)
    p_tr.add_argument("--muon-lr", type=float, default=1.5e-3)
    p_tr.add_argument("--workers", type=int, default=4)
    p_tr.add_argument("--log-every", type=int, default=100)
    p_tr.add_argument("--save-every", type=int, default=2000)
    p_tr.add_argument("--profile-steps", type=int, default=0)
    p_tr.add_argument("--no-compile", action="store_true")
    p_tr.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare_stage1_plan(args.out_dir)
    elif args.cmd == "train":
        tcfg = SpecUniStage1TrainConfig(
            plan_dir=args.plan_dir,
            run_dir=args.run_dir,
            warm_ckpt=args.warm_ckpt,
            batch_size=args.batch_size,
            k_neg=args.k_neg,
            n_mined=args.n_mined,
            n_foreign=args.n_foreign,
            n_hard=args.n_hard,
            mols_cap=args.mols_cap,
            graph_rows=args.graph_rows,
            ce_dropout=args.ce_dropout,
            w_local=args.w_local,
            w_global=args.w_global,
            w_perm_var=args.w_perm_var,
            w_spec_mean=args.w_spec_mean,
            w_local_mean=args.w_local_mean,
            resume_stage1=args.resume_stage1,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            lr=args.lr,
            muon_lr=args.muon_lr,
            workers=args.workers,
            log_every=args.log_every,
            save_every=args.save_every,
            profile_steps=args.profile_steps,
            compile=not args.no_compile,
            seed=args.seed,
        )
        train_stage1(tcfg)


if __name__ == "__main__":
    main()
