"""Stage1-BiEnc: V4-clean multi-scan 10-ppm hard-DB bi-encoder for Stage-1 retrieval & GeMS C.0 flywheel.

Warm-starts directly from V4-clean `TreeCross-v7b` (`MultiScanBagEncoder` + `GraphTowerNoLeak`: CountFP-seeded 6L
Graphormer -> d=512, ~15.5M params) and fine-tunes 100% on real 10-ppm mass-matched DB hard negatives
(`mined + foreign + hard + same-formula decoys`) with strict V4 zero-exposure closure on BOTH owners and decoys.

Subcommands:
  prepare : Build V4-clean training plan + compact contiguous fp/graph store (CPU via cpujob, ~1 min).
  train   : Profile (`--profile-steps 20`) or train `Stage1-BiEnc-v1` (GPU via snap_submit/gpuscope).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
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
from casmi.data.held_panels import CLEAN_SERIES
from casmi.data.held_panels import exclusion as held_panel_exclusion
from casmi.forward.model import ForwardConfig
from casmi.forward.model import MoleculeEncoder as GraphEncoder
from casmi.inverse.data import FingerprintStore, fp_cache, pack_first_fit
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
from casmi.treecross.data import (
    DEFAULT_MOLS0,
    DEFAULT_S1P_EXCL,
    DEFAULT_SPECTRA_PART,
    DEFAULT_V4_COPY_SCANS,
    _scan_energy_features,
    _str_hashes,
    build_blocked_keys,
)
from casmi.treecross.model import MultiScanBagEncoder, NormalizedFpEncoder, TreeCrossConfig
from casmi.usage import Scope

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_V4_BLOCKED_KEYS = ROOT / "data/tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"
DEFAULT_V4_BLOCKED_OWNERS = ROOT / "data/tmp/omni_np_v4_20261125/corpus/blocked-owners.npy"
DEFAULT_WARM_CKPT = ROOT / "runs/treecross/v7b-rag/ema_fixed.pt"


@dataclass
class BiEncModelConfig:
    d_spec: int = 384
    spec_layers: int = 6
    spec_heads: int = 8
    spec_ffn_mult: int = 4
    n_fourier: int = 64
    n_adducts: int = 32
    p_max: int = 96
    s_max: int = 6

    d_mol: int = 256
    mol_layers: int = 6
    mol_heads: int = 8
    mol_ffn_mult: int = 4
    mol_hidden: int = 1024
    d_embed: int = 512
    use_fp_seed: bool = True
    fp_bit_dropout: float = 0.10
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
            d_mol=self.d_mol,
            mol_layers=self.mol_layers,
            mol_heads=self.mol_heads,
            mol_ffn_mult=self.mol_ffn_mult,
            mol_hidden=self.mol_hidden,
            d_embed=self.d_embed,
            use_fp_seed=self.use_fp_seed,
            fp_bit_dropout=self.fp_bit_dropout,
            dropout=self.dropout,
        )


class Stage1BiEncoder(nn.Module):
    """Pure dual-tower Stage-1 bi-encoder extracted from `TreeCrossFormer` (`MultiScanBagEncoder` + `GraphTowerNoLeak`)."""

    def __init__(self, cfg: BiEncModelConfig):
        super().__init__()
        self.cfg = cfg
        tc_cfg = cfg.to_treecross_config()
        self.spec = MultiScanBagEncoder(tc_cfg)
        self.fp = (
            NormalizedFpEncoder(cfg.mol_hidden, cfg.d_mol, cfg.dropout, cfg.fp_bit_dropout)
            if cfg.use_fp_seed
            else None
        )
        self.null_glob = nn.Parameter(torch.zeros(1, cfg.d_mol))
        self.graph = GraphEncoder(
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
            global_input=True,
        )
        self.embed_out = nn.Linear(cfg.d_mol, cfg.d_embed)
        self.log_tau = nn.Parameter(torch.tensor(math.log(cfg.init_tau), dtype=torch.float32))

    def load_from_treecross_state(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load matching `spec.*` and `mol.{fp,null_glob,graph,embed_out}.*` weights strictly from a TreeCross checkpoint."""
        mapped: dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            if k.startswith("spec."):
                mapped[k] = v
            elif k.startswith("mol.fp."):
                mapped[k[4:]] = v
            elif k == "mol.null_glob":
                mapped["null_glob"] = v
            elif k.startswith("mol.graph.") or k.startswith("mol.embed_out."):
                mapped[k[4:]] = v
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        bad_missing = [k for k in missing if k != "log_tau"]
        if bad_missing or unexpected:
            raise RuntimeError(f"Warm-start key mismatch: missing={bad_missing} unexpected={unexpected}")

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
        _, z_spec, _, _, _ = self.spec(
            mz, pmz, w, valid, scan_idx, adduct, polarity, ce, s_valid, s_add, s_pol, s_ce, s_energy
        )
        return z_spec

    def encode_mol_graph(
        self,
        g_feat: torch.Tensor,
        g_kind: torch.Tensor,
        g_mol: torch.Tensor,
        g_bond_pos: torch.Tensor,
        g_bond: torch.Tensor,
        g_mol_tok: torch.Tensor,
        glob: torch.Tensor,
    ) -> torch.Tensor:
        """Static-shape graph encoder pass (suitable for `torch.compile(fullgraph=True)`)."""
        pair = graph_pairs({"g_bond_pos": g_bond_pos, "g_bond": g_bond, "g_kind": g_kind, "g_mol": g_mol}).long()
        M_cap = g_mol_tok.shape[0]
        _, g_full = self.graph(
            g_feat.long(),
            g_kind.long(),
            pair,
            g_mol_tok.long(),
            glob,
            g_mol.long().clamp(0, M_cap - 1),
        )
        return g_full

    def encode_mol(
        self,
        g_feat: torch.Tensor,
        g_kind: torch.Tensor,
        g_mol: torch.Tensor,
        g_bond_pos: torch.Tensor,
        g_bond: torch.Tensor,
        g_mol_tok: torch.Tensor,
        fp_idx: torch.Tensor,
        fp_val: torch.Tensor,
        fp_row: torch.Tensor,
        n_mols: int,
        *,
        graph_fn=None,
    ) -> torch.Tensor:
        M_cap = g_mol_tok.shape[0]
        if self.fp is not None:
            glob_small = self.fp(fp_idx, fp_val, fp_row, n_mols)
            if n_mols < M_cap:
                glob = torch.zeros((M_cap, glob_small.shape[1]), dtype=glob_small.dtype, device=g_feat.device)
                glob[:n_mols] = glob_small
            else:
                glob = glob_small
        else:
            glob = self.null_glob.expand(M_cap, -1)
        fn = self.encode_mol_graph if graph_fn is None else graph_fn
        g_full = fn(g_feat, g_kind, g_mol, g_bond_pos, g_bond, g_mol_tok, glob)
        g_act = g_full[:n_mols]
        with torch.autocast(g_feat.device.type, enabled=False):
            return F.normalize(self.embed_out(g_act.float()), dim=-1, eps=1e-6)

    def tau(self) -> torch.Tensor:
        return torch.exp(self.log_tau.float().clamp(math.log(2.0), math.log(self.cfg.max_tau)))


def compute_bienc_loss(
    z_spec: torch.Tensor,
    z_mol: torch.Tensor,
    cand_slot: torch.Tensor,
    cand_valid: torch.Tensor,
    cand_hash: torch.Tensor,
    mol_hash: torch.Tensor,
    truth_hash: torch.Tensor,
    tau: torch.Tensor,
    *,
    w_local: float = 0.55,
    w_global: float = 0.45,
    w_perm: float = 0.03,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined 10-ppm hard-DB local CE + global cross-mass InfoNCE + zero-cost rolled-spectrum anti-prior penalty.

    Assumes truth molecule for query `b` is at `mol` index `b` (`0..B-1`) AND at `cand_slot[b, 0] == b`.
    """
    with torch.autocast(z_spec.device.type, enabled=False):
        zs = z_spec.float()
        zm = z_mol.float()
        B = zs.shape[0]
        N = zm.shape[0]
        t = tau.float()

        # 1. Local (B, 1+K) hard 10-ppm DB CE over each query's truth (slot 0) + mined/foreign/hard negatives
        c_emb = zm[cand_slot]  # (B, 1+K, D)
        local_cos = torch.einsum("bd,bkd->bk", zs, c_emb)  # (B, 1+K)
        local_logits = local_cos * t
        # Mask invalid decoys and any negative whose metric_key hash matches query truth_hash (never mask slot 0!)
        neg_coll = (cand_hash[:, 1:] == truth_hash[:, None]) | (~cand_valid[:, 1:])
        local_mask = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=zs.device), neg_coll], dim=1)
        local_logits_m = local_logits.masked_fill(local_mask, -1e9)
        target_zero = torch.zeros(B, dtype=torch.long, device=zs.device)
        loss_local = F.cross_entropy(local_logits_m, target_zero)
        local_top1 = float((local_logits_m.argmax(dim=-1) == 0).float().mean().item())

        # 2. Global (B, N) in-batch InfoNCE across all ~3,000 unique batch molecules (truths + all 10-ppm decoys)
        glob_cos = zs @ zm.T  # (B, N)
        glob_logits = glob_cos * t
        # Mask any duplicate-key column `j != b`
        ar_b = torch.arange(B, device=zs.device)
        ar_n = torch.arange(N, device=zs.device)
        is_pos = ar_b[:, None] == ar_n[None, :]
        glob_coll = (mol_hash[None, :] == truth_hash[:, None]) & (~is_pos)
        glob_logits_m = glob_logits.masked_fill(glob_coll, -1e9)
        loss_global = F.cross_entropy(glob_logits_m, ar_b)
        glob_top1 = float((glob_logits_m.argmax(dim=-1) == ar_b).float().mean().item())

        # 3. Zero-cost rolled-spectrum anti-prior penalty: under a wrong spectrum `zs_roll`, truth must not
        # systematically outscore its 10-ppm DB decoys (prevents corpus/NP constant-direction shortcut -> table_perm!)
        loss_perm = zs.new_zeros(())
        perm_margin = 0.0
        if w_perm > 0.0 and B >= 2:
            zs_roll = torch.roll(zs, shifts=1, dims=0)
            roll_ok = truth_hash != torch.roll(truth_hash, shifts=1, dims=0)
            perm_cos = torch.einsum("bd,bkd->bk", zs_roll, c_emb)  # (B, 1+K)
            neg_valid = (~neg_coll).float()  # (B, K)
            neg_cnt = neg_valid.sum(dim=-1)  # (B,)
            valid_row = roll_ok & (neg_cnt > 0)
            if valid_row.any():
                neg_mean = (perm_cos[:, 1:] * neg_valid).sum(dim=-1) / neg_cnt.clamp(min=1.0)
                diff = (perm_cos[:, 0] - neg_mean) * t
                diff_v = diff[valid_row]
                loss_perm = (diff_v * diff_v).mean()
                perm_margin = float((perm_cos[:, 0] - neg_mean)[valid_row].mean().item())

        total = float(w_local) * loss_local + float(w_global) * loss_global + float(w_perm) * loss_perm
        # Diagnostic off-diagonal cosine spread (detects cone collapse immediately!)
        off_cos = float(glob_cos[~is_pos].mean().item()) if N > 1 else 0.0
        pos_cos = float(local_cos[:, 0].mean().item())
        metrics = {
            "loss": float(total.item()),
            "l_local": float(loss_local.item()),
            "l_global": float(loss_global.item()),
            "l_perm": float(loss_perm.item()),
            "top1_loc": local_top1,
            "top1_glob": glob_top1,
            "tau": float(t.item()),
            "pos_cos": pos_cos,
            "off_cos": off_cos,
            "perm_margin": perm_margin,
        }
        return total, metrics


def _build_strict_v4_blocked(
    root: Path = ROOT,
    *,
    s1p_excl_path: Path | None = None,
    v4_blocked_keys_path: Path | None = None,
    v4_blocked_owners_path: Path | None = None,
    v4_copy_scans_path: Path | None = None,
) -> tuple[set[str], set[int], np.ndarray | None, np.ndarray | None, dict]:
    """Strictest V4 zero-exposure closure across splits, CLEAN_SERIES, NP500, H1, W1, and Omni-V4."""
    if s1p_excl_path is None:
        s1p_excl_path = root / "data/tmp/inverse2_20261121/refit/s1-novel-z/inverse-prepared/splits/train_excluded_mols.npy"
    if v4_blocked_keys_path is None:
        v4_blocked_keys_path = root / "data/tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"
    if v4_blocked_owners_path is None:
        v4_blocked_owners_path = root / "data/tmp/omni_np_v4_20261125/corpus/blocked-owners.npy"
    if v4_copy_scans_path is None:
        v4_copy_scans_path = root / "data/tmp/omni_np_v4_20261125/corpus/blocked-copy-scans.npy"
    blocked_keys, blk_rec = build_blocked_keys(root)
    blocked_owners: set[int] = set(np.load(s1p_excl_path).tolist()) if s1p_excl_path.is_file() else set()
    cs_excl = None
    cs_rec: dict = {}
    if (root / "data/bench/series-guard/v2/held-corpus.parquet").is_file():
        cs_excl = held_panel_exclusion(CLEAN_SERIES, corpus=root / "data/corpus", bench=root / "data/bench")
        cs_keys = cs_excl.keys.drop_nulls().to_list()
        blocked_keys.update(cs_keys)
        blocked_owners.update(cs_excl.mols.tolist())
        cs_rec = {
            "panels": list(CLEAN_SERIES),
            "n_held_mols": int(len(cs_excl.mols)),
            "n_held_keys": int(len(cs_keys)),
            "n_held_spectra": int(cs_excl.spectra.sum()),
        }
    v4_bk_cnt = 0
    if v4_blocked_keys_path.is_file():
        v4_ks = pl.read_parquet(v4_blocked_keys_path)["metric_key"].drop_nulls().to_list()
        v4_bk_cnt = len(v4_ks)
        blocked_keys.update(v4_ks)
    v4_bo_cnt = 0
    if v4_blocked_owners_path.is_file():
        v4_bo = np.load(v4_blocked_owners_path).tolist()
        v4_bo_cnt = len(v4_bo)
        blocked_owners.update(v4_bo)
    v4_copy_scans = np.load(v4_copy_scans_path).astype(np.int64) if v4_copy_scans_path.is_file() else None
    cs_spec_mask = cs_excl.spectra if cs_excl is not None else None
    receipt = {
        "base_blocked": blk_rec,
        "clean_series": cs_rec,
        "v4_blocked_keys_count": v4_bk_cnt,
        "v4_blocked_owners_count": v4_bo_cnt,
        "v4_copy_scans_count": int(len(v4_copy_scans)) if v4_copy_scans is not None else 0,
        "total_blocked_keys": len(blocked_keys),
        "total_blocked_owners": len(blocked_owners),
        "blocked_keys_sha256": hashlib.sha256("\n".join(sorted(blocked_keys)).encode()).hexdigest(),
    }
    return blocked_keys, blocked_owners, cs_spec_mask, v4_copy_scans, receipt


def prepare_bienc_plan(
    out_dir: Path,
    *,
    root: Path = ROOT,
    spectra_part_dir: Path = DEFAULT_SPECTRA_PART,
    mols0_dir: Path = DEFAULT_MOLS0,
    max_mined: int = 16,
    max_foreign: int = 12,
    max_hard: int = 10,
    max_db_fallback: int = 12,
    e180_weight: float = 0.25,
    heavy_550_boost: float = 2.0,
    heavy_650_boost: float = 2.5,
    minor_owner_boost: float = 1.5,
    minor_adduct_scan_boost: float = 2.5,
    chunk_mols: int = 250_000,
) -> dict:
    """Build V4-clean owner/spectrum/decoy CSR plan + compact contiguous fp/graph store (zero RDKit, ~1 min CPU)."""
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp_dir = out_dir / "fp"
    gr_dir = out_dir / "graph"
    fp_dir.mkdir(exist_ok=True)
    gr_dir.mkdir(exist_ok=True)

    blocked_keys, blocked_owners, cs_spec_mask, v4_copy_scans, excl_rec = _build_strict_v4_blocked(root)
    blk_df = pl.DataFrame({"key": list(blocked_keys)})
    print(
        f"[prepare] V4 closure: {excl_rec['total_blocked_keys']:,} blocked keys, "
        f"{excl_rec['total_blocked_owners']:,} blocked owners ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    # 1. Load clean corpus structures with >=1 clean eligible spectrum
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

    # Eligible spectra filtered strictly to clean owners + clean scans
    sp_part = SpectrumPart.open(spectra_part_dir)
    el_spec = np.asarray(sp_part.spec, dtype=np.int64)
    sp_store = SpectrumStore(root / "data/corpus/spectra_store")
    meta = pl.read_parquet(
        root / "data/corpus/spectra_store/meta.parquet",
        columns=["mol_id", "precursor_mz", "adduct_id"],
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

    # Compact per-owner spectrum CSR (indexed by owner index 0..n_owners-1)
    oid_clean = mid_to_oid[m_sorted]
    assert (oid_clean >= 0).all()
    o_sp_cnt = np.bincount(oid_clean, minlength=n_owners)
    owner_spec_off = np.zeros(n_owners + 1, dtype=np.int64)
    np.cumsum(o_sp_cnt, out=owner_spec_off[1:])

    # Per-spectrum arrays aligned to SpectrumPart row `p` (store only for `p_sorted`? No, SpectrumPart has ~1.8M rows -> compact!)
    sp_pmz = meta["precursor_mz"].to_numpy().astype(np.float64)[el_spec]
    sp_add = meta["adduct_id"].to_numpy().astype(np.int32)[el_spec]
    add_chg = np.asarray(sp_store.adducts.charge, dtype=np.int8)
    sp_chg = np.where((sp_add >= 0) & (sp_add < len(add_chg)), add_chg[np.clip(sp_add, 0, len(add_chg) - 1)], 0)
    sp_pol = np.where(sp_chg > 0, 1, np.where(sp_chg < 0, 0, 2)).astype(np.int8)
    sp_ce = np.asarray(sp_store.ce[el_spec], dtype=np.float32)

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
    sp_add_w = add_w_lut[np.clip(sp_add, 0, len(add_names))]
    sp_is_minor = is_minor_lut[np.clip(sp_add, 0, len(add_names))]

    # Owner sampling weights: downweight e180-only, boost heavy (>=550 / >=650 Da) and minor-adduct owners
    owner_mass = st_act["mass"].fill_null(0.0).to_numpy().astype(np.float64)
    is_e180 = np.fromiter((libs == ["enveda-180"] for libs in st_act["libs"].to_list()), dtype=np.bool_, count=n_owners)
    has_minor = np.zeros(n_owners, dtype=np.bool_)
    minor_oids = np.unique(oid_clean[sp_is_minor[p_sorted]])
    has_minor[minor_oids] = True
    owner_w = np.where(is_e180, float(e180_weight), 1.0)
    owner_w *= np.where(owner_mass >= 650.0, float(heavy_650_boost), np.where(owner_mass >= 550.0, float(heavy_550_boost), 1.0))
    owner_w *= np.where(has_minor, float(minor_owner_boost), 1.0)
    owner_w = owner_w / owner_w.sum()

    print(
        f"[prepare] Clean owners={n_owners:,} (public/NP={int((~is_e180).sum()):,}, >=550={int((owner_mass >= 550).sum()):,}, "
        f"minor_adduct={int(has_minor.sum()):,}), clean_spectra={len(p_sorted):,} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    # 2. Load & filter 10-ppm DB hard negative tables (strictly excluding blocked keys & owner self-key!)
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

    # Supplement owners with few (<8) hard decoys using same-formula DB decoys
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

    # 3. Map ALL unique SMILES (owners + mined + foreign + hard) once via Polars Rust join in fp_cache & graph_cache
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
    fpc = fp_cache()
    gc = graph_cache()
    fp_map = fpc.found(uniq_s).rename({"row": "fp_row"})
    g_map = gc.found(uniq_s).rename({"row": "g_row"})
    smi_map = fp_map.join(g_map, on="smiles", how="inner").sort("fp_row")
    n_uniq = smi_map.height
    n_miss = len(uniq_s) - n_uniq
    print(
        f"[prepare] Unique SMILES={len(uniq_s):,}, cached_in_both={n_uniq:,}, missing={n_miss:,} "
        f"({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    fp_ok = smi_map["fp_row"].to_numpy().astype(np.int64)
    gr_ok = smi_map["g_row"].to_numpy().astype(np.int64)
    sm_lut = smi_map.select("smiles").with_columns(pl.Series("_uid", np.arange(n_uniq, dtype=np.int32)))

    # Map owners -> uid; zero out sampling weight for any rare uncached owner (e.g. 1/238k unparseable SMILES)
    st_uid = st_act.join(sm_lut, on="smiles", how="left")
    n_owner_miss = int(st_uid["_uid"].null_count())
    if n_owner_miss > 0:
        miss_mask = st_uid["_uid"].is_null().to_numpy()
        print(f"[prepare] Excluding {n_owner_miss} clean owner(s) absent from fp_cache/graph_cache", flush=True)
        owner_w[miss_mask] = 0.0
        owner_w /= owner_w.sum()
    owner_uid = st_uid["_uid"].fill_null(0).to_numpy().astype(np.int32)
    owner_hash = _str_hashes(st_act["key"])

    # Verify ZERO overlap of ALL owner + decoy keys with W1, NP500, H1, and v4 blocked keys!
    all_keys_check = pl.concat(
        [st_act.select("key"), df_mined.select("key"), df_foreign.select("key"), df_hard.select("key")]
    ).unique()
    overlap_n = all_keys_check.join(blk_df, on="key", how="inner").height
    if overlap_n != 0:
        raise RuntimeError(f"EXPOSURE VIOLATION: {overlap_n} keys overlapped with blocked_keys!")

    # Build per-owner CSR for each decoy bucket (mined, foreign, hard)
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

    # 4. Stream compact contiguous fp & graph stores in sorted chunks (low RAM, sequential reads!)
    t_pack = time.monotonic()
    fps = FingerprintStore.cached(fpc)
    graphs = GraphStore.cached(gc)

    fp_idx_s = _NpyStream(fp_dir / "idx.npy", np.uint16)
    fp_val_s = _NpyStream(fp_dir / "val.npy", np.uint8)
    fp_off_arr = np.empty(n_uniq + 1, dtype=np.int64)
    fp_off_arr[0] = 0
    fp_cur = 0

    g_data_s = _NpyStream(gr_dir / "data.npy", np.uint8)
    g_off_arr = np.empty(n_uniq + 1, dtype=np.int64)
    g_off_arr[0] = 0
    g_cur = 0

    for a in range(0, n_uniq, chunk_mols):
        b = min(a + chunk_mols, n_uniq)
        f_sub = fps.take(fp_ok[a:b])
        fp_idx_s.append(f_sub.idx.astype(np.uint16, copy=False))
        fp_val_s.append(f_sub.val.astype(np.uint8, copy=False))
        f_lens = np.diff(f_sub.off)
        np.cumsum(f_lens, out=fp_off_arr[a + 1 : b + 1])
        fp_off_arr[a + 1 : b + 1] += fp_cur
        fp_cur = int(fp_off_arr[b])

        g_sub_data, g_sub_off = graphs.gather(gr_ok[a:b])
        g_data_s.append(g_sub_data.astype(np.uint8, copy=False))
        g_lens = np.diff(g_sub_off)
        np.cumsum(g_lens, out=g_off_arr[a + 1 : b + 1])
        g_off_arr[a + 1 : b + 1] += g_cur
        g_cur = int(g_off_arr[b])

        release_random()

    fp_idx_s.close()
    fp_val_s.close()
    np.save(fp_dir / "off.npy", fp_off_arr)
    g_data_s.close()
    np.save(gr_dir / "off.npy", g_off_arr)

    # Save plan CSR arrays & metadata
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
        "n_public_np_owners": int((~is_e180).sum()),
        "n_heavy_550_owners": int((owner_mass >= 550.0).sum()),
        "n_minor_adduct_owners": int(has_minor.sum()),
        "n_clean_spectra": int(len(p_sorted)),
        "n_unique_mols": int(n_uniq),
        "n_missing_cache": int(n_miss),
        "n_mined_edges": int(len(mined_uid)),
        "n_foreign_edges": int(len(foreign_uid)),
        "n_hard_edges": int(len(hard_uid)),
        "zero_overlap_verified": True,
        "fp_nnz_total": int(fp_cur),
        "g_bytes_total": int(g_cur),
        "pack_seconds": round(time.monotonic() - t_pack, 2),
        "total_seconds": round(time.monotonic() - t0, 2),
        "spectra_part_dir": str(spectra_part_dir),
        "exclusion": excl_rec,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[prepare] DONE in {manifest['total_seconds']}s (pack={manifest['pack_seconds']}s): {json.dumps({k: manifest[k] for k in ('n_owners', 'n_unique_mols', 'n_mined_edges', 'n_foreign_edges', 'n_hard_edges', 'fp_nnz_total', 'g_bytes_total')})}", flush=True)
    return manifest


def _madvise_random(arr: np.ndarray) -> None:
    """Disable 128 KB kernel readahead on random-access mmaps (cuts page-cache thrashing ~32x)."""
    mm = getattr(arr, "_mmap", None)
    if mm is not None and hasattr(mm, "madvise"):
        with contextlib.suppress(OSError):
            mm.madvise(mmap.MADV_RANDOM)


class GpuFpStore:
    """GPU-resident CSR fingerprint store (~4.6 GB VRAM for 6.6M mols, ~0.08 ms gather, ZERO host I/O)."""

    def __init__(self, fp_dir: Path, device: torch.device, *, chunk_elems: int = 64_000_000):
        self.device = device
        idx_np = np.load(fp_dir / "idx.npy", mmap_mode="r")
        val_np = np.load(fp_dir / "val.npy", mmap_mode="r")
        off_np = np.load(fp_dir / "off.npy")

        # Stream directly to GPU in <=128 MB chunks so host anon never spikes by 4.6 GB!
        # Store uint16 bitwise as int16 (CUDA supports int16 indexing; mask & 0xFFFF recovers exact 0..65535).
        self.idx = torch.empty(len(idx_np), dtype=torch.int16, device=device)
        for a in range(0, len(idx_np), chunk_elems):
            b = min(a + chunk_elems, len(idx_np))
            self.idx[a:b].copy_(torch.from_numpy(np.array(idx_np[a:b], copy=True).view(np.int16)), non_blocking=True)
        self.val = torch.empty(len(val_np), dtype=torch.uint8, device=device)
        for a in range(0, len(val_np), chunk_elems):
            b = min(a + chunk_elems, len(val_np))
            self.val[a:b].copy_(torch.from_numpy(np.array(val_np[a:b], copy=True)), non_blocking=True)
        self.off = torch.from_numpy(off_np.astype(np.int64, copy=False)).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        release_random()

    def gather(self, uids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather `(fp_idx, fp_val, fp_row)` directly on device for `uids` (N,) int64."""
        starts = self.off[uids]
        lens = self.off[uids + 1] - starts
        tot = int(lens.sum().item())
        if tot == 0:
            z = torch.empty(0, dtype=torch.long, device=self.device)
            return z, torch.empty(0, dtype=torch.uint8, device=self.device), z
        off_out = torch.cumsum(lens, 0) - lens
        ar_n = torch.arange(uids.shape[0], device=self.device, dtype=torch.long)
        fp_row = torch.repeat_interleave(ar_n, lens)
        pos = torch.arange(tot, device=self.device, dtype=torch.long) + torch.repeat_interleave(starts - off_out, lens)
        return self.idx[pos].to(torch.int64) & 0xFFFF, self.val[pos], fp_row


def pack_bienc_molecules(
    uids: np.ndarray,
    fps: FingerprintStore | None,
    graphs: GraphStore,
    *,
    mols_cap: int,
    graph_rows: int,
    graph_row_len: int = 136,
    tower_tokens: int = 2,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Pack `<= mols_cap - 1` unique molecule `uids` into fixed-shape GraphEncoder + optional sparse FP arrays.

    Reads `uids` in ascending order for sequential mmap access, while placing each molecule into its original slot!
    When `fps is None`, fingerprints are gathered on GPU via `GpuFpStore` (zero host I/O).
    """
    n = len(uids)
    assert n <= mols_cap - 1, f"n={n} exceeds mols_cap-1={mols_cap - 1} (slot {mols_cap - 1} reserved for dummy)"
    fields = graph_fields(graph_rows, graph_row_len, mols_cap, tower_tokens)
    out = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in fields.items()}
    reset_graphs(out, dummy=mols_cap - 1)

    uids_i64 = uids.astype(np.int64, copy=False)
    ord_u = np.argsort(uids_i64, kind="mergesort")
    uids_s = uids_i64[ord_u]
    fitted_s = pack_graphs(graphs, uids_s, ord_u.astype(np.int64), out, pack_first_fit)
    fitted = np.zeros(n, dtype=np.bool_)
    fitted[ord_u] = fitted_s

    if fps is not None:
        fp_part = fps.take(uids_s)
        fp_lens = np.diff(fp_part.off)
        out["fp_idx"] = fp_part.idx.astype(np.int64, copy=False)
        out["fp_val"] = fp_part.val.astype(np.uint8, copy=False)
        out["fp_row"] = np.repeat(ord_u.astype(np.int64), fp_lens)
    return out, fitted


class BiEncBatchDataset(IterableDataset):
    """Multi-scan + 10-ppm hard-DB batch generator reading compact contiguous fp/graph mmaps."""

    def __init__(
        self,
        plan_dir: Path,
        spectra_part_dir: Path = DEFAULT_SPECTRA_PART,
        *,
        batch_size: int = 128,
        k_neg: int = 24,
        n_mined: int = 8,
        n_foreign: int = 8,
        n_hard: int = 8,
        p_max: int = 96,
        s_max: int = 6,
        mols_cap: int = 3264,
        graph_rows: int = 768,
        graph_row_len: int = 136,
        single_scan_prob: float = 0.35,
        ce_dropout: float = 0.35,
        trunc_prob: float = 0.35,
        gpu_fp: bool = True,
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
        self.gpu_fp = bool(gpu_fp)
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

        fps = None if self.gpu_fp else FingerprintStore.load(pd / "fp")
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
        if fps is not None:
            _madvise_random(fps.idx)
            _madvise_random(fps.val)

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
                    o = int(np.searchsorted(owner_cdf, rng.random()))
                    o = min(o, n_owners - 1)
                seen.add(o)
                out_o[i] = o
            return out_o

        def _pick_from_pool(off: np.ndarray, uid_arr: np.ndarray, h_arr: np.ndarray, oid: int, take: int) -> tuple[np.ndarray, np.ndarray]:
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

            # Place all B truth molecules FIRST at slots 0..B-1 (guaranteed unique since oids are unique, and
            # handle rare duplicate SMILES across owners via uid->slot map while keeping slot b = truth[b])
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

                # Sample up to n_mined + n_foreign + n_hard 10-ppm DB hard negatives; reallocate spare quota!
                um, hm = _pick_from_pool(mined_off, mined_uid, mined_hash, oid, self.n_mined)
                uf, hf = _pick_from_pool(foreign_off, foreign_uid, foreign_hash, oid, self.n_foreign)
                uh, hh = _pick_from_pool(hard_off, hard_uid, hard_hash, oid, self.n_hard)

                picked_u = list(um.tolist()) + list(uf.tolist()) + list(uh.tolist())
                picked_h = list(hm.tolist()) + list(hf.tolist()) + list(hh.tolist())

                # Reallocate shortfall from any remaining bucket of the same owner
                if len(picked_u) < K:
                    seen_h = set(picked_h)
                    seen_h.add(int(truth_hash[bi]))
                    for off_x, uid_x, h_x in (
                        (mined_off, mined_uid, mined_hash),
                        (hard_off, hard_uid, hard_hash),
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

            # Pack multi-scan spectrum bags (100% parity with TreeCrossBatchDataset & eval_biencoders.py!)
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
            mol_packed, fitted = pack_bienc_molecules(
                mol_uids_arr,
                fps,
                graphs,
                mols_cap=self.mols_cap,
                graph_rows=self.graph_rows,
                graph_row_len=self.graph_row_len,
            )
            # If any rare decoy overflowed graph_rows, cleanly mask it out (truths always fit in 1024 rows)
            if not fitted.all():
                cand_valid[:, 1:] &= fitted[cand_slot[:, 1:]]

            out_batch = {
                "n_mols": len(mol_uids),
                "mol_uids": mol_uids_arr,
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
            if not self.gpu_fp:
                out_batch["fp_idx"] = mol_packed["fp_idx"]
                out_batch["fp_val"] = mol_packed["fp_val"]
                out_batch["fp_row"] = mol_packed["fp_row"]
            yield out_batch


@dataclass
class BiEncTrainConfig:
    plan_dir: str = "data/tmp/stage1_ret_20261127/bienc_v1_plan"
    run_dir: str = "runs/treecross/stage1-bienc-v1"
    warm_ckpt: str = str(DEFAULT_WARM_CKPT)
    spectra_part_dir: str = str(DEFAULT_SPECTRA_PART)
    batch_size: int = 128
    k_neg: int = 24
    n_mined: int = 8
    n_foreign: int = 8
    n_hard: int = 8
    p_max: int = 96
    s_max: int = 6
    mols_cap: int = 3264
    graph_rows: int = 768
    graph_row_len: int = 136
    single_scan_prob: float = 0.35
    ce_dropout: float = 0.35
    trunc_prob: float = 0.35
    fp_bit_dropout: float = 0.10
    dropout: float = 0.10
    w_local: float = 0.55
    w_global: float = 0.45
    w_perm: float = 0.03
    init_tau: float = 16.0
    max_tau: float = 32.0
    steps: int = 6000
    warmup_steps: int = 300
    lr: float = 2.0e-4
    muon_lr: float = 1.5e-3
    weight_decay: float = 0.02
    muon_wd: float = 0.02
    min_lr_frac: float = 0.05
    max_grad_norm: float = 1.0
    ema_decay: float = 0.997
    workers: int = 3
    log_every: int = 100
    save_every: int = 2000
    profile_steps: int = 0
    compile: bool = True
    seed: int = 0


def _build_optimizers(model: Stage1BiEncoder, cfg: BiEncTrainConfig) -> list[torch.optim.Optimizer]:
    muon_p: list[torch.nn.Parameter] = []
    adam_decay: list[torch.nn.Parameter] = []
    adam_nodecay: list[torch.nn.Parameter] = []
    skip_sub = ("emb", "fp_weight", "embed_out", "pool_q")
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and min(p.shape) >= 32 and not any(s in name for s in skip_sub):
            muon_p.append(p)
        elif p.ndim >= 2 and not any(t in name for t in ("emb", "fp_weight", "bond_bias")):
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


def _lr_scale(step: int, cfg: BiEncTrainConfig) -> float:
    if step < cfg.warmup_steps:
        return float(step + 1) / float(max(1, cfg.warmup_steps))
    prog = float(step - cfg.warmup_steps) / float(max(1, cfg.steps - cfg.warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return cfg.min_lr_frac + 0.5 * (1.0 - cfg.min_lr_frac) * (1.0 + math.cos(math.pi * prog))


def _collate_identity(items):
    return items[0]


def run_train(cfg: BiEncTrainConfig) -> None:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    plan_dir = Path(cfg.plan_dir)
    manifest = json.loads((plan_dir / "manifest.json").read_text())
    assert manifest.get("zero_overlap_verified") is True, "plan manifest missing zero_overlap_verified!"

    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"

    mcfg = BiEncModelConfig(
        p_max=cfg.p_max,
        s_max=cfg.s_max,
        fp_bit_dropout=cfg.fp_bit_dropout,
        dropout=cfg.dropout,
        init_tau=cfg.init_tau,
        max_tau=cfg.max_tau,
    )
    model = Stage1BiEncoder(mcfg).to(device)
    if cfg.warm_ckpt:
        st = torch.load(cfg.warm_ckpt, map_location="cpu", weights_only=False)
        model.load_from_treecross_state(st["model"])
        print(f"Warm-started Stage1BiEncoder strictly from {cfg.warm_ckpt}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Stage1BiEncoder params={n_params:,} device={device}", flush=True)
    (run_dir / "config.json").write_text(
        json.dumps({"train": asdict(cfg), "model": asdict(mcfg), "plan": manifest}, indent=2) + "\n"
    )

    opts = _build_optimizers(model, cfg)
    ema = EMA(list(model.parameters()), decay=cfg.ema_decay)

    spec_fn = torch.compile(model.encode_spec, fullgraph=True) if (cfg.compile and device.type == "cuda") else model.encode_spec
    graph_fn = torch.compile(model.encode_mol_graph, fullgraph=True) if (cfg.compile and device.type == "cuda") else model.encode_mol_graph

    use_gpu_fp = device.type == "cuda"
    gpu_fp_store = GpuFpStore(plan_dir / "fp", device) if use_gpu_fp else None
    if gpu_fp_store is not None:
        fp_gb = (gpu_fp_store.idx.nbytes + gpu_fp_store.val.nbytes + gpu_fp_store.off.nbytes) / (1024**3)
        print(f"Loaded GPU-resident GpuFpStore: {fp_gb:.2f} GiB VRAM (0 host I/O!)", flush=True)

    ds = BiEncBatchDataset(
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
        gpu_fp=use_gpu_fp,
        seed=cfg.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=1,
        num_workers=cfg.workers,
        collate_fn=_collate_identity,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(cfg.workers > 0),
        prefetch_factor=2 if cfg.workers > 0 else None,
    )
    it = iter(loader)
    target_steps = cfg.profile_steps if cfg.profile_steps > 0 else cfg.steps

    def _save_ckpt(path: Path, step_num: int) -> None:
        raw_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        with ema.applied():
            ema_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(
            {
                "step": step_num,
                "model_config": asdict(mcfg),
                "train_config": asdict(cfg),
                "model": ema_sd,
                "raw_model": raw_sd,
                "fit_exclusion_receipt": manifest["exclusion"],
            },
            path,
        )

    with Scope() as scope:
        t_start = time.monotonic()
        t_steady = 0.0
        steady_steps = 0
        loader_wait_s = 0.0
        acc: dict[str, float] = {}
        acc_n = 0

        for step in range(1, target_steps + 1):
            t_ld0 = time.monotonic()
            b = next(it)
            loader_wait_s += time.monotonic() - t_ld0

            if step == 4:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_steady = time.monotonic()
                steady_steps = 0
                loader_wait_s = 0.0

            sc = _lr_scale(step - 1, cfg)
            set_lr_scale(opts, sc)

            n_mols = int(b["n_mols"])
            dev_b = {
                k: torch.from_numpy(v).to(device, non_blocking=True)
                for k, v in b.items()
                if k != "n_mols"
            }

            for o in opts:
                o.zero_grad(set_to_none=True)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                z_spec = spec_fn(
                    dev_b["mz"],
                    dev_b["pmz"],
                    dev_b["w"],
                    dev_b["peak_valid"],
                    dev_b["scan_idx"],
                    dev_b["adduct"],
                    dev_b["polarity"],
                    dev_b["ce"],
                    dev_b["s_valid"],
                    dev_b["s_add"],
                    dev_b["s_pol"],
                    dev_b["s_ce"],
                    dev_b["s_energy"],
                )
                if gpu_fp_store is not None:
                    fp_idx_t, fp_val_t, fp_row_t = gpu_fp_store.gather(dev_b["mol_uids"])
                else:
                    fp_idx_t, fp_val_t, fp_row_t = dev_b["fp_idx"], dev_b["fp_val"], dev_b["fp_row"]
                z_mol = model.encode_mol(
                    dev_b["g_feat"],
                    dev_b["g_kind"],
                    dev_b["g_mol"],
                    dev_b["g_bond_pos"],
                    dev_b["g_bond"],
                    dev_b["g_mol_tok"],
                    fp_idx_t,
                    fp_val_t,
                    fp_row_t,
                    n_mols,
                    graph_fn=graph_fn,
                )
                loss, m = compute_bienc_loss(
                    z_spec,
                    z_mol,
                    dev_b["cand_slot"],
                    dev_b["cand_valid"],
                    dev_b["cand_hash"],
                    dev_b["mol_hash"],
                    dev_b["truth_hash"],
                    model.tau(),
                    w_local=cfg.w_local,
                    w_global=cfg.w_global,
                    w_perm=cfg.w_perm,
                )

            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item())
            if not math.isfinite(gnorm):
                raise RuntimeError(f"Non-finite grad_norm={gnorm} at step {step}!")
            for o in opts:
                o.step()
            ema.update()

            m["gnorm"] = gnorm
            m["n_mols"] = float(n_mols)
            for k, v in m.items():
                acc[k] = acc.get(k, 0.0) + v
            acc_n += 1
            if step >= 4:
                steady_steps += 1

            should_log = (step % cfg.log_every == 0) or (step == target_steps) or (cfg.profile_steps > 0 and step in (1, 3, 10, target_steps))
            if should_log:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                avg = {k: round(v / max(acc_n, 1), 4) for k, v in acc.items()}
                ms_step = (
                    ((time.monotonic() - t_steady) / max(steady_steps, 1)) * 1000.0
                    if steady_steps > 0
                    else ((time.monotonic() - t_start) / step) * 1000.0
                )
                ld_pct = 100.0 * loader_wait_s / max(time.monotonic() - (t_steady if steady_steps > 0 else t_start), 1e-6)
                vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
                rec = {
                    "step": step,
                    "wall_s": round(time.monotonic() - t_start, 1),
                    "ms_step": round(ms_step, 1),
                    "ld_pct": round(ld_pct, 1),
                    "vram_gb": round(vram_gb, 2),
                    "lr_scale": round(sc, 4),
                    **avg,
                }
                print(json.dumps(rec), flush=True)
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                acc.clear()
                acc_n = 0

            if cfg.profile_steps == 0 and cfg.save_every > 0 and (step % cfg.save_every == 0):
                _save_ckpt(run_dir / f"ema_step{step}.pt", step)

        if cfg.profile_steps == 0:
            _save_ckpt(run_dir / "ema_fixed.pt", target_steps)
            print(f"Saved final checkpoint: {run_dir / 'ema_fixed.pt'}", flush=True)

    print("SCOPE:", json.dumps(scope.report()), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage1-BiEnc plan builder and trainer.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--out-dir", type=Path, required=True)
    p_prep.add_argument("--max-mined", type=int, default=16)
    p_prep.add_argument("--max-foreign", type=int, default=12)
    p_prep.add_argument("--max-hard", type=int, default=10)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--plan-dir", type=str, default=BiEncTrainConfig.plan_dir)
    p_tr.add_argument("--run-dir", type=str, default=BiEncTrainConfig.run_dir)
    p_tr.add_argument("--warm-ckpt", type=str, default=BiEncTrainConfig.warm_ckpt)
    p_tr.add_argument("--batch-size", type=int, default=128)
    p_tr.add_argument("--k-neg", type=int, default=24)
    p_tr.add_argument("--steps", type=int, default=6000)
    p_tr.add_argument("--warmup-steps", type=int, default=300)
    p_tr.add_argument("--lr", type=float, default=2.0e-4)
    p_tr.add_argument("--muon-lr", type=float, default=1.5e-3)
    p_tr.add_argument("--w-local", type=float, default=0.55)
    p_tr.add_argument("--w-global", type=float, default=0.45)
    p_tr.add_argument("--w-perm", type=float, default=0.03)
    p_tr.add_argument("--fp-bit-dropout", type=float, default=0.10)
    p_tr.add_argument("--ce-dropout", type=float, default=0.35)
    p_tr.add_argument("--workers", type=int, default=3)
    p_tr.add_argument("--log-every", type=int, default=100)
    p_tr.add_argument("--save-every", type=int, default=2000)
    p_tr.add_argument("--profile-steps", type=int, default=0)
    p_tr.add_argument("--no-compile", action="store_true")
    p_tr.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare_bienc_plan(
            args.out_dir,
            max_mined=args.max_mined,
            max_foreign=args.max_foreign,
            max_hard=args.max_hard,
        )
    elif args.cmd == "train":
        cfg = BiEncTrainConfig(
            plan_dir=args.plan_dir,
            run_dir=args.run_dir,
            warm_ckpt=args.warm_ckpt,
            batch_size=args.batch_size,
            k_neg=args.k_neg,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            lr=args.lr,
            muon_lr=args.muon_lr,
            w_local=args.w_local,
            w_global=args.w_global,
            w_perm=args.w_perm,
            fp_bit_dropout=args.fp_bit_dropout,
            ce_dropout=args.ce_dropout,
            workers=args.workers,
            log_every=args.log_every,
            save_every=args.save_every,
            profile_steps=args.profile_steps,
            compile=not args.no_compile,
            seed=args.seed,
        )
        run_train(cfg)


if __name__ == "__main__":
    main()
