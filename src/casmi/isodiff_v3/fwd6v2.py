"""IsoDiff-v3-Fwd6v2: Direct Peak-Level Pairwise/Setwise Isomer Differentiator on
100% H2-Alias-Clean Frozen `Forward-v6b-v2-AliasClean`.

Key architectural & systems upgrades over legacy `IsoDiff-v3 (Fwd5 + Fwd4.5)`:
  1. 100% H2-Alias-Clean Single Backbone & Corpus (Fail-Closed Provenance):
     - Strictly requires frozen `Forward-v6b-v2-AliasClean` (`ema_best.pt`, verified SHA-256
       and `audit.{h2_alias_closure_leak_check,h2_mask_leak_check,v4_leak_check} == 0`).
     - Explicitly refuses `forward_v6_libopen2_epoch_v1` and verifies `epoch_v2` `build_report.json`.
     - Drops legacy `Forward-v4.5` (eliminating both its H2-alias exposure AND its `-0.0695`
       Zero-CE cliff on `H1` Orbitrap, while halving backbone latency & VRAM).
  2. Direct Peak-Level Competitive Leave-One-Out (`j != i`) Differentials:
     - Observed peaks: `gain - mean_{j!=i}(gain)`, `gain - max_{j!=i}(gain)` (uniqueness margin),
       `resp - mean_{j!=i}(resp)`, `resp - max_{j!=i}(resp)`, and sub-ppm mass-defect advantage
       `|dmz_ppm(i)| - min_{j!=i}|dmz_ppm(j)|`.
     - Absent peaks: `P_k(i) - min_{j!=i} P_k(j)` and `P_k(i) - mean_{j!=i} P_k(j)` gated by
       candidate-symmetric scan explanation strength.
     - 2-layer Peak-x-Candidate Axial Cross-Attention (`d_model=96, n_heads=4`) + exact
       antisymmetric pairwise Graph-Diff x Differential-Peak cross-attention (`A = -A^T`).
     - Multi-CE breakdown trajectory (via Anchored Latent-CE `q_ge`) + Dual-Polarity self-consistency.
     - ZERO static molecule-identity features -> SwapGuard PASS (`perm_mrr <= 0.100`) by construction.
  3. Zero-Sync, `torch.compile`-Ready GPU Execution:
     - Removes `torch.nonzero(pk_active)` host sync from forward pass (static-shape masked ops).
     - Uses `compact_match` + `torch._assert_async` during training (zero `.item()` stalls).
     - Supports arbitrary `K` (`K=8` training, `K=16` Stage-A finalist scoring).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from casmi.e2s.gpumatch import columns, expand, item_mz
from casmi.forward.data import ITEMS, N_PEAK_FEATURES
from casmi.forward.model import INDEX_FIELDS, LOGIT_CAP
from casmi.forward.physics_v5 import (
    ForwardPhysicsV5,
    compute_breakdown_features,
    grass_safe_weights,
    safe_row_lse,
    segment_lse_1d,
    segment_lse_2d,
    spec_denoise_keep_mask,
)
from casmi.isodiff_v2.extractor import (
    _seg_softmax,
    _seg_sum,
    load_forward_v5,
)
from casmi.isodiff_v3.extractor import (
    ANCHORED_CE_GRID,
    N_LCE_HYPS,
    N_SCAN_FEAT_V3,
    build_v3_scan_features,
    compute_anchored_latent_ce_gpu,
)
from casmi.kernels.item_presence import item_presence
from casmi.kernels.match_lik import (
    compact_match,
    compact_match_exact,
    match_likelihood,
)
from casmi.specduel.model import (
    CandidateAxisBlock,
    _masked_max_k,
    _masked_mean_k,
    _masked_min_k,
    build_comparative_absent_tensor,
)
from casmi.specworld.data import check_unsealed

EXPECTED_FWD6V2_CKPT_SHA256 = "e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5"
PINNED_LIB2_STRUCTURES_SHA256 = "d2f5772f5af56ee992b1450f08f6d3145355da446da659790b0fb83dca5b59cc"
PINNED_H2_EMBARGO_MASK_SHA256 = "43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70"
DEFAULT_FWD6V2_REL = Path("runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt")
DEFAULT_EPOCH_V2_REL = Path("data/cache/forward_v6_libopen2_epoch_v2")
FORMAT_FWD6V2 = "casmi-isodiff-v3-fwd6v2"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_fwd6v2_provenance(
    ckpt_path: Path,
    epoch_v2_dir: Path | None = None,
    *,
    expected_sha256: str = EXPECTED_FWD6V2_CKPT_SHA256,
) -> dict[str, Any]:
    """Fail-closed provenance check for 100% H2-alias-clean Forward-v6b-v2 & epoch_v2 corpus."""
    ckpt_p = check_unsealed(Path(ckpt_path))
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"[IsoDiff-v3-Fwd6v2] Missing Forward-v6b-v2 checkpoint: {ckpt_p}")

    actual_sha = _sha256_file(ckpt_p)
    if expected_sha256 and actual_sha != expected_sha256:
        raise RuntimeError(
            f"[IsoDiff-v3-Fwd6v2] FAIL-CLOSED checkpoint SHA-256 mismatch for {ckpt_p}: "
            f"got {actual_sha}, expected {expected_sha256}"
        )

    cfg_p = ckpt_p.parent / "config.json"
    if not cfg_p.is_file():
        raise RuntimeError(f"[IsoDiff-v3-Fwd6v2] FAIL-CLOSED missing backbone config.json: {cfg_p}")
    cfg = json.loads(cfg_p.read_text())
    audit = cfg.get("audit") or {}
    for k in ("h2_alias_closure_leak_check", "h2_mask_leak_check", "v4_leak_check"):
        if audit.get(k) != 0:
            raise RuntimeError(
                f"[IsoDiff-v3-Fwd6v2] FAIL-CLOSED backbone audit.{k}={audit.get(k)!r} != 0 ({cfg_p})"
            )

    prov: dict[str, Any] = {
        "ckpt_path": str(ckpt_p),
        "ckpt_sha256": actual_sha,
        "lineage": cfg.get("lineage", ""),
        "backbone_audit": {
            "h2_alias_closure_leak_check": int(audit["h2_alias_closure_leak_check"]),
            "h2_mask_leak_check": int(audit["h2_mask_leak_check"]),
            "v4_leak_check": int(audit["v4_leak_check"]),
        },
    }

    if epoch_v2_dir is not None:
        ep_p = check_unsealed(Path(epoch_v2_dir))
        if "epoch_v1" in str(ep_p):
            raise RuntimeError(f"[IsoDiff-v3-Fwd6v2] FAIL-CLOSED refusing deprecated epoch_v1 path: {ep_p}")
        rep_p = ep_p / "build_report.json"
        if not rep_p.is_file():
            raise RuntimeError(f"[IsoDiff-v3-Fwd6v2] FAIL-CLOSED missing epoch_v2 build_report.json: {rep_p}")
        rep = json.loads(rep_p.read_text())
        for k in ("h2_alias_closure_leak_check", "h2_mask_leak_check", "v4_leak_check"):
            if rep.get(k) != 0:
                raise RuntimeError(
                    f"[IsoDiff-v3-Fwd6v2] FAIL-CLOSED epoch_v2 {k}={rep.get(k)!r} != 0 ({rep_p})"
                )
        prov["epoch_v2_dir"] = str(ep_p)
        prov["epoch_v2_owners"] = int((rep.get("totals") or {}).get("owners", 0))
        prov["epoch_v2_scans"] = int((rep.get("totals") or {}).get("scans", 0))
        prov["epoch_v2_h2_alias_keys"] = int(
            (rep.get("h2_alias_closure_stats") or {}).get("n_h2_alias_keys", 0)
        )
    return prov


def build_h2_alias_blocked_keys(
    data_root: Path,
    *,
    workers: int = 4,
    include_canonical_smiles: bool = True,
) -> set[str]:
    """Build pinned, fixed-point opaque H2 alias closure + V4 blocked key set without reading sealed H2.

    Verifies pinned SHA-256 of BOTH `library_open_v2/structures.parquet` AND
    `splits/h2_embargo_mask_library_open_v2.npy`, then runs a `while changed:` fixed-point
    alias closure over stored `key`, `train_ik14s`, and canonical `metric_keys(smiles)`.
    """
    lib_dir = check_unsealed(data_root / "library_open_v2")
    st_path = lib_dir / "structures.parquet"
    mask_path = check_unsealed(data_root / "splits/h2_embargo_mask_library_open_v2.npy")
    mask_meta_path = check_unsealed(data_root / "splits/h2_embargo_mask_library_open_v2.json")

    st_sha = _sha256_file(st_path)
    if st_sha != PINNED_LIB2_STRUCTURES_SHA256:
        raise RuntimeError(
            f"[IsoDiff-v3-Fwd6v2] FAIL-CLOSED structures.parquet SHA mismatch: {st_sha} != {PINNED_LIB2_STRUCTURES_SHA256}"
        )
    mask_sha = _sha256_file(mask_path)
    if mask_sha != PINNED_H2_EMBARGO_MASK_SHA256:
        raise RuntimeError(
            f"[IsoDiff-v3-Fwd6v2] FAIL-CLOSED h2 embargo mask SHA mismatch: {mask_sha} != {PINNED_H2_EMBARGO_MASK_SHA256}"
        )

    mask_meta = json.loads(mask_meta_path.read_text())
    h2_drop = np.load(mask_path, allow_pickle=False)
    if h2_drop.dtype != np.bool_ or len(h2_drop) != int(mask_meta["n_library_rows"]):
        raise RuntimeError(f"Unexpected H2 embargo mask shape/dtype: {h2_drop.shape}, {h2_drop.dtype}")

    st_schema = pl.read_parquet_schema(st_path)
    cols = ["key"]
    if "train_ik14s" in st_schema:
        cols.append("train_ik14s")
    if include_canonical_smiles and "smiles" in st_schema:
        cols.append("smiles")
    st = pl.read_parquet(st_path, columns=cols)
    if st.height != len(h2_drop):
        raise RuntimeError(f"structures.parquet height {st.height} != mask len {len(h2_drop)}")

    keys_col = st["key"].to_list()
    aliases_col = st["train_ik14s"].to_list() if "train_ik14s" in st.columns else None
    smiles_col = st["smiles"].to_list() if "smiles" in st.columns else None

    # Seed blocked set from h2_drop rows + V4 blocked keys
    blocked: set[str] = set()
    v4_bk_path = check_unsealed(data_root / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet")
    if v4_bk_path.is_file():
        blocked.update(
            str(k)
            for k in pl.read_parquet(v4_bk_path, columns=["metric_key"])["metric_key"].drop_nulls().to_list()
            if k
        )

    dropped_rows: set[int] = set(np.flatnonzero(h2_drop).tolist())
    # Build key -> row indices map for fast fixed-point expansion
    key_to_rows: dict[str, list[int]] = {}
    for idx, k in enumerate(keys_col):
        if k:
            key_to_rows.setdefault(str(k), []).append(idx)
    if aliases_col is not None:
        for idx, al in enumerate(aliases_col):
            if al:
                for a in al:
                    if a:
                        key_to_rows.setdefault(str(a), []).append(idx)

    # Seed blocked keys from initial dropped rows
    for idx in dropped_rows:
        if keys_col[idx]:
            blocked.add(str(keys_col[idx]))
        if aliases_col is not None and aliases_col[idx]:
            for a in aliases_col[idx]:
                if a:
                    blocked.add(str(a))

    # True fixed-point alias closure (`while changed:`): expand through stored key, train_ik14s, AND canonical metric_keys(smiles)!
    canonical_done_rows: set[int] = set()
    changed = True
    while changed:
        changed = False
        # 1) Pull in any row whose key or train_ik14s hits `blocked`
        new_rows: list[int] = []
        for k in list(blocked):
            for idx in key_to_rows.get(k, ()):
                if idx not in dropped_rows:
                    dropped_rows.add(idx)
                    new_rows.append(idx)
                    if keys_col[idx] and str(keys_col[idx]) not in blocked:
                        blocked.add(str(keys_col[idx]))
                        changed = True
                    if aliases_col is not None and aliases_col[idx]:
                        for a in aliases_col[idx]:
                            if a and str(a) not in blocked:
                                blocked.add(str(a))
                                changed = True

        # 2) Compute canonical metric_keys(smiles) for newly added dropped rows
        if include_canonical_smiles and smiles_col is not None:
            todo_rows = [idx for idx in dropped_rows if idx not in canonical_done_rows]
            if todo_rows:
                from casmi.specuni.expanded_data import canonical_metric_keys_for_smiles

                todo_smis = [str(smiles_col[idx]) for idx in todo_rows if smiles_col[idx]]
                canonical_done_rows.update(todo_rows)
                if todo_smis:
                    for mk in canonical_metric_keys_for_smiles(todo_smis, workers=max(1, int(workers))):
                        if mk and str(mk) not in blocked:
                            blocked.add(str(mk))
                            changed = True
        if new_rows:
            changed = True

    return blocked


def load_verified_fwd6v2(
    ckpt_path: Path,
    device: torch.device,
    *,
    epoch_v2_dir: Path | None = None,
    expected_sha256: str = EXPECTED_FWD6V2_CKPT_SHA256,
) -> tuple[ForwardPhysicsV5, dict[str, Any]]:
    """Fail-closed load of frozen 100% H2-alias-clean Forward-v6b-v2-AliasClean."""
    prov = verify_fwd6v2_provenance(ckpt_path, epoch_v2_dir, expected_sha256=expected_sha256)
    model = load_forward_v5(ckpt_path, device)
    model.eval().requires_grad_(False)
    return model, prov


# ---------------------------------------------------------------------------
# Leave-One-Out (j != i) Candidate-Permutation-Equivariant Reductions
# ---------------------------------------------------------------------------

def _loo_mean(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Mean over all valid `j != i` along `dim`. Exact 0 where <=1 valid candidate."""
    m = mask.unsqueeze(-1) if x.ndim == mask.ndim + 1 else mask
    mf = m.to(x.dtype)
    xm = torch.where(m, x, torch.zeros_like(x))
    total = xm.sum(dim=dim, keepdim=True)
    cnt = mf.sum(dim=dim, keepdim=True)
    other_cnt = (cnt - mf).clamp_min(1.0)
    other_sum = total - xm
    has_other = (cnt - mf) > 0.5
    return torch.where(m & has_other, other_sum / other_cnt, torch.zeros_like(x))


def _loo_max(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Max over all valid `j != i` along `dim` (top-2 trick, O(K), exact permutation-equivariant!)."""
    K = x.shape[dim]
    if K <= 1:
        return torch.zeros_like(x)
    neg_inf = torch.full_like(x, -1e9)
    xm = torch.where(mask, x, neg_inf)
    top2_vals, top2_idx = torch.topk(xm, k=2, dim=dim)
    max1 = top2_vals.select(dim, 0).unsqueeze(dim)
    max2 = top2_vals.select(dim, 1).unsqueeze(dim)
    idx1 = top2_idx.select(dim, 0).unsqueeze(dim)
    pos = torch.arange(K, device=x.device).view(*([1] * dim + [K] + [1] * (x.ndim - dim - 1)))
    is_top1 = pos == idx1
    loo = torch.where(is_top1, max2, max1)
    cnt = mask.sum(dim=dim, keepdim=True)
    has_other = (cnt - mask.to(cnt.dtype)) > 0
    return torch.where(mask & has_other, loo, torch.zeros_like(x))


def _loo_min(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Min over all valid `j != i` along `dim`."""
    return -_loo_max(-x, mask, dim=dim)


# ---------------------------------------------------------------------------
# Frozen Forward-v6b-v2 Single-Backbone Anchored Latent-CE Extractor
# ---------------------------------------------------------------------------

class Fwd6v2LatentCEExtractor(nn.Module):
    """Frozen Forward-v6b-v2-AliasClean (+ Trunk-Once Anchored Latent-CE) evidence extractor.

    Zero `Forward-v4.5` overhead and zero `.item()` host syncs during training.
    """

    def __init__(
        self,
        forward_v6: ForwardPhysicsV5,
        *,
        d_frag_emb: int = 48,
        top_ions: int = 24,
        dropout: float = 0.10,
        ce_grid: tuple[float, ...] = ANCHORED_CE_GRID,
    ):
        super().__init__()
        self.forward_v6 = forward_v6.eval().requires_grad_(False)
        self.d_pair = int(forward_v6.cfg.d_pair)
        self.d_model = int(forward_v6.cfg.d_model)
        self.d_frag_emb = int(d_frag_emb)
        self.top_ions = int(top_ions)
        self.ce_grid = tuple(float(g) for g in ce_grid)

        self.frag_proj = nn.Sequential(
            nn.LayerNorm(self.d_pair),
            nn.Linear(self.d_pair, 2 * d_frag_emb),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_frag_emb, d_frag_emb),
            nn.LayerNorm(d_frag_emb),
        )
        self.atom_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, d_frag_emb),
            nn.LayerNorm(d_frag_emb),
        )

    def _run_frozen_v6_and_lce(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        hits: int,
        *,
        ce_drop_inst: torch.Tensor | None = None,
        exact_match: bool = False,
        capture_atoms: bool = True,
    ) -> dict[str, torch.Tensor]:
        batch, physical = expand(raw, shape)
        if ce_drop_inst is not None:
            ce_in = batch["ce"].masked_fill(ce_drop_inst[:, None], float("nan"))
            batch = dict(batch)
            batch["ce"] = ce_in
        full = batch | physical
        indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
        model = self.forward_v6
        dev = indexed["row_spec"].device
        R = indexed["row_spec"].shape[0]
        S = batch["spec_valid"].shape[0]
        denoise_on = model.cfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")

        with torch.no_grad():
            with torch.autocast(dev.type, enabled=False):
                peak_keep = spec_denoise_keep_mask(
                    full["peak_mz"],
                    batch["peak_w"],
                    batch["peak_spec"],
                    full["spec_pmz"],
                    full["spec_charge"],
                    batch["spec_valid"],
                    model.cfg.denoise_mode,
                    presorted=True,
                )
                w_safe, f_obs = grass_safe_weights(
                    batch["peak_w"],
                    batch["peak_spec"],
                    batch["spec_valid"],
                    model.cfg.grass_tau,
                    presorted=True,
                    peak_keep=peak_keep if denoise_on else None,
                )
                breakdown_all = compute_breakdown_features(
                    full["peak_mz"],
                    w_safe,
                    peak_keep,
                    batch["peak_spec"],
                    full["spec_pmz"],
                    full["spec_charge"],
                    presorted=True,
                )
                breakdown_6 = breakdown_all[:, :6]

                ce_eff, live, log_pi, has_ce = model.obs.calibrate_ce(
                    indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
                )
                ce_eff, log_pi, _ = model.apply_latent_ce(
                    ce_eff,
                    log_pi,
                    has_ce,
                    indexed["domain_id"],
                    full["peak_mz"],
                    w_safe,
                    peak_keep,
                    batch["peak_spec"],
                    full["spec_pmz"],
                    full["spec_charge"],
                    batch["spec_valid"],
                    ce_true=None,
                    presorted=True,
                )
                pi_raw = torch.where(live, torch.exp(log_pi.clamp(-40.0, 0.0)), torch.zeros_like(log_pi))
                pi_norm = pi_raw / pi_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                ce_nat_mean = (pi_norm * ce_eff).sum(dim=-1).clamp(2.0, 180.0)

            captured: list[torch.Tensor] = []
            hook = None
            if capture_atoms:
                def _grab_mol(_mod, _inp, out):
                    captured.append(out[0])
                hook = model.mol.register_forward_hook(_grab_mol)
            try:
                frag, glob = model.fragment_states(indexed)
            finally:
                if hook is not None:
                    hook.remove()
            if capture_atoms and captured:
                tok_is_atom = indexed["tok_kind"] == 2
                atom_h_tok = captured[0] * tok_is_atom[:, None].to(captured[0].dtype)
            else:
                atom_h_tok = None

            with torch.autocast(dev.type, enabled=False):
                cond_base = model.base_cond(indexed["adduct_id"], indexed["mode"], indexed["precursor_mz"])
                gamma_base, beta_base = model.film(cond_base).chunk(2, dim=-1)
                scale_base = 1.0 + torch.tanh(gamma_base)  # precomputed per scan (S, d_pair)
                gamma_e, beta_e = model.energy_cond(ce_eff, has_ce)
                scale_e = 1.0 + torch.tanh(gamma_e)  # (S, K_e, d_pair)

                # Precompute 4-grid Anchored Latent-CE FiLM scales once (G_len, d_pair)
                G_len = len(self.ce_grid)
                ce_grid_vec = torch.tensor(self.ce_grid, dtype=torch.float32, device=dev).view(G_len, 1)
                has_g = torch.ones((G_len,), dtype=torch.float32, device=dev)
                ge_all, be_all = model.energy_cond(ce_grid_vec, has_g)  # (G_len, 1, d_pair)
                scale_g_all = (1.0 + torch.tanh(ge_all[:, 0, :])).to(projected_dtype := frag.dtype)
                beta_g_all = be_all[:, 0, :].to(projected_dtype)

            row_spec = indexed["row_spec"]
            pair_row = indexed["pair_row"]
            pair_frag = indexed["pair_frag"]
            projected = model.frag_proj(frag)
            if model.cfg.frag_layers:
                projected = model.fragment_context(projected, indexed, glob)
            proj_dtype = projected.dtype
            scale_base_d = scale_base.to(proj_dtype)
            beta_base_d = beta_base.to(proj_dtype)
            scale_e_d = scale_e.to(proj_dtype)
            beta_e_d = beta_e.to(proj_dtype)
            scale_g_d = scale_g_all.to(proj_dtype)
            beta_g_d = beta_g_all.to(proj_dtype)

            # Chunked L2-hot energy + 4-grid LCE scoring + row fragment embedding pooling!
            # Keeps peak pair-tensor memory at ~130 MB instead of 10+ GiB and avoids 5x HBM reads of pair_x!
            N_pairs = pair_row.shape[0]
            K_e = ce_eff.shape[1]
            # Exact divisor of tier=0 (917,504 = 2*458,752) & tier=1 (1,376,256 = 3*458,752) => ZERO tail recompiles!
            CHUNK_P = 458_752
            neg_inf_r = torch.full((R, K_e * ITEMS), -torch.inf, dtype=torch.float32, device=dev)
            row_logits_flat = neg_inf_r
            grid_logits_list = [torch.full((R, ITEMS), -torch.inf, dtype=torch.float32, device=dev) for _ in range(G_len)]
            row_frag_num = torch.zeros((R, self.d_pair), dtype=torch.float32, device=dev)
            row_frag_den = torch.zeros((R,), dtype=torch.float32, device=dev)

            for p0 in range(0, N_pairs, CHUNK_P):
                p1 = min(N_pairs, p0 + CHUNK_P)
                pr_c = pair_row[p0:p1]
                pf_c = pair_frag[p0:p1]
                ps_c = row_spec[pr_c]
                px_c = projected[pf_c]  # (C, d_pair)
                h_pair_c = px_c * scale_base_d[ps_c] + beta_base_d[ps_c]
                h_in_c = h_pair_c if model.cfg.energy_before_hidden else model.item_hidden_pre(h_pair_c)

                # Native K_e energy heads
                per_k_c = []
                for k in range(K_e):
                    hk = h_in_c * scale_e_d[ps_c, k] + beta_e_d[ps_c, k]
                    if model.cfg.energy_before_hidden:
                        hk = model.item_hidden_pre(hk)
                    lk = model.item_out(hk)
                    if LOGIT_CAP > 0:
                        lk = LOGIT_CAP * torch.tanh(lk / LOGIT_CAP)
                    per_k_c.append(lk)
                capped_c = per_k_c[0] if K_e == 1 else torch.cat(per_k_c, dim=-1)
                with torch.autocast(dev.type, enabled=False):
                    lse_c = segment_lse_2d(capped_c.float(), pr_c, R, presorted=True, all_finite=False)
                    row_logits_flat = torch.logaddexp(row_logits_flat, lse_c)

                    # Emission-weighted fragment embedding pooling on the hot chunk (zero extra HBM pass!)
                    pw_c = torch.exp(per_k_c[0].float().amax(dim=-1).clamp(-20.0, 20.0))
                    row_frag_den.scatter_add_(0, pr_c, pw_c)
                    row_frag_num.index_add_(0, pr_c, px_c.float() * pw_c[:, None])

                # 4-grid Anchored Latent-CE heads on the same L2-hot h_in_c!
                for g_i in range(G_len):
                    hg = h_in_c * scale_g_d[g_i : g_i + 1] + beta_g_d[g_i : g_i + 1]
                    if model.cfg.energy_before_hidden:
                        hg = model.item_hidden_pre(hg)
                    lg = model.item_out(hg)
                    if LOGIT_CAP > 0:
                        lg = LOGIT_CAP * torch.tanh(lg / LOGIT_CAP)
                    with torch.autocast(dev.type, enabled=False):
                        lse_g = segment_lse_2d(lg.float(), pr_c, R, presorted=True, all_finite=False)
                        grid_logits_list[g_i] = torch.logaddexp(grid_logits_list[g_i], lse_g)

            row_frag_emb = row_frag_num / row_frag_den.clamp_min(1e-8)[:, None]
            row_logits_k = row_logits_flat.view(R, K_e, ITEMS).permute(1, 0, 2)

            noise = model.noise_logits(
                indexed,
                cond_base,
                ce_eff=ce_eff,
                live=live,
                has_ce=has_ce,
                peak_valid=peak_keep if denoise_on else None,
            ).contiguous()

            with torch.autocast(dev.type, enabled=False):
                if exact_match and not torch.is_grad_enabled():
                    pre_match, eff_edges, eff_hits, _ = compact_match_exact(
                        full, edges=int(shape.edges), hits=int(hits)
                    )
                else:
                    eff_edges, eff_hits = int(shape.edges), int(hits)
                    pre_match = compact_match(full, edges=eff_edges, hits=eff_hits)

                if dev.type == "cuda":
                    iv, _ep, _ei, _dm, _emz, _info = pre_match
                else:
                    fields, _info = pre_match
                    iv = fields["item_valid"]

                trans = model.obs.transmission(
                    full["row_mass"], full["spec_pmz"], full["row_spec"], full["domain_id"], presorted=True
                )
                log_p_det, item_valid = model.combine_energies_and_observe(
                    row_logits_k,
                    iv,
                    full["row_mass"],
                    full["spec_pmz"],
                    full["row_spec"],
                    full["domain_id"],
                    live,
                    log_pi,
                    f_obs,
                    presorted=True,
                    trans=trans,
                    prune_live=False,
                )

                off_c = model.obs.offset_ppm.float().contiguous()
                lsp_c = model.obs.log_sigma_ppm.float().contiguous()
                lsa_c = model.obs.log_sigma_abs.float().contiguous()
                full_ws = full | {"peak_w": w_safe}

                measured = match_likelihood(
                    full_ws,
                    log_p_det.contiguous(),
                    noise,
                    off_c,
                    lsp_c,
                    lsa_c,
                    edges=eff_edges,
                    hits=eff_hits,
                    per_peak=True,
                    peak_signal=True,
                    edge_table=True,
                    precomputed_match=pre_match,
                )
                torch._assert_async(
                    (measured["edge_overflow"] == 0) & (measured["hit_overflow"] == 0),
                    "IsoDiff-v3-Fwd6v2 fragment matching overflow",
                )

                ei_use = measured["e_item"]
                if denoise_on:
                    q_max = peak_keep.shape[0] - 1
                    ep_ok = peak_keep[measured["e_peak"].long().clamp(min=0, max=q_max)]
                    ei_use = torch.where(ep_ok, ei_use, torch.full_like(ei_use, (R - 1) * ITEMS))
                present_bits = item_presence(ei_use, measured["edges"], R, ITEMS)
                j_col = torch.arange(ITEMS, device=dev)
                matched_mask = (((present_bits[:, None] >> j_col[None, :]) & 1) != 0) & item_valid
                floor_v = model.cfg.absence_floor_nats
                floor_shift = math.log1p(math.exp(floor_v))
                floor_t = torch.full((S,), floor_v, dtype=torch.float32, device=dev)
                spec_v = full["spec_valid"]

                def _fast_absence(lp_det: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    rm_lse = safe_row_lse(lp_det, matched_mask)
                    raw_lm = segment_lse_1d(rm_lse, row_spec, S, presorted=True)
                    has_m = torch.isfinite(raw_lm) & spec_v
                    raw_safe = torch.where(has_m, raw_lm.clamp(max=0.0), torch.full_like(raw_lm, -100.0))
                    sm_lm = torch.where(spec_v, torch.logaddexp(raw_safe, floor_t) - floor_shift, torch.zeros_like(raw_lm))
                    m_prob = torch.where(has_m, torch.exp(raw_lm.clamp(max=0.0)), torch.zeros_like(raw_lm))
                    unm = torch.where(spec_v, (1.0 - m_prob).clamp(0.0, 1.0), torch.zeros_like(raw_lm))
                    return sm_lm, unm

                smooth_log_m, unmatched_mass = _fast_absence(log_p_det)
                bilateral_ll = measured["spec_ll"] + model.cfg.absence_weight * smooth_log_m

                live_1 = torch.ones((S, 1), dtype=torch.bool, device=dev)
                log_pi_0 = torch.zeros((S, 1), dtype=torch.float32, device=dev)
                has_1 = torch.ones((S,), dtype=torch.float32, device=dev)

            bilat_hyps = [bilateral_ll]
            for g_i, g_val in enumerate(self.ce_grid):
                ce_s = torch.full((S, 1), float(g_val), dtype=torch.float32, device=dev)
                noise_g = model.noise_logits(
                    indexed,
                    cond_base,
                    ce_eff=ce_s,
                    live=live_1,
                    has_ce=has_1,
                    peak_valid=peak_keep if denoise_on else None,
                ).contiguous()
                with torch.autocast(dev.type, enabled=False):
                    lp_g, _ = model.combine_energies_and_observe(
                        grid_logits_list[g_i].unsqueeze(0),
                        iv,
                        full["row_mass"],
                        full["spec_pmz"],
                        full["row_spec"],
                        full["domain_id"],
                        live_1,
                        log_pi_0,
                        f_obs,
                        presorted=True,
                        trans=trans,
                        prune_live=False,
                    )
                    m_g = match_likelihood(
                        full_ws,
                        lp_g.contiguous(),
                        noise_g,
                        off_c,
                        lsp_c,
                        lsa_c,
                        edges=eff_edges,
                        hits=eff_hits,
                        per_peak=True,
                        peak_signal=False,
                        edge_table=False,
                        precomputed_match=pre_match,
                    )
                    sm_g, _ = _fast_absence(lp_g)
                    bilat_hyps.append(m_g["spec_ll"] + model.cfg.absence_weight * sm_g)

            bilat_5 = torch.stack(bilat_hyps, dim=-1)  # (S, 5)

            with torch.autocast(dev.type, enabled=False):
                # CRITICAL FIX: Derive peak_gain, peak_resp, peak_supported from `measured["peak_signal"]`
                # (matching SpecUni `model.py:3389-3393` & IsoDiff-v3 `extractor.py:611-617`)!
                P = batch["peak_w"].shape[0]
                ps = batch["peak_spec"].long().clamp(0, max(0, S - 1))
                signal = measured["peak_signal"]
                peak_valid_s = spec_v[ps] & (ps < S - 1) & (peak_keep if denoise_on else True)
                supported_b = signal.isfinite() & peak_valid_s
                log_ratio = torch.where(supported_b, signal + batch["log_range"][ps], torch.full_like(signal, -40.0))
                pk_gain = torch.where(supported_b, F.softplus(log_ratio - noise), torch.zeros_like(signal))
                pk_resp = torch.where(supported_b, torch.sigmoid(log_ratio - noise), torch.zeros_like(signal))
                pk_supp = supported_b.float()

                # Chunked edge-level attribution (ZERO 4.3 GiB [edge_capacity, 256] FP32 allocation!)
                e_peak_all = measured["e_peak"].long().clamp(0, max(0, P - 1))
                e_item_all = measured["e_item"].long().clamp(0, max(0, R * ITEMS - 1))
                e_dm_all = measured["e_dmz"].float() if "e_dmz" in measured else torch.zeros_like(e_peak_all, dtype=torch.float32)
                e_mz_all = measured["e_mz"].float() if "e_mz" in measured else torch.ones_like(e_peak_all, dtype=torch.float32)
                n_edges_t = measured["edges"]
                E_cap = e_peak_all.shape[0]
                CHUNK_E = 524_288

                pk_w_sum = torch.zeros((P,), dtype=torch.float32, device=dev)
                pk_dmz_num = torch.zeros((P,), dtype=torch.float32, device=dev)
                pk_emb_num = torch.zeros((P, self.d_pair), dtype=torch.float32, device=dev)
                lp_flat = log_p_det.reshape(-1)

                for e0 in range(0, E_cap, CHUNK_E):
                    e1 = min(E_cap, e0 + CHUNK_E)
                    ep_c = e_peak_all[e0:e1]
                    ei_c = e_item_all[e0:e1]
                    ev_c = (torch.arange(e0, e1, device=dev) < n_edges_t) & peak_valid_s[ep_c]
                    ew_c = torch.where(ev_c, torch.exp(lp_flat[ei_c].clamp(-20.0, 0.0)), torch.zeros(e1 - e0, device=dev))
                    e_ppm_c = (e_dm_all[e0:e1] / e_mz_all[e0:e1].clamp_min(1.0) * 1e6).clamp(-30.0, 30.0)
                    pk_w_sum.scatter_add_(0, ep_c, ew_c)
                    pk_dmz_num.scatter_add_(0, ep_c, ew_c * e_ppm_c)
                    pk_emb_num.index_add_(0, ep_c, row_frag_emb[ei_c // ITEMS] * ew_c[:, None])

                pk_w_den = pk_w_sum.clamp_min(1e-8)
                pk_dmz = torch.where(supported_b, pk_dmz_num / pk_w_den, torch.zeros_like(pk_dmz_num))
                pk_emb = pk_emb_num / pk_w_den[:, None]

                # Top-T predicted-but-ABSENT ions per spectrum S: fast FP32 sort + exact FP64 m/z ONLY for selected (S, T)!
                p_flat = torch.exp(log_p_det.clamp(max=0.0)) * item_valid.float()
                unmatched_p = torch.where(item_valid & (~matched_mask), p_flat, torch.zeros_like(p_flat))
                row_unm_p, row_unm_j = unmatched_p.max(dim=-1)  # (R,)

                T = self.top_ions
                spec_counts = _seg_sum(torch.ones(R, dtype=torch.long, device=dev), row_spec, S, presorted=True)
                spec_starts = torch.cumsum(spec_counts, dim=0) - spec_counts
                # FP32 sort key (exact for S <= 200k since row_unm_p in [0, 1])
                sort_key = row_spec.float() * 4.0 - row_unm_p.clamp(0.0, 1.0)
                order = torch.argsort(sort_key, stable=False)
                rank_in_s = torch.arange(R, device=dev) - spec_starts[row_spec[order]]
                keep_t = (rank_in_s < T) & (row_unm_p[order] > 1e-6) & spec_v[row_spec[order]]

                # Use +1 dummy sink slot so invalid rows NEVER overwrite real slot 0!
                sink_st = S * T
                top_p_buf = torch.zeros((sink_st + 1,), dtype=torch.float32, device=dev)
                top_v_buf = torch.zeros((sink_st + 1,), dtype=torch.bool, device=dev)
                top_r_buf = torch.zeros((sink_st + 1,), dtype=torch.long, device=dev)
                top_c_buf = torch.zeros((sink_st + 1,), dtype=torch.long, device=dev)

                flat_slot = row_spec[order] * T + rank_in_s.clamp(0, T - 1)
                flat_slot_v = torch.where(keep_t, flat_slot, torch.full_like(flat_slot, sink_st))
                top_p_buf.scatter_(0, flat_slot_v, torch.where(keep_t, row_unm_p[order], torch.zeros_like(row_unm_p)))
                top_v_buf.scatter_(0, flat_slot_v, keep_t)
                top_r_buf.scatter_(0, flat_slot_v, torch.where(keep_t, order, torch.zeros_like(order)))
                top_c_buf.scatter_(0, flat_slot_v, torch.where(keep_t, row_unm_j[order], torch.zeros_like(row_unm_j)))

                top_p = top_p_buf[:sink_st].view(S, T)
                top_valid = top_v_buf[:sink_st].view(S, T)
                top_row_idx = top_r_buf[:sink_st].view(S, T)
                top_col_idx = top_c_buf[:sink_st].view(S, T)

                # Compute exact FP64 m/z ONLY for the selected (S, T) absent rows (25x less work!)
                shift_c, loss_c, carrier_c = columns(dev, torch.float64)
                tr_flat = top_row_idx.view(-1)
                tc_flat = top_col_idx.view(-1)
                ts_flat = row_spec[tr_flat]
                top_mz = item_mz(
                    physical["row_mass"][tr_flat],
                    physical["spec_charge"][ts_flat].to(torch.float64),
                    physical["spec_carrier_mass"][ts_flat],
                    shift_c[tc_flat],
                    loss_c[tc_flat],
                    carrier_c[tc_flat],
                ).view(S, T)
                top_mz = torch.where(top_valid, top_mz, torch.zeros_like(top_mz))
                top_emb = row_frag_emb[top_row_idx]  # (S, T, d_pair)

                # Per-scan min_w & concentration
                pw_ok = torch.where(peak_keep & (w_safe > 0.0), w_safe, torch.full_like(w_safe, 1e9))
                scan_min_w = torch.full((S,), 1e9, dtype=torch.float32, device=dev)
                scan_min_w.scatter_reduce_(0, ps, pw_ok, reduce="amin", include_self=True)
                scan_min_w = torch.where(scan_min_w < 1e8, scan_min_w, torch.zeros_like(scan_min_w))
                scan_w2 = _seg_sum(w_safe * w_safe, ps, S, presorted=True)
                scan_w1 = _seg_sum(w_safe, ps, S, presorted=True).clamp_min(1e-8)
                scan_conc = (scan_w2 / (scan_w1 * scan_w1)).clamp(0.0, 1.0)

        # Trainable projections (gradients flow here!)
        pk_e = self.frag_proj(pk_emb.to(self.frag_proj[0].weight.dtype)).float()
        top_e = self.frag_proj(top_emb.to(self.frag_proj[0].weight.dtype)).float()
        atom_e = (
            self.atom_proj(atom_h_tok.to(self.atom_proj[0].weight.dtype)).float()
            if atom_h_tok is not None
            else None
        )

        def _clean(t: torch.Tensor) -> torch.Tensor:
            return torch.nan_to_num(t.float(), nan=0.0, posinf=0.0, neginf=0.0)

        return {
            "spec_ll": _clean(measured["spec_ll"]),
            "spec_valid": batch["spec_valid"].bool(),
            "bilateral_ll": _clean(bilateral_ll),
            "bilat_5": _clean(bilat_5),
            "explained": _clean(1.0 - unmatched_mass).clamp(0.0, 1.0),
            "breakdown_6": _clean(breakdown_6),
            "has_ce": has_ce.bool(),
            "ce_nat_mean": _clean(ce_nat_mean).clamp(2.0, 180.0),
            "scan_min_w": _clean(scan_min_w).clamp(0.0, 1.0),
            "scan_conc": _clean(scan_conc).clamp(0.0, 1.0),
            "prec_mz": _clean(full["spec_pmz"]).clamp(1.0, 5000.0),
            "spec_charge": _clean(full["spec_charge"]),
            "peak_w": _clean(w_safe).clamp(0.0, 1.0),
            "peak_mz": _clean(full["peak_mz"]).clamp(0.0, 5000.0),
            "peak_noise": _clean(noise).clamp(-30.0, 30.0),
            "peak_feat": _clean(batch["peak_feat"]).clamp(-50.0, 50.0),
            "peak_gain": _clean(pk_gain).clamp(-50.0, 50.0),
            "peak_resp": _clean(pk_resp).clamp(0.0, 1.0),
            "peak_supp": _clean(pk_supp).clamp(0.0, 1.0),
            "peak_dmz": _clean(pk_dmz).clamp(-50.0, 50.0),
            "peak_e": _clean(pk_e),
            "top_mz": torch.nan_to_num(top_mz, nan=0.0, posinf=0.0, neginf=0.0),
            "top_p": _clean(top_p).clamp(0.0, 1.0),
            "top_valid": top_valid,
            "top_e": _clean(top_e),
            "atom_e": _clean(atom_e) if atom_e is not None else None,
            "tok_mol": indexed["tok_mol"],
            "tok_kind": indexed["tok_kind"],
            "ce_raw": batch["ce"].float(),
            "peak_spec": ps,
            "peak_keep": peak_keep,
        }


# ---------------------------------------------------------------------------
# Direct Peak-Level Pairwise/Setwise Isomer Differentiator (Zero-Sync!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IsoDiffV3Fwd6v2Config:
    d_model: int = 64
    d_frag_emb: int = 48
    n_heads: int = 4
    n_axial_layers: int = 2
    max_peaks_per_scan: int = 64
    top_ions: int = 24
    absent_per_cand: int = 5
    absent_prob_floor: float = 0.005
    absent_tol_ppm: float = 15.0
    absent_tol_abs: float = 0.003
    max_absent_channels: int = 24
    anti_cap: float = 4.0
    atom_cap: int = 96
    dropout: float = 0.15
    proj_dropout: float = 0.10
    use_lce_backbone: bool = True
    lce_p_native_ce: float = 0.50
    lce_p_native_nan: float = 0.20
    lce_beta: float = 8.0


class IsoDiffV3Fwd6v2Arbitrator(nn.Module):
    """Zero-sync, torch.compile-ready Direct Peak-Level Pairwise/Setwise Isomer Differentiator.

    Strict invariants:
      - Exact Antisymmetry: A(i, j | S) == -A(j, i | S) (< 1e-6)
      - Candidate-Permutation Equivariance: delta(pi(C), S) == pi(delta(C, S)) (< 1e-5)
      - Zero-Spectrum & Identical-Prediction Vanishing: delta == 0.0 identically
      - Zero static molecule-identity features (purely spectrum-conditioned differentials).
    """

    def __init__(self, cfg: IsoDiffV3Fwd6v2Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        de = cfg.d_frag_emb
        dp = float(cfg.dropout)
        scan_dim = N_SCAN_FEAT_V3

        # 1. Zero-CE-safe scan encoder
        self.scan_enc = nn.Sequential(
            nn.Linear(scan_dim, d),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # 2. Observed-peak competitive LOO encoder:
        #    12 peak differentials (gain, gain_loo_m, gain_loo_mx, resp, resp_loo_m, resp_loo_mx,
        #    supp, supp_loo_m, dmz, abs_dmz, abs_dmz_loo_min, disagree_p) + (N_PEAK_FEATURES + 4) + 2*de
        obs_in = 12 + (N_PEAK_FEATURES + 4) + 2 * de
        # Absent-peak competitive LOO encoder:
        #    10 absent differentials (P_k, P_loo_m, P_loo_min, P_above, P_above_loo_m,
        #    logP, logP_loo_m, mz_500, mz_rel, floor) + 2*de
        abs_in = 10 + 2 * de
        self.obs_in = nn.Sequential(nn.Linear(obs_in, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dp))
        self.abs_in = nn.Sequential(nn.Linear(abs_in, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dp))

        self.obs_axial = nn.ModuleList(CandidateAxisBlock(d, cfg.n_heads) for _ in range(cfg.n_axial_layers))
        self.abs_axial = nn.ModuleList(CandidateAxisBlock(d, cfg.n_heads) for _ in range(cfg.n_axial_layers))

        # 3. Pairwise peak-differential cross-attention (NO static molecule identity!)
        #    Queries come from candidate's own peak-conditioned axial summary (zero when spectrum empty!)
        self.obs_q = nn.Linear(d, d, bias=False)
        self.obs_k = nn.Linear(d, d, bias=False)
        self.obs_v = nn.Linear(d, d, bias=False)
        self.abs_q = nn.Linear(d, d, bias=False)
        self.abs_k = nn.Linear(d, d, bias=False)
        self.abs_v = nn.Linear(d, d, bias=False)

        # Attention bias on pairwise peak-level differentials (gain, resp, supp, mass-defect advantage)
        self.obs_att_bias = nn.Linear(5, 1, bias=False)
        self.abs_att_bias = nn.Linear(3, 1, bias=False)

        # 4. Candidate-symmetric Spectrum-Support & Uncertainty Gate
        self.spec_gate = nn.Sequential(
            nn.Linear(9, 32),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.spec_gate[-1].weight)
        nn.init.constant_(self.spec_gate[-1].bias, 1.0)

        # 5. Per-scan pairwise state fusion (14 directional physical scalars + 2*d peak/absent vectors)
        self.n_scan_pair_scalars = 14
        self.pair_scan_fuse = nn.Sequential(
            nn.Linear(2 * d + self.n_scan_pair_scalars, d, bias=False),
            nn.LayerNorm(d, elementwise_affine=True),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(d, d, bias=False),
        )

        # 6. Candidate-symmetric scan-reliability gate (zero-init -> uniform 1/M_b at step 0)
        self.rel_gate = nn.Sequential(
            nn.Linear(scan_dim + 6, d),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(d, 1),
        )
        nn.init.zeros_(self.rel_gate[-1].weight)
        nn.init.zeros_(self.rel_gate[-1].bias)

        # 7. Multi-CE breakdown regime parameters (Low=15, Mid=35, High=60 eV)
        self.register_buffer("ce_centers", torch.tensor([15.0, 35.0, 60.0], dtype=torch.float32), persistent=False)
        self.register_buffer("ce_grid_buf", torch.tensor(ANCHORED_CE_GRID, dtype=torch.float32), persistent=False)
        self.ce_log_width = nn.Parameter(torch.tensor(math.log(14.0)))

        # 8. Dual-Polarity & Multi-CE Antisymmetric Readout (zero bias -> exact antisymmetry!)
        self.n_bag_pair_scalars = 14
        readout_in = 5 * d + self.n_bag_pair_scalars
        self.readout = nn.Sequential(
            nn.Linear(readout_in, 2 * d, bias=False),
            nn.LayerNorm(2 * d),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(2 * d, d, bias=False),
            nn.SiLU(),
            nn.Dropout(dp),
            nn.Linear(d, 1, bias=False),
        )
        nn.init.normal_(self.readout[-1].weight, mean=0.0, std=1e-3)

        # Strictly positive standalone Forward-v6b-v2 LCE anchor slope
        self.beta_v6_raw = nn.Parameter(torch.tensor(0.0))

    @property
    def beta_v6(self) -> torch.Tensor:
        return F.softplus(self.beta_v6_raw)

    def forward(
        self,
        *,
        group_bag: torch.Tensor,          # (G,) int64 in [0, B)
        group_valid: torch.Tensor,        # (G, K) bool
        group_real: torch.Tensor,         # (G,) bool
        n_bags: int,
        bag_cand_valid: torch.Tensor,     # (B, K) bool
        spec_ll: torch.Tensor,            # (G, K) float32
        bilateral_ll: torch.Tensor,       # (G, K) float32
        lce_bilat: torch.Tensor,          # (G, K) float32
        lce_resid: torch.Tensor,          # (G, K) float32
        explained: torch.Tensor,          # (G, K) float32
        spec_charge: torch.Tensor,        # (G,) float32 (+1 / -1)
        scan_feat: torch.Tensor,          # (G, N_SCAN_FEAT_V3) float32
        ce_vals: torch.Tensor,            # (G, MAX_CE) float32
        ce_known: torch.Tensor,           # (G, MAX_CE) bool
        has_ce_raw: torch.Tensor,         # (G,) bool
        ce_nat_mean: torch.Tensor,        # (G,) float32
        q_ge: torch.Tensor,               # (G, 5) float32
        q_ent: torch.Tensor,              # (G,) float32
        scan_min_w: torch.Tensor,         # (G,) float32
        prec_mz: torch.Tensor,            # (G,) float32
        gpeak_valid: torch.Tensor,        # (G, P_max) bool
        gain: torch.Tensor,               # (G, P_max, K) float32
        resp: torch.Tensor,               # (G, P_max, K) float32
        supported: torch.Tensor,          # (G, P_max, K) float32
        dmz_ppm: torch.Tensor,            # (G, P_max, K) float32
        e_obs: torch.Tensor,              # (G, P_max, K, de) float32
        peak_w: torch.Tensor,             # (G, P_max) float32
        peak_mz: torch.Tensor,            # (G, P_max) float32
        peak_noise: torch.Tensor,         # (G, P_max) float32
        peak_feat: torch.Tensor,          # (G, P_max, 14) float32
        top_mz: torch.Tensor,             # (G, K, T) float64
        top_p: torch.Tensor,              # (G, K, T) float32
        top_valid: torch.Tensor,          # (G, K, T) bool
        top_e: torch.Tensor,              # (G, K, T, de) float32
    ) -> dict[str, torch.Tensor]:
        G, K = group_valid.shape
        B = n_bags
        d = self.cfg.d_model
        dev = spec_ll.device
        dtype = (
            torch.get_autocast_dtype(dev.type)
            if torch.is_autocast_enabled(dev.type)
            else self.scan_enc[0].weight.dtype
        )

        gv = group_valid & group_real[:, None]
        pair_ok = bag_cand_valid[:, :, None] & bag_cand_valid[:, None, :]
        eye_k = torch.eye(K, dtype=torch.bool, device=dev)[None, :, :]
        pair_off = pair_ok & ~eye_k
        g_pair_off = (gv[:, :, None] & gv[:, None, :]) & ~eye_k

        # ---- 0. Hard Zero-Signal Mask & Candidate-Symmetric Spectrum-Support Gate ----
        pw_clean = torch.where(gpeak_valid, peak_w.clamp_min(0.0), torch.zeros_like(peak_w))  # (G, P_max)
        scan_pw_sum = pw_clean.sum(dim=1)  # (G,)
        expl_max_g = _masked_max_k(explained, gv, dim=1).squeeze(1)
        expl_mean_g = _masked_mean_k(explained, gv, dim=1).squeeze(1)
        has_obs_signal_g = group_real & (scan_pw_sum > 1e-8) & (expl_max_g > 1e-6)

        bl_ref = lce_bilat if self.cfg.use_lce_backbone else bilateral_ll
        ll_max_g = _masked_max_k(bl_ref, gv, dim=1).squeeze(1)
        ll_mean_g = _masked_mean_k(bl_ref, gv, dim=1).squeeze(1)

        pk_cand_ok = gv[:, None, :] & gpeak_valid[:, :, None] & (pw_clean[:, :, None] > 0.0)  # (G, P_max, K)
        obs_gain_g = (pw_clean[:, :, None] * gain).masked_fill(~pk_cand_ok, 0.0).sum(dim=1)  # (G, K)
        gain_max_g = _masked_max_k(obs_gain_g, gv, dim=1).squeeze(1)

        gate_in = torch.stack(
            (
                expl_max_g,
                expl_mean_g,
                (ll_max_g / 10.0).clamp(-3.0, 3.0),
                ((ll_max_g - ll_mean_g) / 10.0).clamp(0.0, 3.0),
                gain_max_g.asinh(),
                q_ent,
                q_ge[:, 0],
                has_ce_raw.float(),
                has_obs_signal_g.float(),
            ),
            dim=-1,
        )
        spec_gate_g = torch.sigmoid(self.spec_gate(gate_in.to(dtype)).squeeze(-1).float())
        spec_gate_g = torch.where(has_obs_signal_g, spec_gate_g, torch.zeros_like(spec_gate_g))

        scan_emb = self.scan_enc(scan_feat.to(dtype))  # (G, d)

        # ---- 1. Dense (G, P_max) Observed-Peak Competitive LOO Differentials + Tensor-Core GEMM ----
        abs_dmz = dmz_ppm.abs().clamp(0.0, 50.0)

        gain_loo_m = gain - _loo_mean(gain, pk_cand_ok, dim=2)
        gain_loo_mx = gain - _loo_max(gain, pk_cand_ok, dim=2)
        resp_loo_m = resp - _loo_mean(resp, pk_cand_ok, dim=2)
        resp_loo_mx = resp - _loo_max(resp, pk_cand_ok, dim=2)
        supp_loo_m = supported - _loo_mean(supported, pk_cand_ok, dim=2)
        abs_dmz_adv = abs_dmz - _loo_min(abs_dmz, pk_cand_ok, dim=2)
        disagree_p = _masked_max_k(gain, pk_cand_ok, dim=2) - _masked_min_k(gain, pk_cand_ok, dim=2)  # (G, P_max, 1)
        e_obs_loo_m = e_obs - _loo_mean(e_obs, pk_cand_ok, dim=2)

        pmz_g = prec_mz.clamp_min(1.0)[:, None]  # (G, 1)
        p_meta = torch.cat(
            (
                peak_feat.float(),
                torch.stack((pw_clean, peak_mz / 500.0, peak_mz / pmz_g, peak_noise / 6.0), dim=-1),
            ),
            dim=-1,
        )  # (G, P_max, 18)
        p_meta_k = p_meta[:, :, None, :].expand(-1, -1, K, -1)
        obs_scalars = torch.stack(
            (
                gain.asinh(),
                gain_loo_m.asinh(),
                gain_loo_mx.asinh(),
                resp,
                resp_loo_m,
                resp_loo_mx,
                supported,
                supp_loo_m,
                (dmz_ppm / 10.0).clamp(-3.0, 3.0),
                (abs_dmz / 10.0).clamp(0.0, 3.0),
                (abs_dmz_adv / 10.0).clamp(-3.0, 3.0),
                disagree_p.expand(-1, -1, K).asinh(),
            ),
            dim=-1,
        )
        O_raw = torch.cat((obs_scalars, p_meta_k, e_obs.float(), e_obs_loo_m.float()), dim=-1)
        O_raw = O_raw.masked_fill(~pk_cand_ok[:, :, :, None], 0.0)
        H_obs = self.obs_in(O_raw.to(dtype)) + scan_emb[:, None, None, :]
        H_obs = H_obs.masked_fill(~pk_cand_ok[:, :, :, None], 0.0)
        pk_cand_safe = pk_cand_ok | (~pk_cand_ok.any(dim=2, keepdim=True))
        for layer in self.obs_axial:
            H_obs = layer(H_obs, pk_cand_safe)
        H_obs = H_obs.masked_fill(~pk_cand_ok[:, :, :, None], 0.0)

        # Pairwise differential peak cross-attention via PURE BATCHED BF16 TENSOR-CORE GEMM!
        # Zero (G, P_max, K, K, d) materialization -> 10x lower VRAM & higher Wattage!
        q_obs = self.obs_q(H_obs)  # (G, P_max, K, d)
        k_obs = self.obs_k(H_obs)
        v_obs = self.obs_v(H_obs)
        pk_pair_ok = (pk_cand_ok[:, :, :, None] & pk_cand_ok[:, :, None, :]) & (~eye_k[:, None, :, :])  # (G, P_max, K, K)

        dg_ij = gain[:, :, :, None] - gain[:, :, None, :]
        dr_ij = resp[:, :, :, None] - resp[:, :, None, :]
        ds_ij = supported[:, :, :, None] - supported[:, :, None, :]
        dm_adv_ij = abs_dmz[:, :, None, :] - abs_dmz[:, :, :, None]

        diff_act_obs = (
            torch.tanh(dg_ij.abs() + dr_ij.abs() + ds_ij.abs() + 0.1 * dm_adv_ij.abs()) * pk_pair_ok.float()
        )
        att_dot = torch.einsum("gpid,gpjd->gpij", q_obs, k_obs).float() / math.sqrt(d)
        att_extra = self.obs_att_bias(
            torch.stack(
                (
                    F.relu(dg_ij).asinh(),
                    F.relu(-dg_ij).asinh(),
                    F.relu(dr_ij),
                    F.relu(ds_ij),
                    (dm_adv_ij / 10.0).clamp(-2.0, 2.0),
                ),
                dim=-1,
            ).to(dtype)
        ).squeeze(-1).float()
        att_logits_obs = att_dot + att_extra + torch.log(pw_clean.clamp_min(1e-5))[:, :, None, None]
        any_p = pk_pair_ok.any(dim=1, keepdim=True)
        att_obs = torch.softmax(att_logits_obs.masked_fill(~(pk_pair_ok | ~any_p), -1e9), dim=1)
        att_obs = torch.where(pk_pair_ok, att_obs, torch.zeros_like(att_obs))
        w_att_obs = (att_obs * diff_act_obs).to(dtype)  # (G, P_max, K, K)

        obs_pair_vec = (
            torch.einsum("gpij,gpid->gijd", w_att_obs, v_obs)
            - torch.einsum("gpij,gpjd->gijd", w_att_obs, v_obs)
        ).float()

        dis_s = disagree_p.squeeze(-1)  # (G, P_max)
        w_dg = pw_clean[:, :, None, None] * F.relu(dg_ij) * pk_pair_ok.float()
        w_dis = (pw_clean * (dis_s / (dis_s + 1.0)))[:, :, None, None] * F.relu(dg_ij) * pk_pair_ok.float()
        sc_obs_win = w_dg.sum(dim=1)
        sc_obs_dis = w_dis.sum(dim=1)
        sc_obs_resp = (pw_clean[:, :, None, None] * F.relu(dr_ij) * pk_pair_ok.float()).sum(dim=1)
        sc_obs_supp = (pw_clean[:, :, None, None] * F.relu(ds_ij) * pk_pair_ok.float()).sum(dim=1)
        sc_obs_dmz = (
            pw_clean[:, :, None, None] * F.relu(dm_adv_ij / 10.0).clamp(0.0, 2.0) * pk_pair_ok.float()
        ).sum(dim=1)

        # ---- 2. Comparative Predicted-but-ABSENT Disproof (LOO Min & Mean) ----
        dummy_u = torch.zeros((G, K, self.cfg.top_ions, 16), dtype=torch.float32, device=dev)
        absent = build_comparative_absent_tensor(
            top_mz,
            top_p,
            top_valid,
            dummy_u,
            top_e,
            gv,
            prec_mz,
            absent_per_cand=self.cfg.absent_per_cand,
            prob_floor=self.cfg.absent_prob_floor,
            tol_ppm=self.cfg.absent_tol_ppm,
            tol_abs=self.cfg.absent_tol_abs,
            max_channels=self.cfg.max_absent_channels,
        )
        P_k = absent["P_k"]          # (G, J, K)
        chan_w = absent["chan_w"]     # (G, J)
        chan_valid = absent["chan_valid"]  # (G, J)
        chan_mz = absent["chan_mz"]  # (G, J)
        e_abs = absent["e_abs"]      # (G, J, K, de)
        J = P_k.shape[1]

        abs_cand_ok = gv[:, None, :] & chan_valid[:, :, None]
        P_loo_m = P_k - _loo_mean(P_k, abs_cand_ok, dim=2)
        P_loo_min = P_k - _loo_min(P_k, abs_cand_ok, dim=2)
        floor_g = scan_min_w[:, None, None]
        P_above = (P_k - floor_g).clamp_min(0.0)
        P_above_loo_m = torch.where(abs_cand_ok, P_above - _loo_mean(P_above, abs_cand_ok, dim=2), torch.zeros_like(P_above))
        logP = torch.log1p(P_k / 0.01)
        logP_loo_m = logP - _loo_mean(logP, abs_cand_ok, dim=2)
        e_abs_loo_m = e_abs - _loo_mean(e_abs, abs_cand_ok, dim=2)
        mz_500 = (chan_mz / 500.0)[:, :, None].expand(-1, -1, K)
        mz_rel = (chan_mz / prec_mz.clamp_min(1.0)[:, None])[:, :, None].expand(-1, -1, K)
        floor_b = floor_g.expand(-1, J, K)

        abs_scalars = torch.stack(
            (P_k, P_loo_m, P_loo_min, P_above, P_above_loo_m, logP, logP_loo_m, mz_500, mz_rel, floor_b),
            dim=-1,
        )
        U_raw = torch.cat((abs_scalars, e_abs.float(), e_abs_loo_m.float()), dim=-1)
        U_raw = U_raw.masked_fill(~abs_cand_ok[:, :, :, None], 0.0)
        H_abs = self.abs_in(U_raw.to(dtype)) + scan_emb[:, None, None, :]
        H_abs = H_abs.masked_fill(~abs_cand_ok[:, :, :, None], 0.0)
        abs_cand_safe = abs_cand_ok | (~abs_cand_ok.any(dim=2, keepdim=True))
        for layer in self.abs_axial:
            H_abs = layer(H_abs, abs_cand_safe)
        H_abs = H_abs.masked_fill(~abs_cand_ok[:, :, :, None], 0.0)

        dp_ij = P_k[:, :, :, None] - P_k[:, :, None, :]
        dp_ab_ij = P_above[:, :, :, None] - P_above[:, :, None, :]
        abs_pair_ok = g_pair_off[:, None, :, :] & chan_valid[:, :, None, None]
        diff_act_abs = torch.tanh(10.0 * dp_ij.abs()) * abs_pair_ok.float()

        q_abs = self.abs_q(H_abs).float()
        k_abs = self.abs_k(H_abs).float()
        v_abs = self.abs_v(H_abs).float()
        att_dot_abs = torch.einsum("gmid,gmjd->gmij", q_abs, k_abs) / math.sqrt(d)
        att_ex_abs = self.abs_att_bias(
            torch.stack((F.relu(dp_ij), F.relu(-dp_ij), F.relu(dp_ab_ij)), dim=-1).to(dtype)
        ).squeeze(-1).float()
        att_log_abs = att_dot_abs + att_ex_abs + torch.log(chan_w.clamp_min(1e-6))[:, :, None, None]
        any_j = abs_pair_ok.any(dim=1, keepdim=True)
        att_abs = torch.softmax(att_log_abs.masked_fill(~(abs_pair_ok | ~any_j), -1e9), dim=1)
        att_abs = torch.where(abs_pair_ok, att_abs, torch.zeros_like(att_abs))
        w_att_abs = att_abs * diff_act_abs
        abs_pair_vec = torch.einsum("gmij,gmid->gijd", w_att_abs, v_abs) - torch.einsum("gmij,gmjd->gijd", w_att_abs, v_abs)

        cw = chan_w[:, :, None, None] * abs_pair_ok.float()
        sc_abs_pen = (cw * F.relu(dp_ij)).sum(dim=1)
        sc_abs_ab = (cw * F.relu(dp_ab_ij)).sum(dim=1)

        # ---- 3. Per-Scan Pairwise State Fusion ----
        spec_ll_ij = (spec_ll[:, :, None] - spec_ll[:, None, :]) * g_pair_off.float()
        bilat_ll_ij = (bilateral_ll[:, :, None] - bilateral_ll[:, None, :]) * g_pair_off.float()
        lce_bilat_ij = (lce_bilat[:, :, None] - lce_bilat[:, None, :]) * g_pair_off.float()
        lce_resid_ij = (lce_resid[:, :, None] - lce_resid[:, None, :]) * g_pair_off.float()
        expl_ij = (explained[:, :, None] - explained[:, None, :]) * g_pair_off.float()

        scan_pair_scalars = torch.stack(
            (
                spec_ll_ij.asinh(),
                bilat_ll_ij.asinh(),
                lce_bilat_ij.asinh(),
                lce_resid_ij.asinh(),
                expl_ij,
                sc_obs_win.asinh(),
                sc_obs_win.transpose(1, 2).asinh(),
                sc_obs_dis.asinh(),
                sc_obs_dis.transpose(1, 2).asinh(),
                sc_obs_resp,
                sc_obs_supp,
                sc_obs_dmz,
                sc_abs_pen,
                sc_abs_ab,
            ),
            dim=-1,
        )  # (G, K, K, 14)

        sg_b = spec_gate_g[:, None, None, None]
        obs_pair_vec = obs_pair_vec * sg_b
        abs_pair_vec = abs_pair_vec * sg_b
        scan_pair_scalars = scan_pair_scalars * sg_b

        pair_in = torch.cat((obs_pair_vec, abs_pair_vec, scan_pair_scalars), dim=-1)
        H_scan = self.pair_scan_fuse(pair_in.to(dtype)).float() * g_pair_off[:, :, :, None].float() * sg_b

        # ---- 4. Candidate-Symmetric Scan Reliability Weighting ----
        rel_in = torch.cat(
            (
                scan_feat.float(),
                torch.stack(
                    (
                        expl_max_g,
                        expl_mean_g,
                        (ll_max_g / 10.0).clamp(-3.0, 3.0),
                        ((ll_max_g - ll_mean_g) / 10.0).clamp(0.0, 3.0),
                        gain_max_g.asinh(),
                        spec_gate_g,
                    ),
                    dim=-1,
                ),
            ),
            dim=-1,
        )
        rel_logit = self.rel_gate(rel_in.to(dtype)).squeeze(-1).float()
        rel_w = _seg_softmax(rel_logit, group_bag, B, has_obs_signal_g)

        # ---- 5. Dual-Polarity & Multi-CE Breakdown Aggregation ----
        is_pos = has_obs_signal_g & (spec_charge > 0.0)
        is_neg = has_obs_signal_g & (spec_charge < 0.0)
        w_pos = _seg_softmax(rel_logit, group_bag, B, is_pos)
        w_neg = _seg_softmax(rel_logit, group_bag, B, is_neg)

        H_all = _seg_sum((rel_w[:, None, None, None] * H_scan).reshape(G, K * K * d), group_bag, B, presorted=False).view(B, K, K, d)
        H_pos = _seg_sum((w_pos[:, None, None, None] * H_scan).reshape(G, K * K * d), group_bag, B, presorted=False).view(B, K, K, d)
        H_neg = _seg_sum((w_neg[:, None, None, None] * H_scan).reshape(G, K * K * d), group_bag, B, presorted=False).view(B, K, K, d)

        has_pos_b = (_seg_sum(is_pos.float(), group_bag, B, presorted=False) > 0.5)
        has_neg_b = (_seg_sum(is_neg.float(), group_bag, B, presorted=False) > 0.5)
        is_dp_b = has_pos_b & has_neg_b

        # Multi-CE regime weights (Low=15, Mid=35, High=60 eV) from Anchored Latent-CE posterior q_ge!
        ce_w_sigma = torch.exp(self.ce_log_width).clamp(4.0, 40.0)
        nodes_g = torch.cat((ce_nat_mean.clamp(2.0, 180.0)[:, None], self.ce_grid_buf[None, :].expand(G, -1)), dim=-1)
        ce_eff_g = (q_ge * nodes_g).sum(dim=-1)  # (G,)
        dist_ce = (ce_eff_g[:, None] - self.ce_centers[None, :]) / ce_w_sigma
        ce_reg_w = torch.exp(-0.5 * dist_ce * dist_ce) * has_obs_signal_g[:, None].float()  # (G, 3)

        H_ce_list = []
        m_ce_list = []
        for r_i in range(3):
            wr_raw = ce_reg_w[:, r_i] * rel_w
            wr_sum = _seg_sum(wr_raw, group_bag, B, presorted=False).clamp_min(1e-8)
            wr = wr_raw / wr_sum[group_bag]
            H_ce_list.append(
                _seg_sum((wr[:, None, None, None] * H_scan).reshape(G, K * K * d), group_bag, B, presorted=False).view(B, K, K, d)
            )
            m_ce_list.append(_seg_sum(wr[:, None, None] * lce_bilat_ij, group_bag, B, presorted=False))

        H_ce_stack = torch.stack(H_ce_list, dim=1)  # (B, 3, K, K, d)
        H_ce_min = H_ce_stack.amin(dim=1)
        H_ce_spread = H_ce_stack.amax(dim=1) - H_ce_min

        # Bag-level physical pairwise scalars (dual-polarity + multi-CE + observed/absent)
        def _bag_wsum(mat: torch.Tensor, w_g: torch.Tensor) -> torch.Tensor:
            return _seg_sum(w_g[:, None, None] * mat, group_bag, B, presorted=False)

        def _scan_rms_norm(m: torch.Tensor) -> torch.Tensor:
            sq = (m * m * g_pair_off.float()).sum(dim=(1, 2), keepdim=True)
            cnt = g_pair_off.float().sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
            rms = (sq / cnt).clamp_min(0.0625).sqrt()
            return (m / rms).clamp(-4.5, 4.5) * g_pair_off.float()

        lce_z_g = _scan_rms_norm(lce_bilat_ij)
        m_lce_all = _bag_wsum(lce_bilat_ij, rel_w)
        m_lce_pos = _bag_wsum(lce_z_g, w_pos)
        m_lce_neg = _bag_wsum(lce_z_g, w_neg)
        dp_f = is_dp_b[:, None, None].float()
        m_pol_agree = dp_f * torch.where(
            (m_lce_pos * m_lce_neg) > 0.0,
            torch.sign(m_lce_pos) * torch.minimum(m_lce_pos.abs(), m_lce_neg.abs()),
            torch.zeros_like(m_lce_pos),
        )
        m_pol_bal = torch.where(
            is_dp_b[:, None, None],
            0.5 * (m_lce_pos + m_lce_neg),
            torch.where(has_pos_b[:, None, None], m_lce_pos, m_lce_neg),
        )
        m_ce_stack = torch.stack(m_ce_list, dim=1)
        m_ce_min = m_ce_stack.amin(dim=1)
        m_ce_spread = m_ce_stack.amax(dim=1) - m_ce_min

        bag_obs_win = _bag_wsum(sc_obs_win, rel_w)
        bag_obs_dis = _bag_wsum(sc_obs_dis, rel_w)
        bag_obs_dmz = _bag_wsum(sc_obs_dmz, rel_w)
        bag_abs_pen = _bag_wsum(sc_abs_pen, rel_w)
        bag_abs_ab = _bag_wsum(sc_abs_ab, rel_w)

        bag_spec_gate = _seg_sum(rel_w * spec_gate_g, group_bag, B, presorted=False)
        has_bag_sig = _seg_sum(has_obs_signal_g.float(), group_bag, B, presorted=False) > 0.5
        bag_spec_gate = torch.where(has_bag_sig, bag_spec_gate, torch.zeros_like(bag_spec_gate))

        bag_scalars = torch.stack(
            (
                m_lce_all.asinh(),
                m_lce_pos,
                m_lce_neg,
                m_pol_bal,
                m_pol_agree,
                m_ce_min.asinh(),
                m_ce_spread.asinh(),
                bag_obs_win.asinh(),
                bag_obs_win.transpose(1, 2).asinh(),
                bag_obs_dis.asinh(),
                bag_obs_dmz,
                bag_abs_pen,
                bag_abs_ab,
                dp_f.expand(B, K, K),
            ),
            dim=-1,
        ) * bag_spec_gate[:, None, None, None]

        # ---- 6. Exact Algebraic Antisymmetry & Cycle-Free Hodge Projection ----
        feat_ij = torch.cat((H_all, H_pos, H_neg, H_ce_min, H_ce_spread, bag_scalars), dim=-1)
        raw_ij = self.readout(feat_ij.to(dtype)).squeeze(-1).float()
        anti_raw = 0.5 * (raw_ij - raw_ij.transpose(1, 2))
        C = float(self.cfg.anti_cap)
        A_neural = bag_spec_gate[:, None, None] * (C * torch.tanh(anti_raw / C))
        A_neural = torch.where(pair_off, A_neural, torch.zeros_like(A_neural))

        n_other = pair_off.float().sum(dim=-1).clamp_min(1.0)
        delta_score = A_neural.sum(dim=-1) / n_other
        delta_score = torch.where(bag_cand_valid, delta_score, torch.zeros_like(delta_score))

        # Standalone Forward-v6b-v2 LCE anchor (summed over scans per bag)
        LL_v6 = _seg_sum(
            torch.where(gv, bl_ref, torch.zeros_like(bl_ref)),
            group_bag,
            B,
            presorted=False,
        )
        LL_v6_c = LL_v6 - _masked_mean_k(LL_v6, bag_cand_valid, dim=1)
        LL_v6_c = torch.where(bag_cand_valid, LL_v6_c, torch.zeros_like(LL_v6_c))
        scores = self.beta_v6 * LL_v6_c + delta_score
        scores = torch.where(bag_cand_valid, scores, torch.zeros_like(scores))

        return {
            "A_neural": A_neural,
            "delta_score": delta_score,
            "scores": scores,
            "LL": LL_v6,
            "bag_spec_gate": bag_spec_gate,
            "spec_gate_g": spec_gate_g,
        }


class IsoDiffV3Fwd6v2(nn.Module):
    """End-to-end frozen Forward-v6b-v2-AliasClean + trainable IsoDiffV3Fwd6v2Arbitrator."""

    def __init__(self, forward_v6: ForwardPhysicsV5, cfg: IsoDiffV3Fwd6v2Config):
        super().__init__()
        self.cfg = cfg
        self.extractor = Fwd6v2LatentCEExtractor(
            forward_v6,
            d_frag_emb=cfg.d_frag_emb,
            top_ions=cfg.top_ions,
            dropout=cfg.proj_dropout,
        )
        self.arbitrator = IsoDiffV3Fwd6v2Arbitrator(cfg)

    def trainable_parameters(self):
        for p in self.extractor.frag_proj.parameters():
            if p.requires_grad:
                yield p
        for p in self.extractor.atom_proj.parameters():
            if p.requires_grad:
                yield p
        for p in self.arbitrator.parameters():
            if p.requires_grad:
                yield p

    def forward_ragged(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        hits: int,
        *,
        bag_mols: torch.Tensor,         # (B_o, K) int64 (unused by zero-prior arbitrator, kept for API compat)
        bag_valid: torch.Tensor,        # (B_o, K) bool
        inst_owner: torch.Tensor,       # (S,) int64
        inst_cand: torch.Tensor,        # (S,) int64
        inst_group: torch.Tensor,       # (S,) int64 in [0, G]
        group_bag: torch.Tensor,        # (G,) int64 in [0, B)
        group_spec: torch.Tensor,       # (G,) int64 in [0, S)
        group_real: torch.Tensor,       # (G,) bool
        bag_cand_valid: torch.Tensor,   # (B, K) bool
        n_bags: int,
        gpeaks_cap: int,
        ce_drop_bag: torch.Tensor | None = None,
        exact_match: bool = False,
    ) -> dict[str, torch.Tensor]:
        G = group_bag.shape[0]
        K = bag_cand_valid.shape[1]
        S = int(shape.spectra)
        dev = group_bag.device

        ce_drop_inst = None
        if ce_drop_bag is not None:
            ig_safe = inst_group.clamp(0, G - 1)
            in_g = (inst_group >= 0) & (inst_group < G)
            ce_drop_inst = torch.where(in_g, ce_drop_bag[group_bag[ig_safe]], torch.zeros(S, dtype=torch.bool, device=dev))

        ext = self.extractor._run_frozen_v6_and_lce(
            raw, shape, hits, ce_drop_inst=ce_drop_inst, exact_match=exact_match, capture_atoms=False
        )

        # Scatter instance-level (S,) tensors into group x candidate (G, K) tensors using +1 dummy sink
        # so invalid/padded entries NEVER clobber real index 0!
        inst_valid = ext["spec_valid"].bool() & (inst_group >= 0) & (inst_group < G) & (inst_cand >= 0) & (inst_cand < K)
        g_idx = inst_group.clamp(0, G - 1)
        k_idx = inst_cand.clamp(0, K - 1)
        sink_gk = G * K
        flat_gk = g_idx * K + k_idx
        idx_v = torch.where(inst_valid, flat_gk, torch.full_like(flat_gk, sink_gk))

        def _scatter_gk(src: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
            out = torch.full((sink_gk + 1,), fill, dtype=src.dtype, device=dev)
            out.scatter_(0, idx_v, src)
            return out[:sink_gk].view(G, K)

        gv_buf = torch.zeros((sink_gk + 1,), dtype=torch.bool, device=dev)
        gv_buf.scatter_(0, idx_v, inst_valid)
        group_valid = gv_buf[:sink_gk].view(G, K) & group_real[:, None]

        spec_ll = _scatter_gk(ext["spec_ll"])
        bilateral_ll = _scatter_gk(ext["bilateral_ll"])
        explained = _scatter_gk(ext["explained"])

        b5_buf = torch.zeros((sink_gk + 1, N_LCE_HYPS), dtype=torch.float32, device=dev)
        b5_buf.scatter_(0, idx_v[:, None].expand(-1, N_LCE_HYPS), ext["bilat_5"])
        bilat_5_gk = b5_buf[:sink_gk].view(G, K, N_LCE_HYPS)

        # Group-level representative valid instance index `rep_inst` in [0, S) using +1 dummy sink!
        inst_ids = torch.arange(S, dtype=torch.long, device=dev)
        g_dst = torch.where(inst_valid, g_idx, torch.full_like(g_idx, G))
        rep_buf = torch.zeros(G + 1, dtype=torch.long, device=dev)
        rep_buf.scatter_(0, g_dst, inst_ids)
        rep_inst = rep_buf[:G]
        gs = rep_inst
        has_ce_raw = ext["has_ce"][gs] & group_real
        ce_nat_mean = ext["ce_nat_mean"][gs]
        ce_vals = ext["ce_raw"][gs]
        ce_known = torch.isfinite(ce_vals) & (ce_vals > 0.0)
        ce_max = torch.where(ce_known, ce_vals, torch.zeros_like(ce_vals)).amax(dim=-1)
        ce_min = torch.where(ce_known, ce_vals, torch.full_like(ce_vals, 1e6)).amin(dim=-1)
        ce_span_raw = torch.where(ce_known.any(dim=-1), (ce_max - ce_min).clamp_min(0.0) / 100.0, torch.zeros_like(ce_max))
        is_stepped = (ce_known.sum(dim=-1) >= 2).float()

        lce = compute_anchored_latent_ce_gpu(
            bilat_5_gk,
            group_valid,
            has_ce_raw,
            ce_nat_mean,
            p_native_ce=self.cfg.lce_p_native_ce,
            p_native_nan=self.cfg.lce_p_native_nan,
            beta=self.cfg.lce_beta,
        )
        scan_feat = build_v3_scan_features(
            ce_eff_post=lce["ce_eff_post"],
            ce_nat_mean=ce_nat_mean,
            q_ge=lce["q_ge"],
            q_ent=lce["q_ent"],
            ce_std_post=lce["ce_std_post"],
            has_ce_raw=has_ce_raw,
            ce_span_raw=ce_span_raw,
            is_stepped=is_stepped,
            spec_charge=ext["spec_charge"][gs],
            prec_mz=ext["prec_mz"][gs],
            scan_min_w=ext["scan_min_w"][gs],
            scan_conc=ext["scan_conc"][gs],
            breakdown_6=ext["breakdown_6"][gs],
        )

        # Scatter top-T absent ions into (G, K, T) using +1 dummy sink
        T = self.cfg.top_ions
        de = self.cfg.d_frag_emb
        top_mz_buf = torch.zeros((sink_gk + 1, T), dtype=torch.float64, device=dev)
        top_p_buf = torch.zeros((sink_gk + 1, T), dtype=torch.float32, device=dev)
        top_v_buf = torch.zeros((sink_gk + 1, T), dtype=torch.bool, device=dev)
        top_e_buf = torch.zeros((sink_gk + 1, T, de), dtype=torch.float32, device=dev)

        top_mz_buf.scatter_(0, idx_v[:, None].expand(-1, T), ext["top_mz"])
        top_p_buf.scatter_(0, idx_v[:, None].expand(-1, T), ext["top_p"])
        top_v_buf.scatter_(0, idx_v[:, None].expand(-1, T), ext["top_valid"])
        top_e_buf.scatter_(0, idx_v[:, None, None].expand(-1, T, de), ext["top_e"])

        top_mz_gk = top_mz_buf[:sink_gk]
        top_p_gk = top_p_buf[:sink_gk]
        top_v_gk = top_v_buf[:sink_gk]
        top_e_gk = top_e_buf[:sink_gk]

        # Pack observed peaks into dense (G, P_max, K) tensors using +1 dummy sinks!
        P = ext["peak_w"].shape[0]
        ps = ext["peak_spec"]
        P_max = int(self.cfg.max_peaks_per_scan)
        sp_counts = _seg_sum(torch.ones(P, dtype=torch.long, device=dev), ps, S, presorted=True)
        sp_starts = torch.cumsum(sp_counts, dim=0) - sp_counts
        pk_local = torch.arange(P, device=dev) - sp_starts[ps]

        pk_grp = inst_group[ps]
        pk_cand = inst_cand[ps]
        pk_ok = inst_valid[ps] & (pk_local < P_max) & ext["peak_keep"]
        g_c = pk_grp.clamp(0, G - 1)
        p_c = pk_local.clamp(0, P_max - 1)
        k_c = pk_cand.clamp(0, K - 1)
        sink_gpk = G * P_max * K
        sink_gp = G * P_max
        dst_gpk = (g_c * P_max + p_c) * K + k_c
        dst_gp = g_c * P_max + p_c
        df_v = torch.where(pk_ok, dst_gpk, torch.full_like(dst_gpk, sink_gpk))

        def _scatter_pk_k(src: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((sink_gpk + 1,), dtype=src.dtype, device=dev)
            out.scatter_(0, df_v, src)
            return out[:sink_gpk].view(G, P_max, K)

        gain_gk = _scatter_pk_k(ext["peak_gain"])
        resp_gk = _scatter_pk_k(ext["peak_resp"])
        supp_gk = _scatter_pk_k(ext["peak_supp"])
        dmz_gk = _scatter_pk_k(ext["peak_dmz"])

        e_obs_buf = torch.zeros((sink_gpk + 1, de), dtype=torch.float32, device=dev)
        e_obs_buf.scatter_(0, df_v[:, None].expand(-1, de), ext["peak_e"])
        e_obs_gk = e_obs_buf[:sink_gpk].view(G, P_max, K, de)

        # Group-level peak metadata from representative instances (where ps == rep_inst[g_c]) using +1 dummy sink!
        is_rep_pk = pk_ok & (ps == rep_inst[g_c])
        rep_dst = torch.where(is_rep_pk, dst_gp, torch.full_like(dst_gp, sink_gp))
        gpv_buf = torch.zeros(sink_gp + 1, dtype=torch.bool, device=dev)
        gpv_buf.scatter_(0, rep_dst, is_rep_pk)
        gpeak_valid = gpv_buf[:sink_gp].view(G, P_max)

        def _scatter_gp(src: torch.Tensor) -> torch.Tensor:
            if src.ndim == 1:
                out = torch.zeros((sink_gp + 1,), dtype=src.dtype, device=dev)
                out.scatter_(0, rep_dst, src)
                return out[:sink_gp].view(G, P_max)
            out = torch.zeros((sink_gp + 1, src.shape[1]), dtype=src.dtype, device=dev)
            out.scatter_(0, rep_dst[:, None].expand(-1, src.shape[1]), src)
            return out[:sink_gp].view(G, P_max, src.shape[1])

        gp_w = _scatter_gp(ext["peak_w"])
        gp_mz = _scatter_gp(ext["peak_mz"])
        gp_noise = _scatter_gp(ext["peak_noise"])
        gp_feat = _scatter_gp(ext["peak_feat"])

        out = self.arbitrator(
            group_bag=group_bag,
            group_valid=group_valid,
            group_real=group_real,
            n_bags=n_bags,
            bag_cand_valid=bag_cand_valid,
            spec_ll=spec_ll,
            bilateral_ll=bilateral_ll,
            lce_bilat=lce["lce_bilat"],
            lce_resid=lce["lce_resid"],
            explained=explained,
            spec_charge=ext["spec_charge"][gs],
            scan_feat=scan_feat,
            ce_vals=ce_vals,
            ce_known=ce_known,
            has_ce_raw=has_ce_raw,
            ce_nat_mean=ce_nat_mean,
            q_ge=lce["q_ge"],
            q_ent=lce["q_ent"],
            scan_min_w=ext["scan_min_w"][gs],
            prec_mz=ext["prec_mz"][gs],
            gpeak_valid=gpeak_valid,
            gain=gain_gk,
            resp=resp_gk,
            supported=supp_gk,
            dmz_ppm=dmz_gk,
            e_obs=e_obs_gk,
            peak_w=gp_w,
            peak_mz=gp_mz,
            peak_noise=gp_noise,
            peak_feat=gp_feat,
            top_mz=top_mz_gk.view(G, K, T),
            top_p=top_p_gk.view(G, K, T),
            top_valid=top_v_gk.view(G, K, T),
            top_e=top_e_gk.view(G, K, T, de),
        )
        gm = gpeak_valid[:, :, None].expand_as(gain_gk).float()
        gm_den = gm.sum().clamp_min(1.0)
        out["pk_gain_mean"] = ((gain_gk * gm).sum() / gm_den).detach()
        out["pk_resp_mean"] = ((resp_gk * gm).sum() / gm_den).detach()
        out["pk_supp_mean"] = ((supp_gk * gm).sum() / gm_den).detach()
        return out


def isodiff_v3_fwd6v2_loss(
    out_r: dict[str, torch.Tensor],
    out_w: dict[str, torch.Tensor],
    *,
    valid: torch.Tensor,          # (B_o, K) bool
    wrong_valid: torch.Tensor,    # (B_o, K) bool
    positive: torch.Tensor,       # (B_o, K) bool
    donor_truth: torch.Tensor,    # (B_o, K) bool
    use_recip: torch.Tensor,      # (B_o,) bool
    label_smoothing: float = 0.03,
) -> dict[str, torch.Tensor]:
    """Pure-physics differential listwise + pairwise + reciprocal + foreign-null loss."""
    B_o, K = valid.shape
    dev = valid.device
    has_pos = (positive & valid).any(dim=1)
    n_val = valid.sum(dim=1)
    comp = has_pos & (n_val >= 2)
    comp_f = comp.float()
    n_comp = comp_f.sum().clamp_min(1.0)

    # 1. Listwise CE on pure differential `delta_score` and combined `scores`
    def _list_ce(sc: torch.Tensor, pos: torch.Tensor, m: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        sc_m = sc.masked_fill(~m, -1e9)
        log_p = F.log_softmax(sc_m, dim=-1)
        pos_f = (pos & m).float()
        pos_cnt = pos_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        tgt = pos_f / pos_cnt
        if label_smoothing > 0.0:
            mf = m.float()
            unif = mf / mf.sum(dim=-1, keepdim=True).clamp_min(1.0)
            tgt = (1.0 - label_smoothing) * tgt + label_smoothing * unif
        per_b = -(tgt * torch.where(m, log_p, torch.zeros_like(log_p))).sum(dim=-1)
        return (per_b * active.float()).sum() / active.float().sum().clamp_min(1.0)

    list_delta = _list_ce(out_r["delta_score"], positive, valid, comp)
    list_total = _list_ce(out_r["scores"], positive, valid, comp)

    # 2. Direct Pairwise BCE on antisymmetric matrix A_neural(true, rival) > 0
    A_r = out_r["A_neural"]  # (B_o, K, K)
    pos_r = positive & valid
    neg_r = (~positive) & valid
    pair_m = (pos_r[:, :, None] & neg_r[:, None, :]) & comp[:, None, None]
    pair_loss_mat = F.softplus(-A_r)
    pair_neural = (pair_loss_mat * pair_m.float()).sum() / pair_m.float().sum().clamp_min(1.0)

    # 3. Reciprocal measured-partner flip loss on `out_w` (when donor is in slate!)
    has_recip = use_recip & (donor_truth & wrong_valid).any(dim=1) & (wrong_valid.sum(dim=1) >= 2)
    recip_loss = _list_ce(out_w["delta_score"], donor_truth, wrong_valid, has_recip)
    recip_active = has_recip.any().float()
    recip_loss = recip_loss * recip_active

    # 4. Foreign-spectrum SwapGuard null control: when spectrum is foreign (not reciprocal!),
    #    both `A_neural` and `bag_spec_gate` must vanish!
    is_foreign = (~use_recip) & wrong_valid.any(dim=1)
    for_f = is_foreign.float()
    n_for = for_f.sum().clamp_min(1.0)
    A_w = out_w["A_neural"]
    for_a_sq = (A_w * A_w).mean(dim=(1, 2))
    foreign_null = (for_a_sq * for_f).sum() / n_for

    # Margin-calibrated gate supervision: matched bags -> ~0.85, foreign bags -> 0.0 (FP32 outside autocast)
    with torch.autocast(dev.type, enabled=False):
        gate_r = out_r["bag_spec_gate"].float().clamp(1e-5, 1.0 - 1e-5)
        gate_w = out_w["bag_spec_gate"].float().clamp(1e-5, 1.0 - 1e-5)
        bce_r = -(0.85 * gate_r.log() + 0.15 * (1.0 - gate_r).log())
        bce_f = -(1.0 - gate_w).log()
        gate_loss_r = (bce_r * comp_f).sum() / n_comp
        gate_loss_f = (bce_f * for_f).sum() / n_for

    loss = (
        1.0 * pair_neural
        + 1.0 * list_delta
        + 0.35 * list_total
        + 0.60 * recip_loss
        + 0.50 * foreign_null
        + 0.25 * (gate_loss_r + gate_loss_f)
    )

    return {
        "loss": loss,
        "pair_neural": pair_neural.detach(),
        "list_delta": list_delta.detach(),
        "list_total": list_total.detach(),
        "recip": recip_loss.detach(),
        "foreign_null": foreign_null.detach(),
        "gate_r_mean": ((gate_r.detach() * comp_f).sum() / n_comp),
        "gate_f_mean": ((gate_w.detach() * for_f).sum() / n_for),
    }
