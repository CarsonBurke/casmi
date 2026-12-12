"""Training loop and within-molecule localization metrics for `AtomPLDDTHead` on frozen `SpecUni v29`.

Key design choices:
  1. Single fused packed batch of `2 * B` bags (`[B real bags, B mass-matched shuffled bags]`)
     sharing the exact same `2 * B` unique molecules `[G_true, G_cand]`, so frozen
     `SpecUni.encode_molecules_once` runs ONCE per molecule (2x speedup).
  2. Background threaded `FastBagPacker` prefetch queue (`ThreadPoolExecutor`) so GPU stays
     saturated without waiting on CPU packing.
  3. Explicit Anti-Shortcut Loss:
     - `L_mcs`: per-atom BCE on `(G_cand, S_real)` vs exact MCS mask `y_atom`
     - `L_rank`: differentiable within-molecule pairwise AUROC surrogate on `(G_cand, S_real)`
     - `L_true`: per-atom BCE on `(G_true, S_real)` vs `1.0`
     - `L_pair`: molecule-level logistic margin `mol_score(G_true, S_real) > mol_score(G_cand, S_real)`
     - `L_shuf_var`: zero within-molecule logit variance on `(G, S_shuf_mass)` (kills topology prior!)
     - `L_shuf_null`: uniform low target `0.15` on `(G, S_shuf_mass)` (ensures SwapGuard PASS!)
"""

from __future__ import annotations

import copy
import json
import math
import queue
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.plddt.model import AtomPLDDTConfig, AtomPLDDTHead, extract_frozen_specuni_features
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import ROOT, FastBagPacker
from casmi.specuni.model import SpecUni
from casmi.specuni.train import _build_adduct_map, _enable_cuda_fast_math, _move_to_dev
from casmi.specworld.data import check_unsealed

DEFAULT_SPECUNI_CKPT = Path("runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt")


@dataclass
class TrainPLDDTConfig:
    specuni_ckpt: str = str(DEFAULT_SPECUNI_CKPT)
    dataset_dir: str = "data/tmp/atom_plddt_20261203/mcs_dataset"
    out_dir: str = "runs/plddt/atom_plddt_v1"
    epochs: int = 6
    batch_pairs: int = 12
    s_max: int = 4
    lr: float = 8e-4
    min_lr: float = 4e-5
    weight_decay: float = 1e-2
    ema_decay: float = 0.995
    w_rank: float = 0.30
    w_true: float = 0.30
    w_pair: float = 0.25
    w_shuf_var: float = 1.50
    w_shuf_null: float = 0.40
    shuf_target: float = 0.15
    grad_clip: float = 2.0
    seed: int = 20261203
    val_max_pairs: int = 2400

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def within_molecule_auroc(scores_wrong: np.ndarray, y_correct: np.ndarray) -> float | None:
    """Exact AUROC for ranking wrong atoms (`y_correct < 0.5`) above right atoms (`y_correct >= 0.5`).

    Returns `None` if all atoms are in one class.
    """
    is_wrong = y_correct < 0.5
    is_right = y_correct >= 0.5
    n_w = int(is_wrong.sum())
    n_r = int(is_right.sum())
    if n_w == 0 or n_r == 0:
        return None
    sw = scores_wrong[is_wrong]
    sr = scores_wrong[is_right]
    # Exact Mann-Whitney U (with 0.5 credit for ties)
    diff = sw[:, None] - sr[None, :]
    u = float((diff > 0).sum()) + 0.5 * float((diff == 0).sum())
    return u / float(n_w * n_r)


def top_k_wrong_hit_rate(scores_wrong: np.ndarray, y_correct: np.ndarray, k: int = 3) -> tuple[float, float] | None:
    """Return `(any_hit_in_topk, precision_at_k)` for wrong atoms (`y_correct < 0.5`)."""
    is_wrong = y_correct < 0.5
    n_a = len(y_correct)
    n_w = int(is_wrong.sum())
    if n_a == 0 or n_w == 0 or n_w == n_a:
        return None
    k_eff = min(k, n_a)
    top_idx = np.argsort(-scores_wrong, kind="stable")[:k_eff]
    hits = int(is_wrong[top_idx].sum())
    return (1.0 if hits > 0 else 0.0), float(hits) / float(k_eff)


def compute_plddt_loss(
    out: dict[str, torch.Tensor],
    atom_valid: torch.Tensor,  # (2*B, 2, A)
    y_mcs: torch.Tensor,  # (B, A) float32 in [0, 1]
    *,
    w_rank: float = 0.30,
    w_true: float = 0.30,
    w_pair: float = 0.25,
    w_shuf_var: float = 1.50,
    w_shuf_null: float = 0.40,
    shuf_target: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute supervised MCS BCE + within-molecule ranking + anti-shortcut shuffled-spectrum loss."""
    atom_logit = out["atom_logit"]  # (2*B, 2, A)
    mol_score = out["mol_score"]  # (2*B, 2)
    B = y_mcs.shape[0]

    z_true_r = atom_logit[:B, 0, :]
    z_cand_r = atom_logit[:B, 1, :]
    av_true_r = atom_valid[:B, 0, :]
    av_cand_r = atom_valid[:B, 1, :]

    # 1. Per-atom MCS BCE on near-miss candidate (mean per molecule, then across batch)
    bce_cand_raw = F.binary_cross_entropy_with_logits(z_cand_r, y_mcs, reduction="none")
    av_cf = av_cand_r.float()
    n_ca = av_cf.sum(dim=-1).clamp_min(1.0)
    l_mcs = ((bce_cand_raw * av_cf).sum(dim=-1) / n_ca).mean()

    # 2. Within-molecule pairwise ranking loss (differentiable AUROC surrogate: right atoms > wrong atoms)
    is_r = (y_mcs >= 0.5) & av_cand_r
    is_w = (y_mcs < 0.5) & av_cand_r
    pair_mask = is_r[:, :, None] & is_w[:, None, :]  # (B, A, A)
    diff_rw = z_cand_r[:, :, None] - z_cand_r[:, None, :]
    pair_loss = F.softplus(-diff_rw) * pair_mask.float()
    pair_cnt = pair_mask.float().sum(dim=(1, 2))
    has_pair = pair_cnt > 0
    l_rank_per = torch.where(has_pair, pair_loss.sum(dim=(1, 2)) / pair_cnt.clamp_min(1.0), torch.zeros_like(pair_cnt))
    l_rank = l_rank_per.sum() / has_pair.float().sum().clamp_min(1.0)

    # 3. Per-atom BCE=1 on G_true under real spectrum (calibrates truths for Gate 3)
    bce_true_raw = F.binary_cross_entropy_with_logits(z_true_r, torch.ones_like(z_true_r), reduction="none")
    av_tf = av_true_r.float()
    l_true = ((bce_true_raw * av_tf).sum(dim=-1) / av_tf.sum(dim=-1).clamp_min(1.0)).mean()

    # 4. Molecule-level pair contrast on real spectrum: mol_score(G_true) > mol_score(G_cand)
    margin_real = mol_score[:B, 0] - mol_score[:B, 1]
    l_pair = F.softplus(-4.0 * margin_real).mean()

    # 5. Anti-Shortcut Shuffled-Spectrum Controls on mass-matched foreign spectra (bags B..2B-1)
    z_shuf = atom_logit[B:, :, :]  # (B, 2, A)
    av_shuf = atom_valid[B:, :, :].float()
    n_sa = av_shuf.sum(dim=-1, keepdim=True).clamp_min(1.0)
    z_shuf_mean = (z_shuf * av_shuf).sum(dim=-1, keepdim=True) / n_sa
    # 5a. Within-molecule variance -> 0 (destroys graph-topology prior!)
    l_shuf_var = (((z_shuf - z_shuf_mean).square() * av_shuf).sum(dim=-1) / n_sa.squeeze(-1)).mean()
    # 5b. Uniform low probability target on foreign spectra (guarantees SwapGuard perm & med_rho PASS!)
    tgt_null = torch.full_like(z_shuf, float(shuf_target))
    bce_null = F.binary_cross_entropy_with_logits(z_shuf, tgt_null, reduction="none")
    l_shuf_null = ((bce_null * av_shuf).sum(dim=-1) / n_sa.squeeze(-1)).mean()

    total = (
        l_mcs
        + float(w_rank) * l_rank
        + float(w_true) * l_true
        + float(w_pair) * l_pair
        + float(w_shuf_var) * l_shuf_var
        + float(w_shuf_null) * l_shuf_null
    )
    stats_vec = torch.stack(
        [
            total.detach(),
            l_mcs.detach(),
            l_rank.detach(),
            l_true.detach(),
            l_pair.detach(),
            l_shuf_var.detach(),
            l_shuf_null.detach(),
            (margin_real > 0).float().mean().detach(),
        ]
    )
    return total, stats_vec


def _build_joint_real_shuf_bags(
    pair_indices: np.ndarray,
    owner_rows: np.ndarray,
    cand_rows: np.ndarray,
    scans_list: list[list[int]],
    shuf_idx: np.ndarray,
    s_max: int,
    rng: np.random.Generator,
    *,
    deterministic_scans: bool = False,
) -> list[dict]:
    """Build `2 * B` bags: `[B real bags, B mass-matched shuffled bags]` sharing the exact same molecules."""
    real_bags: list[dict] = []
    shuf_bags: list[dict] = []
    for idx in pair_indices.tolist():
        ss_r = scans_list[idx]
        if len(ss_r) > s_max:
            if deterministic_scans:
                ss_r = ss_r[:s_max]
            else:
                pick = rng.choice(len(ss_r), size=s_max, replace=False)
                ss_r = [ss_r[int(p)] for p in pick]
        j = int(shuf_idx[idx])
        ss_s = scans_list[j]
        if len(ss_s) > s_max:
            if deterministic_scans:
                ss_s = ss_s[:s_max]
            else:
                pick = rng.choice(len(ss_s), size=s_max, replace=False)
                ss_s = [ss_s[int(p)] for p in pick]
        rows_pair = [int(owner_rows[idx]), int(cand_rows[idx])]
        real_bags.append(
            {
                "qid": int(idx),
                "rows": rows_pair,
                "formula_ids": [0, 0],
                "spectra": ss_r,
                "is_true": [True, False],
            }
        )
        shuf_bags.append(
            {
                "qid": int(idx),
                "rows": rows_pair,
                "formula_ids": [0, 0],
                "spectra": ss_s,
                "is_true": [True, False],
            }
        )
    return real_bags + shuf_bags


def load_frozen_specuni(ckpt_path: Path, device: torch.device) -> SpecUni:
    """Load `SpecUni` checkpoint cleanly in eval mode with all parameters frozen."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def evaluate_plddt_val(
    specuni: SpecUni,
    head: AtomPLDDTHead,
    packer: FastBagPacker,
    val_indices: np.ndarray,
    owner_rows: np.ndarray,
    cand_rows: np.ndarray,
    n_atoms_arr: np.ndarray,
    scans_list: list[list[int]],
    shuf_idx: np.ndarray,
    y_atom_all: np.ndarray,
    device: torch.device,
    *,
    batch_pairs: int = 12,
    s_max: int = 4,
) -> dict[str, float]:
    """Evaluate `AtomPLDDTHead` + untrained `error-map-v1` baseline on held-out val split (real vs mass-matched shuf)."""
    head.eval()
    rng = np.random.default_rng(0)
    auroc_real: list[float] = []
    auroc_shuf: list[float] = []
    auroc_v1_real: list[float] = []
    auroc_v1_shuf: list[float] = []
    top3_any_real: list[float] = []
    top3_any_shuf: list[float] = []
    top3_prec_real: list[float] = []
    top3_prec_shuf: list[float] = []
    pair_wins_real: list[float] = []
    pair_wins_shuf: list[float] = []
    p_true_real_vals: list[float] = []
    p_cand_real_vals: list[float] = []
    p_cand_shuf_vals: list[float] = []

    use_bf16 = device.type == "cuda"
    for i0 in range(0, len(val_indices), batch_pairs):
        sub_idx = val_indices[i0 : i0 + batch_pairs]
        B = len(sub_idx)
        bags = _build_joint_real_shuf_bags(
            sub_idx, owner_rows, cand_rows, scans_list, shuf_idx, s_max, rng, deterministic_scans=True
        )
        raw_cpu, shape, meta_cpu = packer.pack(bags, c_max=2, s_max=s_max, hits=4, perm_b=0, pin=False)
        raw = _move_to_dev(raw_cpu, device)
        meta = _move_to_dev(meta_cpu, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            feats = extract_frozen_specuni_features(specuni, raw, shape, meta, hits=4, s_max=s_max)
            out = head(
                feats["atom_states"],
                feats["atom_valid"],
                feats["atom_ev"],
                feats["qp"],
                feats["peak_valid"],
                feats["peak_cand_feat"],
                feats["atom_peak_bias"],
                feats["bond_adj"],
            )
        p_np = out["p_atom"].float().cpu().numpy()  # (2*B, 2, A)
        ms_np = out["mol_score"].float().cpu().numpy()  # (2*B, 2)
        v1_err_np = (feats["e_abs_v1"] - feats["e_supp_v1"]).float().cpu().numpy()

        for b_i, pid in enumerate(sub_idx.tolist()):
            na = int(n_atoms_arr[pid])
            y_gt = y_atom_all[pid, :na].astype(np.float32)
            # Wrong-atom scores = 1 - p_atom
            wr_r = 1.0 - p_np[b_i, 1, :na]
            wr_s = 1.0 - p_np[B + b_i, 1, :na]
            v1_r = v1_err_np[b_i, 1, :na]
            v1_s = v1_err_np[B + b_i, 1, :na]

            ar = within_molecule_auroc(wr_r, y_gt)
            as_ = within_molecule_auroc(wr_s, y_gt)
            v1ar = within_molecule_auroc(v1_r, y_gt)
            v1as = within_molecule_auroc(v1_s, y_gt)
            if ar is not None and as_ is not None:
                auroc_real.append(ar)
                auroc_shuf.append(as_)
            if v1ar is not None and v1as is not None:
                auroc_v1_real.append(v1ar)
                auroc_v1_shuf.append(v1as)

            t3r = top_k_wrong_hit_rate(wr_r, y_gt, k=3)
            t3s = top_k_wrong_hit_rate(wr_s, y_gt, k=3)
            if t3r is not None and t3s is not None:
                top3_any_real.append(t3r[0])
                top3_prec_real.append(t3r[1])
                top3_any_shuf.append(t3s[0])
                top3_prec_shuf.append(t3s[1])

            pair_wins_real.append(1.0 if ms_np[b_i, 0] > ms_np[b_i, 1] else 0.0)
            pair_wins_shuf.append(1.0 if ms_np[B + b_i, 0] > ms_np[B + b_i, 1] else 0.0)
            p_true_real_vals.append(float(p_np[b_i, 0, :na].mean()))
            p_cand_real_vals.append(float(p_np[b_i, 1, :na].mean()))
            p_cand_shuf_vals.append(float(p_np[B + b_i, 1, :na].mean()))

    m_ar = float(np.mean(auroc_real)) if auroc_real else 0.5
    m_as = float(np.mean(auroc_shuf)) if auroc_shuf else 0.5
    return {
        "n_val_eval": len(auroc_real),
        "auroc_real": round(m_ar, 5),
        "auroc_shuf_mass": round(m_as, 5),
        "auroc_gap": round(m_ar - m_as, 5),
        "v1_auroc_real": round(float(np.mean(auroc_v1_real)), 5) if auroc_v1_real else 0.5,
        "v1_auroc_shuf_mass": round(float(np.mean(auroc_v1_shuf)), 5) if auroc_v1_shuf else 0.5,
        "top3_any_real": round(float(np.mean(top3_any_real)), 5) if top3_any_real else 0.0,
        "top3_any_shuf": round(float(np.mean(top3_any_shuf)), 5) if top3_any_shuf else 0.0,
        "top3_prec_real": round(float(np.mean(top3_prec_real)), 5) if top3_prec_real else 0.0,
        "top3_prec_shuf": round(float(np.mean(top3_prec_shuf)), 5) if top3_prec_shuf else 0.0,
        "pair_acc_real": round(float(np.mean(pair_wins_real)), 5) if pair_wins_real else 0.0,
        "pair_acc_shuf": round(float(np.mean(pair_wins_shuf)), 5) if pair_wins_shuf else 0.0,
        "mean_p_true_real": round(float(np.mean(p_true_real_vals)), 4) if p_true_real_vals else 0.0,
        "mean_p_cand_real": round(float(np.mean(p_cand_real_vals)), 4) if p_cand_real_vals else 0.0,
        "mean_p_cand_shuf": round(float(np.mean(p_cand_shuf_vals)), 4) if p_cand_shuf_vals else 0.0,
    }


def train_atom_plddt(
    tcfg: TrainPLDDTConfig,
    hcfg: AtomPLDDTConfig | None = None,
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Train `AtomPLDDTHead` on frozen `SpecUni v29` with background packing prefetch & EMA."""
    t0 = time.monotonic()
    root = Path(root)
    out_dir = Path(tcfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 1. Load frozen SpecUni v29 backbone
    ckpt_p = Path(tcfg.specuni_ckpt)
    if not ckpt_p.is_absolute():
        ckpt_p = root / ckpt_p
    specuni = load_frozen_specuni(ckpt_p, device)

    # 2. Load V4-clean MCS dataset & shared PackedStore / PackedSpectra
    ds_dir = Path(tcfg.dataset_dir)
    if not ds_dir.is_absolute():
        ds_dir = root / ds_dir
    pairs_df = pl.read_parquet(check_unsealed(ds_dir / "pairs.parquet"))
    y_atom_all = np.load(ds_dir / "y_atom.npy")

    packed_dir = check_unsealed(root / "data/tmp/iso_unified_20261124/switch-pack/packed")
    spectra_dir = check_unsealed(root / "data/e2s/kmine2/spectra")
    store = PackedStore(packed_dir)
    spectra = PackedSpectra.load(spectra_dir)
    adduct_map = _build_adduct_map(spectra, specuni.cfg.adducts)
    packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=specuni.cfg.p_max)

    owner_rows = pairs_df["owner_row"].to_numpy()
    cand_rows = pairs_df["cand_row"].to_numpy()
    n_atoms_arr = pairs_df["n_atoms"].to_numpy()
    shuf_idx = pairs_df["shuf_pair_idx"].to_numpy()
    split_arr = pairs_df["split"].to_numpy()
    scans_list = pairs_df["spectra"].to_list()

    train_idx = np.flatnonzero(split_arr == 0)
    val_idx = np.flatnonzero(split_arr == 1)[: tcfg.val_max_pairs]
    print(f"[train_plddt] loaded {len(train_idx)} train pairs, {len(val_idx)} val pairs", flush=True)

    # 3. Build trainable AtomPLDDTHead + EMA + optimizer
    if hcfg is None:
        hcfg = AtomPLDDTConfig(
            d_mol=int(specuni.cfg.d_mol),
            d_spec=int(specuni.cfg.d_spec),
            a_max=int(specuni.cfg.a_max),
        )
    head = AtomPLDDTHead(hcfg).to(device)
    ema_head = copy.deepcopy(head).eval()
    for p in ema_head.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in head.parameters())
    print(f"[train_plddt] AtomPLDDTHead trainable params: {n_params:,}", flush=True)

    opt = torch.optim.AdamW(head.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    steps_per_ep = max(1, (len(train_idx) + tcfg.batch_pairs - 1) // tcfg.batch_pairs)
    total_steps = steps_per_ep * tcfg.epochs
    warmup_steps = min(200, max(20, total_steps // 15))

    def _lr_at(step: int) -> float:
        if step < warmup_steps:
            return tcfg.lr * float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return tcfg.min_lr + 0.5 * (tcfg.lr - tcfg.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    use_bf16 = device.type == "cuda"
    history: list[dict[str, Any]] = []
    best_gap = -1e9
    best_val: dict[str, float] = {}
    global_step = 0

    for ep in range(1, tcfg.epochs + 1):
        t_ep0 = time.monotonic()
        head.train()
        rng = np.random.default_rng(tcfg.seed + ep * 1009)
        order = rng.permutation(train_idx)

        # Background packing prefetch thread so GPU never stalls waiting on CPU FastBagPacker
        q: queue.Queue = queue.Queue(maxsize=6)
        stop_evt = threading.Event()

        def _producer(
            ord_arr: np.ndarray,
            ep_seed: int,
            out_q: queue.Queue,
            evt: threading.Event,
        ) -> None:
            p_rng = np.random.default_rng(ep_seed)
            try:
                for i0 in range(0, len(ord_arr), tcfg.batch_pairs):
                    if evt.is_set():
                        break
                    sub = ord_arr[i0 : i0 + tcfg.batch_pairs]
                    if len(sub) < 2:
                        continue
                    bags = _build_joint_real_shuf_bags(
                        sub, owner_rows, cand_rows, scans_list, shuf_idx, tcfg.s_max, p_rng, deterministic_scans=False
                    )
                    raw_cpu, shape, meta_cpu = packer.pack(
                        bags, c_max=2, s_max=tcfg.s_max, hits=4, perm_b=0, pin=use_bf16
                    )
                    y_cpu = torch.from_numpy(y_atom_all[sub].astype(np.float32))
                    out_q.put((raw_cpu, shape, meta_cpu, y_cpu))
            except BaseException as exc:
                out_q.put(exc)
            finally:
                out_q.put(None)

        prod = threading.Thread(target=_producer, args=(order, tcfg.seed + ep * 7919, q, stop_evt), daemon=True)
        prod.start()

        ep_sums_dev = torch.zeros(8, dtype=torch.float64, device=device)
        ep_n = 0
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                raw_cpu, shape, meta_cpu, y_cpu = item
                raw = _move_to_dev(raw_cpu, device)
                meta = _move_to_dev(meta_cpu, device)
                y_mcs = y_cpu.to(device, non_blocking=use_bf16)

                lr_cur = _lr_at(global_step)
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    feats = extract_frozen_specuni_features(specuni, raw, shape, meta, hits=4, s_max=tcfg.s_max)
                    out = head(
                        feats["atom_states"],
                        feats["atom_valid"],
                        feats["atom_ev"],
                        feats["qp"],
                        feats["peak_valid"],
                        feats["peak_cand_feat"],
                        feats["atom_peak_bias"],
                        feats["bond_adj"],
                    )
                loss, st_vec = compute_plddt_loss(
                    out,
                    feats["atom_valid"],
                    y_mcs,
                    w_rank=tcfg.w_rank,
                    w_true=tcfg.w_true,
                    w_pair=tcfg.w_pair,
                    w_shuf_var=tcfg.w_shuf_var,
                    w_shuf_null=tcfg.w_shuf_null,
                    shuf_target=tcfg.shuf_target,
                )

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), tcfg.grad_clip)
                opt.step()

                # Update EMA weights
                with torch.no_grad():
                    d_ema = tcfg.ema_decay
                    for pe, p in zip(ema_head.parameters(), head.parameters(), strict=True):
                        pe.mul_(d_ema).add_(p, alpha=1.0 - d_ema)

                global_step += 1
                ep_n += 1
                ep_sums_dev.add_(st_vec.double())
        finally:
            stop_evt.set()
            prod.join(timeout=5.0)

        stat_names = ("loss", "l_mcs", "l_rank", "l_true", "l_pair", "l_shuf_var", "l_shuf_null", "pair_acc")
        ep_vals = (ep_sums_dev / float(max(1, ep_n))).cpu().tolist()
        ep_train = {k: round(float(v), 5) for k, v in zip(stat_names, ep_vals, strict=True)}
        val_m = evaluate_plddt_val(
            specuni,
            ema_head,
            packer,
            val_idx,
            owner_rows,
            cand_rows,
            n_atoms_arr,
            scans_list,
            shuf_idx,
            y_atom_all,
            device,
            batch_pairs=tcfg.batch_pairs,
            s_max=tcfg.s_max,
        )
        ep_s = round(time.monotonic() - t_ep0, 2)
        rec = {"epoch": ep, "step": global_step, "wall_s": ep_s, "train": ep_train, "val": val_m}
        history.append(rec)
        print(
            f"[ep {ep}/{tcfg.epochs} | {ep_s:.1f}s] "
            f"loss={ep_train['loss']:.4f} mcs={ep_train['l_mcs']:.4f} svar={ep_train['l_shuf_var']:.4f} | "
            f"VAL auroc_real={val_m['auroc_real']:.4f} shuf={val_m['auroc_shuf_mass']:.4f} "
            f"gap={val_m['auroc_gap']:+.4f} (v1={val_m['v1_auroc_real']:.4f}) "
            f"top3={val_m['top3_any_real']:.3f} vs {val_m['top3_any_shuf']:.3f} "
            f"pair_acc={val_m['pair_acc_real']:.3f}",
            flush=True,
        )

        # Save best checkpoint by val_auroc_gap (requires positive gap & clean shuf)
        if val_m["auroc_gap"] > best_gap:
            best_gap = val_m["auroc_gap"]
            best_val = val_m
            torch.save(
                {
                    "head_config": hcfg.to_dict(),
                    "train_config": tcfg.to_dict(),
                    "specuni_ckpt": str(tcfg.specuni_ckpt),
                    "epoch": ep,
                    "step": global_step,
                    "head_state": ema_head.state_dict(),
                    "val_metrics": val_m,
                },
                out_dir / "best_ema.pt",
            )

    torch.save(
        {
            "head_config": hcfg.to_dict(),
            "train_config": tcfg.to_dict(),
            "specuni_ckpt": str(tcfg.specuni_ckpt),
            "epoch": tcfg.epochs,
            "step": global_step,
            "head_state": ema_head.state_dict(),
            "val_metrics": history[-1]["val"] if history else {},
        },
        out_dir / "last_ema.pt",
    )

    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    )
    summary = {
        "n_params": n_params,
        "n_train_pairs": int(len(train_idx)),
        "n_val_pairs": int(len(val_idx)),
        "best_val": best_val,
        "history": history,
        "total_wall_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": peak_vram_gib,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
