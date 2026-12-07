"""100.000% V4 + Opaque-H2 Alias-Clean `SpecUni v35-Unfrozen-PeakXAttn` driver.

Major architectural leap beyond `SpecUni v34-ZeroCE-PeakDiff` (`2acf02587`):
  (a) Unfreeze top-3 GNN layers (`forward_v5.mol.layers.3..5`) with differential LR (`trunk 3e-5`,
      `cascade 1.5e-5`, `head/new 3e-4`, cosine schedule) + `L2-SP=1500.0` + `bilat_gen=0.25`.
  (b) Lightweight 2-layer Zero-Prior-Bypass Peak-to-Atom Cross-Attention (`PeakAtomCrossAttnV2`,
      `d=128`, `H=4`, Top-48 peaks, T4-safe FP16) where atom embeddings attend directly over observed
      MS/MS peaks (`m/z`, `log_int`, `neutral_loss = pmz - mz`, `qp`) + candidate unexplained residuals
      (`1 - resp`, `w_norm*(1 - resp)`, `1 - supp`), feeding BOTH `h_base` (`r_cross`) and `duel_head` `Z` (`s_duel`).
  (c) Cross-batch foreign-spectrum invariance regularizer (`l_shuf_batch_var` on unified `score_perm`
      with acquisition-matched foreign spectra) + `l_fwd_perm`, preventing unfrozen GNN prior leakage.
  (d) Shared-scan CE-drop deduplication (`42.5%` exact marginal rate) + `v34`'s `40%` 1-scan dropout,
      `70%` GPU intensity warp, `80%` Top-8 Tanimoto hard regioisomers, and unconstrained `beta_fwd`/`beta_duel`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import polars as pl
import torch

_HERE = Path(__file__).resolve().parents[2]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from casmi.compile_cache import grant  # noqa: E402
from casmi.specuni.config import SpecUniConfig  # noqa: E402
from casmi.specuni.data import ROOT  # noqa: E402
from casmi.specuni.eval import (  # noqa: E402
    _eval_swapguard,
    mrr25_denom,
    mrr25_per_query,
    paired_family_bootstrap,
)
from casmi.specuni.model import PeakAtomCrossAttnV2, SpecUni  # noqa: E402
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specuni.train import main as train_main  # noqa: E402
from scripts.specuni.run_v30_libopen2_recip_c1v4 import (  # noqa: E402
    _compute_z_perm_true,
    _score_w1_slices,
)
from scripts.specuni.run_v31_fullcorpus import (  # noqa: E402
    _count_non_finite,
    _overflow_remaining_total,
)
from scripts.specuni.run_v32_deepscale import (  # noqa: E402
    DEFAULT_DOMAIN_WEIGHTS,
    _eval_k64_closed_kuhn_swapguard,
    _eval_k128_swapguard,
    _score_panel_cap120k,
)
from scripts.specuni.run_v33_alias_clean import (  # noqa: E402
    PINNED_H2_MASK_SHA256,
    V6B_CLEAN_EMA_SHA256,
    V6B_CLEAN_RUN_DIR,
)
from scripts.specuni.run_v34_zeroce_peakdiff import (  # noqa: E402
    EPOCH_V2_DIR,
    TANIMOTO_EP2_DIR,
    _compute_panel_slices,
    _GpuPowerSampler,
    verify_v34_alias_clean_inputs,
)

DATA = ROOT / "data"
RUNS = ROOT / "runs"
V34_CLEAN_EMA_PATH = RUNS / "specuni/v34_zeroce_peakdiff_s2a/ema_stage2a.pt"
V34_CLEAN_EMA_SHA256 = "2b18863cc689d31a236dc898ba9cbd605bb44b884a2c802dadf1180081e951ce"
V34_GATE_DIR = DATA / "tmp/specuni_v34_zeroce_peakdiff_20261206/gate_v34_s2a_6000_cap120k"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_v35_invariants(device: torch.device) -> dict:
    """Verify exact 0.0 ULP permutation invariance & T4 FP16 safety on PeakAtomCrossAttnV2."""
    torch.manual_seed(20261207)
    mod = PeakAtomCrossAttnV2(
        d_mol=256, d_spec=384, d_cross=256, d_duel=128, d_ap=128, n_layers=2, n_heads=4, topk=48, dropout=0.0
    ).to(device).eval()

    B, C, A, P, N_mol = 2, 16, 40, 96, 20
    mol_atoms = torch.randn(N_mol, A, 256, device=device)
    mol_atom_valid = torch.ones(N_mol, A, dtype=torch.bool, device=device)
    mol_atom_valid[:, 30:] = False
    qp = torch.randn(B, P, 384, device=device)
    peak_mz = torch.rand(B, P, device=device) * 400.0 + 50.0
    precursor_mz = torch.tensor([500.0, 460.0], device=device)
    w = torch.rand(B, P, device=device)
    peak_valid = torch.ones(B, P, dtype=torch.bool, device=device)
    peak_valid[:, 70:] = False
    resp_p = torch.rand(B, C, P, device=device)
    supp_p = (resp_p > 0.5).float()
    cand_mol = torch.randint(0, N_mol, (B, C), device=device)
    cand_valid = torch.ones(B, C, dtype=torch.bool, device=device)
    cand_valid[1, 12:] = False

    perm = torch.randperm(C, device=device)
    with torch.no_grad():
        dh1, dz1 = mod(
            mol_atoms=mol_atoms, mol_atom_valid=mol_atom_valid, qp=qp, peak_mz=peak_mz,
            precursor_mz=precursor_mz, w=w, peak_valid=peak_valid, resp_p=resp_p, supp_p=supp_p,
            cand_mol=cand_mol, cand_valid=cand_valid,
        )
        dh2, dz2 = mod(
            mol_atoms=mol_atoms, mol_atom_valid=mol_atom_valid, qp=qp, peak_mz=peak_mz,
            precursor_mz=precursor_mz, w=w, peak_valid=peak_valid,
            resp_p=resp_p[:, perm], supp_p=supp_p[:, perm],
            cand_mol=cand_mol[:, perm], cand_valid=cand_valid[:, perm],
        )
    dh_diff = float((dh1[:, perm] - dh2).abs().max().item())
    dz_diff = float((dz1[:, perm] - dz2).abs().max().item())

    # FP16 T4 check at C=128, A=80, P=160
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
        dh16, dz16 = mod(
            mol_atoms=torch.randn(128, 80, 256, device=device),
            mol_atom_valid=torch.ones(128, 80, dtype=torch.bool, device=device),
            qp=torch.randn(1, 160, 384, device=device),
            peak_mz=torch.rand(1, 160, device=device) * 400.0 + 50.0,
            precursor_mz=torch.tensor([500.0], device=device),
            w=torch.rand(1, 160, device=device),
            peak_valid=torch.ones(1, 160, dtype=torch.bool, device=device),
            resp_p=torch.rand(1, 128, 160, device=device),
            supp_p=torch.randint(0, 2, (1, 128, 160), device=device).float(),
            cand_mol=torch.arange(128, device=device)[None, :],
            cand_valid=torch.ones(1, 128, dtype=torch.bool, device=device),
        )
    fp16_finite = bool(torch.isfinite(dh16).all().item() and torch.isfinite(dz16).all().item())
    return {
        "perm_max_abs_diff_h": dh_diff,
        "perm_max_abs_diff_duel": dz_diff,
        "perm_zero_ulp_pass": bool(dh_diff == 0.0 and dz_diff == 0.0),
        "fp16_k128_finite": fp16_finite,
    }


def _check_weight_movement(init_ckpt: Path, trained_ckpt: Path, freeze_bottom_gnn: int = 3) -> dict:
    """Verify frozen bottom GNN layers did NOT move while top GNN layers & Peak-XAttn DID move."""
    ck0 = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    ck1 = torch.load(trained_ckpt, map_location="cpu", weights_only=False)
    sd0 = ck0.get("model", ck0)
    sd1 = ck1.get("model", ck1)

    frozen_prefixes = tuple(f"forward_v5.mol.layers.{i}." for i in range(freeze_bottom_gnn)) + (
        "forward_v5.mol.atom_emb.",
        "forward_v5.mol.spd_bias.",
        "forward_v5.mol.bond_bias.",
        "forward_v5.mol.global_tok",
    )
    top_gnn_prefixes = tuple(f"forward_v5.mol.layers.{i}." for i in range(freeze_bottom_gnn, 6))

    frozen_max_diff = 0.0
    n_frozen_checked = 0
    top_gnn_max_diff = 0.0
    top_gnn_l2 = 0.0
    n_top_checked = 0
    for k, v1 in sd1.items():
        if k in sd0 and sd0[k].shape == v1.shape:
            diff = float((v1.float() - sd0[k].float()).abs().max().item())
            if k.startswith(frozen_prefixes):
                frozen_max_diff = max(frozen_max_diff, diff)
                n_frozen_checked += 1
            elif k.startswith(top_gnn_prefixes):
                top_gnn_max_diff = max(top_gnn_max_diff, diff)
                top_gnn_l2 += float((v1.float() - sd0[k].float()).square().sum().item())
                n_top_checked += 1

    px_gate_h = float(sd1["peak_atom_xattn.res_gate_h"].float().abs().mean().item()) if "peak_atom_xattn.res_gate_h" in sd1 else 0.0
    px_gate_d = float(sd1["peak_atom_xattn.res_gate_duel"].float().abs().mean().item()) if "peak_atom_xattn.res_gate_duel" in sd1 else 0.0
    return {
        "n_frozen_checked": n_frozen_checked,
        "frozen_bottom_gnn_max_diff": frozen_max_diff,
        "frozen_bottom_intact": bool(frozen_max_diff == 0.0 and n_frozen_checked > 0),
        "n_top_gnn_checked": n_top_checked,
        "top_gnn_max_diff": round(top_gnn_max_diff, 6),
        "top_gnn_l2_delta": round(float(top_gnn_l2**0.5), 6),
        "top_gnn_moved": bool(top_gnn_max_diff > 1e-6),
        "peak_xattn_gate_h_mean_abs": round(px_gate_h, 6),
        "peak_xattn_gate_duel_mean_abs": round(px_gate_d, 6),
        "peak_xattn_moved": bool(abs(px_gate_h - 0.05) > 1e-5 or abs(px_gate_d - 0.05) > 1e-5),
    }


def _build_train_cli(
    args: argparse.Namespace,
    out_dir: Path,
    *,
    total_steps: int,
    stop_step: int,
    warmup_steps: int,
    wall_budget_s: float = 0.0,
) -> list[str]:
    cli = [
        "stage2a",
        "--out-dir", str(out_dir),
        "--v5-run-dir", str(args.v5_run_dir),
        "--v5-ckpt-name", str(args.v5_ckpt_name),
        "--h2-embargo-filter",
        "--libopen2-recip-data",
        "--libopen2-epoch-cache", str(args.epoch_v2_dir),
        "--libopen2-recip-frac", str(args.lo2_frac),
        "--libopen2-batch-bags", str(args.lo2_batch_bags),
        "--libopen2-tanimoto-hard",
        "--libopen2-tanimoto-hard-frac", str(args.tanimoto_hard_frac),
        "--libopen2-tanimoto-hard-dir", str(args.tanimoto_hard_dir),
        "--libopen2-cross-formula-prob", str(args.cross_formula_prob),
        "--libopen2-absent-frac", "0.15",
        "--recip-pair-frac", str(args.recip_pair_frac),
        "--recip-weight", str(args.recip_weight),
        "--batch-bags", str(args.batch_bags),
        "--cands", str(args.cands),
        "--train-s-max", str(args.train_s_max),
        "--d-cross", "256",
        "--cross-layers", str(args.cross_layers),
        "--duel-axial-layers", str(args.duel_axial_layers),
        "--layerscale-init", "0.28",
        "--use-real-frag-atoms",
        "--use-nl-pair-bias",
        "--use-nl-triangle",
        "--use-attn-pooling",
        "--use-latent-ce",
        "--ce-drop-prob", str(args.ce_drop_prob),
        "--bag-ce-drop-prob", str(args.bag_ce_drop_prob),
        "--ce-aux-weight", "0.10",
        "--single-scan-drop-prob", str(args.single_scan_drop_prob),
        "--intensity-warp-prob", str(args.intensity_warp_prob),
        "--intensity-warp-gamma-lo", str(args.intensity_warp_gamma_lo),
        "--intensity-warp-gamma-hi", str(args.intensity_warp_gamma_hi),
        "--free-score-scales",
        "--use-regime-score-scales" if args.use_regime_score_scales else "--no-use-regime-score-scales",
        "--p-max", str(args.p_max),
        "--use-mass-self-cal",
        "--use-atom-peak",
        "--atom-peak-gate-init", "0.05",
        "--use-peak-atom-xattn",
        "--peak-atom-xattn-layers", str(args.peak_atom_xattn_layers),
        "--peak-atom-xattn-dim", str(args.peak_atom_xattn_dim),
        "--peak-atom-xattn-heads", str(args.peak_atom_xattn_heads),
        "--peak-atom-xattn-topk", str(args.peak_atom_xattn_topk),
        "--peak-atom-xattn-gate-init", str(args.peak_atom_xattn_gate_init),
        "--use-bilat-unmatched",
        "--use-frag-tree-pair-bias",
        "--use-peak-residual-duel",
        "--clean-head1-math",
        "--denoise-mode", "ABC",
        "--domain-rebalance",
        "--domain-weights", str(args.domain_weights),
        "--grad-checkpoint-layers" if args.grad_checkpoint_layers else "--no-grad-checkpoint-layers",
        "--checkpoint-energies" if args.checkpoint_energies else "--no-checkpoint-energies",
        "--freeze-head1" if args.freeze_head1 else "--no-freeze-head1",
        "--freeze-latent-ce",
        "--freeze-bottom-gnn", str(args.freeze_bottom_gnn),
        "--detach-fwd-from-list",
        "--lr", str(args.lr),
        "--min-lr", str(args.min_lr),
        "--head-lr-scale", str(args.head_lr_scale),
        "--backbone-lr-scale", str(args.backbone_lr_scale),
        "--cascade-lr-scale", str(args.cascade_lr_scale),
        "--l2sp-weight", str(0.0 if args.freeze_head1 else args.l2sp_weight),
        "--bilat-gen-weight", str(0.0 if args.freeze_head1 else args.bilat_gen_weight),
        "--s3-perm-weight", str(args.perm_weight),
        "--fwd-perm-weight", str(0.0 if args.freeze_head1 else args.fwd_perm_weight),
        "--shuf-batch-var-weight", str(args.shuf_batch_var_weight),
        "--aux-rcross-weight", str(args.aux_rcross_weight),
        "--aux-duel-weight", str(args.aux_duel_weight),
        "--perm-ramp-start", str(args.perm_ramp_start),
        "--perm-ramp-steps", str(args.perm_ramp_steps),
        "--total-steps", str(total_steps),
        "--stop-step", str(stop_step),
        "--wall-budget-s", str(wall_budget_s),
        "--warmup-steps", str(warmup_steps),
        "--prefetch-workers", str(args.prefetch_workers),
        "--compile" if args.compile else "--no-compile",
        "--seed", str(args.seed),
    ]
    if args.new_only_prefixes:
        cli.extend(["--new-only-prefixes", str(args.new_only_prefixes)])
    if args.init_ckpt is not None:
        cli.extend(["--init-ckpt", str(args.init_ckpt)])
    return cli


def run_v35_bench(args: argparse.Namespace, receipt: dict) -> dict:
    """Run a 64-step micro-benchmark verifying >=450W power, VRAM, grad flow, and 0.0 ULP invariance."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inv_rep = _verify_v35_invariants(device)
    print("[v35 INVARIANTS]", json.dumps(inv_rep, indent=2), flush=True)
    if not inv_rep["perm_zero_ulp_pass"] or not inv_rep["fp16_k128_finite"]:
        raise RuntimeError(f"v35 invariant check failed: {inv_rep}")

    bench_dir = args.out_work / f"bench_{args.bench_steps}steps_b{args.batch_bags}_gck{int(args.grad_checkpoint_layers)}"
    bench_dir.mkdir(parents=True, exist_ok=True)
    sampler = _GpuPowerSampler(interval_s=0.25)
    t0 = time.monotonic()
    sampler.start()
    try:
        cli = _build_train_cli(
            args,
            bench_dir,
            total_steps=max(args.bench_steps, 100),
            stop_step=args.bench_steps,
            warmup_steps=min(16, args.bench_steps),
            wall_budget_s=0.0,
        )
        cli.append("--fresh")
        train_main(cli)
    finally:
        sampler.stop()
    wall_s = time.monotonic() - t0
    gpu_sum = sampler.summary(skip_first_s=wall_s * 0.65)
    move_rep = _check_weight_movement(
        args.init_ckpt, bench_dir / "ckpt_last.pt", freeze_bottom_gnn=int(args.freeze_bottom_gnn)
    )
    rep = {
        "bench_steps": int(args.bench_steps),
        "batch_bags": int(args.batch_bags),
        "lo2_batch_bags": int(args.lo2_batch_bags),
        "grad_checkpoint_layers": bool(args.grad_checkpoint_layers),
        "checkpoint_energies": bool(args.checkpoint_energies),
        "p_max": int(args.p_max),
        "wall_s": round(wall_s, 2),
        "steps_per_s_incl_compile": round(args.bench_steps / max(wall_s, 1e-6), 3),
        "gpu_warm_tail": gpu_sum,
        "power_target_450w_pass": bool(gpu_sum.get("mean_power_w", 0.0) >= 450.0 or gpu_sum.get("p90_power_w", 0.0) >= 470.0),
        "invariants": inv_rep,
        "weight_movement": move_rep,
        "epoch_v2_owners": receipt["epoch_v2_owners"],
    }
    (bench_dir / "bench_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("[v35 BENCH REPORT]", json.dumps(rep, indent=2), flush=True)
    return rep


def run_v35_gate(
    ckpt_path: Path,
    out_dir: Path,
    device: torch.device,
    *,
    tag: str = "v35_s2a_cap120k",
    chunk_k: int = 24,
    max_frags_per_unit: int = 120_000,
    input_receipt: dict | None = None,
    init_ckpt: Path | None = V34_CLEAN_EMA_PATH,
    freeze_bottom_gnn: int = 3,
) -> dict:
    """Decisive standalone Gate evaluation vs SpecUni v34-ZeroCE-PeakDiff."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    _enable_cuda_fast_math(device)

    ckpt_sha = _sha256_file(ckpt_path)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    dmode = str(getattr(cfg, "denoise_mode", "ABC"))
    move_rep = (
        _check_weight_movement(init_ckpt, ckpt_path, freeze_bottom_gnn=freeze_bottom_gnn)
        if init_ckpt is not None and init_ckpt.is_file()
        else None
    )

    # 1. SwapGuard k64 (registered + closed-Kuhn)
    sg_reg = _eval_swapguard(model, out_dir, device, batch_queries=1, chunk_k=chunk_k, use_tta=False, denoise_mode=dmode)
    z_reg = _compute_z_perm_true(sg_reg["perm_df"], "specuni_score", "qid")
    sg_reg_rep = {
        "right": round(float(sg_reg["right"]), 5),
        "perm": round(float(sg_reg["perm"]), 5),
        "median_rho": round(float(sg_reg["median_rho"]), 5),
        "z_perm_true": round(z_reg, 5),
        "head1_fwd_right": round(float(sg_reg["head1_fwd_right"]), 5),
        "head1_fwd_perm": round(float(sg_reg["head1_fwd_perm"]), 5),
        "n_non_finite": _count_non_finite(sg_reg["right_df"], "specuni_score")
        + _count_non_finite(sg_reg["perm_df"], "specuni_score"),
    }
    sg_reg["right_df"].write_parquet(out_dir / f"{tag}_sg_right.parquet")
    sg_reg["perm_df"].write_parquet(out_dir / f"{tag}_sg_perm.parquet")

    sg_k64 = _eval_k64_closed_kuhn_swapguard(
        model, sg_reg["right_df"], device, dmode=dmode, chunk_k=chunk_k, max_frags_per_unit=max_frags_per_unit
    )
    print(f"[v35 {tag} SG k64 closed-Kuhn] {json.dumps(sg_k64)}", flush=True)

    res: dict = {
        "tag": tag,
        "ckpt": str(ckpt_path),
        "ckpt_sha256": ckpt_sha,
        "beta_fwd": round(float(model.beta_fwd.item()), 5),
        "beta_duel": round(float(model.beta_duel.item()), 5),
        "beta_ion": round(float(model.beta_ion.item()), 5),
        "input_receipt": input_receipt,
        "weight_movement": move_rep,
        "chunk_k": chunk_k,
        "max_frags_per_unit": max_frags_per_unit,
        "swapguard_k64": sg_k64,
        "swapguard_k64_registered_table_perm": sg_reg_rep,
        "panels": {},
        "t4_vram_gib": {},
    }
    scored: dict[str, pl.DataFrame] = {}

    # 2. H1-k128 & NP500-k128 (normal + Zero-CE + slices + T4 FP16 peak VRAM)
    for pname, p_in_rel, p_ev_rel in (
        ("h1", "wide-donors/h1-k128-input", "eval/h1-k128"),
        ("np500", "wide-donors/np500-k128-input", "eval/np500-k128"),
    ):
        p_in = DATA / "tmp/iso_rag_20261125" / p_in_rel
        p_ev = DATA / "tmp/iso_unified_20261124" / p_ev_rel
        lbl_b = pl.read_parquet(p_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        lbl_c = pl.read_parquet(p_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        p_ids = lbl_b["bag_id"].implode()
        qdf = pl.read_parquet(p_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
        cdf = (
            pl.read_parquet(p_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(p_ids))
            .join(lbl_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        ov: dict[str, int] = {}
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        t_p0 = time.monotonic()
        df_n = _score_panel_cap120k(
            model, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed", device,
            id_col="bag_id", batch_queries=1, chunk_k=chunk_k, dmode=dmode,
            max_frags_per_unit=max_frags_per_unit, overflow_stats=ov,
        )
        p_wall = time.monotonic() - t_p0
        peak_res = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        res["t4_vram_gib"][pname] = {
            "peak_alloc_gib": round(peak_alloc, 3),
            "peak_reserved_gib": round(peak_res, 3),
            "ms_per_q": round(1000.0 * p_wall / max(1, lbl_b.height), 1),
        }
        df_n.write_parquet(out_dir / f"{tag}_{pname}.parquet")
        scored[pname] = df_n

        df_z = _score_panel_cap120k(
            model, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed", device,
            id_col="bag_id", batch_queries=1, chunk_k=chunk_k, dmode=dmode,
            max_frags_per_unit=max_frags_per_unit, mask_zero_ce=True,
        )
        df_z.write_parquet(out_dir / f"{tag}_{pname}_zeroce.parquet")

        n_q = lbl_b.height
        m_norag = mrr25_denom(df_n, "bag_id", "is_true", "specuni_score", n_q)
        m_zeroce = mrr25_denom(df_z, "bag_id", "is_true", "specuni_score", n_q)
        res["panels"][pname] = {
            "norag": round(m_norag, 5),
            "zeroce_norag": round(m_zeroce, 5),
            "zeroce_drop": round(m_zeroce - m_norag, 5),
            "ll_fwd": round(mrr25_denom(df_n, "bag_id", "is_true", "specuni_ll_fwd", n_q), 5),
            "r_cross": round(mrr25_denom(df_n, "bag_id", "is_true", "specuni_r_cross", n_q), 5),
            "s_duel": round(mrr25_denom(df_n, "bag_id", "is_true", "specuni_s_duel", n_q), 5),
            "slices": _compute_panel_slices(qdf, p_in / "read-table/spectra", df_n, sc_zeroce_df=df_z),
            "n_nan": _count_non_finite(df_n, "specuni_score") + _count_non_finite(df_z, "specuni_score"),
            "overflow_stats": ov,
        }
        print(f"[v35 {tag} {pname}] {json.dumps(res['panels'][pname])} vram={res['t4_vram_gib'][pname]}", flush=True)

    # 3. Closed-Kuhn k128 SwapGuard
    res["swapguard_k128"] = _eval_k128_swapguard(
        model, scored["np500"], device, dmode=dmode, chunk_k=chunk_k, max_frags_per_unit=max_frags_per_unit
    )
    print(f"[v35 {tag} SG k128] {json.dumps(res['swapguard_k128'])}", flush=True)

    # 4. W1 Strict (2,736 queries) normal + 0%-CE masked + slices
    w1_in = DATA / "tmp/iso_rag_20261125/wide-donors/w1-input"
    w1_pk = DATA / "tmp/iso_unified_20261124/w1-packed"
    w1_b = pl.read_parquet(w1_in / "bags.parquet")
    w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
    ov_w1: dict[str, int] = {}
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    t_w0 = time.monotonic()
    w1_sc = _score_panel_cap120k(
        model, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed", device,
        id_col="bag_id", batch_queries=1, chunk_k=chunk_k, dmode=dmode,
        max_frags_per_unit=max_frags_per_unit, overflow_stats=ov_w1,
    )
    w1_wall = time.monotonic() - t_w0
    res["t4_vram_gib"]["w1"] = {
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0,
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / (1024**3), 3) if device.type == "cuda" else 0.0,
        "ms_per_q": round(1000.0 * w1_wall / max(1, w1_b.height), 1),
    }
    w1_sc.write_parquet(out_dir / f"{tag}_w1.parquet")

    w1_sc_z = _score_panel_cap120k(
        model, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed", device,
        id_col="bag_id", batch_queries=1, chunk_k=chunk_k, dmode=dmode,
        max_frags_per_unit=max_frags_per_unit, mask_zero_ce=True,
    )
    w1_sc_z.write_parquet(out_dir / f"{tag}_w1_zeroce.parquet")

    w1_sl, w1_per_q = _score_w1_slices(w1_sc, "specuni_score")
    w1_fwd_sl, _ = _score_w1_slices(w1_sc, "specuni_ll_fwd")
    w1_rc_sl, _ = _score_w1_slices(w1_sc, "specuni_r_cross")
    w1_duel_sl, _ = _score_w1_slices(w1_sc, "specuni_s_duel")
    w1_z_sl, _ = _score_w1_slices(w1_sc_z, "specuni_score")
    w1_acq_slices = _compute_panel_slices(w1_b, w1_pk / "spectra", w1_sc, w1_per_q_df=w1_per_q)
    res["panels"]["w1"] = {
        "norag": w1_sl,
        "zeroce_masked": w1_z_sl,
        "ll_fwd": w1_fwd_sl,
        "r_cross": w1_rc_sl,
        "s_duel": w1_duel_sl,
        "acq_slices": w1_acq_slices,
        "n_nan": _count_non_finite(w1_sc, "specuni_score") + _count_non_finite(w1_sc_z, "specuni_score"),
        "overflow_stats": ov_w1,
    }
    print(f"[v35 {tag} w1] norag={json.dumps(w1_sl)} zeroce={json.dumps(w1_z_sl)} acq={json.dumps(w1_acq_slices)}", flush=True)

    # 5. Paired family bootstrap directly vs SpecUni v34-ZeroCE-PeakDiff
    if (V34_GATE_DIR / "v34_s2a_6000_cap120k_h1.parquet").is_file():
        res["vs_v34_cap120k"] = {}
        for pn, ev_rel, v34_fn in (
            ("h1", "eval/h1-k128", "v34_s2a_6000_cap120k_h1.parquet"),
            ("np500", "eval/np500-k128", "v34_s2a_6000_cap120k_np500.parquet"),
        ):
            lbl_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124" / ev_rel / "bags.parquet").filter(
                pl.col("variant") == "primary"
            )
            qo = lbl_b.select("bag_id", pl.col("truth_key" if "truth_key" in lbl_b.columns else "bag_id").alias("_fam"))
            fams = qo["_fam"].to_numpy()
            da = scored[pn]
            db = pl.read_parquet(V34_GATE_DIR / v34_fn)
            ma = qo.join(mrr25_per_query(da, "bag_id", "is_true", "specuni_score"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
            mb = qo.join(mrr25_per_query(db, "bag_id", "is_true", "specuni_score"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
            res["vs_v34_cap120k"][pn] = {
                "v35": round(float(ma.mean()), 5),
                "v34": round(float(mb.mean()), 5),
                "boot": paired_family_bootstrap(ma, mb, fams),
            }
        v34_w1_p = V34_GATE_DIR / "v34_s2a_6000_cap120k_w1.parquet"
        if v34_w1_p.is_file():
            _, v34_w1_pq = _score_w1_slices(pl.read_parquet(v34_w1_p), "specuni_score")
            joined = w1_per_q.select("bag_id", "family", pl.col("_sc").alias("v35")).join(
                v34_w1_pq.select("bag_id", pl.col("_sc").alias("v34")), on="bag_id", how="inner"
            )
            res["vs_v34_cap120k"]["w1"] = {
                "v35": round(float(joined["v35"].mean()), 5),
                "v34": round(float(joined["v34"].mean()), 5),
                "boot": paired_family_bootstrap(
                    joined["v35"].to_numpy(), joined["v34"].to_numpy(), joined["family"].to_numpy()
                ),
            }

    # 6. Pre-registered Gate Summary
    all_n_nan = sum(int(res["panels"][p]["n_nan"]) for p in ("h1", "np500", "w1"))
    all_ov_rem = sum(_overflow_remaining_total(res["panels"][p].get("overflow_stats")) for p in ("h1", "np500", "w1"))
    max_vram = max(float(res["t4_vram_gib"][p]["peak_alloc_gib"]) for p in ("h1", "np500", "w1"))
    res["max_fp16_alloc_gib"] = round(max_vram, 3)

    k128_perm = float(res["swapguard_k128"]["perm"])
    k128_rho = abs(float(res["swapguard_k128"]["median_rho"]))
    res["t4_vram_pass"] = bool(max_vram <= 8.0 and all_n_nan == 0 and all_ov_rem == 0)
    res["sg_k128_strict_pass"] = bool(res["swapguard_k128"]["gate_pass"] and k128_perm <= 0.095 and k128_rho <= 0.05)
    res["pred_targets_pass"] = bool(
        res["panels"]["w1"]["norag"]["strict_2736"] >= 0.442
        and res["panels"]["h1"]["norag"] >= 0.323
        and res["panels"]["np500"]["norag"] >= 0.650
        and res["sg_k128_strict_pass"]
        and res["t4_vram_pass"]
    )
    res["elapsed_s"] = round(time.monotonic() - t0, 1)
    (out_dir / f"{tag}_gate_report.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[v35 {tag} GATE REPORT]", json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="SpecUni v35-Unfrozen-PeakXAttn driver")
    ap.add_argument("--stages", type=str, required=True, help="Comma-separated stages: verify,bench,stage2a,gate")
    ap.add_argument("--v5-run-dir", type=Path, default=V6B_CLEAN_RUN_DIR)
    ap.add_argument("--v5-ckpt-name", type=str, default="ema_best.pt")
    ap.add_argument("--expected-v5-sha256", type=str, default=V6B_CLEAN_EMA_SHA256)
    ap.add_argument("--init-ckpt", type=Path, default=V34_CLEAN_EMA_PATH)
    ap.add_argument("--expected-init-sha256", type=str, default=V34_CLEAN_EMA_SHA256)
    ap.add_argument("--epoch-v2-dir", type=Path, default=EPOCH_V2_DIR)
    ap.add_argument("--tanimoto-hard-dir", type=Path, default=TANIMOTO_EP2_DIR)
    ap.add_argument("--tanimoto-hard-frac", type=float, default=0.80)
    ap.add_argument("--cross-formula-prob", type=float, default=0.10)
    ap.add_argument("--p-max", type=int, default=160)
    ap.add_argument("--out-work", type=Path, default=DATA / "tmp/specuni_v35_unfrozen_xattn_20261207")
    ap.add_argument("--s2a-dir", type=Path, default=RUNS / "specuni/v35_unfrozen_xattn_s2a")
    ap.add_argument("--gate-ckpt", type=Path, default=None)
    ap.add_argument("--gate-tag", type=str, default="v35_s2a_cap120k")
    ap.add_argument("--cross-layers", type=int, default=6)
    ap.add_argument("--duel-axial-layers", type=int, default=4)
    ap.add_argument("--peak-atom-xattn-layers", type=int, default=2)
    ap.add_argument("--peak-atom-xattn-dim", type=int, default=128)
    ap.add_argument("--peak-atom-xattn-heads", type=int, default=4)
    ap.add_argument("--peak-atom-xattn-topk", type=int, default=48)
    ap.add_argument("--peak-atom-xattn-gate-init", type=float, default=0.05)
    ap.add_argument("--freeze-head1", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--use-regime-score-scales", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--freeze-bottom-gnn", type=int, default=3)
    ap.add_argument("--new-only-prefixes", type=str, default="")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=-1.0)
    ap.add_argument("--head-lr-scale", type=float, default=0.25)
    ap.add_argument("--backbone-lr-scale", type=float, default=0.10)
    ap.add_argument("--cascade-lr-scale", type=float, default=0.05)
    ap.add_argument("--l2sp-weight", type=float, default=1500.0)
    ap.add_argument("--bilat-gen-weight", type=float, default=0.25)
    ap.add_argument("--shuf-batch-var-weight", type=float, default=0.35)
    ap.add_argument("--fwd-perm-weight", type=float, default=0.15)
    ap.add_argument("--total-steps", type=int, default=1200)
    ap.add_argument("--stop-step", type=int, default=0)
    ap.add_argument("--wall-budget-s", type=float, default=540.0)
    ap.add_argument("--bench-steps", type=int, default=64)
    ap.add_argument("--warmup-steps", type=int, default=120)
    ap.add_argument("--batch-bags", type=int, default=16)
    ap.add_argument("--lo2-batch-bags", type=int, default=16)
    ap.add_argument("--cands", type=int, default=20)
    ap.add_argument("--train-s-max", type=int, default=4)
    ap.add_argument("--lo2-frac", type=float, default=0.65)
    ap.add_argument("--domain-weights", type=str, default=DEFAULT_DOMAIN_WEIGHTS)
    ap.add_argument("--ce-drop-prob", type=float, default=0.15)
    ap.add_argument("--bag-ce-drop-prob", type=float, default=0.35)
    ap.add_argument("--single-scan-drop-prob", type=float, default=0.40)
    ap.add_argument("--intensity-warp-prob", type=float, default=0.70)
    ap.add_argument("--intensity-warp-gamma-lo", type=float, default=0.6)
    ap.add_argument("--intensity-warp-gamma-hi", type=float, default=1.6)
    ap.add_argument("--recip-pair-frac", type=float, default=0.75)
    ap.add_argument("--recip-weight", type=float, default=0.35)
    ap.add_argument("--perm-weight", type=float, default=0.45)
    ap.add_argument("--aux-rcross-weight", type=float, default=0.35)
    ap.add_argument("--aux-duel-weight", type=float, default=0.30)
    ap.add_argument("--perm-ramp-start", type=int, default=0)
    ap.add_argument("--perm-ramp-steps", type=int, default=1)
    ap.add_argument("--eval-chunk-k", type=int, default=24)
    ap.add_argument("--max-frags-per-unit", type=int, default=120000)
    ap.add_argument("--prefetch-workers", type=int, default=min(6, max(2, grant())))
    ap.add_argument("--grad-checkpoint-layers", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--checkpoint-energies", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()

    receipt = verify_v34_alias_clean_inputs(
        args.v5_run_dir,
        args.v5_ckpt_name,
        args.epoch_v2_dir,
        args.tanimoto_hard_dir,
        args.init_ckpt,
        expected_v5_sha256=(args.expected_v5_sha256 or None),
        expected_init_sha256=(args.expected_init_sha256 or None),
        expected_h2_mask_sha256=PINNED_H2_MASK_SHA256,
    )
    print("[v35 ALIAS-CLEAN INPUT RECEIPT]", json.dumps(receipt, indent=2), flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for st in stages:
        if st == "verify":
            inv = _verify_v35_invariants(device)
            print("[v35 INVARIANTS]", json.dumps(inv, indent=2), flush=True)
        elif st == "bench":
            run_v35_bench(args, receipt)
        elif st == "stage2a":
            args.s2a_dir.mkdir(parents=True, exist_ok=True)
            (args.s2a_dir / "v35_provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
            cli = _build_train_cli(
                args,
                args.s2a_dir,
                total_steps=int(args.total_steps),
                stop_step=int(args.stop_step),
                warmup_steps=int(args.warmup_steps),
                wall_budget_s=float(args.wall_budget_s),
            )
            if args.fresh:
                cli.append("--fresh")
            sampler = _GpuPowerSampler(interval_s=0.5)
            sampler.start()
            t_s2a = time.monotonic()
            try:
                train_main(cli)
            finally:
                sampler.stop()
            s2a_wall = time.monotonic() - t_s2a
            gpu_sum = sampler.summary(skip_first_s=min(90.0, s2a_wall * 0.25))
            ema_p = args.s2a_dir / "ema_stage2a.pt"
            ckpt_last_p = args.s2a_dir / "ckpt_last.pt"
            if ckpt_last_p.is_file():
                # Always sync ema_stage2a.pt to latest ckpt_last.pt EMA if stopped early by wall budget
                ck_last = torch.load(ckpt_last_p, map_location="cpu", weights_only=False)
                if (not ema_p.is_file()) or (
                    int(torch.load(ema_p, map_location="cpu", weights_only=False).get("step", -1)) < int(ck_last["step"])
                ):
                    torch.save({"config": ck_last["config"], "step": ck_last["step"], "model": ck_last["ema"]}, ema_p)
            if ema_p.is_file():
                move_rep = _check_weight_movement(args.init_ckpt, ema_p, freeze_bottom_gnn=int(args.freeze_bottom_gnn))
                prov_out = {
                    **receipt,
                    "ema_ckpt_sha256": _sha256_file(ema_p),
                    "weight_movement": move_rep,
                    "s2a_wall_s": round(s2a_wall, 1),
                    "gpu_warm_summary": gpu_sum,
                }
                (args.s2a_dir / "v35_provenance.json").write_text(json.dumps(prov_out, indent=2) + "\n")
                print("[v35 WEIGHT MOVEMENT]", json.dumps(move_rep, indent=2), flush=True)
                print("[v35 S2A GPU SUMMARY]", json.dumps(gpu_sum, indent=2), flush=True)
        elif st == "gate":
            ckpt = args.gate_ckpt or (args.s2a_dir / "ema_stage2a.pt")
            run_v35_gate(
                ckpt,
                args.out_work / f"gate_{args.gate_tag}",
                device,
                tag=args.gate_tag,
                chunk_k=int(args.eval_chunk_k),
                max_frags_per_unit=int(args.max_frags_per_unit),
                input_receipt=receipt,
                init_ckpt=args.init_ckpt,
                freeze_bottom_gnn=int(args.freeze_bottom_gnn),
            )
        else:
            raise ValueError(f"Unknown stage: {st}")


if __name__ == "__main__":
    main()
