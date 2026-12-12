"""Training & profiling entrypoint for Stage1-Unified v1.

Subcommands:
  prepare : Build V4-clean 10-ppm hard-DB plan + compact CountFP & GraphStore (CPU via cpujob).
  train   : Profile (`--profile-steps 30`) or train Stage1-Unified v1 (GPU via mlq + gpuscope).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from casmi.optim import Muon
from casmi.stage1_unified.data import GpuFpStore, UnifiedScanDataset, build_corpus_negatives, prepare_bienc_plan
from casmi.stage1_unified.model import (
    Stage1UnifiedConfig,
    Stage1UnifiedModel,
    compute_stage1_unified_loss,
)
from casmi.training import EMA, device_lrs, set_lr_scale
from casmi.usage import Scope


def _build_optimizers(
    model: Stage1UnifiedModel,
    *,
    muon_lr: float,
    adam_lr: float,
    weight_decay: float,
) -> tuple[Muon, torch.optim.AdamW]:
    muon_params, adam_decay, adam_nodecay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_matrix = p.ndim == 2 and p.shape[0] >= 64 and p.shape[1] >= 64
        is_embed_or_out = (
            "emb" in name
            or "fp_weight" in name
            or "mol_pma" in name
            or "spec.out" in name
            or "slot_out" in name
            or "form_" in name
        )
        if is_matrix and not is_embed_or_out:
            muon_params.append(p)
        elif p.ndim >= 2 and "ln" not in name and "norm" not in name and "log_tau" not in name:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    opt_muon = Muon(muon_params, lr=muon_lr, weight_decay=weight_decay, normuon=True)
    opt_adam = torch.optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": weight_decay},
            {"params": adam_nodecay, "weight_decay": 0.0},
        ],
        lr=adam_lr,
        fused=torch.cuda.is_available(),
    )
    return opt_muon, opt_adam


def _lr_mult(step: int, warmup: int, total: int, min_frac: float = 0.05) -> float:
    if step < warmup:
        return float(step + 1) / float(max(warmup, 1))
    prog = float(step - warmup) / float(max(total - warmup, 1))
    prog = min(max(prog, 0.0), 1.0)
    return min_frac + 0.5 * (1.0 - min_frac) * (1.0 + math.cos(math.pi * prog))


def train_stage1_unified(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    plan_dir = Path(args.plan)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = Stage1UnifiedConfig(
        mol_hidden=args.mol_hidden,
        d_sub=args.d_sub,
        d_form=args.d_form,
        alpha_form=args.alpha_form,
        fp_bit_dropout=args.fp_bit_dropout,
        dropout=args.dropout,
        init_tau=args.init_tau,
        max_tau=args.max_tau,
    )
    model = Stage1UnifiedModel(cfg).to(device)

    if args.resume:
        st = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=True)
        print(f"[train] Resumed weights from {args.resume}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] Stage1UnifiedModel params={n_params:,}, device={device}, cfg={asdict(cfg)}", flush=True)

    use_gpu_fp = device.type == "cuda" and (plan_dir / "fp/idx.npy").is_file()
    gpu_fp_store = GpuFpStore(plan_dir / "fp", device) if use_gpu_fp else None
    if gpu_fp_store is not None:
        fp_gb = (gpu_fp_store.idx.nbytes + gpu_fp_store.val.nbytes + gpu_fp_store.off.nbytes) / (1024**3)
        print(f"[train] Loaded GpuFpStore into VRAM: {fp_gb:.2f} GiB", flush=True)

    ds = UnifiedScanDataset(
        plan_dir,
        batch_size=args.batch_size,
        k_neg=args.k_neg,
        n_corpus=args.n_corpus,
        n_mined=args.n_mined,
        n_foreign=args.n_foreign,
        n_hard=args.n_hard,
        p_max=cfg.p_max,
        mols_cap=args.mols_cap,
        graph_rows=args.graph_rows,
        ce_dropout=args.ce_dropout,
        peak_dropout=args.peak_dropout,
        mass_sort_prob=args.mass_sort_prob,
        minor_adduct_mult=args.minor_adduct_mult,
        gpu_fp=use_gpu_fp,
        seed=args.seed,
    )
    dl = DataLoader(
        ds,
        batch_size=None,
        num_workers=args.workers,
        prefetch_factor=4 if args.workers > 0 else None,
        persistent_workers=args.workers > 0,
        pin_memory=device.type == "cuda",
    )
    it = iter(dl)

    spec_fn = model.encode_spec_full
    graph_fn = model.encode_mol_graph
    if args.compile and device.type == "cuda":
        spec_fn = torch.compile(model.encode_spec_full, fullgraph=True)
        graph_fn = torch.compile(model.encode_mol_graph, fullgraph=True)

    opt_muon, opt_adam = _build_optimizers(
        model, muon_lr=args.muon_lr, adam_lr=args.adam_lr, weight_decay=args.weight_decay
    )
    opts = [opt_muon, opt_adam]
    device_lrs(opts)
    ema = EMA(list(model.parameters()), decay=args.ema_decay, fused=device.type == "cuda")

    total_steps = args.profile_steps if args.profile_steps > 0 else args.steps
    scope = Scope()
    t_start = time.monotonic()
    t_step_sum = 0.0
    t_load_sum = 0.0
    n_timed = 0
    metrics_path = out_dir / "metrics.jsonl"
    last_metrics: dict[str, float] = {}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    for step in range(total_steps):
        tl0 = time.monotonic()
        batch = next(it)
        tl1 = time.monotonic()

        mult = _lr_mult(step, args.warmup, args.steps, min_frac=0.05)
        set_lr_scale(opts, mult)

        mz = batch["mz"].to(device, non_blocking=True)
        w = batch["w"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        pmz = batch["pmz"].to(device, non_blocking=True)
        adduct = batch["adduct"].to(device, non_blocking=True)
        polarity = batch["polarity"].to(device, non_blocking=True)
        ce = batch["ce"].to(device, non_blocking=True)
        energy = batch["energy"].to(device, non_blocking=True)
        cand_slot = batch["cand_slot"].to(device, non_blocking=True)
        cand_valid = batch["cand_valid"].to(device, non_blocking=True)
        cand_hash = batch["cand_hash"].to(device, non_blocking=True)
        mol_hash = batch["mol_hash"].to(device, non_blocking=True)
        truth_hash = batch["truth_hash"].to(device, non_blocking=True)
        n_mols = int(batch["n_mols"])

        g_feat = batch["g_feat"].to(device, non_blocking=True)
        g_kind = batch["g_kind"].to(device, non_blocking=True)
        g_mol = batch["g_mol"].to(device, non_blocking=True)
        g_bond_pos = batch["g_bond_pos"].to(device, non_blocking=True)
        g_bond = batch["g_bond"].to(device, non_blocking=True)
        g_mol_tok = batch["g_mol_tok"].to(device, non_blocking=True)

        if gpu_fp_store is not None:
            mol_uids = batch["mol_uids"].to(device, non_blocking=True)
            fp_idx, fp_val, fp_row = gpu_fp_store.gather(mol_uids)
        else:
            fp_idx = batch["fp_idx"].to(device, non_blocking=True)
            fp_val = batch["fp_val"].to(device, non_blocking=True)
            fp_row = batch["fp_row"].to(device, non_blocking=True)

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)

        do_log = (step + 1) % args.log_every == 0 or step == 0 or (step + 1) == total_steps
        if args.aux_ramp > 0:
            aux_scale = min(max(float(step - args.aux_warmup) / float(args.aux_ramp), 0.0), 1.0)
        else:
            aux_scale = 1.0 if step >= args.aux_warmup else 0.0
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z_spec, z_spec_form, form_pred_raw = spec_fn(mz, w, valid, pmz, adduct, polarity, ce, energy)
            z_mol, z_mol_form, mol_form_cont, mol_form_bin, mol_has_graph = model.encode_mol(
                g_feat, g_kind, g_mol, g_bond_pos, g_bond, g_mol_tok,
                fp_idx, fp_val, fp_row, n_mols, graph_fn=graph_fn, return_formula=True,
            )
            loss, metrics = compute_stage1_unified_loss(
                z_spec, z_mol, cand_slot, cand_valid, cand_hash, mol_hash, truth_hash, polarity, model.tau(),
                z_spec_form=z_spec_form,
                z_mol_form=z_mol_form,
                form_pred_raw=form_pred_raw,
                mol_form_cont=mol_form_cont,
                mol_form_bin=mol_form_bin,
                mol_has_graph=mol_has_graph,
                alpha_form=cfg.alpha_form if cfg.d_form > 0 else 0.0,
                w_form_aux=args.w_form_aux if cfg.d_form > 0 else 0.0,
                w_form_ce=args.w_form_ce if cfg.d_form > 0 else 0.0,
                w_form_cond_hub=(args.w_form_cond_hub * aux_scale) if cfg.d_form > 0 else 0.0,
                w_local=args.w_local,
                w_global=args.w_global,
                csls_alpha=args.csls_alpha,
                w_swap_corr=args.w_swap_corr * aux_scale,
                w_swap_margin=args.w_swap_margin * aux_scale,
                w_swap_var=args.w_swap_var * aux_scale,
                w_hub_local=args.w_hub_local * aux_scale,
                w_hub_global=args.w_hub_global * aux_scale,
                w_cond_hub_var=args.w_cond_hub_var * aux_scale,
                w_cond_hub_corr=args.w_cond_hub_corr * aux_scale,
                cond_hub_k=args.cond_hub_k,
                w_spec_center=args.w_spec_center,
                w_mol_mean_corr=args.w_mol_mean_corr * aux_scale,
                w_slot_div=args.w_slot_div,
                return_metrics=do_log,
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt_muon.step()
        opt_adam.step()
        ema.update()

        if step >= 5:
            if device.type == "cuda" and (args.profile_steps > 0 or do_log):
                torch.cuda.synchronize()
            t_load_sum += tl1 - tl0
            t_step_sum += time.monotonic() - tl0
            n_timed += 1

        if do_log:
            ms_step = 1000.0 * t_step_sum / max(n_timed, 1)
            ld_pct = 100.0 * t_load_sum / max(t_step_sum, 1e-6)
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            last_metrics = dict(metrics)
            row = {
                "step": step + 1,
                "lr_mult": round(mult, 4),
                "ms_step": round(ms_step, 1),
                "ld_pct": round(ld_pct, 1),
                "vram_gb": round(vram_gb, 2),
                "n_mols": n_mols,
                **{k: round(v, 5) for k, v in metrics.items()},
            }
            with metrics_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(
                f"[step {step+1:5d}/{total_steps}] loss={metrics['loss']:.4f} loc={metrics['l_local']:.3f} "
                f"glob={metrics['l_global']:.3f} faux={metrics['l_form_aux']:.3f} fce={metrics['l_form_ce']:.3f} "
                f"fcos={metrics['pos_form_cos']:.3f} chub={metrics['cond_hub_std']:.4f} crho={metrics['cond_rho']:+.3f} "
                f"top1={metrics['top1_loc']:.3f}/{metrics['top1_glob']:.3f} "
                f"tau={metrics['tau']:.1f} pos={metrics['pos_cos']:.3f} "
                f"scos={metrics['spec_slot_cos']:.3f} mcos={metrics['mol_slot_cos']:.3f} "
                f"{ms_step:.1f}ms/st (ld {ld_pct:.1f}%) vram={vram_gb:.1f}G",
                flush=True,
            )
            if args.profile_steps == 0 and args.slot_check_step > 0 and (step + 1) == args.slot_check_step:
                sc = metrics["spec_slot_cos"]
                mc = metrics["mol_slot_cos"]
                if sc >= args.max_slot_cos or mc >= args.max_slot_cos:
                    raise RuntimeError(
                        f"SLOT COLLAPSE KILL GATE at step {step+1}: spec_slot_cos={sc:.4f}, mol_slot_cos={mc:.4f} "
                        f"(limit < {args.max_slot_cos:.2f})"
                    )
                print(
                    f"[gate step {step+1}] SLOT DIVERSITY PASS: spec_slot_cos={sc:.4f} < {args.max_slot_cos:.2f}, "
                    f"mol_slot_cos={mc:.4f} < {args.max_slot_cos:.2f}",
                    flush=True,
                )

        if args.profile_steps == 0 and args.save_every > 0 and (step + 1) % args.save_every == 0:
            with ema.applied():
                ema_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            ckpt = {
                "step": step + 1,
                "model_config": asdict(cfg),
                "model": ema_sd,
                "raw_model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "args": vars(args),
            }
            torch.save(ckpt, out_dir / f"ema_step{step+1}.pt")

    wall_s = time.monotonic() - t_start
    ms_step = 1000.0 * t_step_sum / max(n_timed, 1)
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    usage = scope.stop()

    if args.profile_steps == 0:
        with ema.applied():
            ema_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        ckpt = {
            "step": total_steps,
            "model_config": asdict(cfg),
            "model": ema_sd,
            "raw_model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "args": vars(args),
            "terminal_metrics": last_metrics,
        }
        torch.save(ckpt, out_dir / "ema_final.pt")

    summary = {
        "steps": total_steps,
        "profile_only": args.profile_steps > 0,
        "wall_s": round(wall_s, 2),
        "ms_step": round(ms_step, 2),
        "vram_peak_gb": round(vram_gb, 2),
        "usage": usage,
        "terminal_metrics": last_metrics,
    }
    (out_dir / ("profile.json" if args.profile_steps > 0 else "train_summary.json")).write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(f"[done] {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Build V4-clean 10-ppm hard-DB plan + compact CountFP & GraphStore")
    p_prep.add_argument("--out", type=Path, required=True)
    p_prep.add_argument("--e180-weight", type=float, default=0.35)
    p_prep.add_argument("--heavy-550-boost", type=float, default=2.0)
    p_prep.add_argument("--heavy-650-boost", type=float, default=2.5)
    p_prep.add_argument("--minor-owner-boost", type=float, default=1.5)
    p_prep.add_argument("--minor-adduct-scan-boost", type=float, default=2.5)

    p_tr = sub.add_parser("train", help="Profile or train Stage1-Unified")
    p_tr.add_argument("--plan", type=Path, required=True)
    p_tr.add_argument("--out", type=Path, required=True)
    p_tr.add_argument("--resume", type=Path, default=None)
    p_tr.add_argument("--steps", type=int, default=10000)
    p_tr.add_argument("--profile-steps", type=int, default=0)
    p_tr.add_argument("--warmup", type=int, default=500)
    p_tr.add_argument("--batch-size", type=int, default=256)
    p_tr.add_argument("--k-neg", type=int, default=16)
    p_tr.add_argument("--n-corpus", type=int, default=6)
    p_tr.add_argument("--n-mined", type=int, default=2)
    p_tr.add_argument("--n-foreign", type=int, default=6)
    p_tr.add_argument("--n-hard", type=int, default=2)
    p_tr.add_argument("--mols-cap", type=int, default=4096)
    p_tr.add_argument("--graph-rows", type=int, default=1024)
    p_tr.add_argument("--mol-hidden", type=int, default=2048)
    p_tr.add_argument("--d-sub", type=int, default=256)
    p_tr.add_argument("--d-form", type=int, default=32)
    p_tr.add_argument("--alpha-form", type=float, default=0.25)
    p_tr.add_argument("--w-form-aux", type=float, default=0.30)
    p_tr.add_argument("--w-form-ce", type=float, default=0.25)
    p_tr.add_argument("--w-form-cond-hub", type=float, default=10.0)
    p_tr.add_argument("--minor-adduct-mult", type=float, default=1.0)
    p_tr.add_argument("--fp-bit-dropout", type=float, default=0.20)
    p_tr.add_argument("--dropout", type=float, default=0.12)
    p_tr.add_argument("--init-tau", type=float, default=16.0)
    p_tr.add_argument("--max-tau", type=float, default=32.0)
    p_tr.add_argument("--ce-dropout", type=float, default=0.35)
    p_tr.add_argument("--peak-dropout", type=float, default=0.05)
    p_tr.add_argument("--mass-sort-prob", type=float, default=0.50)
    p_tr.add_argument("--muon-lr", type=float, default=4.0e-3)
    p_tr.add_argument("--adam-lr", type=float, default=4.0e-4)
    p_tr.add_argument("--weight-decay", type=float, default=0.06)
    p_tr.add_argument("--grad-clip", type=float, default=1.0)
    p_tr.add_argument("--ema-decay", type=float, default=0.997)
    p_tr.add_argument("--w-local", type=float, default=0.55)
    p_tr.add_argument("--w-global", type=float, default=0.45)
    p_tr.add_argument("--csls-alpha", type=float, default=0.0)
    p_tr.add_argument("--w-swap-corr", type=float, default=1.00)
    p_tr.add_argument("--w-swap-margin", type=float, default=0.15)
    p_tr.add_argument("--w-swap-var", type=float, default=0.0)
    p_tr.add_argument("--w-hub-local", type=float, default=30.0)
    p_tr.add_argument("--w-hub-global", type=float, default=20.0)
    p_tr.add_argument("--w-cond-hub-var", type=float, default=95.0)
    p_tr.add_argument("--w-cond-hub-corr", type=float, default=2.00)
    p_tr.add_argument("--cond-hub-k", type=int, default=16)
    p_tr.add_argument("--aux-warmup", type=int, default=1000)
    p_tr.add_argument("--aux-ramp", type=int, default=1500)
    p_tr.add_argument("--w-spec-center", type=float, default=1.50)
    p_tr.add_argument("--w-mol-mean-corr", type=float, default=0.25)
    p_tr.add_argument("--w-slot-div", type=float, default=0.10)
    p_tr.add_argument("--slot-check-step", type=int, default=500)
    p_tr.add_argument("--max-slot-cos", type=float, default=0.35)
    p_tr.add_argument("--workers", type=int, default=2)
    p_tr.add_argument("--log-every", type=int, default=50)
    p_tr.add_argument("--save-every", type=int, default=2000)
    p_tr.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p_tr.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "prepare":
        import os
        import casmi.treecross.bienc as _bienc

        tree_root = Path(__file__).resolve().parents[4]
        repo_root = tree_root
        if not (repo_root / "data/corpus").is_dir() and (repo_root.parents[1] / "data/corpus").is_dir():
            repo_root = repo_root.parents[1]
        # Ensure all V4 exclusion paths & cache roots resolve to the main repo's data/ even from a git worktree
        os.environ.setdefault("CASMI_CACHE_ROOT", str(repo_root / "data/cache"))
        _bienc.ROOT = repo_root
        _bienc.DEFAULT_V4_BLOCKED_KEYS = repo_root / "data/tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"
        _bienc.DEFAULT_V4_BLOCKED_OWNERS = repo_root / "data/tmp/omni_np_v4_20261125/corpus/blocked-owners.npy"
        _bienc.DEFAULT_V4_COPY_SCANS = repo_root / "data/tmp/omni_np_v4_20261125/corpus/blocked-copy-scans.npy"
        _bienc.DEFAULT_S1P_EXCL = repo_root / "data/tmp/inverse2_20261121/refit/s1-novel-z/inverse-prepared/excluded-owners.npy"
        sp_part_dir = repo_root / _bienc.DEFAULT_SPECTRA_PART.relative_to(tree_root)
        mols0_dir = repo_root / _bienc.DEFAULT_MOLS0.relative_to(tree_root)
        manifest = prepare_bienc_plan(
            args.out,
            root=repo_root,
            spectra_part_dir=sp_part_dir,
            mols0_dir=mols0_dir,
            e180_weight=args.e180_weight,
            heavy_550_boost=args.heavy_550_boost,
            heavy_650_boost=args.heavy_650_boost,
            minor_owner_boost=args.minor_owner_boost,
            minor_adduct_scan_boost=args.minor_adduct_scan_boost,
        )
        assert manifest["exclusion"]["total_blocked_keys"] >= 70_000, f"V4 closure incomplete: {manifest['exclusion']}"
        assert manifest["zero_overlap_verified"] is True
        cneg = build_corpus_negatives(args.out)
        manifest["corpus_negatives"] = cneg
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        train_stage1_unified(args)


if __name__ == "__main__":
    main()
