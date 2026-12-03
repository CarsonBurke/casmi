"""Fast frozen-backbone copy-closed RAG fine-tuning for TreeCross (`v6b` Flash & `v3` SpecEmbed-ANN v2 + C1PeakFormer v3).

Phase 1 (~2-3 min GPU, no_grad, optional disk cache): caches exact pre-RAG `h_base (N_rows, d_cross)`,
`tc_score` (`score_0`), `tc_expl` (`explained_bag`), and per-bag peak coordinates over all V4-embargoed
`s3_fit` (or legacy `fit-r25`) bags using the frozen `TreeCross` backbone.
Phase 2 (~60-90s GPU): trains ONLY `model.lib_readout` (and optional `model.regio_refiner`) with
full-bag `bag_ce + aux_weight * lib_aux_ce + c1_oos_weight * l_c1_oos + analog_zero_mean_weight * l_analog_zm`
and EMA `0.995`.

Because the entire `TreeCross` backbone (`spec`, `mol`, `layers`, `post_cand`, `yield_head`, `final_ln`,
`score_head`) stays 100% frozen, `NoRAG` (`library=None` or empty donors) and `SwapGuard (NoRAG)` are
mathematically guaranteed bit-exact identical to the base checkpoint!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.isoformer.c1_sidecar import C1CandidateStore, attach_c1_features
from casmi.isoformer.library_data import LibrarySidecar, move_library
from casmi.training import EMA
from casmi.treecross.data import ROOT
from casmi.treecross.eval import score_panel_with_cache
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer
from casmi.treecross.rag import (
    apply_rag_head,
    assemble_sidecar_for_treecross,
    compute_analog_zero_mean_loss,
    compute_rag_aux_loss,
    multi_truth_list_ce,
)
from casmi.usage import Scope

DEFAULT_FIT_SPEC = ROOT / "data/tmp/iso_rag_20261125/wide-donors/fit-input/input.json"
DEFAULT_FIT_SIDECAR = ROOT / "data/tmp/iso_rag_20261125/v4-flash-sidecars/fit-r25"
DEFAULT_V4_BLOCKED_FIT = ROOT / "data/tmp/iso_rag_20261125/v4-preflight/blocked-fit-bags.parquet"
DEFAULT_FIT_FP_SIDECAR = ROOT / "data/tmp/gemini_20261125/fp_sidecars/switch-pack"
DEFAULT_S3_STRICT_DIR = ROOT / "data/tmp/iso_unified_20261124/lists-s3-strict"
DEFAULT_KMINE2_PACKED = ROOT / "data/tmp/iso_unified_20261124/switch-pack/packed"
DEFAULT_KMINE2_SPECTRA = ROOT / "data/e2s/kmine2/spectra"


def _file_sha256_head(path: Path) -> str:
    h = hashlib.sha256()
    st = path.stat()
    h.update(f"{path.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def run_train_rag(
    base_ckpt: Path,
    run_dir: Path,
    *,
    fit_spec: Path = DEFAULT_FIT_SPEC,
    fit_sidecar: Path = DEFAULT_FIT_SIDECAR,
    s3_strict_dir: Path | None = None,
    blocked_fit_path: Path = DEFAULT_V4_BLOCKED_FIT,
    fp_sidecar_dir: Path = DEFAULT_FIT_FP_SIDECAR,
    cands: int = 0,
    cache_path: Path | None = None,
    cache_batch_queries: int = 16,
    epochs: int = 6,
    batch_bags: int = 16,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    rag_dropout: float = 0.50,
    rag_direct_gate_scale: float = 2.0,
    use_exact_flash_feat: bool = False,
    use_c1_readout: bool = False,
    c1_scores_path: Path | None = None,
    c1_min_prob: float = 0.70,
    c1_dropout: float = 0.45,
    c1_gate_scale: float = 8.0,
    c1_lr_scale: float = 1.5,
    c1_oos_weight: float = 1.0,
    use_regio_donor_refiner: bool = False,
    analog_zero_mean_weight: float = 0.0,
    aux_weight: float = 0.50,
    ema_decay: float = 0.995,
    eval_s_max: int = 8,
    eval_p_max: int = 128,
    sort_scans: bool = True,
    profile_steps: int = 0,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir.mkdir(parents=True, exist_ok=True)

    with Scope() as scope:
        t0 = time.monotonic()
        # 1. Load frozen base TreeCross checkpoint and attach zero-init RAG modules
        ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
        mc = dict(ck["model_config"])
        mc.setdefault("use_cleaved_bond", True)
        mc.setdefault("use_intensity_budget", True)
        mc.setdefault("use_yield_head", True)
        mc.setdefault("use_view_bridge", False)
        mc.setdefault("use_ssmax", False)
        mc.setdefault("use_p2a_hit_bias", False)
        mc.setdefault("frag_dropout", 0.0)
        mc.setdefault("grad_checkpoint_layers", False)
        mc["use_library_rag"] = True
        mc["rag_dropout"] = float(rag_dropout)
        mc["rag_direct_gate_scale"] = float(rag_direct_gate_scale)
        mc["rag_use_exact_flash_feat"] = bool(use_exact_flash_feat)
        mc["rag_use_c1_readout"] = bool(use_c1_readout)
        mc["rag_c1_dropout"] = float(c1_dropout)
        mc["rag_c1_gate_scale"] = float(c1_gate_scale)
        mc["use_regio_donor_refiner"] = bool(use_regio_donor_refiner)
        mcfg = TreeCrossConfig.from_checkpoint(mc)

        eff_s_max = max(mcfg.s_max, int(eval_s_max))
        eff_p_max = max(mcfg.p_max, int(eval_p_max))

        model = TreeCrossFormer(mcfg).to(device)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in base ckpt: {unexpected}")
        non_rag_missing = [k for k in missing if not k.startswith(("lib_readout.", "regio_refiner."))]
        if non_rag_missing:
            raise RuntimeError(f"Non-RAG missing keys: {non_rag_missing}")

        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(("lib_readout.", "regio_refiner."))

        c1_params, base_rag_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith(("lib_readout.c1_readout_net.", "lib_readout.exact_flash_proj.")):
                c1_params.append(p)
            else:
                base_rag_params.append(p)
        rag_params = base_rag_params + c1_params
        n_lib_p = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("lib_readout."))
        n_reg_p = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("regio_refiner."))
        print(
            f"TreeCross-RAG loaded base={base_ckpt} (step={ck.get('step')}) | "
            f"trainable={len(rag_params)} tensors ({n_lib_p:,} lib_readout + {n_reg_p:,} regio_refiner) | "
            f"S={eff_s_max}, P={eff_p_max}, c1={use_c1_readout}(g={c1_gate_scale},mp={c1_min_prob}), "
            f"regio={use_regio_donor_refiner}, zm={analog_zero_mean_weight} | device={device}",
            flush=True,
        )

        # Verify sidecar V4 leak check if manifest carries sev2_union receipt
        sc_manifest_p = fit_sidecar / "manifest.json"
        if sc_manifest_p.is_file():
            sc_man = json.loads(sc_manifest_p.read_text())
            sev2_info = sc_man.get("inputs", {}).get("sev2_union")
            if isinstance(sev2_info, dict) and int(sev2_info.get("v4_leak_check", -1)) != 0:
                raise RuntimeError(f"Sidecar {fit_sidecar} failed v4_leak_check: {sev2_info}")

        # 2. Resolve tables & stores (`s3_strict_dir` for SEv2-406k s3_fit, or legacy `fit_spec`)
        if s3_strict_dir is not None:
            bags_path = s3_strict_dir / "bags.parquet"
            lists_path = s3_strict_dir / "lists_s3.parquet"
            spectra_dir = DEFAULT_KMINE2_SPECTRA
            packed_dir = DEFAULT_KMINE2_PACKED
        else:
            roles = json.loads(fit_spec.read_text())
            spec_dir = fit_spec.parent

            def _res(p_str: str) -> Path:
                p = Path(p_str)
                return p if p.is_absolute() else (spec_dir / p).resolve()

            bags_path = _res(roles["tables"]["bags"]["path"])
            lists_path = _res(roles["tables"]["candidates"]["path"])
            spectra_dir = _res(roles["stores"]["packed"]["path"])
            packed_dir = _res(roles["stores"]["graph"]["path"])

        cache_sig = {
            "base_sig": _file_sha256_head(base_ckpt),
            "lists_sig": _file_sha256_head(lists_path),
            "blocked_sig": _file_sha256_head(blocked_fit_path),
            "cands": int(cands),
            "eval_s_max": eff_s_max,
            "eval_p_max": eff_p_max,
            "sort_scans": bool(sort_scans),
            "denoise_mode": str(mcfg.denoise_mode),
        }

        # 3. Phase 1: Extract (or load cached) exact frozen-backbone `h_base`, `tc_score`, `tc_expl` & `bag_peaks`
        if cache_path is not None and cache_path.is_file():
            t_ld = time.monotonic()
            blob = torch.load(cache_path, map_location="cpu", weights_only=False)
            if blob.get("cache_sig") != cache_sig:
                raise RuntimeError(
                    f"Phase-1 cache signature mismatch at {cache_path}: expected {cache_sig}, got {blob.get('cache_sig')}"
                )
            bid_s = blob["bid_s"]
            row_s = blob["row_s"]
            true_s = blob["true_s"]
            sc0_s = blob["sc0_s"]
            expl_s = blob["expl_s"]
            fid_s = blob["fid_s"]
            h_s = blob["h_s"]
            bag_peaks = blob["bag_peaks"]
            bag_slices = blob["bag_slices"]
            print(
                f"Phase 1 loaded cached h_base from {cache_path} in {time.monotonic() - t_ld:.2f}s | "
                f"bags={len(bag_slices):,}, h_s={h_s.shape} ({h_s.nbytes / 1e6:.1f} MB)",
                flush=True,
            )
            del blob
        else:
            blk_df = pl.read_parquet(blocked_fit_path, columns=["bag_id"])
            blk_ids = blk_df["bag_id"].implode()
            bags_df = pl.read_parquet(bags_path).filter(
                (pl.col("split") == "fit")
                & pl.col("bag_has_truth")
                & (pl.col("spectra").list.len() > 0)
                & (~pl.col("bag_id").is_in(blk_ids))
            )
            ok_bids = bags_df["bag_id"].implode()
            cols = ["bag_id", "row", "key", "formula", "is_true"]
            lists_schema = pl.read_parquet_schema(lists_path)
            if cands > 0 and "rank" in lists_schema:
                cols.append("rank")
            lists_df = pl.read_parquet(lists_path, columns=cols).filter(pl.col("bag_id").is_in(ok_bids))
            if cands > 0:
                sort_cols = ["bag_id", "is_true", "rank"] if "rank" in lists_df.columns else ["bag_id", "is_true"]
                sort_desc = [False, True, False] if "rank" in lists_df.columns else [False, True]
                lists_df = (
                    lists_df.sort(sort_cols, descending=sort_desc)
                    .with_columns(pl.cum_count("row").over("bag_id").alias("_pos"))
                    .filter(pl.col("_pos") <= int(cands))
                    .drop("_pos")
                )
            print(
                f"V4-embargoed fit: bags={bags_df.height:,} (excluded {blk_df.height}), "
                f"rows={lists_df.height:,} (cands_cap={cands})",
                flush=True,
            )

            t_p1 = time.monotonic()
            model.eval()
            scored_df, h_base_np, bag_peaks = score_panel_with_cache(
                model,
                bags_df,
                lists_df,
                spectra_dir,
                packed_dir,
                fp_sidecar_dir,
                device,
                id_col="bag_id",
                row_col="row",
                chunk_cands=64,
                batch_queries=int(cache_batch_queries),
                eval_s_max=eff_s_max,
                eval_p_max=eff_p_max,
                sort_scans=sort_scans,
                return_h_base=True,
            )
            assert h_base_np is not None
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                f"Phase 1 backbone cache complete in {time.monotonic() - t_p1:.1f}s | "
                f"h_base={h_base_np.shape} ({h_base_np.nbytes / 1e6:.1f} MB)",
                flush=True,
            )

            bid_arr = scored_df["bag_id"].to_numpy().astype(np.int64)
            row_arr = scored_df["row"].to_numpy().astype(np.int64)
            true_arr = scored_df["is_true"].to_numpy().astype(bool)
            sc0_arr = scored_df["tc_score"].to_numpy().astype(np.float32)
            expl_arr = (
                scored_df["tc_expl"].to_numpy().astype(np.float32)
                if "tc_expl" in scored_df.columns
                else np.zeros(scored_df.height, dtype=np.float32)
            )
            forms_list = scored_df["formula"].fill_null("").to_list()
            f_uniq: dict[str, int] = {}
            fid_arr = np.empty(len(forms_list), dtype=np.int64)
            for i, f in enumerate(forms_list):
                v = f_uniq.get(f)
                if v is None:
                    v = len(f_uniq)
                    f_uniq[f] = v
                fid_arr[i] = v

            ord_b = np.argsort(bid_arr, kind="mergesort")
            bid_s = bid_arr[ord_b]
            row_s = row_arr[ord_b]
            true_s = true_arr[ord_b]
            sc0_s = sc0_arr[ord_b]
            expl_s = expl_arr[ord_b]
            fid_s = fid_arr[ord_b]
            h_s = h_base_np[ord_b]  # (N_rows, d_cross) float16
            del h_base_np, scored_df

            st = np.flatnonzero(np.r_[True, np.diff(bid_s) != 0])
            en = np.r_[st[1:], len(bid_s)]
            bag_slices: list[tuple[int, int, int]] = []
            for s_i, e_i in zip(st.tolist(), en.tolist(), strict=True):
                bid = int(bid_s[s_i])
                if (e_i - s_i) >= 2 and true_s[s_i:e_i].any() and bid in bag_peaks:
                    bag_slices.append((bid, s_i, e_i))

            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_c = cache_path.with_suffix(".tmp")
                torch.save(
                    {
                        "cache_sig": cache_sig,
                        "bid_s": bid_s,
                        "row_s": row_s,
                        "true_s": true_s,
                        "sc0_s": sc0_s,
                        "expl_s": expl_s,
                        "fid_s": fid_s,
                        "h_s": h_s,
                        "bag_peaks": bag_peaks,
                        "bag_slices": bag_slices,
                    },
                    tmp_c,
                )
                tmp_c.replace(cache_path)
                print(f"Saved Phase-1 cache to {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)

        n_bags = len(bag_slices)
        print(f"Prepared {n_bags:,} valid full-bag training units for Phase 2 RAG readout", flush=True)

        # Open certified v3 sidecar + optional C1PeakFormer v3 store AFTER Phase 1 finishes!
        sidecar = LibrarySidecar.open(
            fit_sidecar, lists_path.parent, spectra_dir, packed_dir, donor_readout=True, flash_analog=True
        )
        c1_store: C1CandidateStore | None = None
        if use_c1_readout:
            if c1_scores_path is None or not c1_scores_path.is_file():
                raise ValueError("--use-c1-readout requires a valid --c1-scores-path parquet file")
            c1_store = C1CandidateStore.load(c1_scores_path, min_prob=float(c1_min_prob))
            n_act_c1 = int((c1_store.feats[:, 4] > 0.5).sum()) if len(c1_store.keys) else 0
            print(
                f"Loaded C1CandidateStore from {c1_scores_path}: {len(c1_store.keys):,} entries "
                f"(min_prob={c1_min_prob:.2f}, active={n_act_c1:,})",
                flush=True,
            )

        # 4. Phase 2: Train ONLY `model.lib_readout` (+ optional `model.regio_refiner`)
        param_groups = [{"params": base_rag_params, "lr": lr}]
        if c1_params:
            param_groups.append({"params": c1_params, "lr": lr * float(c1_lr_scale)})
        opt = torch.optim.AdamW(
            param_groups,
            lr=lr,
            weight_decay=weight_decay,
            fused=(device.type == "cuda"),
        )
        ema = EMA(rag_params, decay=ema_decay)
        steps_per_ep = max(1, (n_bags + batch_bags - 1) // batch_bags)
        total_steps = int(profile_steps) if profile_steps > 0 else epochs * steps_per_ep
        warmup = max(20, min(200, total_steps // 10))
        P_eval = eff_p_max
        rng = np.random.default_rng(seed)

        log_path = run_dir / "log.jsonl"
        step = 0
        acc = {
            "loss": 0.0,
            "ce_rag": 0.0,
            "ce_base": 0.0,
            "aux": 0.0,
            "c1_oos": 0.0,
            "zm": 0.0,
            "t1_base": 0.0,
            "t1_rag": 0.0,
            "r_ana_abs_mean": 0.0,
        }
        acc_n = 0
        prof_times: list[float] = []
        nan_count = 0

        model.eval()
        assert model.lib_readout is not None
        model.lib_readout.train()
        if model.regio_refiner is not None:
            model.regio_refiner.train()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_p2 = time.monotonic()

        n_ep_loop = max(1, (total_steps + steps_per_ep - 1) // steps_per_ep) if profile_steps > 0 else epochs
        for ep in range(n_ep_loop):
            perm = rng.permutation(n_bags)
            for b0 in range(0, n_bags, batch_bags):
                if profile_steps > 0 and step >= profile_steps:
                    break
                idx_b = perm[b0 : b0 + batch_bags]
                B = len(idx_b)
                if B == 0:
                    continue
                t_s0 = time.perf_counter()
                step += 1
                if step <= warmup:
                    lr_s = float(step) / float(warmup)
                else:
                    prog = min(max((step - warmup) / float(max(1, total_steps - warmup)), 0.0), 1.0)
                    lr_s = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt.param_groups[0]["lr"] = lr * lr_s
                if len(opt.param_groups) > 1:
                    opt.param_groups[1]["lr"] = lr * float(c1_lr_scale) * lr_s

                C_b = max(bag_slices[i][2] - bag_slices[i][1] for i in idx_b.tolist())
                bag_ids_np = np.full((B,), -1, dtype=np.int64)
                cand_rows_np = np.full((B, C_b), -1, dtype=np.int64)
                cand_valid_np = np.zeros((B, C_b), dtype=bool)
                is_true_np = np.zeros((B, C_b), dtype=bool)
                fid_np = np.full((B, C_b), -1, dtype=np.int64)
                h_np = np.zeros((B, C_b, h_s.shape[1]), dtype=np.float16)
                sc0_np = np.full((B, C_b), -1e9, dtype=np.float32)
                expl_np = np.zeros((B, C_b), dtype=np.float32)

                p_sid_np = np.full((B, P_eval), -1, dtype=np.int64)
                p_lpos_np = np.full((B, P_eval), -1, dtype=np.int64)
                p_w_np = np.zeros((B, P_eval), dtype=np.float32)
                p_val_np = np.zeros((B, P_eval), dtype=bool)

                for j, bi in enumerate(idx_b.tolist()):
                    bid, s_i, e_i = bag_slices[bi]
                    nc = e_i - s_i
                    bag_ids_np[j] = bid
                    cand_rows_np[j, :nc] = row_s[s_i:e_i]
                    cand_valid_np[j, :nc] = True
                    is_true_np[j, :nc] = true_s[s_i:e_i]
                    fid_np[j, :nc] = fid_s[s_i:e_i]
                    h_np[j, :nc] = h_s[s_i:e_i]
                    sc0_np[j, :nc] = sc0_s[s_i:e_i]
                    expl_np[j, :nc] = expl_s[s_i:e_i]
                    ps, plp, pw, pv = bag_peaks[bid]
                    p_sid_np[j, : len(ps)] = ps
                    p_lpos_np[j, : len(plp)] = plp
                    p_w_np[j, : len(pw)] = pw
                    p_val_np[j, : len(pv)] = pv

                ev_cpu = assemble_sidecar_for_treecross(
                    sidecar, bag_ids_np, cand_rows_np, p_sid_np, p_lpos_np, p_val_np
                )
                if c1_store is not None:
                    ev_cpu = attach_c1_features(ev_cpu, c1_store.assemble(bag_ids_np, cand_rows_np))
                ev = move_library(ev_cpu, device)
                h_t = torch.from_numpy(h_np).to(device)
                cv_t = torch.from_numpy(cand_valid_np).to(device)
                it_t = torch.from_numpy(is_true_np).to(device)
                fid_t = torch.from_numpy(fid_np).to(device)
                pv_t = torch.from_numpy(p_val_np).to(device)
                pw_t = torch.from_numpy(p_w_np).to(device)
                sc0_t = torch.from_numpy(sc0_np).to(device)
                expl_t = torch.from_numpy(expl_np).to(device)

                # Scale-adaptive simulated OOS score_0 for C1 calibration (prevents in-sample starvation!)
                cv_f = cv_t.float()
                sc0_clean = torch.where(cv_t, sc0_t, 0.0)
                s0_mean = sc0_clean.sum(dim=-1, keepdim=True) / cv_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                s0_var = ((sc0_clean - s0_mean).square() * cv_f).sum(dim=-1, keepdim=True) / cv_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                s0_sd = torch.sqrt(s0_var.clamp(min=0.0) + 1e-6).clamp(min=1.0)
                score0_oos = torch.where(
                    cv_t, 0.65 * (sc0_clean - s0_mean) + 0.90 * s0_sd * torch.randn_like(sc0_clean), 0.0
                )
                score0_for_c1 = score0_oos if (use_c1_readout and c1_oos_weight > 0.0) else sc0_clean

                opt.zero_grad(set_to_none=True)
                sc_rag, lib_out = apply_rag_head(
                    model,
                    h_t,
                    ev,
                    pv_t,
                    cv_t,
                    pw_t,
                    cand_formula_id=fid_t,
                    score_0=sc0_clean,
                    score_0_c1=score0_for_c1,
                    explained_bag=expl_t,
                )
                ce_rag = multi_truth_list_ce(sc_rag, it_t, cv_t)
                valid_q = it_t.any(dim=-1) & (cv_t.sum(dim=-1) >= 2)
                t_slot = it_t.float().argmax(dim=-1)
                aux_rag = compute_rag_aux_loss(lib_out, model.lib_readout, cv_t, t_slot, valid_q, is_true=it_t)

                l_c1_oos = sc_rag.new_zeros((), dtype=torch.float32)
                if (
                    c1_oos_weight > 0.0
                    and lib_out.r_lib_c1 is not None
                    and ev.c1_feat is not None
                ):
                    has_c1_bag = ((ev.c1_feat[..., 4] > 0.5) & cv_t).any(dim=-1) & valid_q
                    if has_c1_bag.any():
                        l_c1_oos = multi_truth_list_ce(
                            (score0_oos.detach() + lib_out.r_lib_c1.float())[has_c1_bag],
                            it_t[has_c1_bag],
                            cv_t[has_c1_bag],
                        )
                if (
                    c1_oos_weight > 0.0
                    and use_exact_flash_feat
                    and lib_out.r_lib_exact is not None
                    and lib_out.has_exact is not None
                ):
                    ok_e = lib_out.has_exact & valid_q
                    if ok_e.any():
                        l_c1_oos = l_c1_oos + 0.15 * multi_truth_list_ce(
                            (score0_oos.detach() + lib_out.r_lib_exact.float())[ok_e],
                            it_t[ok_e],
                            cv_t[ok_e],
                        )

                l_zm = (
                    compute_analog_zero_mean_loss(lib_out, cv_t)
                    if analog_zero_mean_weight > 0.0
                    else sc_rag.new_zeros((), dtype=torch.float32)
                )

                loss = (
                    ce_rag
                    + float(aux_weight) * aux_rag
                    + float(c1_oos_weight) * l_c1_oos
                    + float(analog_zero_mean_weight) * l_zm
                )
                if not torch.isfinite(loss) or not torch.isfinite(sc_rag).all():
                    nan_count += 1
                    print(f"[WARNING step {step}] non-finite loss/logits; skipping step", flush=True)
                    opt.zero_grad(set_to_none=True)
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(rag_params, 2.0)
                opt.step()
                ema.update()

                if profile_steps > 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt_ms = (time.perf_counter() - t_s0) * 1000.0
                    if step > 5:
                        prof_times.append(dt_ms)
                    if step in (1, 10, 25, profile_steps):
                        lib_g = float(
                            sum(
                                p.grad.detach().float().abs().sum().item()
                                for n, p in model.named_parameters()
                                if n.startswith("lib_readout.") and p.grad is not None
                            )
                        )
                        reg_g = float(
                            sum(
                                p.grad.detach().float().abs().sum().item()
                                for n, p in model.named_parameters()
                                if n.startswith("regio_refiner.") and p.grad is not None
                            )
                        )
                        vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                        print(
                            f"profile step {step}/{profile_steps}: {dt_ms:.2f}ms loss={loss.item():.4f} "
                            f"ce={ce_rag.item():.4f} aux={aux_rag.item():.4f} c1={l_c1_oos.item():.4f} "
                            f"zm={l_zm.item():.4f} lib_g={lib_g:.3f} reg_g={reg_g:.3f} vram={vram:.3f}GiB",
                            flush=True,
                        )
                    continue

                with torch.no_grad():
                    ce_b = multi_truth_list_ce(sc0_t, it_t, cv_t)
                    t1_b = it_t.gather(1, sc0_t.masked_fill(~cv_t, -1e9).argmax(dim=1, keepdim=True)).float().mean()
                    t1_r = it_t.gather(1, sc_rag.masked_fill(~cv_t, -1e9).argmax(dim=1, keepdim=True)).float().mean()
                    if lib_out.r_lib_analog is not None and lib_out.has_analog is not None and lib_out.has_analog.any():
                        ra = lib_out.r_lib_analog.float()
                        m_a = (ra * cv_f).sum(dim=-1) / cv_f.sum(dim=-1).clamp(min=1.0)
                        ra_abs_m = float(m_a[lib_out.has_analog].abs().mean().item())
                    else:
                        ra_abs_m = 0.0
                acc["loss"] += float(loss.item())
                acc["ce_rag"] += float(ce_rag.item())
                acc["ce_base"] += float(ce_b.item())
                acc["aux"] += float(aux_rag.item())
                acc["c1_oos"] += float(l_c1_oos.item())
                acc["zm"] += float(l_zm.item())
                acc["t1_base"] += float(t1_b.item())
                acc["t1_rag"] += float(t1_r.item())
                acc["r_ana_abs_mean"] += ra_abs_m
                acc_n += 1

                if step % 200 == 0 or step == total_steps:
                    rec = {
                        "step": step,
                        "epoch": ep + 1,
                        "lr": round(lr * lr_s, 6),
                        "elapsed_s": round(time.monotonic() - t0, 1),
                        **{k: round(v / max(1, acc_n), 4) for k, v in acc.items()},
                    }
                    print(f"rag step {step}/{total_steps}: {json.dumps(rec)}", flush=True)
                    with log_path.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    for k in acc:
                        acc[k] = 0.0
                    acc_n = 0

        if profile_steps > 0:
            vram_alloc = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            vram_res = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
            med_ms = float(np.median(prof_times)) if prof_times else 0.0
            prof_rep = {
                "profile_steps": profile_steps,
                "nan_count": nan_count,
                "median_step_ms": round(med_ms, 2),
                "mean_step_ms": round(float(np.mean(prof_times)) if prof_times else 0.0, 2),
                "est_6ep_s": round(med_ms * (epochs * steps_per_ep) / 1000.0, 1),
                "peak_vram_alloc_gib": round(vram_alloc, 3),
                "peak_vram_reserved_gib": round(vram_res, 3),
                "n_lib_params": n_lib_p,
                "n_regio_params": n_reg_p,
                "phase2_wall_s": round(time.monotonic() - t_p2, 2),
                "total_wall_s": round(time.monotonic() - t0, 2),
                "usage": scope.report(),
            }
            (run_dir / "profile.json").write_text(json.dumps(prof_rep, indent=2) + "\n")
            print("TREECROSS-RAG PROFILE SUMMARY:", json.dumps(prof_rep), flush=True)
            return prof_rep

        # 5. Save EMA checkpoint (100% compatible with `casmi.treecross.eval` AND live serving!)
        rag_receipt = {
            "base_ckpt": str(base_ckpt),
            "base_step": ck.get("step"),
            "fit_sidecar": str(fit_sidecar),
            "s3_strict_dir": str(s3_strict_dir) if s3_strict_dir is not None else None,
            "blocked_fit_path": str(blocked_fit_path),
            "blocked_fit_sha256": hashlib.sha256(blocked_fit_path.read_bytes()).hexdigest(),
            "c1_scores_path": str(c1_scores_path) if c1_scores_path is not None else None,
            "c1_min_prob": float(c1_min_prob) if use_c1_readout else None,
            "c1_gate_scale": float(c1_gate_scale) if use_c1_readout else None,
            "c1_dropout": float(c1_dropout) if use_c1_readout else None,
            "use_exact_flash_feat": bool(use_exact_flash_feat),
            "use_c1_readout": bool(use_c1_readout),
            "use_regio_donor_refiner": bool(use_regio_donor_refiner),
            "analog_zero_mean_weight": float(analog_zero_mean_weight),
            "n_fit_bags": n_bags,
            "cands_cap": int(cands),
            "epochs": epochs,
            "steps": step,
            "rag_dropout": rag_dropout,
            "rag_direct_gate_scale": rag_direct_gate_scale,
            "frozen_backbone": True,
            "nan_count": nan_count,
        }
        with ema.applied():
            payload = {
                "step": ck.get("step", 0),
                "rag_steps": step,
                "model_config": asdict(mcfg),
                "train_config": ck.get("train_config", {}),
                "fit_exclusion_receipt": ck.get("fit_exclusion_receipt", {}),
                "rag_receipt": rag_receipt,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            }
            tmp = run_dir / ".ema_fixed.tmp"
            torch.save(payload, tmp)
            tmp.replace(run_dir / "ema_fixed.pt")

        vram_alloc = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        res = {
            "ckpt": str(run_dir / "ema_fixed.pt"),
            "rag_receipt": rag_receipt,
            "peak_vram_alloc_gib": round(vram_alloc, 3),
            "phase2_wall_s": round(time.monotonic() - t_p2, 1),
            "elapsed_s": round(time.monotonic() - t0, 1),
            "usage": scope.report(),
        }
        (run_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n")
        print("TREECROSS-RAG DONE:", json.dumps(res), flush=True)
        return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train frozen-backbone copy-closed RAG readout for TreeCross")
    p.add_argument("--base-ckpt", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--fit-sidecar", type=Path, default=DEFAULT_FIT_SIDECAR)
    p.add_argument("--s3-strict-dir", type=Path, default=None)
    p.add_argument("--blocked-fit-path", type=Path, default=DEFAULT_V4_BLOCKED_FIT)
    p.add_argument("--fp-sidecar-dir", type=Path, default=DEFAULT_FIT_FP_SIDECAR)
    p.add_argument("--cands", type=int, default=0)
    p.add_argument("--cache-path", type=Path, default=None)
    p.add_argument("--cache-batch-queries", type=int, default=16)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-bags", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--rag-dropout", type=float, default=0.50)
    p.add_argument("--rag-direct-gate-scale", type=float, default=2.0)
    p.add_argument("--use-exact-flash-feat", action="store_true")
    p.add_argument("--use-c1-readout", action="store_true")
    p.add_argument("--c1-scores-path", type=Path, default=None)
    p.add_argument("--c1-min-prob", type=float, default=0.70)
    p.add_argument("--c1-dropout", type=float, default=0.45)
    p.add_argument("--c1-gate-scale", type=float, default=8.0)
    p.add_argument("--c1-lr-scale", type=float, default=1.5)
    p.add_argument("--c1-oos-weight", type=float, default=1.0)
    p.add_argument("--use-regio-donor-refiner", action="store_true")
    p.add_argument("--analog-zero-mean-weight", type=float, default=0.0)
    p.add_argument("--aux-weight", type=float, default=0.50)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--eval-s-max", type=int, default=8)
    p.add_argument("--eval-p-max", type=int, default=128)
    p.add_argument("--no-sort-scans", action="store_true")
    p.add_argument("--profile-steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    run_train_rag(
        args.base_ckpt,
        args.run_dir,
        fit_sidecar=args.fit_sidecar,
        s3_strict_dir=args.s3_strict_dir,
        blocked_fit_path=args.blocked_fit_path,
        fp_sidecar_dir=args.fp_sidecar_dir,
        cands=args.cands,
        cache_path=args.cache_path,
        cache_batch_queries=args.cache_batch_queries,
        epochs=args.epochs,
        batch_bags=args.batch_bags,
        lr=args.lr,
        weight_decay=args.weight_decay,
        rag_dropout=args.rag_dropout,
        rag_direct_gate_scale=args.rag_direct_gate_scale,
        use_exact_flash_feat=args.use_exact_flash_feat,
        use_c1_readout=args.use_c1_readout,
        c1_scores_path=args.c1_scores_path,
        c1_min_prob=args.c1_min_prob,
        c1_dropout=args.c1_dropout,
        c1_gate_scale=args.c1_gate_scale,
        c1_lr_scale=args.c1_lr_scale,
        c1_oos_weight=args.c1_oos_weight,
        use_regio_donor_refiner=args.use_regio_donor_refiner,
        analog_zero_mean_weight=args.analog_zero_mean_weight,
        aux_weight=args.aux_weight,
        ema_decay=args.ema_decay,
        eval_s_max=args.eval_s_max,
        eval_p_max=args.eval_p_max,
        sort_scans=not args.no_sort_scans,
        profile_steps=args.profile_steps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
