"""Fast frozen-backbone copy-closed Flash v3 RAG fine-tuning (`TreeCross-v6b`).

Phase 1 (~60-80s GPU, no_grad): caches exact pre-RAG `h_base (N_rows, d_cross)` and per-bag peak coordinates over all
14,440 V4-embargoed `fit-r25` bags using the frozen `TreeCross-v6.1` backbone.
Phase 2 (~30-60s GPU): trains ONLY `model.lib_readout` (`LibraryDonorReadout`, ~150K params, 50% RAG dropout,
`direct_gate_scale=2.0`) for 6 epochs with full-bag `bag_ce + 0.50 * lib_aux_ce` and EMA `0.995`.

Because the entire `TreeCross-v6.1` backbone (`spec`, `mol`, `layers`, `yield_head`, `final_ln`, `score_head`) stays
100% frozen, `norag` (`library=None`) and `np500/table_perm` are mathematically guaranteed bit-exact identical to S2!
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

from casmi.isoformer.library_data import LibrarySidecar, move_library
from casmi.training import EMA
from casmi.treecross.data import ROOT
from casmi.treecross.eval import score_panel_with_cache
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer
from casmi.treecross.rag import (
    apply_rag_head,
    assemble_sidecar_for_treecross,
    compute_rag_aux_loss,
    multi_truth_list_ce,
)
from casmi.usage import Scope

DEFAULT_FIT_SPEC = ROOT / "data/tmp/iso_rag_20261125/wide-donors/fit-input/input.json"
DEFAULT_FIT_SIDECAR = ROOT / "data/tmp/iso_rag_20261125/v4-flash-sidecars/fit-r25"
DEFAULT_V4_BLOCKED_FIT = ROOT / "data/tmp/iso_rag_20261125/v4-preflight/blocked-fit-bags.parquet"
DEFAULT_FIT_FP_SIDECAR = ROOT / "data/tmp/gemini_20261125/fp_sidecars/switch-pack"


def run_train_rag(
    base_ckpt: Path,
    run_dir: Path,
    *,
    fit_spec: Path = DEFAULT_FIT_SPEC,
    fit_sidecar: Path = DEFAULT_FIT_SIDECAR,
    blocked_fit_path: Path = DEFAULT_V4_BLOCKED_FIT,
    fp_sidecar_dir: Path = DEFAULT_FIT_FP_SIDECAR,
    epochs: int = 6,
    batch_bags: int = 16,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    rag_dropout: float = 0.50,
    rag_direct_gate_scale: float = 2.0,
    aux_weight: float = 0.50,
    ema_decay: float = 0.995,
    eval_s_max: int = 8,
    eval_p_max: int = 128,
    sort_scans: bool = True,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir.mkdir(parents=True, exist_ok=True)

    with Scope() as scope:
        t0 = time.monotonic()
        # 1. Load frozen base TreeCross-v6.1 checkpoint and attach zero-init `LibraryDonorReadout`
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
        mcfg = TreeCrossConfig.from_checkpoint(mc)

        model = TreeCrossFormer(mcfg).to(device)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in base ckpt: {unexpected}")
        non_rag_missing = [k for k in missing if not k.startswith("lib_readout.")]
        if non_rag_missing:
            raise RuntimeError(f"Non-RAG missing keys: {non_rag_missing}")

        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("lib_readout.")
        rag_params = [p for p in model.parameters() if p.requires_grad]
        print(
            f"TreeCross-v6b loaded base={base_ckpt} (step={ck.get('step')}) | "
            f"trainable lib_readout params={sum(p.numel() for p in rag_params):,} | device={device}",
            flush=True,
        )

        # 2. Load V4-embargoed `fit-r25` tables first (defer opening 1.6 GB sidecar until Phase 2 to avoid page-cache clash!)
        roles = json.loads(fit_spec.read_text())
        spec_dir = fit_spec.parent
        def _res(p_str: str) -> Path:
            p = Path(p_str)
            return p if p.is_absolute() else (spec_dir / p).resolve()
        bags_path = _res(roles["tables"]["bags"]["path"])
        lists_path = _res(roles["tables"]["candidates"]["path"])
        spectra_dir = _res(roles["stores"]["packed"]["path"])
        packed_dir = _res(roles["stores"]["graph"]["path"])

        blk_df = pl.read_parquet(blocked_fit_path, columns=["bag_id"])
        blk_ids = blk_df["bag_id"].implode()
        bags_df = pl.read_parquet(bags_path).filter(
            (pl.col("split") == "fit") & pl.col("bag_has_truth") & (~pl.col("bag_id").is_in(blk_ids))
        )
        ok_bids = bags_df["bag_id"].implode()
        lists_df = pl.read_parquet(
            lists_path, columns=["bag_id", "row", "key", "formula", "is_true"]
        ).filter(pl.col("bag_id").is_in(ok_bids))
        print(
            f"V4-embargoed fit-r25: bags={bags_df.height:,} (excluded {blk_df.height}), rows={lists_df.height:,}",
            flush=True,
        )

        # 3. Phase 1: Extract exact frozen-backbone `h_base` + per-bag peak layout ONCE (row-sorted + prefetched!)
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
            batch_queries=24,
            eval_s_max=eval_s_max,
            eval_p_max=eval_p_max,
            sort_scans=sort_scans,
            return_h_base=True,
        )
        assert h_base_np is not None
        print(
            f"Phase 1 backbone cache complete in {time.monotonic() - t_p1:.1f}s | "
            f"h_base={h_base_np.shape} ({h_base_np.nbytes / 1e6:.1f} MB)",
            flush=True,
        )

        # Open certified Flash v3 sidecar now that `switch-pack/packed` (94 GB) is closed!
        sidecar = LibrarySidecar.open(
            fit_sidecar, lists_path.parent, spectra_dir, packed_dir, donor_readout=True, flash_analog=True
        )

        # Group cached rows into contiguous per-bag slices for fast full-bag training!
        bid_arr = scored_df["bag_id"].to_numpy().astype(np.int64)
        row_arr = scored_df["row"].to_numpy().astype(np.int64)
        true_arr = scored_df["is_true"].to_numpy().astype(bool)
        sc0_arr = scored_df["tc_score"].to_numpy().astype(np.float32)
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
        n_bags = len(bag_slices)
        print(f"Prepared {n_bags:,} valid full-bag training units for Phase 2 RAG readout", flush=True)

        # 4. Phase 2: Train ONLY `model.lib_readout` with 50% RAG dropout + `bag_ce + 0.50 * lib_aux_ce`
        opt = torch.optim.AdamW(rag_params, lr=lr, weight_decay=weight_decay)
        ema = EMA(rag_params, decay=ema_decay)
        steps_per_ep = max(1, (n_bags + batch_bags - 1) // batch_bags)
        total_steps = epochs * steps_per_ep
        warmup = max(50, total_steps // 15)
        P_eval = max(mcfg.p_max, int(eval_p_max))
        rng = np.random.default_rng(seed)

        log_path = run_dir / "log.jsonl"
        step = 0
        acc = {"loss": 0.0, "ce_rag": 0.0, "ce_base": 0.0, "aux": 0.0, "t1_base": 0.0, "t1_rag": 0.0}
        acc_n = 0

        model.eval()
        assert model.lib_readout is not None
        model.lib_readout.train()

        for ep in range(epochs):
            perm = rng.permutation(n_bags)
            for b0 in range(0, n_bags, batch_bags):
                idx_b = perm[b0 : b0 + batch_bags]
                B = len(idx_b)
                if B == 0:
                    continue
                step += 1
                if step <= warmup:
                    lr_s = float(step) / float(warmup)
                else:
                    prog = min(max((step - warmup) / float(max(1, total_steps - warmup)), 0.0), 1.0)
                    lr_s = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr * lr_s

                C_b = max(bag_slices[i][2] - bag_slices[i][1] for i in idx_b.tolist())
                bag_ids_np = np.full((B,), -1, dtype=np.int64)
                cand_rows_np = np.full((B, C_b), -1, dtype=np.int64)
                cand_valid_np = np.zeros((B, C_b), dtype=bool)
                is_true_np = np.zeros((B, C_b), dtype=bool)
                fid_np = np.full((B, C_b), -1, dtype=np.int64)
                h_np = np.zeros((B, C_b, h_s.shape[1]), dtype=np.float16)
                sc0_np = np.full((B, C_b), -1e9, dtype=np.float32)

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
                    ps, plp, pw, pv = bag_peaks[bid]
                    p_sid_np[j, : len(ps)] = ps
                    p_lpos_np[j, : len(plp)] = plp
                    p_w_np[j, : len(pw)] = pw
                    p_val_np[j, : len(pv)] = pv

                ev = move_library(
                    assemble_sidecar_for_treecross(sidecar, bag_ids_np, cand_rows_np, p_sid_np, p_lpos_np, p_val_np),
                    device,
                )
                h_t = torch.from_numpy(h_np).to(device)
                cv_t = torch.from_numpy(cand_valid_np).to(device)
                it_t = torch.from_numpy(is_true_np).to(device)
                fid_t = torch.from_numpy(fid_np).to(device)
                pv_t = torch.from_numpy(p_val_np).to(device)
                pw_t = torch.from_numpy(p_w_np).to(device)
                sc0_t = torch.from_numpy(sc0_np).to(device)

                opt.zero_grad(set_to_none=True)
                sc_rag, lib_out = apply_rag_head(model, h_t, ev, pv_t, cv_t, pw_t, cand_formula_id=fid_t)
                ce_rag = multi_truth_list_ce(sc_rag, it_t, cv_t)
                valid_q = it_t.any(dim=-1) & (cv_t.sum(dim=-1) >= 2)
                t_slot = it_t.float().argmax(dim=-1)
                aux_rag = compute_rag_aux_loss(lib_out, model.lib_readout, cv_t, t_slot, valid_q, is_true=it_t)
                loss = ce_rag + float(aux_weight) * aux_rag
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rag_params, 1.0)
                opt.step()
                ema.update()

                with torch.no_grad():
                    ce_b = multi_truth_list_ce(sc0_t, it_t, cv_t)
                    t1_b = it_t.gather(1, sc0_t.masked_fill(~cv_t, -1e9).argmax(dim=1, keepdim=True)).float().mean()
                    t1_r = it_t.gather(1, sc_rag.masked_fill(~cv_t, -1e9).argmax(dim=1, keepdim=True)).float().mean()
                acc["loss"] += float(loss.item())
                acc["ce_rag"] += float(ce_rag.item())
                acc["ce_base"] += float(ce_b.item())
                acc["aux"] += float(aux_rag.item())
                acc["t1_base"] += float(t1_b.item())
                acc["t1_rag"] += float(t1_r.item())
                acc_n += 1

                if step % 200 == 0 or step == total_steps:
                    rec = {
                        "step": step,
                        "epoch": ep + 1,
                        "lr": round(lr * lr_s, 6),
                        "elapsed_s": round(time.monotonic() - t0, 1),
                        **{k: round(v / acc_n, 4) for k, v in acc.items()},
                    }
                    print(f"rag step {step}/{total_steps}: {json.dumps(rec)}", flush=True)
                    with log_path.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    for k in acc:
                        acc[k] = 0.0
                    acc_n = 0

        # 5. Save EMA checkpoint (100% compatible with `casmi.treecross.eval --rag-eval` AND `--no-rag`!)
        rag_receipt = {
            "base_ckpt": str(base_ckpt),
            "base_step": ck.get("step"),
            "fit_sidecar": str(fit_sidecar),
            "blocked_fit_path": str(blocked_fit_path),
            "blocked_fit_sha256": hashlib.sha256(blocked_fit_path.read_bytes()).hexdigest(),
            "n_fit_bags": n_bags,
            "epochs": epochs,
            "steps": step,
            "rag_dropout": rag_dropout,
            "rag_direct_gate_scale": rag_direct_gate_scale,
            "frozen_backbone": True,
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

        res = {
            "ckpt": str(run_dir / "ema_fixed.pt"),
            "rag_receipt": rag_receipt,
            "elapsed_s": round(time.monotonic() - t0, 1),
            "usage": scope.report(),
        }
        (run_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n")
        print("TREECROSS-V6B RAG DONE:", json.dumps(res), flush=True)
        return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train frozen-backbone copy-closed RAG readout (TreeCross-v6b)")
    p.add_argument("--base-ckpt", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-bags", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--rag-dropout", type=float, default=0.50)
    p.add_argument("--rag-direct-gate-scale", type=float, default=2.0)
    p.add_argument("--aux-weight", type=float, default=0.50)
    p.add_argument("--eval-s-max", type=int, default=8)
    p.add_argument("--eval-p-max", type=int, default=128)
    p.add_argument("--no-sort-scans", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    run_train_rag(
        args.base_ckpt,
        args.run_dir,
        epochs=args.epochs,
        batch_bags=args.batch_bags,
        lr=args.lr,
        rag_dropout=args.rag_dropout,
        rag_direct_gate_scale=args.rag_direct_gate_scale,
        aux_weight=args.aux_weight,
        eval_s_max=args.eval_s_max,
        eval_p_max=args.eval_p_max,
        sort_scans=not args.no_sort_scans,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
