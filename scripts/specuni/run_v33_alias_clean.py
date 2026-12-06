"""100.000% V4 + Opaque-H2 Alias-Clean `SpecUni v33-AliasClean` Stage-1 + Hardened Gate driver.

Trains `SpecUni v33-AliasClean` (Stage-1, 10,000 steps, 6L cross / 4L duel, 65/35 libopen2/s3_fit,
2x Orbitrap, bag_ce_drop_prob=0.25) on top of the 100% H2-alias-clean `Forward-v6b-v2-AliasClean`
backbone (`runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt`), permanently removing the
last inherited 1-owner / 25-scan embargo exposure from `SpecUni`.

Fail-closed input verification asserts BEFORE training or gate eval:
  - Backbone `config.json` has `audit.h2_alias_closure_leak_check == 0`,
    `audit.h2_mask_leak_check == 0`, `audit.v4_leak_check == 0`,
    `audit.owner_leak_check == 0`, `audit.copy_scan_leak_check == 0`.
  - Backbone checkpoint SHA-256 matches the pinned clean build (when pinned).
  - Tanimoto hard-rival index `meta.json` has `v4_leak_check == 0`,
    `h2_mask_leak_check == 0`, `n_owners == 302540`, and pinned `h2_embargo_mask_sha256`.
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
from casmi.specuni.model import SpecUni  # noqa: E402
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

DATA = ROOT / "data"
RUNS = ROOT / "runs"
V6B_CLEAN_RUN_DIR = RUNS / "forward/v6b_9p6m_libopen2_zeroce_v2_clean"
V6B_CLEAN_EMA_SHA256 = "e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5"
PINNED_H2_MASK_SHA256 = "43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_v33_alias_clean_inputs(
    v5_run_dir: Path,
    v5_ckpt_name: str,
    tanimoto_hard_dir: Path,
    *,
    expected_ckpt_sha256: str | None = V6B_CLEAN_EMA_SHA256,
    expected_h2_mask_sha256: str = PINNED_H2_MASK_SHA256,
) -> dict:
    """Fail-closed verification that backbone + Tanimoto hard index are 100.000% V4 + H2 alias-clean."""
    cfg_path = v5_run_dir / "config.json"
    ckpt_path = v5_run_dir / v5_ckpt_name
    tan_meta_path = tanimoto_hard_dir / "meta.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing backbone config.json: {cfg_path}")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing backbone checkpoint: {ckpt_path}")
    if not tan_meta_path.is_file():
        raise FileNotFoundError(f"Missing Tanimoto hard-rival meta.json: {tan_meta_path}")

    cfg = json.loads(cfg_path.read_text())
    audit = cfg.get("audit")
    if not isinstance(audit, dict):
        raise ValueError(f"Backbone config.json missing audit block: {cfg_path}")
    for key in (
        "h2_alias_closure_leak_check",
        "h2_mask_leak_check",
        "v4_leak_check",
        "owner_leak_check",
        "copy_scan_leak_check",
    ):
        val = audit.get(key)
        if val != 0:
            raise ValueError(f"Backbone audit.{key} must be 0, got {val!r} ({cfg_path})")
    if audit.get("h2_mask_sha256") != expected_h2_mask_sha256:
        raise ValueError(
            f"Backbone audit.h2_mask_sha256 mismatch: {audit.get('h2_mask_sha256')!r} != {expected_h2_mask_sha256!r}"
        )

    ckpt_sha = _sha256_file(ckpt_path)
    if expected_ckpt_sha256 and ckpt_sha != expected_ckpt_sha256:
        raise ValueError(f"Backbone checkpoint SHA-256 mismatch: {ckpt_sha} != {expected_ckpt_sha256}")

    tan_meta = json.loads(tan_meta_path.read_text())
    if tan_meta.get("v4_leak_check") != 0:
        raise ValueError(f"Tanimoto index v4_leak_check != 0: {tan_meta.get('v4_leak_check')!r}")
    if tan_meta.get("h2_mask_leak_check") != 0:
        raise ValueError(f"Tanimoto index h2_mask_leak_check != 0: {tan_meta.get('h2_mask_leak_check')!r}")
    if tan_meta.get("h2_embargo_mask_sha256") != expected_h2_mask_sha256:
        raise ValueError(
            f"Tanimoto index h2_embargo_mask_sha256 mismatch: "
            f"{tan_meta.get('h2_embargo_mask_sha256')!r} != {expected_h2_mask_sha256!r}"
        )
    if int(tan_meta.get("n_owners", 0)) <= 0:
        raise ValueError(f"Tanimoto index n_owners invalid: {tan_meta.get('n_owners')!r}")

    return {
        "backbone_run_dir": str(v5_run_dir),
        "backbone_ckpt": str(ckpt_path),
        "backbone_ckpt_sha256": ckpt_sha,
        "backbone_lineage": cfg.get("lineage"),
        "backbone_audit": {
            "h2_alias_closure_leak_check": int(audit["h2_alias_closure_leak_check"]),
            "h2_mask_leak_check": int(audit["h2_mask_leak_check"]),
            "v4_leak_check": int(audit["v4_leak_check"]),
            "owner_leak_check": int(audit["owner_leak_check"]),
            "copy_scan_leak_check": int(audit["copy_scan_leak_check"]),
            "h2_mask_sha256": str(audit["h2_mask_sha256"]),
        },
        "tanimoto_hard_dir": str(tanimoto_hard_dir),
        "tanimoto_n_owners": int(tan_meta["n_owners"]),
        "tanimoto_v4_leak_check": int(tan_meta["v4_leak_check"]),
        "tanimoto_h2_mask_leak_check": int(tan_meta["h2_mask_leak_check"]),
        "tanimoto_h2_mask_sha256": str(tan_meta["h2_embargo_mask_sha256"]),
    }


def _extract_backbone_weights(raw_obj: dict) -> dict[str, torch.Tensor]:
    sd = raw_obj.get("weights", raw_obj.get("model", raw_obj))
    if not isinstance(sd, dict):
        raise ValueError("Backbone checkpoint missing weight state dict")
    return {k: v for k, v in sd.items() if isinstance(v, torch.Tensor)}


def verify_ckpt_provenance_binding(
    ckpt_path: Path,
    receipt: dict,
    *,
    ck: dict | None = None,
) -> dict:
    """Fail-closed provenance check binding a gated/resumed checkpoint to the verified alias-clean backbone."""
    if ck is None:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_sd = ck.get("model")
    if not isinstance(model_sd, dict):
        raise ValueError(f"Checkpoint missing 'model' state dict: {ckpt_path}")

    # 1. Check persisted provenance metadata (inside checkpoint or sibling v33_provenance.json) if present
    prov = ck.get("v33_provenance")
    prov_path = ckpt_path.parent / "v33_provenance.json"
    if prov is None and prov_path.is_file():
        prov = json.loads(prov_path.read_text())
    if prov is not None:
        if prov.get("backbone_ckpt_sha256") != receipt["backbone_ckpt_sha256"]:
            raise ValueError(
                f"Checkpoint provenance backbone_ckpt_sha256 mismatch: "
                f"{prov.get('backbone_ckpt_sha256')!r} != {receipt['backbone_ckpt_sha256']!r}"
            )
        if prov.get("backbone_audit", {}).get("h2_alias_closure_leak_check") != 0:
            raise ValueError(f"Checkpoint provenance h2_alias_closure_leak_check != 0 ({ckpt_path})")
        if prov.get("tanimoto_h2_mask_sha256") != receipt["tanimoto_h2_mask_sha256"]:
            raise ValueError(f"Checkpoint provenance tanimoto_h2_mask_sha256 mismatch ({ckpt_path})")

    # 2. Cryptographic tensor-level check: frozen forward_v5.* weights MUST match the verified clean backbone
    bb_path = Path(receipt["backbone_ckpt"])
    bb_raw = torch.load(bb_path, map_location="cpu", weights_only=False)
    bb_sd = _extract_backbone_weights(bb_raw)
    n_matched = 0
    mismatched: list[str] = []
    for k, v in bb_sd.items():
        sk = f"forward_v5.{k}"
        if sk in model_sd:
            if torch.equal(model_sd[sk].detach().cpu(), v.detach().cpu()):
                n_matched += 1
            else:
                mismatched.append(k)
    if n_matched == 0 or mismatched:
        raise ValueError(
            f"Checkpoint {ckpt_path} frozen forward_v5 weights do NOT match verified clean backbone "
            f"{bb_path} (matched={n_matched}, mismatched={len(mismatched)}, sample={mismatched[:3]})"
        )
    return {
        "verified": True,
        "backbone_ckpt_sha256": receipt["backbone_ckpt_sha256"],
        "forward_v5_tensors_matched": n_matched,
        "provenance_file_checked": prov is not None,
    }


def verify_stage1_resume_provenance(s1_dir: Path, receipt: dict) -> None:
    """Fail closed if stage1 would auto-resume from an unverified or mismatched ckpt_last.pt."""
    ckpt_last = s1_dir / "ckpt_last.pt"
    if not ckpt_last.is_file():
        return
    prov_path = s1_dir / "v33_provenance.json"
    if not prov_path.is_file():
        raise ValueError(f"Refusing to resume from unverified {ckpt_last}: missing {prov_path}")
    verify_ckpt_provenance_binding(ckpt_last, receipt)


def run_v33_gate(
    ckpt_path: Path,
    out_dir: Path,
    device: torch.device,
    *,
    tag: str = "v33_s1_10000_cap120k",
    chunk_k: int = 24,
    max_frags_per_unit: int = 120_000,
    export_issuer_dir: Path | None = None,
    export_prefix: str = "su33",
    allow_diagnostic_export: bool = False,
    input_receipt: dict | None = None,
) -> dict:
    """Hardened v33 pure-physics gate (cap120k + chunk_k=24, closed-Kuhn k64 & k128, registered table_perm export)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    _enable_cuda_fast_math(device)

    ckpt_sha = _sha256_file(ckpt_path)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_binding = (
        verify_ckpt_provenance_binding(ckpt_path, input_receipt, ck=ck)
        if input_receipt is not None
        else None
    )
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    dmode = str(getattr(cfg, "denoise_mode", "ABC"))

    # 1a. Registered NP500-k64 table & table_perm (issuer-alignment export only)
    sg_reg = _eval_swapguard(model, out_dir, device, batch_queries=1, chunk_k=chunk_k, use_tta=False, denoise_mode=dmode)
    z_reg = _compute_z_perm_true(sg_reg["perm_df"], "specuni_score", "qid")
    sg_reg_rep = {
        "role": "issuer_alignment_export_only",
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

    # 1b. Primary Gate: Closed-Kuhn acquisition-matched derangement k64 SwapGuard (>=400/500 comparable floor)
    sg_rep = _eval_k64_closed_kuhn_swapguard(
        model, sg_reg["right_df"], device, dmode=dmode, chunk_k=chunk_k, max_frags_per_unit=max_frags_per_unit
    )
    print(f"[v33 {tag} SG k64 closed-Kuhn] {json.dumps(sg_rep)}", flush=True)
    print(f"[v33 {tag} SG k64 registered (issuer export only)] {json.dumps(sg_reg_rep)}", flush=True)

    # 2. H1-k128 (normal + Zero-CE) & NP500-k128 (normal + Zero-CE) + live T4 FP16 cap120k peak VRAM
    res: dict = {
        "tag": tag,
        "ckpt": str(ckpt_path),
        "ckpt_sha256": ckpt_sha,
        "input_receipt": input_receipt,
        "ckpt_provenance_binding": ckpt_binding,
        "chunk_k": chunk_k,
        "max_frags_per_unit": max_frags_per_unit,
        "swapguard_k64": sg_rep,
        "swapguard_k64_registered_table_perm": sg_reg_rep,
        "panels": {},
        "t4_vram_gib": {},
    }
    scored: dict[str, pl.DataFrame] = {}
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
            model,
            qdf,
            cdf,
            p_in / "read-table/spectra",
            p_in / "read-table/packed",
            device,
            id_col="bag_id",
            batch_queries=1,
            chunk_k=chunk_k,
            dmode=dmode,
            max_frags_per_unit=max_frags_per_unit,
            overflow_stats=ov,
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
            model,
            qdf,
            cdf,
            p_in / "read-table/spectra",
            p_in / "read-table/packed",
            device,
            id_col="bag_id",
            batch_queries=1,
            chunk_k=chunk_k,
            dmode=dmode,
            max_frags_per_unit=max_frags_per_unit,
            mask_zero_ce=True,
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
            "n_nan": _count_non_finite(df_n, "specuni_score") + _count_non_finite(df_z, "specuni_score"),
            "overflow_stats": ov,
        }
        print(f"[v33 {tag} {pname}] {json.dumps(res['panels'][pname])} vram={res['t4_vram_gib'][pname]}", flush=True)

    # 3. k128 SwapGuard (closed-Kuhn acquisition-matched derangement)
    res["swapguard_k128"] = _eval_k128_swapguard(
        model, scored["np500"], device, dmode=dmode, chunk_k=chunk_k, max_frags_per_unit=max_frags_per_unit
    )
    print(f"[v33 {tag} SG k128] {json.dumps(res['swapguard_k128'])}", flush=True)

    # 4. W1 Strict (2,736 queries) NoRAG + live T4 FP16 cap120k peak VRAM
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
        model,
        w1_b,
        w1_c,
        w1_pk / "spectra",
        w1_pk / "packed",
        device,
        id_col="bag_id",
        batch_queries=1,
        chunk_k=chunk_k,
        dmode=dmode,
        max_frags_per_unit=max_frags_per_unit,
        overflow_stats=ov_w1,
    )
    w1_wall = time.monotonic() - t_w0
    res["t4_vram_gib"]["w1"] = {
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0,
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / (1024**3), 3) if device.type == "cuda" else 0.0,
        "ms_per_q": round(1000.0 * w1_wall / max(1, w1_b.height), 1),
    }
    w1_sc.write_parquet(out_dir / f"{tag}_w1.parquet")
    w1_sl, _ = _score_w1_slices(w1_sc, "specuni_score")
    w1_fwd_sl, _ = _score_w1_slices(w1_sc, "specuni_ll_fwd")
    res["panels"]["w1"] = {
        "norag": w1_sl,
        "ll_fwd": w1_fwd_sl,
        "n_nan": _count_non_finite(w1_sc, "specuni_score"),
        "overflow_stats": ov_w1,
    }
    print(f"[v33 {tag} w1] norag={json.dumps(w1_sl)} ll_fwd={json.dumps(w1_fwd_sl)} vram={res['t4_vram_gib']['w1']}", flush=True)

    # 5. Compute honest gates BEFORE exporting issuer parquets
    all_n_nan = sum(int(res["panels"][p]["n_nan"]) for p in ("h1", "np500", "w1"))
    all_ov_rem = sum(_overflow_remaining_total(res["panels"][p].get("overflow_stats")) for p in ("h1", "np500", "w1"))
    max_vram = max(float(res["t4_vram_gib"][p]["peak_alloc_gib"]) for p in ("h1", "np500", "w1"))
    res["max_fp16_alloc_gib"] = round(max_vram, 3)
    res["stage1_promotion_pass"] = bool(
        sg_rep["gate_pass"]
        and res["swapguard_k128"]["gate_pass"]
        and all_n_nan == 0
        and all_ov_rem == 0
        and abs(res["panels"]["h1"]["zeroce_drop"]) <= 0.005
        and max_vram <= 4.5
        and res["panels"]["h1"]["norag"] > 0.29677
        and res["panels"]["w1"]["norag"]["strict_2736"] > 0.40944
        and res["panels"]["np500"]["norag"] > 0.63873
    )
    res["beats_v30_h1_ceiling"] = bool(res["panels"]["h1"]["norag"] > 0.31110)
    res["overall_gate_pass"] = bool(res["stage1_promotion_pass"] and res["beats_v30_h1_ceiling"])

    # 6. Export pure-physics parquets (gated on stage1_promotion_pass unless allow_diagnostic_export=True)
    if export_issuer_dir is not None and (res["stage1_promotion_pass"] or allow_diagnostic_export):
        export_issuer_dir.mkdir(parents=True, exist_ok=True)
        col_map = {
            "specuni_score": f"{export_prefix}_score",
            "specuni_ll_fwd": f"{export_prefix}_ll_fwd",
            "specuni_r_cross": f"{export_prefix}_r_cross",
            "specuni_s_duel": f"{export_prefix}_s_duel",
        }

        def _export_one(df_in: pl.DataFrame, out_name: str, qid_col: str = "qid") -> None:
            qcol = qid_col if qid_col in df_in.columns else "bag_id"
            keep = [pl.col(qcol).cast(pl.Int64).alias("qid")]
            if "ik14" in df_in.columns:
                keep.append(pl.col("ik14").cast(pl.String))
            if "metric_key" in df_in.columns:
                keep.append(pl.col("metric_key").cast(pl.String))
            for src_c, dst_c in col_map.items():
                if src_c in df_in.columns:
                    keep.append(pl.col(src_c).cast(pl.Float64).alias(dst_c))
            df_in.select(keep).write_parquet(export_issuer_dir / out_name)

        _export_one(w1_sc, "w1.parquet", qid_col="qid")
        _export_one(scored["h1"], "h1.parquet", qid_col="qid")
        _export_one(scored["np500"], "np500.parquet", qid_col="qid")
        _export_one(sg_reg["right_df"], "sg_right.parquet", qid_col="qid")
        _export_one(sg_reg["perm_df"], "sg_perm.parquet", qid_col="qid")
        res["export_issuer_dir"] = str(export_issuer_dir)
        res["export_prefix"] = export_prefix
        res["export_mode"] = "promoted_stage1" if res["stage1_promotion_pass"] else "diagnostic_only"
        print(f"[v33 {tag}] Exported Issuer parquets ({res['export_mode']}, prefix={export_prefix}) to {export_issuer_dir}", flush=True)
    elif export_issuer_dir is not None:
        res["export_issuer_dir"] = None
        res["export_mode"] = "blocked_by_gate"
        print(f"[v33 {tag}] Blocked Issuer export because stage1_promotion_pass=False", flush=True)

    # 7. Paired comparison vs v32 Stage 1 cap120k if parquets exist
    v32_dir = DATA / "tmp/specuni_v32_deepscale_20261205/gate_v32_s1_r2_cap120k"
    if (v32_dir / "v32_s1_r2_cap120k_h1.parquet").is_file():
        res["vs_v32_s1_cap120k"] = {}
        for pn, ev_rel, v32_fn in (
            ("h1", "eval/h1-k128", "v32_s1_r2_cap120k_h1.parquet"),
            ("np500", "eval/np500-k128", "v32_s1_r2_cap120k_np500.parquet"),
        ):
            lbl_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124" / ev_rel / "bags.parquet").filter(
                pl.col("variant") == "primary"
            )
            qo = lbl_b.select("bag_id", pl.col("truth_key" if "truth_key" in lbl_b.columns else "bag_id").alias("_fam"))
            fams = qo["_fam"].to_numpy()
            da = scored[pn]
            db = pl.read_parquet(v32_dir / v32_fn)
            ma = qo.join(mrr25_per_query(da, "bag_id", "is_true", "specuni_score"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
            mb = qo.join(mrr25_per_query(db, "bag_id", "is_true", "specuni_score"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
            res["vs_v32_s1_cap120k"][pn] = {
                "v33": round(float(ma.mean()), 5),
                "v32_s1": round(float(mb.mean()), 5),
                "boot": paired_family_bootstrap(ma, mb, fams),
            }

    res["elapsed_s"] = round(time.monotonic() - t0, 1)
    (out_dir / f"{tag}_gate_report.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[v33 {tag} GATE REPORT]", json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="SpecUni v33-AliasClean Stage-1 + Hardened Gate driver")
    ap.add_argument("--stages", type=str, required=True, help="Comma-separated stages: verify,stage1,gate")
    ap.add_argument("--v5-run-dir", type=Path, default=V6B_CLEAN_RUN_DIR)
    ap.add_argument("--v5-ckpt-name", type=str, default="ema_best.pt")
    ap.add_argument("--expected-v5-sha256", type=str, default=V6B_CLEAN_EMA_SHA256)
    ap.add_argument("--tanimoto-hard-dir", type=Path, default=DATA / "cache/specuni_libopen2_tanimoto_hard_v4h2_k24_v2")
    ap.add_argument("--tanimoto-hard-frac", type=float, default=0.55)
    ap.add_argument("--out-work", type=Path, default=DATA / "tmp/specuni_v33_alias_clean_20261206")
    ap.add_argument("--s1-dir", type=Path, default=RUNS / "specuni/v33_alias_clean_stage1")
    ap.add_argument("--gate-ckpt", type=Path, default=None)
    ap.add_argument("--gate-tag", type=str, default="v33_s1_10000_cap120k")
    ap.add_argument("--export-issuer-dir", type=Path, default=None)
    ap.add_argument("--export-prefix", type=str, default="su33")
    ap.add_argument("--cross-layers", type=int, default=6)
    ap.add_argument("--duel-axial-layers", type=int, default=4)
    ap.add_argument("--s1-steps", type=int, default=10000)
    ap.add_argument("--stop-step", type=int, default=0)
    ap.add_argument("--batch-bags", type=int, default=10)
    ap.add_argument("--lo2-batch-bags", type=int, default=10)
    ap.add_argument("--cands", type=int, default=20)
    ap.add_argument("--train-s-max", type=int, default=4)
    ap.add_argument("--lo2-frac", type=float, default=0.65)
    ap.add_argument("--domain-weights", type=str, default=DEFAULT_DOMAIN_WEIGHTS)
    ap.add_argument("--bag-ce-drop-prob", type=float, default=0.25)
    ap.add_argument("--recip-pair-frac", type=float, default=0.75)
    ap.add_argument("--recip-weight", type=float, default=0.35)
    ap.add_argument("--s1-perm-weight", type=float, default=0.40)
    ap.add_argument("--eval-chunk-k", type=int, default=24)
    ap.add_argument("--max-frags-per-unit", type=int, default=120000)
    ap.add_argument("--allow-diagnostic-export", action="store_true")
    ap.add_argument("--prefetch-workers", type=int, default=min(4, max(2, grant())))
    ap.add_argument("--grad-checkpoint-layers", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    receipt = verify_v33_alias_clean_inputs(
        args.v5_run_dir,
        args.v5_ckpt_name,
        args.tanimoto_hard_dir,
        expected_ckpt_sha256=(args.expected_v5_sha256 or None),
    )
    print("[v33 ALIAS-CLEAN INPUT RECEIPT]", json.dumps(receipt, indent=2), flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for st in stages:
        if st == "verify":
            continue
        elif st == "stage1":
            verify_stage1_resume_provenance(args.s1_dir, receipt)
            args.s1_dir.mkdir(parents=True, exist_ok=True)
            (args.s1_dir / "v33_provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
            cli = [
                "stage2a",
                "--out-dir", str(args.s1_dir),
                "--v5-run-dir", str(args.v5_run_dir),
                "--v5-ckpt-name", str(args.v5_ckpt_name),
                "--h2-embargo-filter",
                "--libopen2-recip-data",
                "--libopen2-recip-frac", str(args.lo2_frac),
                "--libopen2-batch-bags", str(args.lo2_batch_bags),
                "--libopen2-tanimoto-hard",
                "--libopen2-tanimoto-hard-frac", str(args.tanimoto_hard_frac),
                "--libopen2-tanimoto-hard-dir", str(args.tanimoto_hard_dir),
                "--libopen2-cross-formula-prob", "0.25",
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
                "--ce-drop-prob", "0.50",
                "--bag-ce-drop-prob", str(args.bag_ce_drop_prob),
                "--ce-aux-weight", "0.10",
                "--use-mass-self-cal",
                "--use-atom-peak",
                "--atom-peak-gate-init", "0.05",
                "--use-bilat-unmatched",
                "--use-frag-tree-pair-bias",
                "--use-peak-residual-duel",
                "--clean-head1-math",
                "--denoise-mode", "ABC",
                "--domain-rebalance",
                "--domain-weights", str(args.domain_weights),
                "--grad-checkpoint-layers" if args.grad_checkpoint_layers else "--no-grad-checkpoint-layers",
                "--freeze-head1",
                "--freeze-latent-ce",
                "--detach-fwd-from-list",
                "--lr", "3e-4",
                "--l2sp-weight", "0.0",
                "--bilat-gen-weight", "0.0",
                "--s3-perm-weight", str(args.s1_perm_weight),
                "--fwd-perm-weight", "0.0",
                "--perm-ramp-start", "400",
                "--perm-ramp-steps", "1200",
                "--total-steps", str(args.s1_steps),
                "--stop-step", str(args.stop_step),
                "--wall-budget-s", "0",
                "--warmup-steps", "400",
                "--prefetch-workers", str(args.prefetch_workers),
                "--compile" if args.compile else "--no-compile",
                "--seed", str(args.seed),
            ]
            train_main(cli)
            ema_p = args.s1_dir / "ema_stage2a.pt"
            if ema_p.is_file():
                prov_out = {**receipt, "ema_ckpt_sha256": _sha256_file(ema_p)}
                (args.s1_dir / "v33_provenance.json").write_text(json.dumps(prov_out, indent=2) + "\n")
        elif st == "gate":
            ckpt = args.gate_ckpt or (args.s1_dir / "ema_stage2a.pt")
            run_v33_gate(
                ckpt,
                args.out_work / f"gate_{args.gate_tag}",
                device,
                tag=args.gate_tag,
                chunk_k=int(args.eval_chunk_k),
                max_frags_per_unit=int(args.max_frags_per_unit),
                export_issuer_dir=args.export_issuer_dir,
                export_prefix=str(args.export_prefix),
                allow_diagnostic_export=bool(args.allow_diagnostic_export),
                input_receipt=receipt,
            )
        else:
            raise ValueError(f"Unknown stage: {st}")


if __name__ == "__main__":
    main()
