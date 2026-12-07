"""100.000% V4 + Opaque-H2 Alias-Clean `SpecUni v34-ZeroCE-PeakDiff` driver.

Upgrades `SpecUni v33-AliasClean` (frozen `Forward-v6b-v2-AliasClean`, 217/217 tensors `torch.equal`)
on fail-closed `epoch_v2` (306,710 clean owners, `h2_alias_closure_leak_check == 0`) to directly
attack the `0%-CE` and `1-scan` C2 blind spot:
  - 50% whole-bag CE-dropout (`bag_ce_drop_prob=0.50`, `ce_drop_prob=0.50`)
  - 40% single-scan bag-dropout (`single_scan_drop_prob=0.40`)
  - Cross-instrument power-law intensity warp (`intensity_warp_prob=0.70`, `gamma in [0.6, 1.6]`)
  - Hard same-formula regioisomer negative mining (`tanimoto_hard_frac=0.65`, `cross_formula_prob=0.15`)
  - Active `PeakResidualDuelBlock` (per-peak LOO differentials + absent-peak disproof)
  - Full-strength SwapGuard regularization from step 1 (`s3_perm_weight=0.45`, `perm_ramp_start=0`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

_HERE = Path(__file__).resolve().parents[2]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from casmi.compile_cache import grant  # noqa: E402
from casmi.e2s.kpack import PackedSpectra  # noqa: E402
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
from scripts.specuni.run_v33_alias_clean import (  # noqa: E402
    PINNED_H2_MASK_SHA256,
    V6B_CLEAN_EMA_SHA256,
    V6B_CLEAN_RUN_DIR,
    verify_ckpt_provenance_binding,
    verify_v33_alias_clean_inputs,
)

DATA = ROOT / "data"
RUNS = ROOT / "runs"
V33_CLEAN_EMA_PATH = RUNS / "specuni/v33_alias_clean_stage1/ema_stage2a.pt"
V33_CLEAN_EMA_SHA256 = "c5d79bb7e35a7efe52efb0834e10d50bafe5cb4b8ed1adb6460d3bc0ead04616"
EPOCH_V2_DIR = DATA / "cache/forward_v6_libopen2_epoch_v2"
TANIMOTO_EP2_DIR = DATA / "cache/specuni_libopen2_tanimoto_hard_v4h2_k24_ep2"
V33_GATE_DIR = DATA / "tmp/specuni_v33_alias_clean_20261206/gate_v33_s1_10000_cap120k"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_v34_alias_clean_inputs(
    v5_run_dir: Path,
    v5_ckpt_name: str,
    epoch_v2_dir: Path,
    tanimoto_hard_dir: Path,
    init_ckpt: Path | None = V33_CLEAN_EMA_PATH,
    *,
    expected_v5_sha256: str | None = V6B_CLEAN_EMA_SHA256,
    expected_init_sha256: str | None = V33_CLEAN_EMA_SHA256,
    expected_h2_mask_sha256: str = PINNED_H2_MASK_SHA256,
    expected_epoch_v2_owners: int = 306710,
) -> dict:
    """Fail-closed verification of Forward-v6b-v2, epoch_v2, Tanimoto hard index, and v33 init ckpt."""
    base_receipt = verify_v33_alias_clean_inputs(
        v5_run_dir,
        v5_ckpt_name,
        tanimoto_hard_dir,
        expected_ckpt_sha256=expected_v5_sha256,
        expected_h2_mask_sha256=expected_h2_mask_sha256,
    )

    ep_rep_path = epoch_v2_dir / "build_report.json"
    if not ep_rep_path.is_file():
        raise FileNotFoundError(f"Missing epoch_v2 build_report.json: {ep_rep_path}")
    ep_rep = json.loads(ep_rep_path.read_text())
    for key in ("h2_alias_closure_leak_check", "h2_mask_leak_check", "v4_leak_check"):
        val = ep_rep.get(key)
        if val != 0:
            raise ValueError(f"epoch_v2 {key} must be 0, got {val!r} ({ep_rep_path})")
    ep_owners = int((ep_rep.get("totals") or {}).get("owners", 0))
    if expected_epoch_v2_owners > 0 and ep_owners != expected_epoch_v2_owners:
        raise ValueError(f"epoch_v2 owners mismatch: {ep_owners} != {expected_epoch_v2_owners}")

    init_info: dict | None = None
    if init_ckpt is not None:
        if not init_ckpt.is_file():
            raise FileNotFoundError(f"Missing init checkpoint: {init_ckpt}")
        init_sha = _sha256_file(init_ckpt)
        if expected_init_sha256 and init_sha != expected_init_sha256:
            raise ValueError(f"Init checkpoint SHA-256 mismatch: {init_sha} != {expected_init_sha256}")
        bind = verify_ckpt_provenance_binding(init_ckpt, base_receipt)
        init_info = {
            "init_ckpt": str(init_ckpt),
            "init_ckpt_sha256": init_sha,
            "forward_v5_tensors_matched": int(bind["forward_v5_tensors_matched"]),
        }

    return {
        **base_receipt,
        "epoch_v2_dir": str(epoch_v2_dir),
        "epoch_v2_owners": ep_owners,
        "epoch_v2_h2_alias_closure_leak_check": int(ep_rep["h2_alias_closure_leak_check"]),
        "epoch_v2_h2_mask_leak_check": int(ep_rep["h2_mask_leak_check"]),
        "epoch_v2_v4_leak_check": int(ep_rep["v4_leak_check"]),
        "init_provenance": init_info,
    }


def _compute_panel_slices(
    bags_df: pl.DataFrame,
    sp_dir: Path,
    sc_df: pl.DataFrame,
    *,
    sc_zeroce_df: pl.DataFrame | None = None,
    w1_per_q_df: pl.DataFrame | None = None,
) -> dict:
    """Compute MRR25 across overall, 1-scan, multi-scan, ce_absent, and 1-scan & ce_absent slices."""
    sp = PackedSpectra.load(sp_dir)
    ce = np.asarray(sp.ce, dtype=np.float32)
    n_scans = []
    ce_absent = []
    for sids in bags_df["spectra"].to_list():
        sids_l = list(sids)
        n_scans.append(len(sids_l))
        ce_absent.append(bool(np.all(~np.isfinite(ce[sids_l]))) if sids_l else True)
    meta = bags_df.select("bag_id").with_columns(
        pl.Series("n_scans", n_scans),
        pl.Series("ce_absent", ce_absent),
    )

    slices = [
        ("all", pl.lit(True)),
        ("1scan", pl.col("n_scans") == 1),
        ("multiscan", pl.col("n_scans") > 1),
        ("ce_absent", pl.col("ce_absent")),
        ("ce_present", ~pl.col("ce_absent")),
        ("1scan_ce_absent", (pl.col("n_scans") == 1) & pl.col("ce_absent")),
    ]
    out: dict[str, dict] = {}
    if w1_per_q_df is not None:
        m2 = w1_per_q_df.join(meta, on="bag_id", how="left")
        for label, filt in slices:
            sub = m2.filter(filt)
            if sub.height > 0:
                out[label] = {"n": int(sub.height), "mrr25": round(float(sub["_sc"].mean()), 5)}
        return out

    for label, filt in slices:
        sub = meta.filter(filt)
        if sub.height == 0:
            continue
        ids = sub["bag_id"].implode()
        df = sc_df.filter(pl.col("bag_id").is_in(ids))
        n = int(sub.height)
        entry: dict = {
            "n": n,
            "score": round(mrr25_denom(df, "bag_id", "is_true", "specuni_score", n), 5),
            "ll_fwd": round(mrr25_denom(df, "bag_id", "is_true", "specuni_ll_fwd", n), 5),
            "r_cross": round(mrr25_denom(df, "bag_id", "is_true", "specuni_r_cross", n), 5),
            "s_duel": round(mrr25_denom(df, "bag_id", "is_true", "specuni_s_duel", n), 5),
        }
        if sc_zeroce_df is not None:
            dfz = sc_zeroce_df.filter(pl.col("bag_id").is_in(ids))
            entry["zeroce_score"] = round(mrr25_denom(dfz, "bag_id", "is_true", "specuni_score", n), 5)
        out[label] = entry
    return out


def _build_train_cli(args: argparse.Namespace, out_dir: Path, *, total_steps: int, stop_step: int, warmup_steps: int) -> list[str]:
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
        "--free-score-scales" if args.free_score_scales else "--no-free-score-scales",
        "--p-max", str(args.p_max),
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
        "--lr", str(args.lr),
        "--l2sp-weight", "0.0",
        "--bilat-gen-weight", "0.0",
        "--s3-perm-weight", str(args.perm_weight),
        "--aux-rcross-weight", str(args.aux_rcross_weight),
        "--aux-duel-weight", str(args.aux_duel_weight),
        "--fwd-perm-weight", "0.0",
        "--perm-ramp-start", str(args.perm_ramp_start),
        "--perm-ramp-steps", str(args.perm_ramp_steps),
        "--total-steps", str(total_steps),
        "--stop-step", str(stop_step),
        "--wall-budget-s", "0",
        "--warmup-steps", str(warmup_steps),
        "--prefetch-workers", str(args.prefetch_workers),
        "--compile" if args.compile else "--no-compile",
        "--seed", str(args.seed),
    ]
    if args.init_ckpt is not None:
        cli.extend(["--init-ckpt", str(args.init_ckpt)])
    return cli


class _GpuPowerSampler:
    """Lightweight background nvidia-smi power/util/VRAM sampler for micro-benchmark verification."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.samples: list[tuple[float, float, float, float]] = []
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._t.start()

    def stop(self) -> None:
        self._stop.set()
        self._t.join(timeout=2.0)

    def _run(self) -> None:
        t0 = time.monotonic()
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=power.draw,utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=1.0,
                ).strip().splitlines()[0]
                pw, util, mem = [float(x.strip()) for x in out.split(",")]
                self.samples.append((time.monotonic() - t0, pw, util, mem / 1024.0))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def summary(self, skip_first_s: float = 15.0) -> dict:
        warm = [s for s in self.samples if s[0] >= skip_first_s] or self.samples
        if not warm:
            return {"n_samples": 0}
        pws = np.asarray([s[1] for s in warm], dtype=np.float64)
        utils = np.asarray([s[2] for s in warm], dtype=np.float64)
        mems = np.asarray([s[3] for s in warm], dtype=np.float64)
        return {
            "n_samples": int(len(warm)),
            "mean_power_w": round(float(pws.mean()), 1),
            "p50_power_w": round(float(np.median(pws)), 1),
            "p90_power_w": round(float(np.percentile(pws, 90)), 1),
            "max_power_w": round(float(pws.max()), 1),
            "mean_util_pct": round(float(utils.mean()), 1),
            "peak_vram_gib": round(float(mems.max()), 2),
        }


def run_v34_bench(args: argparse.Namespace, receipt: dict) -> dict:
    """Run a 64-step micro-benchmark and report warm RTX 5090 power (W), step/s, and VRAM."""
    bench_dir = args.out_work / f"bench_{args.bench_steps}steps_b{args.batch_bags}"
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
            warmup_steps=min(20, args.bench_steps),
        )
        cli.append("--fresh")
        train_main(cli)
    finally:
        sampler.stop()
    wall_s = time.monotonic() - t0
    gpu_sum = sampler.summary(skip_first_s=wall_s * 0.72)
    rep = {
        "bench_steps": int(args.bench_steps),
        "batch_bags": int(args.batch_bags),
        "lo2_batch_bags": int(args.lo2_batch_bags),
        "grad_checkpoint_layers": bool(args.grad_checkpoint_layers),
        "p_max": int(args.p_max),
        "wall_s": round(wall_s, 2),
        "steps_per_s_incl_compile": round(args.bench_steps / max(wall_s, 1e-6), 3),
        "gpu_warm_tail": gpu_sum,
        "power_target_480w_pass": bool(gpu_sum.get("p90_power_w", 0.0) >= 480.0 or gpu_sum.get("mean_power_w", 0.0) >= 480.0),
        "epoch_v2_owners": receipt["epoch_v2_owners"],
    }
    (bench_dir / "bench_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("[v34 BENCH REPORT]", json.dumps(rep, indent=2), flush=True)
    return rep


def run_v34_gate(
    ckpt_path: Path,
    out_dir: Path,
    device: torch.device,
    *,
    tag: str = "v34_s2a_cap120k",
    chunk_k: int = 24,
    max_frags_per_unit: int = 120_000,
    export_issuer_dir: Path | None = None,
    export_prefix: str = "su34",
    allow_diagnostic_export: bool = False,
    input_receipt: dict | None = None,
) -> dict:
    """Decisive Gate 1 + Gate 2 verification vs SpecUni v33-AliasClean."""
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

    # 1. SwapGuard k64 (registered for issuer alignment + closed-Kuhn primary)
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

    sg_k64 = _eval_k64_closed_kuhn_swapguard(
        model, sg_reg["right_df"], device, dmode=dmode, chunk_k=chunk_k, max_frags_per_unit=max_frags_per_unit
    )
    print(f"[v34 {tag} SG k64 closed-Kuhn] {json.dumps(sg_k64)}", flush=True)

    res: dict = {
        "tag": tag,
        "ckpt": str(ckpt_path),
        "ckpt_sha256": ckpt_sha,
        "input_receipt": input_receipt,
        "ckpt_provenance_binding": ckpt_binding,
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
            "slices": _compute_panel_slices(qdf, p_in / "read-table/spectra", df_n, sc_zeroce_df=df_z),
            "n_nan": _count_non_finite(df_n, "specuni_score") + _count_non_finite(df_z, "specuni_score"),
            "overflow_stats": ov,
        }
        print(f"[v34 {tag} {pname}] {json.dumps(res['panels'][pname])} vram={res['t4_vram_gib'][pname]}", flush=True)

    # 3. Closed-Kuhn k128 SwapGuard (Gate 2: perm <= 0.095 target, strictly <= 0.100)
    res["swapguard_k128"] = _eval_k128_swapguard(
        model, scored["np500"], device, dmode=dmode, chunk_k=chunk_k, max_frags_per_unit=max_frags_per_unit
    )
    print(f"[v34 {tag} SG k128] {json.dumps(res['swapguard_k128'])}", flush=True)

    # 4. W1 Strict (2,736 queries) normal + 0%-CE masked + 1-scan & ce_absent slices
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

    w1_sc_z = _score_panel_cap120k(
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
        mask_zero_ce=True,
    )
    w1_sc_z.write_parquet(out_dir / f"{tag}_w1_zeroce.parquet")

    w1_sl, w1_per_q = _score_w1_slices(w1_sc, "specuni_score")
    w1_fwd_sl, _ = _score_w1_slices(w1_sc, "specuni_ll_fwd")
    w1_duel_sl, _ = _score_w1_slices(w1_sc, "specuni_s_duel")
    w1_z_sl, _ = _score_w1_slices(w1_sc_z, "specuni_score")
    w1_acq_slices = _compute_panel_slices(w1_b, w1_pk / "spectra", w1_sc, w1_per_q_df=w1_per_q)
    res["panels"]["w1"] = {
        "norag": w1_sl,
        "zeroce_masked": w1_z_sl,
        "ll_fwd": w1_fwd_sl,
        "s_duel": w1_duel_sl,
        "acq_slices": w1_acq_slices,
        "n_nan": _count_non_finite(w1_sc, "specuni_score") + _count_non_finite(w1_sc_z, "specuni_score"),
        "overflow_stats": ov_w1,
    }
    print(f"[v34 {tag} w1] norag={json.dumps(w1_sl)} zeroce={json.dumps(w1_z_sl)} acq={json.dumps(w1_acq_slices)}", flush=True)

    # 5. Paired bootstrap vs SpecUni v33-AliasClean
    if (V33_GATE_DIR / "v33_s1_10000_cap120k_h1.parquet").is_file():
        res["vs_v33_cap120k"] = {}
        for pn, ev_rel, v33_fn in (
            ("h1", "eval/h1-k128", "v33_s1_10000_cap120k_h1.parquet"),
            ("np500", "eval/np500-k128", "v33_s1_10000_cap120k_np500.parquet"),
        ):
            lbl_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124" / ev_rel / "bags.parquet").filter(
                pl.col("variant") == "primary"
            )
            qo = lbl_b.select("bag_id", pl.col("truth_key" if "truth_key" in lbl_b.columns else "bag_id").alias("_fam"))
            fams = qo["_fam"].to_numpy()
            da = scored[pn]
            db = pl.read_parquet(V33_GATE_DIR / v33_fn)
            ma = qo.join(mrr25_per_query(da, "bag_id", "is_true", "specuni_score"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
            mb = qo.join(mrr25_per_query(db, "bag_id", "is_true", "specuni_score"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
            res["vs_v33_cap120k"][pn] = {
                "v34": round(float(ma.mean()), 5),
                "v33": round(float(mb.mean()), 5),
                "boot": paired_family_bootstrap(ma, mb, fams),
            }
        v33_w1_p = V33_GATE_DIR / "v33_s1_10000_cap120k_w1.parquet"
        if v33_w1_p.is_file():
            _, v33_w1_pq = _score_w1_slices(pl.read_parquet(v33_w1_p), "specuni_score")
            joined = w1_per_q.select("bag_id", "family", pl.col("_sc").alias("v34")).join(
                v33_w1_pq.select("bag_id", pl.col("_sc").alias("v33")), on="bag_id", how="inner"
            )
            sp_w1 = PackedSpectra.load(w1_pk / "spectra")
            ce_w1 = np.asarray(sp_w1.ce, dtype=np.float32)
            w1_meta = w1_b.select("bag_id").with_columns(
                pl.Series("n_scans", [len(list(s)) for s in w1_b["spectra"].to_list()]),
                pl.Series(
                    "ce_absent",
                    [bool(np.all(~np.isfinite(ce_w1[list(s)]))) if len(list(s)) else True for s in w1_b["spectra"].to_list()],
                ),
            )
            j_meta = joined.join(w1_meta, on="bag_id", how="left")
            slice_flips: dict[str, dict] = {}
            for sl_name, filt in (
                ("1scan", pl.col("n_scans") == 1),
                ("ce_absent", pl.col("ce_absent")),
                ("ce_present", ~pl.col("ce_absent")),
            ):
                sub = j_meta.filter(filt)
                a = sub["v34"].to_numpy()
                b = sub["v33"].to_numpy()
                slice_flips[sl_name] = {
                    "n": int(sub.height),
                    "v34": round(float(a.mean()), 5),
                    "v33": round(float(b.mean()), 5),
                    "delta": round(float(a.mean() - b.mean()), 5),
                    "wins": int((a > b + 1e-9).sum()),
                    "losses": int((b > a + 1e-9).sum()),
                    "top1_flips_won": int(((a >= 0.999) & (b < 0.999)).sum()),
                    "top1_flips_lost": int(((b >= 0.999) & (a < 0.999)).sum()),
                }
            res["vs_v33_cap120k"]["w1"] = {
                "v34": round(float(joined["v34"].mean()), 5),
                "v33": round(float(joined["v33"].mean()), 5),
                "boot": paired_family_bootstrap(
                    joined["v34"].to_numpy(), joined["v33"].to_numpy(), joined["family"].to_numpy()
                ),
                "slice_flips": slice_flips,
            }

    # 6. Decisive Gate 1 + Gate 2 Verdict
    all_n_nan = sum(int(res["panels"][p]["n_nan"]) for p in ("h1", "np500", "w1"))
    all_ov_rem = sum(_overflow_remaining_total(res["panels"][p].get("overflow_stats")) for p in ("h1", "np500", "w1"))
    max_vram = max(float(res["t4_vram_gib"][p]["peak_alloc_gib"]) for p in ("h1", "np500", "w1"))
    res["max_fp16_alloc_gib"] = round(max_vram, 3)

    v33_h1 = 0.29305
    v33_np500 = 0.64095
    v33_w1 = 0.41410
    v33_w1_1scan = 0.32071
    res["gate1_pass"] = bool(
        res["panels"]["h1"]["norag"] > v33_h1
        and res["panels"]["np500"]["norag"] > v33_np500
        and res["panels"]["w1"]["norag"]["strict_2736"] > v33_w1
        and res["panels"]["w1"]["acq_slices"].get("1scan", {}).get("mrr25", 0.0) > v33_w1_1scan
    )
    k128_perm = float(res["swapguard_k128"]["perm"])
    res["gate2_pass"] = bool(
        res["swapguard_k128"]["gate_pass"]
        and k128_perm <= 0.100
        and all_n_nan == 0
        and all_ov_rem == 0
        and abs(res["panels"]["h1"]["zeroce_drop"]) <= 0.005
        and max_vram <= 4.5
    )
    res["gate2_strict_095_pass"] = bool(res["gate2_pass"] and k128_perm <= 0.095)
    res["overall_promotion_pass"] = bool(res["gate1_pass"] and res["gate2_pass"])

    # 7. Export su34_* issuer-alignment parquets
    if export_issuer_dir is not None and (res["overall_promotion_pass"] or allow_diagnostic_export):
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
        res["export_mode"] = "promoted_v34" if res["overall_promotion_pass"] else "diagnostic_only"

    res["elapsed_s"] = round(time.monotonic() - t0, 1)
    (out_dir / f"{tag}_gate_report.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[v34 {tag} GATE REPORT]", json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="SpecUni v34-ZeroCE-PeakDiff driver")
    ap.add_argument("--stages", type=str, required=True, help="Comma-separated stages: verify,bench,stage2a,gate")
    ap.add_argument("--v5-run-dir", type=Path, default=V6B_CLEAN_RUN_DIR)
    ap.add_argument("--v5-ckpt-name", type=str, default="ema_best.pt")
    ap.add_argument("--expected-v5-sha256", type=str, default=V6B_CLEAN_EMA_SHA256)
    ap.add_argument("--init-ckpt", type=Path, default=V33_CLEAN_EMA_PATH)
    ap.add_argument("--expected-init-sha256", type=str, default=V33_CLEAN_EMA_SHA256)
    ap.add_argument("--epoch-v2-dir", type=Path, default=EPOCH_V2_DIR)
    ap.add_argument("--tanimoto-hard-dir", type=Path, default=TANIMOTO_EP2_DIR)
    ap.add_argument("--tanimoto-hard-frac", type=float, default=0.80)
    ap.add_argument("--cross-formula-prob", type=float, default=0.10)
    ap.add_argument("--free-score-scales", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--p-max", type=int, default=160)
    ap.add_argument("--out-work", type=Path, default=DATA / "tmp/specuni_v34_zeroce_peakdiff_20261206")
    ap.add_argument("--s2a-dir", type=Path, default=RUNS / "specuni/v34_zeroce_peakdiff_s2a")
    ap.add_argument("--gate-ckpt", type=Path, default=None)
    ap.add_argument("--gate-tag", type=str, default="v34_s2a_cap120k")
    ap.add_argument("--export-issuer-dir", type=Path, default=None)
    ap.add_argument("--export-prefix", type=str, default="su34")
    ap.add_argument("--cross-layers", type=int, default=6)
    ap.add_argument("--duel-axial-layers", type=int, default=4)
    ap.add_argument("--total-steps", type=int, default=8000)
    ap.add_argument("--stop-step", type=int, default=0)
    ap.add_argument("--bench-steps", type=int, default=64)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--batch-bags", type=int, default=12)
    ap.add_argument("--lo2-batch-bags", type=int, default=12)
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
    ap.add_argument("--allow-diagnostic-export", action="store_true")
    ap.add_argument("--prefetch-workers", type=int, default=min(6, max(2, grant())))
    ap.add_argument("--grad-checkpoint-layers", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    receipt = verify_v34_alias_clean_inputs(
        args.v5_run_dir,
        args.v5_ckpt_name,
        args.epoch_v2_dir,
        args.tanimoto_hard_dir,
        args.init_ckpt,
        expected_v5_sha256=(args.expected_v5_sha256 or None),
        expected_init_sha256=(args.expected_init_sha256 or None),
    )
    print("[v34 ALIAS-CLEAN INPUT RECEIPT]", json.dumps(receipt, indent=2), flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for st in stages:
        if st == "verify":
            continue
        elif st == "bench":
            run_v34_bench(args, receipt)
        elif st == "stage2a":
            args.s2a_dir.mkdir(parents=True, exist_ok=True)
            (args.s2a_dir / "v34_provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
            cli = _build_train_cli(
                args,
                args.s2a_dir,
                total_steps=int(args.total_steps),
                stop_step=int(args.stop_step),
                warmup_steps=int(args.warmup_steps),
            )
            train_main(cli)
            ema_p = args.s2a_dir / "ema_stage2a.pt"
            if ema_p.is_file():
                prov_out = {**receipt, "ema_ckpt_sha256": _sha256_file(ema_p)}
                (args.s2a_dir / "v34_provenance.json").write_text(json.dumps(prov_out, indent=2) + "\n")
        elif st == "gate":
            ckpt = args.gate_ckpt or (args.s2a_dir / "ema_stage2a.pt")
            run_v34_gate(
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
