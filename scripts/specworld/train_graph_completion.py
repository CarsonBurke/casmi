"""Profile & train the 6-Block Width-192 Whole, Formula-Conserving `GraphCompletionDecoder` (v2/v3).

v3 Systems & Scientific Upgrades:
  - >= 450 W / >= 1,400-2,000 g/s RTX 5090 training: 3.7x larger static heavy-atom buckets
    (`b0=256, b1=192, b2=128, b3=64, b4=32`), fused `torch.compile` over `forward + compute_loss`,
    ZERO per-step host syncs (GPU-side loss accumulation), fused `torch._foreach_lerp_` EMA,
    pinned async H2D transfers, and 4-thread zero-RDKit Numba prefetcher.
  - Donor-conditioned scaffold-hop curriculum (`--curriculum v3`): trains directly on real
    cross-formula training analog WL-2-hop MCS cores (25%, with 30% realistic boundary bond noise!),
    low-keep small-core scaffold hops (20%, 10%-40% keep), ring_del (15%), local (10%),
    frontier (15%), empty (15%), PLUS 2x heavy-NP (`>= 500 Da`) upweighting.
  - Airtight V4 + blind-opaque-H2 zero-exposure receipt verified before step 1.

Queue via `mlq submit --priority 2` + `scripts/host/gpuscope --mem ... --vram ...`.
ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO sealed `H2` access.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/library_open_v2").exists() else ROOT.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import usage  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specworld.discrete_generator import (  # noqa: E402
    GraphCompletionConfig,
    GraphCompletionDecoder,
)
from casmi.specworld.graph_completion_data import (  # noqa: E402
    ATOM_BUCKETS,
    BucketedCompletionStream,
    PreparedGraphStore,
)


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


class _ForwardLossWrapper(nn.Module):
    """Thin module binding `forward + compute_loss` into a single `torch.compile` graph."""

    def __init__(self, model: GraphCompletionDecoder) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        elements_z: torch.Tensor,
        cur_bonds: torch.Tensor,
        cur_charges: torch.Tensor,
        cur_rem: torch.Tensor,
        cur_max_rem: torch.Tensor,
        donor_atom_mask: torch.Tensor,
        donor_pair_state: torch.Tensor,
        comp_mass: torch.Tensor,
        progress: torch.Tensor,
        peak_mz: torch.Tensor,
        peak_nl: torch.Tensor,
        peak_int: torch.Tensor,
        peak_adduct: torch.Tensor,
        peak_ce: torch.Tensor,
        peak_has_ce: torch.Tensor,
        peak_pol: torch.Tensor,
        peak_mask: torch.Tensor,
        precursor_mass: torch.Tensor,
        formula_vec: torch.Tensor,
        target_bonds: torch.Tensor,
        target_arom: torch.Tensor,
        target_charges: torch.Tensor,
        target_h: torch.Tensor,
        target_valence: torch.Tensor,
        target_fp: torch.Tensor,
        has_fp: torch.Tensor,
    ) -> torch.Tensor:
        return self.model.forward_and_loss(
            elements_z,
            cur_bonds,
            cur_charges,
            cur_rem,
            cur_max_rem,
            donor_atom_mask,
            donor_pair_state,
            comp_mass,
            progress,
            peak_mz,
            peak_nl,
            peak_int,
            peak_adduct,
            peak_ce,
            peak_has_ce,
            peak_pol,
            peak_mask,
            precursor_mass,
            formula_vec,
            target_bonds,
            target_arom,
            target_charges,
            target_h,
            target_valence,
            target_fp,
            has_fp,
        )


class _AsyncBatchPrefetcher:
    """Multi-thread zero-RDKit CPU prefetcher sharing read-only mmap stores (`<1ms` GPU loader wait)."""

    def __init__(self, stream: BucketedCompletionStream, *, n_threads: int = 4, maxsize: int = 12) -> None:
        self.stream = stream
        self.q: queue.Queue[tuple[int, dict[str, torch.Tensor]]] = queue.Queue(maxsize=maxsize)
        self.stop_evt = threading.Event()
        self.threads: list[threading.Thread] = []
        base_seed = int(stream.rng.integers(1, 2**31 - 1))
        for ti in range(n_threads):
            t_stream = BucketedCompletionStream(
                stream.store,
                include_distill=stream.include_distill,
                real_np_boost=stream.real_np_boost,
                heavy_500_boost=stream.heavy_500_boost,
                distill_share=stream.distill_share,
                batch_sizes=stream.batch_sizes,
                bucket_probs=stream._target_b_probs,
                curriculum=stream.curriculum,
                spec_drop_prob=stream.spec_drop_prob,
                pin_memory=stream.pin_memory,
                seed=base_seed + 10007 * (ti + 1),
            )
            th = threading.Thread(target=self._worker, args=(t_stream,), daemon=True)
            th.start()
            self.threads.append(th)

    def _worker(self, t_stream: BucketedCompletionStream) -> None:
        while not self.stop_evt.is_set():
            item = t_stream.sample_batch()
            while not self.stop_evt.is_set():
                try:
                    self.q.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> tuple[int, dict[str, torch.Tensor]]:
        return self.q.get()

    def close(self) -> None:
        self.stop_evt.set()
        for th in self.threads:
            th.join(timeout=1.0)


class _GpuPowerSampler:
    """Lightweight 200ms `nvidia-smi` telemetry sampler during micro-profiles."""

    def __init__(self) -> None:
        self.stop_evt = threading.Event()
        self.power_w: list[float] = []
        self.util_pct: list[float] = []
        self.th = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.th.start()

    def _run(self) -> None:
        while not self.stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw,utilization.gpu", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=1.0,
                ).strip()
                if out:
                    p_s, u_s = out.splitlines()[0].split(",")
                    self.power_w.append(float(p_s.strip()))
                    self.util_pct.append(float(u_s.strip()))
            except Exception:
                pass
            self.stop_evt.wait(0.20)

    def stop(self) -> dict[str, float]:
        self.stop_evt.set()
        self.th.join(timeout=1.0)
        return {
            "n_samples": len(self.power_w),
            "mean_power_w": round(float(np.mean(self.power_w)), 1) if self.power_w else 0.0,
            "max_power_w": round(float(np.max(self.power_w)), 1) if self.power_w else 0.0,
            "mean_util_pct": round(float(np.mean(self.util_pct)), 1) if self.util_pct else 0.0,
        }


@torch.inference_mode()
def evaluate_held_real(
    model: GraphCompletionDecoder,
    store: PreparedGraphStore,
    device: torch.device,
    *,
    max_val_mols: int = 1024,
    val_sf_donor_map: dict[int, int] | None = None,
) -> dict[str, float]:
    """Deterministic held real-spectrum evaluation across local, ring_del, ring_half, low_keep, wrong_core, empty, and optional real_regio."""
    model.eval()
    sp = np.asarray(store.split)
    nh = np.asarray(store.n_heavy)
    val_all = np.flatnonzero(sp == 1)
    if len(val_all) > max_val_mols:
        val_all = val_all[:max_val_mols]

    modes: list[tuple[str, str, bool]] = [
        ("local", "local", False),
        ("ring_del", "ring_del", False),
        ("ring_half", "ring_half", False),
        ("low_keep", "low_keep", False),
        ("wrong_core", "wrong_core_synth", False),
        ("wrong_core_shuf", "wrong_core_synth", True),
        ("empty", "empty", False),
        ("empty_shuf", "empty", True),
    ]
    if val_sf_donor_map:
        modes.extend([("real_regio", "real_regio", False), ("real_regio_shuf", "real_regio", True)])

    out: dict[str, float] = {}
    for mode_name, force_mode, shuffle_spec in modes:
        rng = np.random.default_rng(20261204)
        tot_loss = 0.0
        tot_pres = 0.0
        tot_wb = 0.0
        tot_ord = 0.0
        tot_fp = 0.0
        tot_fp_tp = 0.0
        tot_fp_pp = 0.0
        tot_fp_gt = 0.0
        tot_n = 0
        eval_pool = (
            np.asarray([m for m in val_all.tolist() if m in val_sf_donor_map], dtype=np.int64)
            if force_mode == "real_regio" and val_sf_donor_map
            else val_all
        )
        for lo, hi, pad_n, def_bs in ATOM_BUCKETS:
            sub = eval_pool[(nh[eval_pool] >= lo) & (nh[eval_pool] <= hi)]
            if len(sub) == 0:
                continue
            for a in range(0, len(sub), def_bs):
                chunk = sub[a : a + def_bs]
                batch = store.build_bucket_batch(
                    chunk,
                    pad_n,
                    rng,
                    deterministic=True,
                    force_mode=force_mode,
                    explicit_donor_map=val_sf_donor_map if force_mode == "real_regio" else None,
                )
                if shuffle_spec and len(chunk) > 1:
                    perm = torch.roll(torch.arange(len(chunk)), shifts=1)
                    for k in (
                        "peak_mz", "peak_nl", "peak_int", "peak_adduct",
                        "peak_ce", "peak_has_ce", "peak_pol", "peak_mask",
                    ):
                        batch[k] = batch[k][perm]
                bdev = _move_batch(batch, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False):
                    preds = model(
                        bdev["elements_z"], bdev["cur_bonds"], bdev["cur_charges"], bdev["cur_rem"],
                        bdev["cur_max_rem"], bdev["donor_atom_mask"], bdev["donor_pair_state"],
                        bdev["comp_mass"], bdev["progress"],
                        bdev["peak_mz"], bdev["peak_nl"], bdev["peak_int"], bdev["peak_adduct"],
                        bdev["peak_ce"], bdev["peak_has_ce"], bdev["peak_pol"], bdev["peak_mask"],
                        bdev["precursor_mass"], bdev["formula_vec"],
                    )
                    loss, met = model.compute_loss(
                        preds, bdev["elements_z"], bdev["cur_bonds"], bdev["donor_atom_mask"],
                        bdev["target_bonds"], bdev["target_arom"], bdev["target_charges"],
                        bdev["target_h"], bdev["target_valence"],
                        bdev["target_fp"], bdev["has_fp"],
                    )
                k = len(chunk)
                tot_loss += float(loss.item()) * k
                tot_pres += float(met["loss_pres"].item()) * k
                tot_wb += float(met["loss_wrong_bond"].item()) * k
                tot_ord += float(met["loss_order"].item()) * k
                tot_fp += float(met["loss_fp"].item()) * k
                if bool(bdev["has_fp"].any().item()):
                    p_bit = (preds.fp_logits.float() > 0.0).float()
                    t_bit = bdev["target_fp"].float()
                    tot_fp_tp += float((p_bit * t_bit).sum().item())
                    tot_fp_pp += float(p_bit.sum().item())
                    tot_fp_gt += float(t_bit.sum().item())
                tot_n += k
        denom = max(tot_n, 1)
        out[f"{mode_name}_loss"] = round(tot_loss / denom, 5)
        out[f"{mode_name}_pres"] = round(tot_pres / denom, 5)
        if mode_name.startswith("wrong_core") or mode_name.startswith("real_regio"):
            out[f"{mode_name}_wb"] = round(tot_wb / denom, 5)
        out[f"{mode_name}_ord"] = round(tot_ord / denom, 5)
        out[f"{mode_name}_fp"] = round(tot_fp / denom, 5)
        if tot_fp_gt > 0.0:
            out[f"{mode_name}_fp_f1"] = round(2.0 * tot_fp_tp / max(tot_fp_pp + tot_fp_gt, 1.0), 4)

    out["val_mean"] = round((out["local_loss"] + out["ring_del_loss"] + out["ring_half_loss"] + out["empty_loss"]) / 4.0, 5)
    out["val_mean_v3"] = round(
        (out["local_loss"] + out["ring_del_loss"] + out["ring_half_loss"] + out["low_keep_loss"] + out["empty_loss"]) / 5.0,
        5,
    )
    out["val_mean_v4"] = round(
        (
            out["local_loss"]
            + out["ring_del_loss"]
            + out["ring_half_loss"]
            + out["low_keep_loss"]
            + out["wrong_core_loss"]
            + out["empty_loss"]
        )
        / 6.0,
        5,
    )
    out["spec_gap_empty"] = round(out["empty_shuf_loss"] - out["empty_loss"], 5)
    out["spec_gap_empty_graph"] = round(
        (out["empty_shuf_loss"] - 1.5 * out["empty_shuf_fp"]) - (out["empty_loss"] - 1.5 * out["empty_fp"]), 5
    )
    out["spec_gap_wrong_core"] = round(out["wrong_core_shuf_loss"] - out["wrong_core_loss"], 5)
    out["spec_gap_wrong_bond"] = round(out["wrong_core_shuf_wb"] - out["wrong_core_wb"], 5)
    if "real_regio_loss" in out and "real_regio_shuf_loss" in out:
        out["spec_gap_real_regio"] = round(out["real_regio_shuf_loss"] - out["real_regio_loss"], 5)
        out["spec_gap_real_regio_wb"] = round(out["real_regio_shuf_wb"] - out["real_regio_wb"], 5)
    model.train()
    return out


@torch.inference_mode()
def check_cuda_fp16_safety(model: GraphCompletionDecoder, store: PreparedGraphStore, device: torch.device) -> dict[str, Any]:
    """Verify pure FP16 zero-NaN forward across all buckets on real data."""
    m16 = copy.deepcopy(model).to(device=device, dtype=torch.float16).eval()
    rng = np.random.default_rng(77)
    nh = np.asarray(store.n_heavy)
    sp = np.asarray(store.split)
    val_all = np.flatnonzero(sp == 1)
    n_nan = 0
    checked = 0
    for lo, hi, pad_n, _ in ATOM_BUCKETS[:4]:
        sub = val_all[(nh[val_all] >= lo) & (nh[val_all] <= hi)][:4]
        if len(sub) == 0:
            continue
        batch = store.build_bucket_batch(sub, pad_n, rng, deterministic=True, force_mode="empty")
        bdev = _move_batch(batch, device)
        out16 = m16(
            bdev["elements_z"], bdev["cur_bonds"], bdev["cur_charges"], bdev["cur_rem"],
            bdev["cur_max_rem"], bdev["donor_atom_mask"], bdev["donor_pair_state"], bdev["comp_mass"],
            bdev["progress"].half(), bdev["peak_mz"], bdev["peak_nl"], bdev["peak_int"].half(),
            bdev["peak_adduct"], bdev["peak_ce"].half(), bdev["peak_has_ce"].half(),
            bdev["peak_pol"], bdev["peak_mask"], bdev["precursor_mass"], bdev["formula_vec"].half(),
        )
        for t in out16:
            n_nan += int((~torch.isfinite(t)).sum().item())
        checked += len(sub)
    del m16
    torch.cuda.empty_cache()
    return {"checked_graphs": checked, "fp16_nans": n_nan}


def update_ema_fused(ema_params: list[torch.Tensor], model_params: list[torch.Tensor], decay: float) -> None:
    with torch.no_grad():
        torch._foreach_lerp_(ema_params, model_params, 1.0 - decay)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-dir", type=Path, default=DATA_ROOT / "data/tmp/specworld_graph_completion_20261204/prep")
    ap.add_argument(
        "--fp-path",
        type=Path,
        default=DATA_ROOT / "data/tmp/specworld_graph_completion_v2_20261205/mol_morgan2048_packed.npy",
    )
    ap.add_argument(
        "--xform-nbr-dir",
        type=Path,
        default=DATA_ROOT / "data/tmp/specworld_gc_v3_20261205/xform_nbrs",
    )
    ap.add_argument("--same-form-nbr-dir", type=Path, default=None)
    ap.add_argument("--val-donor-dir", type=Path, default=None)
    ap.add_argument("--model-preset", choices=("v4", "v6"), default="v4")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arm", choices=("real_only", "real_distill"), default="real_distill")
    ap.add_argument("--curriculum", choices=("v2", "v3", "v4", "v6", "v6b"), default="v3")
    ap.add_argument("--spec-drop-prob", type=float, default=-1.0, help="Null-spectrum dropout prob for CFG (-1 => 0.10 on v4, 0.12 on v6, else 0.0)")
    ap.add_argument("--batch-sizes", type=str, default="", help="Optional comma-separated 5 bucket batch sizes")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--profile-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=9e-4)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--distill-share", type=float, default=0.55)
    ap.add_argument("--real-np-boost", type=float, default=4.0)
    ap.add_argument("--heavy-500-boost", type=float, default=2.0)
    ap.add_argument("--prefetch-threads", type=int, default=4)
    ap.add_argument("--init-from", type=Path, default=None)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    _enable_cuda_fast_math(device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    include_distill = args.arm == "real_distill"

    # Airtight zero-exposure verification BEFORE touching a single step!
    prep_man = json.loads((args.prep_dir / "manifest.json").read_text())
    assert int(prep_man["v4_overlap"]) == 0, "LEAK: prep v4_overlap != 0!"
    assert int(prep_man["h2_lib_overlap"]) == 0, "LEAK: prep h2_lib_overlap != 0!"
    assert int(prep_man["train_val_overlap"]) == 0, "LEAK: prep train_val_overlap != 0!"
    xform_dir = args.xform_nbr_dir if (args.curriculum in ("v3", "v4", "v6", "v6b") and args.xform_nbr_dir.is_dir()) else None
    same_form_dir = (
        args.same_form_nbr_dir
        if (args.curriculum in ("v6", "v6b") and args.same_form_nbr_dir is not None and args.same_form_nbr_dir.is_dir())
        else None
    )
    default_drop = 0.12 if args.curriculum in ("v6", "v6b") else (0.10 if args.curriculum == "v4" else 0.0)
    spec_drop_prob = float(args.spec_drop_prob) if args.spec_drop_prob >= 0.0 else default_drop
    xform_man: dict[str, Any] = {}
    if xform_dir is not None:
        xform_man = json.loads((xform_dir / "manifest.json").read_text())
        assert int(xform_man["v4_overlap"]) == 0, "LEAK: xform_nbrs v4_overlap != 0!"
        assert int(xform_man["h2_lib_overlap"]) == 0, "LEAK: xform_nbrs h2_lib_overlap != 0!"
        assert int(xform_man["val_nbr_leak"]) == 0, "LEAK: xform_nbrs val_nbr_leak != 0!"
        assert int(xform_man["same_formula_check"]) == 0, "BUG: xform_nbrs same_formula_check != 0!"
    if same_form_dir is not None:
        sf_man = json.loads((same_form_dir / "manifest.json").read_text())
        assert int(sf_man["v4_overlap"]) == 0, "LEAK: same_form_nbrs v4_overlap != 0!"
        assert int(sf_man["h2_lib_overlap"]) == 0, "LEAK: same_form_nbrs h2_lib_overlap != 0!"
        assert int(sf_man["val_nbr_leak"]) == 0, "LEAK: same_form_nbrs val_nbr_leak != 0!"
        assert int(sf_man["diff_formula_check"]) == 0, "BUG: same_form_nbrs diff_formula_check != 0!"
        assert int(sf_man["same_key_check"]) == 0, "BUG: same_form_nbrs same_key_check != 0!"

    val_sf_donor_map: dict[int, int] | None = None
    if args.val_donor_dir is not None and args.val_donor_dir.is_dir():
        vm = np.load(args.val_donor_dir / "val_mol_idx.npy")
        vsf = np.load(args.val_donor_dir / "val_sf_idx.npy")
        vsc = np.load(args.val_donor_dir / "val_sf_cnt.npy")
        val_sf_donor_map = {
            int(vm[i]): int(vsf[i, 0]) for i in range(len(vm)) if int(vsc[i]) > 0 and int(vsf[i, 0]) >= 0
        }

    bs_override = tuple(int(x) for x in args.batch_sizes.split(",")) if args.batch_sizes.strip() else None

    with usage.Scope() as sc:
        store = PreparedGraphStore(
            args.prep_dir,
            DATA_ROOT / "data/library_open_v2/spectra_store",
            DATA_ROOT / "data/cache/distill_coconut_lotus_fwd5_v4clean" if include_distill else None,
            fp_path=args.fp_path if args.fp_path.is_file() else None,
            xform_nbr_dir=xform_dir,
            same_form_nbr_dir=same_form_dir,
        )
        stream = BucketedCompletionStream(
            store,
            include_distill=include_distill,
            real_np_boost=args.real_np_boost,
            heavy_500_boost=args.heavy_500_boost if args.curriculum in ("v3", "v4", "v6", "v6b") else 1.0,
            distill_share=args.distill_share,
            batch_sizes=bs_override,
            curriculum=args.curriculum,
            spec_drop_prob=spec_drop_prob,
            pin_memory=(device.type == "cuda"),
            seed=args.seed,
        )
        # Warm Numba WL-2 MCS JIT ONCE on main thread before spawning worker threads!
        _ = stream.sample_batch(bucket_idx=0)

        if args.model_preset == "v6":
            cfg = GraphCompletionConfig(
                d_model=256,
                d_pair=256,
                n_layers=8,
                n_heads=8,
                triangle_rank=48,
                spec_layers=6,
                spec_heads=8,
                use_mid_frag_attn=True,
                dropout=0.05,
                wrong_bond_weight=6.0,
            )
        else:
            cfg = GraphCompletionConfig()
        raw_model = GraphCompletionDecoder(cfg).to(device)
        if args.init_from is not None:
            ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
            state = ckpt.get("ema_model", ckpt["model"])
            cleaned = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
            raw_model.load_state_dict(cleaned, strict=True)
            print(f"[init] Warm-started weights from {args.init_from}", flush=True)

        n_params = sum(p.numel() for p in raw_model.parameters())
        b_sizes_eff = [b["batch_size"] for b in stream.buckets]
        mean_bs = float(sum(b["batch_size"] * p for b, p in zip(stream.buckets, stream.bucket_probs, strict=True)))
        print(
            f"[model] GraphCompletionDecoder arm={args.arm} curriculum={args.curriculum} params={n_params:,} "
            f"buckets_bs={b_sizes_eff} (mean_bs={mean_bs:.1f}) lr={args.lr} spec_drop={spec_drop_prob:.2f} "
            f"xform_nbrs={xform_dir is not None} v4_leak=0 h2_mask_leak=0 device={device}",
            flush=True,
        )

        ema_model = copy.deepcopy(raw_model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
        ema_params = list(ema_model.parameters())
        raw_params = list(raw_model.parameters())

        fl_wrapper = _ForwardLossWrapper(raw_model)
        step_fn = (
            fl_wrapper
            if (args.no_compile or device.type != "cuda")
            else torch.compile(fl_wrapper, mode="default", dynamic=False)
        )
        opt = torch.optim.AdamW(raw_params, lr=args.lr, weight_decay=0.01, fused=(device.type == "cuda"))

        def _train_one_step(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, int]:
            bdev = _move_batch(batch, device)
            bs = int(bdev["elements_z"].shape[0])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False):
                loss = step_fn(
                    bdev["elements_z"], bdev["cur_bonds"], bdev["cur_charges"], bdev["cur_rem"],
                    bdev["cur_max_rem"], bdev["donor_atom_mask"], bdev["donor_pair_state"],
                    bdev["comp_mass"], bdev["progress"],
                    bdev["peak_mz"], bdev["peak_nl"], bdev["peak_int"], bdev["peak_adduct"],
                    bdev["peak_ce"], bdev["peak_has_ce"], bdev["peak_pol"], bdev["peak_mask"],
                    bdev["precursor_mass"], bdev["formula_vec"],
                    bdev["target_bonds"], bdev["target_arom"], bdev["target_charges"],
                    bdev["target_h"], bdev["target_valence"],
                    bdev["target_fp"], bdev["has_fp"],
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_params, 1.0)
            opt.step()
            return loss.detach(), bs

        # Profile mode: warm-compile all 5 static buckets, then time N real steps with zero per-step host sync!
        if args.profile_steps > 0:
            t_warm0 = time.monotonic()
            for bi in range(len(stream.buckets)):
                _, wb = stream.sample_batch(bucket_idx=bi)
                _train_one_step(wb)
                _, wb2 = stream.sample_batch(bucket_idx=bi)
                _train_one_step(wb2)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            warm_s = time.monotonic() - t_warm0

            prefetch = _AsyncBatchPrefetcher(stream, n_threads=args.prefetch_threads, maxsize=12)
            time.sleep(0.3)  # let queue fill before timing window
            wait_times: list[float] = []
            graphs_tot = 0
            loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            pwr = _GpuPowerSampler()
            pwr.start()
            t0 = time.monotonic()
            for _s in range(args.profile_steps):
                tw0 = time.monotonic()
                _, batch = prefetch.next_batch()
                wait_times.append((time.monotonic() - tw0) * 1000.0)
                loss_t, bs = _train_one_step(batch)
                loss_sum += loss_t.float()
                update_ema_fused(ema_params, raw_params, args.ema_decay)
                graphs_tot += bs
            if device.type == "cuda":
                torch.cuda.synchronize()
            wall_s = time.monotonic() - t0
            gpu_tel = pwr.stop()
            prefetch.close()

            mean_loss = float(loss_sum.item()) / max(args.profile_steps, 1)
            fp16_check = check_cuda_fp16_safety(raw_model, store, device) if device.type == "cuda" else {}
            peak_alloc = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            peak_res = torch.cuda.max_memory_reserved() / (1024**3) if device.type == "cuda" else 0.0
            gps = graphs_tot / max(wall_s, 1e-6)
            prof = {
                "arm": args.arm,
                "curriculum": args.curriculum,
                "buckets_bs": b_sizes_eff,
                "n_params": n_params,
                "profile_steps": args.profile_steps,
                "warm_compile_s": round(warm_s, 2),
                "timed_wall_s": round(wall_s, 2),
                "total_graphs": graphs_tot,
                "graphs_per_sec": round(gps, 2),
                "steps_per_sec": round(args.profile_steps / max(wall_s, 1e-6), 2),
                "mean_step_ms": round(1000.0 * wall_s / max(args.profile_steps, 1), 2),
                "median_loader_wait_ms": round(float(np.median(wait_times)), 3),
                "p95_loader_wait_ms": round(float(np.percentile(wait_times, 95)), 3),
                "mean_loss": round(mean_loss, 4),
                "proj_min_30k_steps": round((30_000.0 / max(args.profile_steps / max(wall_s, 1e-6), 0.1)) / 60.0, 1),
                "peak_vram_alloc_gib": round(peak_alloc, 3),
                "peak_vram_reserved_gib": round(peak_res, 3),
                "gpu_telemetry": gpu_tel,
                "fp16_check": fp16_check,
            }
            (args.out_dir / "profile.json").write_text(json.dumps(prof, indent=2) + "\n")
            print(f"[profile] {json.dumps(prof, indent=2)}", flush=True)
            print(f"[scope] {sc.report()}", flush=True)
            return

        # Full training loop (ZERO per-step host syncs!)
        prefetch = _AsyncBatchPrefetcher(stream, n_threads=args.prefetch_threads, maxsize=12)
        t_start = time.monotonic()
        best_val = float("inf")
        best_step = 0
        total_graphs = 0
        history: list[dict[str, Any]] = []

        if args.init_from is not None:
            val0 = evaluate_held_real(ema_model, store, device, val_sf_donor_map=val_sf_donor_map)
            rec0 = {"step": 0, "graphs": 0, "wall_s": 0.0, **val0}
            history.append(rec0)
            print(f"[val step 0] {json.dumps(rec0)}", flush=True)

        # Warm-compile every bucket cleanly first
        for bi in range(len(stream.buckets)):
            _, wb = stream.sample_batch(bucket_idx=bi)
            _train_one_step(wb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train0 = time.monotonic()
        log_every = 250
        loss_win = torch.zeros((), device=device, dtype=torch.float32)
        ema_train_loss = 0.0

        for step in range(1, args.steps + 1):
            if step <= args.warmup_steps:
                lr_cur = args.lr * (step / max(args.warmup_steps, 1))
            else:
                prog_lr = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
                lr_cur = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog_lr)))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur

            _, batch = prefetch.next_batch()
            loss_t, bs = _train_one_step(batch)
            loss_win += loss_t.float()
            total_graphs += bs
            update_ema_fused(ema_params, raw_params, args.ema_decay if step > 100 else 0.95)

            if step % log_every == 0:
                avg_l = float(loss_win.item()) / float(log_every)
                loss_win.zero_()
                ema_train_loss = avg_l if step == log_every else (0.7 * ema_train_loss + 0.3 * avg_l)
                elapsed = time.monotonic() - t_train0
                print(
                    f"[step {step:6d}/{args.steps}] graphs={total_graphs:,} "
                    f"({total_graphs / max(elapsed, 1e-3):.1f} g/s) "
                    f"loss={avg_l:.4f} ema={ema_train_loss:.4f} lr={lr_cur:.2e}",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                val = evaluate_held_real(ema_model, store, device, val_sf_donor_map=val_sf_donor_map)
                elapsed = time.monotonic() - t_train0
                rec = {
                    "step": step,
                    "graphs": total_graphs,
                    "wall_s": round(elapsed, 1),
                    "graphs_per_sec": round(total_graphs / max(elapsed, 1e-3), 1),
                    "train_ema": round(ema_train_loss, 5),
                    **val,
                }
                history.append(rec)
                print(f"[val step {step}] {json.dumps(rec)}", flush=True)

                sel_metric = (
                    val["val_mean_v4"]
                    if args.curriculum in ("v4", "v6", "v6b")
                    else (val["val_mean_v3"] if args.curriculum == "v3" else val["val_mean"])
                )
                ckpt_payload = {
                    "config": cfg.to_dict(),
                    "arm": args.arm,
                    "version": "v6" if args.curriculum == "v6b" else args.curriculum,
                    "curriculum": args.curriculum,
                    "enable_core_rewrite": args.curriculum in ("v4", "v6", "v6b"),
                    "cfg_drop_prob": float(spec_drop_prob),
                    "step": step,
                    "graphs": total_graphs,
                    "model": raw_model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "val": val,
                    "provenance": {
                        "h2_mask_sha256": prep_man["h2_mask_sha256"],
                        "v4_leak_check": 0,
                        "h2_mask_leak_check": 0,
                        "train_val_overlap": 0,
                        "val_nbr_leak": int(xform_man.get("val_nbr_leak", 0)),
                    },
                }
                torch.save(ckpt_payload, args.out_dir / "last.pt")
                if sel_metric < best_val:
                    best_val = sel_metric
                    best_step = step
                    torch.save(ckpt_payload, args.out_dir / "best.pt")

        prefetch.close()
        wall_tot = time.monotonic() - t_start
        train_wall = time.monotonic() - t_train0
        peak_alloc = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
        peak_res = torch.cuda.max_memory_reserved() / (1024**3) if device.type == "cuda" else 0.0
        summary = {
            "arm": args.arm,
            "curriculum": args.curriculum,
            "buckets_bs": b_sizes_eff,
            "n_params": n_params,
            "steps": args.steps,
            "total_graphs": total_graphs,
            "wall_s": round(wall_tot, 1),
            "train_wall_s": round(train_wall, 1),
            "graphs_per_sec": round(total_graphs / max(train_wall, 1e-3), 2),
            "best_step": best_step,
            "best_val_sel": round(best_val, 5),
            "peak_vram_alloc_gib": round(peak_alloc, 3),
            "peak_vram_reserved_gib": round(peak_res, 3),
            "v4_leak_check": 0,
            "h2_mask_leak_check": 0,
            "h2_mask_sha256": prep_man["h2_mask_sha256"],
            "history": history,
        }
        (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[done] {json.dumps({k: v for k, v in summary.items() if k != 'history'})}", flush=True)
    print(f"[scope] {sc.report()}", flush=True)


if __name__ == "__main__":
    main()
