"""Profile and train SpecWorld Unified Shared Spectrum Reader & Exact-Key Arbiter on V4+H2-clean `library_open_v2`.

Strict provenance & compute discipline:
  - Reuses `data/tmp/e2e_v3_20261204/pack/` + `data/cache/forward_v6_libopen2_epoch_v1/packed_spectra`
    + H2+V4-filtered `data/tmp/specuni_v5_20261130/writer_hn_pack/` (asserts `v4_leak_check == 0`
    and `h2_mask_leak_check == 0` against `h2_embargo_mask_library_open_v2.npy` SHA-256 `43df5992b41e92b8...`).
  - NEVER touches `data/splits/h2_frozen_20261127/` or any sealed H2 file. ZERO NIST, ZERO third-party weights, ZERO `pc_sids`.
  - Uses shared-memory thread prefetch (`ThreadPoolExecutor` sized from `casmi.compile_cache.grant()`) so
    mmap stores & index arrays are loaded ONCE (minimal host RSS).
  - Supports `--profile-steps 50` (Step 2 mandatory real-path profile) and full 2-stage training:
      Stage 3a: rearrangement branch OFF (exact bond-cleavage + isotopes + CE marginalization + shared background + arbiter)
      Stage 3b: rearrangement branch ON (competing normalized atom-conditioned rearrangement + branch-ON/OFF val read)
  - Full save/resume support (`--resume`) and EMA checkpointing.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from queue import Queue
from threading import Event, Thread

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MAIN_ROOT = _REPO_ROOT.parents[1] if _REPO_ROOT.parent.name == ".worktrees" else _REPO_ROOT
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from casmi import cache as casmi_cache, compile_cache, usage  # noqa: E402
from casmi.specworld.unified_data import (  # noqa: E402
    LibOpen2UnifiedSource,
    RawBagSpec,
    collate_unified_bags,
)
from casmi.specworld.unified_reader import (  # noqa: E402
    SpecWorldUnifiedReaderArbiter,
    UnifiedBatch,
    UnifiedReaderConfig,
    unified_reader_loss,
)
from casmi.specworld.unified_serve import (  # noqa: E402
    load_unified_reader_checkpoint,
    save_unified_reader_checkpoint,
)


def _mem_gib() -> tuple[float, float]:
    rss = anon = 0.0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = float(line.split()[1]) / (1024.0 * 1024.0)
                elif line.startswith("RssAnon:"):
                    anon = float(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return rss, anon


def _enable_fast_cuda() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def _compile_submodules(model: SpecWorldUnifiedReaderArbiter, *, enabled: bool) -> None:
    """Compile ONLY bucketed-shape attention/FFN blocks with bounded cache size (zero guard/RAM growth!)."""
    if not enabled or not torch.cuda.is_available():
        return
    torch._dynamo.config.cache_size_limit = 8
    # Only compile blocks whose sequence dims are strictly bucketed ({32,48,64,96,128}, mult-of-32, fixed K)
    # Never compile ragged U_tot modules like item_mlp which vary every step.
    for i in range(len(model.graph_trunk.blocks)):
        model.graph_trunk.blocks[i] = torch.compile(model.graph_trunk.blocks[i], dynamic=True)
    for i in range(len(model.peak_trunk.blocks)):
        model.peak_trunk.blocks[i] = torch.compile(model.peak_trunk.blocks[i], dynamic=True)
    for i in range(len(model.arbiter.blocks)):
        model.arbiter.blocks[i] = torch.compile(model.arbiter.blocks[i], dynamic=True)


def _pin_batch(batch: UnifiedBatch) -> UnifiedBatch:
    return UnifiedBatch(
        **{
            k: v.pin_memory() if isinstance(v, torch.Tensor) and v.device.type == "cpu" else v
            for k, v in batch.__dict__.items()
        }
    )


class PrefetchBatchStream:
    """Bounded background thread pool collating `UnifiedBatch`es ahead of the GPU with shared mmap stores."""

    def __init__(
        self,
        source: LibOpen2UnifiedSource,
        mol_store,
        spectra,
        sec_mol,
        sec_spec,
        owner_schedule: np.ndarray,
        *,
        batch_size: int,
        k_cands: int,
        max_scans: int,
        max_bag_peaks: int,
        writer_frac: float,
        seed: int,
        workers: int,
        pin_memory: bool,
        prefetch_batches: int = 2,
        start_step: int = 0,
    ):
        self.source = source
        self.mol_store = mol_store
        self.spectra = spectra
        self.sec_mol = sec_mol
        self.sec_spec = sec_spec
        self.owner_schedule = owner_schedule
        self.batch_size = batch_size
        self.k_cands = k_cands
        self.max_scans = max_scans
        self.max_bag_peaks = max_bag_peaks
        self.writer_frac = writer_frac if (sec_mol is not None and len(source.writer_bags) > 0) else 0.0
        self.seed = seed
        self.workers = max(1, workers)
        self.pin_memory = pin_memory
        self.prefetch_batches = max(2, prefetch_batches)
        self.start_step = max(0, int(start_step))

    def _sample_step_bags(self, step_idx: int) -> list[RawBagSpec]:
        rng = np.random.default_rng(self.seed + step_idx * 9973)
        lo = step_idx * self.batch_size
        hi = min(lo + self.batch_size, len(self.owner_schedule))
        owners = self.owner_schedule[lo:hi]
        bags: list[RawBagSpec] = []
        for oi in owners:
            if self.writer_frac > 0.0 and rng.random() < self.writer_frac:
                bags.append(self.source.sample_writer_hn_bag(rng, max_scans=self.max_scans))
            else:
                bags.append(
                    self.source.sample_bag(
                        int(oi),
                        rng,
                        k_cands=self.k_cands,
                        max_scans=self.max_scans,
                    )
                )
        return bags

    def _build_from_bags(self, bags: list[RawBagSpec]) -> tuple[UnifiedBatch, torch.Tensor, float]:
        t0 = time.perf_counter()
        batch, target = collate_unified_bags(
            bags,
            self.mol_store,
            self.spectra,
            secondary_mol_store=self.sec_mol,
            secondary_spectra=self.sec_spec,
            max_bag_peaks=self.max_bag_peaks,
        )
        # Release mmap PTEs immediately after copying batch slices so RssFile never balloons!
        casmi_cache.release_random()
        if self.pin_memory:
            batch = _pin_batch(batch)
            target = target.pin_memory()
        return batch, target, (time.perf_counter() - t0) * 1000.0

    def __iter__(self):
        n_steps = len(self.owner_schedule) // self.batch_size
        if n_steps == 0 or self.start_step >= n_steps:
            return
        q: Queue = Queue(maxsize=self.prefetch_batches)
        stop = Event()
        ahead = 6

        def producer():
            try:
                sampled_cache: dict[int, list[RawBagSpec]] = {}

                def _prime_readahead(s_idx: int) -> None:
                    if s_idx >= n_steps or s_idx in sampled_cache:
                        return
                    bgs = self._sample_step_bags(s_idx)
                    sampled_cache[s_idx] = bgs
                    prim = [r for bg in bgs if bg.store_tag == 0 for r in bg.cand_rows]
                    if prim and hasattr(self.mol_store, "read_ahead"):
                        self.mol_store.read_ahead(prim)

                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    for s_pre in range(self.start_step, min(n_steps, self.start_step + ahead + self.prefetch_batches)):
                        _prime_readahead(s_pre)
                    pending = []
                    next_s = self.start_step
                    while next_s < min(n_steps, self.start_step + self.prefetch_batches + self.workers):
                        _prime_readahead(next_s)
                        pending.append((next_s, pool.submit(self._build_from_bags, sampled_cache.pop(next_s))))
                        next_s += 1
                    while pending and not stop.is_set():
                        s_i, fut = pending.pop(0)
                        item = fut.result()
                        if next_s < n_steps and not stop.is_set():
                            _prime_readahead(next_s + ahead)
                            _prime_readahead(next_s)
                            pending.append((next_s, pool.submit(self._build_from_bags, sampled_cache.pop(next_s))))
                            next_s += 1
                        q.put((s_i, item))
            except Exception as exc:
                q.put(("ERR", exc))
            finally:
                q.put(None)

        th = Thread(target=producer, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if item[0] == "ERR":
                    raise item[1]
                yield item[0], item[1]
        finally:
            stop.set()
            # Drain to unblock producer if exiting early
            while not q.empty():
                try:
                    q.get_nowait()
                except Exception:
                    break
            th.join(timeout=2.0)


class ModelEMA:
    def __init__(self, model: SpecWorldUnifiedReaderArbiter, decay: float = 0.999):
        raw = getattr(model, "_orig_mod", model)
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().clone() for k, v in raw.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: SpecWorldUnifiedReaderArbiter, step: int) -> None:
        raw = getattr(model, "_orig_mod", model)
        eff_decay = min(self.decay, (1.0 + step) / (10.0 + step))
        one_minus = 1.0 - eff_decay
        for k, v in raw.state_dict().items():
            ck = k.replace("._orig_mod.", ".").replace("_orig_mod.", "")
            if v.is_floating_point():
                self.shadow[ck].mul_(eff_decay).add_(v.detach().float(), alpha=one_minus)
            else:
                self.shadow[ck].copy_(v.detach())

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.cpu() for k, v in self.shadow.items()}


def _build_val_batches(
    source: LibOpen2UnifiedSource,
    mol_store,
    spectra,
    *,
    max_val_owners: int = 512,
    batch_size: int = 16,
    k_cands: int = 16,
    max_scans: int = 4,
    max_bag_peaks: int = 256,
) -> list[tuple[UnifiedBatch, torch.Tensor]]:
    rng = np.random.default_rng(1337)
    val_ids = source.val_indices[:max_val_owners]
    batches = []
    for lo in range(0, len(val_ids), batch_size):
        chunk = val_ids[lo : lo + batch_size]
        bags = [
            source.sample_bag(int(oi), rng, k_cands=k_cands, max_scans=max_scans, deterministic=True)
            for oi in chunk
        ]
        batches.append(collate_unified_bags(bags, mol_store, spectra, max_bag_peaks=max_bag_peaks))
    return batches


@torch.no_grad()
def _evaluate_internal_val(
    model: SpecWorldUnifiedReaderArbiter,
    val_batches: list[tuple[UnifiedBatch, torch.Tensor]],
    device: torch.device,
    *,
    rearrangement_branch: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    model.eval()
    n_bags = 0
    sum_nll = 0.0
    sum_rr_lik = 0.0
    sum_rr_arb = 0.0
    sum_top1_lik = 0.0
    sum_top1_arb = 0.0
    sum_expl = 0.0
    sum_rshare = 0.0
    sum_rdelta = 0.0

    for batch, target in val_batches:
        bg = batch.to(device, non_blocking=device.type == "cuda")
        tg = target.to(device, non_blocking=device.type == "cuda")
        with torch.amp.autocast(device.type, enabled=device.type == "cuda", dtype=amp_dtype):
            out = model(bg, rearrangement_branch=rearrangement_branch, apply_training_dropout=False)

        lik = out.likelihood_score.float()
        arb = out.arbiter_logit.float()
        b_cnt, k_cnt = lik.shape
        for i in range(b_cnt):
            ti = int(tg[i].item())
            if not (0 <= ti < k_cnt) or not bool(bg.cand_valid[i, ti].item()):
                continue
            val_m = bg.cand_valid[i]
            n_bags += 1
            sum_nll += float(-lik[i, ti].item())
            sum_expl += float(out.observed_support[i, ti].item())
            sum_rshare += float(out.rearr_share[i, ti].item())
            sum_rdelta += float(out.rearr_delta[i, ti].item())

            l_row = lik[i][val_m]
            a_row = arb[i][val_m]
            # Target is at slot 0 in deterministic val bags
            l_gt = (l_row > lik[i, ti]).sum().item()
            a_gt = (a_row > arb[i, ti]).sum().item()
            sum_rr_lik += 1.0 / float(l_gt + 1)
            sum_rr_arb += 1.0 / float(a_gt + 1)
            sum_top1_lik += 1.0 if l_gt == 0 else 0.0
            sum_top1_arb += 1.0 if a_gt == 0 else 0.0

    denom = max(1, n_bags)
    return {
        "n_bags": n_bags,
        "val_nll": round(sum_nll / denom, 4),
        "val_mrr_lik": round(sum_rr_lik / denom, 4),
        "val_mrr_arb": round(sum_rr_arb / denom, 4),
        "val_top1_lik": round(sum_top1_lik / denom, 4),
        "val_top1_arb": round(sum_top1_arb / denom, 4),
        "val_expl": round(sum_expl / denom, 4),
        "val_rearr_share": round(sum_rshare / denom, 4),
        "val_rearr_delta": round(sum_rdelta / denom, 4),
    }


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr_frac: float = 0.05) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return peak_lr * (min_lr_frac + 0.5 * (1.0 - min_lr_frac) * (1.0 + math.cos(math.pi * prog)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", type=Path, default=_MAIN_ROOT / "data")
    ap.add_argument("--pack-dir", type=Path, default=None)
    ap.add_argument("--writer-hn-dir", type=Path, default=_MAIN_ROOT / "data/tmp/specuni_v5_20261130/writer_hn_pack")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--k-cands", type=int, default=16)
    ap.add_argument("--max-scans", type=int, default=4)
    ap.add_argument("--max-bag-peaks", type=int, default=256)
    ap.add_argument("--writer-frac", type=float, default=0.05)
    ap.add_argument("--stage3a-epochs", type=int, default=4)
    ap.add_argument("--stage3b-epochs", type=int, default=2)
    ap.add_argument("--max-steps-per-epoch", type=int, default=0, help="0 = full epoch over all clean owners")
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--weight-decay", type=float, default=0.03)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--swap-every", type=int, default=1, help="Run reciprocal SwapGuard pass every N steps")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--profile-steps", type=int, default=0, help=">0: run N real packed steps and exit with profile JSON")
    ap.add_argument("--profile-rearr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--reset-schedule", action="store_true", help="Load model+EMA weights from --resume but reset epoch/step/optimizer schedule")
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _enable_fast_cuda()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    n_workers = max(1, min(args.workers, compile_cache.grant()))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    with usage.Scope() as scope:
        t_init0 = time.monotonic()
        source = LibOpen2UnifiedSource(
            args.data_root,
            pack_dir=args.pack_dir,
            writer_hn_dir=args.writer_hn_dir,
            seed=args.seed,
        )
        mol_store, spectra, sec_mol, sec_spec = source.open_stores()
        init_s = time.monotonic() - t_init0
        print(f"[init] loaded clean libopen2 source in {init_s:.2f}s | audit={json.dumps(source.audit)}", flush=True)

        cfg = UnifiedReaderConfig(
            d_model=128,
            n_heads=4,
            graph_layers=4,
            peak_layers=4,
            sparse_layers=2,
            arbiter_layers=2,
            ffn_mult=3,
            n_ce_grid=4,
            n_rearr_quad=24,
            rearr_dim=64,
            use_isotopes=True,
            rearrangement_branch=True,
            ce_dropout=0.50,
            domain_dropout=0.15,
        )
        start_epoch = 0
        start_step_in_epoch = 0
        global_step = 0
        resume_payload = None
        if args.resume is not None and args.resume.exists():
            model, resume_payload = load_unified_reader_checkpoint(args.resume, device=device, use_ema=False)
            cfg = model.cfg
            meta_r = resume_payload.get("meta", {})
            if not args.reset_schedule:
                start_epoch = int(meta_r.get("next_epoch", 0))
                start_step_in_epoch = int(meta_r.get("next_step_in_epoch", 0))
                global_step = int(meta_r.get("global_step", 0))
            print(
                f"[resume] loaded {args.resume} (reset_schedule={args.reset_schedule}) at next_epoch={start_epoch} "
                f"next_step_in_epoch={start_step_in_epoch} global_step={global_step}",
                flush=True,
            )
        else:
            model = SpecWorldUnifiedReaderArbiter(cfg).to(device)

        n_params = sum(p.numel() for p in model.parameters())
        print(f"[model] SpecWorldUnifiedReaderArbiter params={n_params:,} ({n_params/1e6:.2f}M) device={device}", flush=True)

        # Optimizer (decoupled weight decay, excluding norms/biases/1D calibration scalars)
        decay_p, no_decay_p = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "norm" in name or "bias" in name or "emb" in name:
                no_decay_p.append(p)
            else:
                decay_p.append(p)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_p, "weight_decay": args.weight_decay},
                {"params": no_decay_p, "weight_decay": 0.0},
            ],
            lr=args.lr,
            betas=(0.9, 0.95),
            fused=(device.type == "cuda"),
        )
        if (not args.reset_schedule) and resume_payload is not None and resume_payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])

        ema = ModelEMA(model, decay=args.ema_decay)
        if resume_payload is not None and resume_payload.get("ema_state_dict") is not None:
            ema.shadow = {k: v.float().to(device) for k, v in resume_payload["ema_state_dict"].items()}
        resume_payload = None
        gc.collect()

        _compile_submodules(model, enabled=args.compile)

        # --- Profile mode (Step 2 mandatory real-path qualification!) ---
        if args.profile_steps > 0:
            n_prof = args.profile_steps
            rng = np.random.default_rng(args.seed + 777)
            owners = rng.choice(source.train_indices, size=n_prof * args.batch_size, replace=True, p=source.train_probs)
            stream = PrefetchBatchStream(
                source,
                mol_store,
                spectra,
                sec_mol,
                sec_spec,
                owners,
                batch_size=args.batch_size,
                k_cands=args.k_cands,
                max_scans=args.max_scans,
                max_bag_peaks=args.max_bag_peaks,
                writer_frac=args.writer_frac,
                seed=args.seed + 777,
                workers=n_workers,
                pin_memory=False,
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            wall_ms: list[float] = []
            cuda_ms: list[float] = []
            collate_ms: list[float] = []
            wait_ms: list[float] = []
            edge_retries = 0
            hit_retries = 0
            n_nans = 0
            model.train()
            t_prev = time.perf_counter()
            for step_i, (batch, target, col_ms) in stream:
                t_got = time.perf_counter()
                wait_ms.append((t_got - t_prev) * 1000.0)
                collate_ms.append(col_ms)
                batch = batch.to(device, non_blocking=(device.type == "cuda"))
                target = target.to(device, non_blocking=(device.type == "cuda"))
                do_swap = (step_i % max(1, args.swap_every)) == 0
                swap_perm = torch.roll(torch.arange(batch.cand_valid.shape[0], device=device), shifts=1) if do_swap else None

                if device.type == "cuda":
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                t_s0 = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=(device.type == "cuda"), dtype=amp_dtype):
                    if swap_perm is not None:
                        real, swapped = model(
                            batch,
                            rearrangement_branch=args.profile_rearr,
                            swap_bag_perm=swap_perm,
                        )
                    else:
                        real = model(batch, rearrangement_branch=args.profile_rearr)
                        swapped = None
                    losses = unified_reader_loss(real, batch, target, swapped=swapped)
                    loss = losses["loss"]
                if not torch.isfinite(loss):
                    n_nans += 1
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if device.type == "cuda":
                    ev1.record()
                    torch.cuda.synchronize()
                    cuda_ms.append(float(ev0.elapsed_time(ev1)))
                else:
                    cuda_ms.append((time.perf_counter() - t_s0) * 1000.0)
                wall_ms.append((time.perf_counter() - t_prev) * 1000.0)
                edge_retries += int(real.match_stats.get("edge_overflow_retries", 0))
                hit_retries += int(real.match_stats.get("hit_overflow_retries", 0))
                if step_i in (0, 9, 24, n_prof - 1):
                    print(
                        f"[profile step {step_i+1}/{n_prof}] wall={wall_ms[-1]:.1f}ms cuda={cuda_ms[-1]:.1f}ms "
                        f"wait={wait_ms[-1]:.1f}ms col={col_ms:.1f}ms loss={float(loss.item()):.4f} "
                        f"gen={float(losses['l_gen'].item()):.4f} arb={float(losses['l_arb'].item()):.4f}",
                        flush=True,
                    )
                t_prev = time.perf_counter()

            # Drop first 10 warmup/compile steps for steady-state stats
            warm_sl = slice(min(10, len(wall_ms) // 2), len(wall_ms))
            w_arr = np.array(wall_ms[warm_sl], dtype=np.float64)
            c_arr = np.array(cuda_ms[warm_sl], dtype=np.float64)
            wt_arr = np.array(wait_ms[warm_sl], dtype=np.float64)
            co_arr = np.array(collate_ms[warm_sl], dtype=np.float64)
            dev_share = float(c_arr.sum() / max(w_arr.sum(), 1e-9))
            steps_per_ep = len(source.train_indices) // args.batch_size
            proj_ep_min = float(np.median(w_arr) * steps_per_ep / 60000.0)
            proj_6ep_hr = proj_ep_min * 6.0 / 60.0
            peak_vram = (
                round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
            )
            peak_res = (
                round(torch.cuda.max_memory_reserved(device) / (1024**3), 3) if device.type == "cuda" else 0.0
            )
            rep = {
                "profile_steps": n_prof,
                "warm_steps": int(len(w_arr)),
                "batch_size": args.batch_size,
                "k_cands": args.k_cands,
                "max_scans": args.max_scans,
                "rearrangement_branch": args.profile_rearr,
                "compile": args.compile,
                "workers": n_workers,
                "n_params": n_params,
                "wall_ms_p50": round(float(np.median(w_arr)), 2),
                "wall_ms_p90": round(float(np.percentile(w_arr, 90)), 2),
                "cuda_ms_p50": round(float(np.median(c_arr)), 2),
                "cuda_ms_p90": round(float(np.percentile(c_arr, 90)), 2),
                "wait_ms_p50": round(float(np.median(wt_arr)), 2),
                "collate_ms_p50": round(float(np.median(co_arr)), 2),
                "device_interval_share": round(dev_share, 4),
                "steps_per_epoch": steps_per_ep,
                "proj_epoch_min": round(proj_ep_min, 2),
                "proj_6epochs_gpu_hr": round(proj_6ep_hr, 2),
                "peak_vram_alloc_gib": peak_vram,
                "peak_vram_reserved_gib": peak_res,
                "edge_overflow_retries": edge_retries,
                "hit_overflow_retries": hit_retries,
                "n_nans": n_nans,
                "audit": source.audit,
                "usage": scope.report(),
            }
            (args.out_dir / "profile_report.json").write_text(json.dumps(rep, indent=2) + "\n")
            print(f"[profile DONE] {json.dumps(rep, indent=2)}", flush=True)
            return

        # --- Full 2-Stage Training (Stage 3a -> Stage 3b) ---
        total_epochs = args.stage3a_epochs + args.stage3b_epochs
        raw_steps_per_ep = len(source.train_indices) // args.batch_size
        steps_per_ep = min(raw_steps_per_ep, args.max_steps_per_epoch) if args.max_steps_per_epoch > 0 else raw_steps_per_ep
        total_steps = total_epochs * steps_per_ep
        warmup_steps = max(200, int(0.05 * total_steps))

        # Do NOT hold materialized val batches in RAM during training — stream on-the-fly at epoch end!
        print(f"[val] streaming {min(512, len(source.val_indices))} deterministic internal val owners on-the-fly per epoch", flush=True)

        config_dump = {
            "model": asdict(cfg),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "n_params": n_params,
            "steps_per_epoch": steps_per_ep,
            "total_steps": total_steps,
            "audit": source.audit,
        }
        (args.out_dir / "config.json").write_text(json.dumps(config_dump, indent=2) + "\n")
        ledger_path = args.out_dir / "epoch_ledger.jsonl"

        best_val_mrr = -1.0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_train_start = time.monotonic()

        for ep in range(start_epoch, total_epochs):
            use_rearr = ep >= args.stage3a_epochs
            stage_name = "stage3b_rearr_on" if use_rearr else "stage3a_rearr_off"
            ep_rng = np.random.default_rng(args.seed + ep * 100003)
            # Sample weighted epoch order covering all clean train owners
            owners = ep_rng.choice(
                source.train_indices,
                size=steps_per_ep * args.batch_size,
                replace=True,
                p=source.train_probs,
            )
            ep_start_step = start_step_in_epoch if ep == start_epoch else 0
            stream = PrefetchBatchStream(
                source,
                mol_store,
                spectra,
                sec_mol,
                sec_spec,
                owners,
                batch_size=args.batch_size,
                k_cands=args.k_cands,
                max_scans=args.max_scans,
                max_bag_peaks=args.max_bag_peaks,
                writer_frac=args.writer_frac,
                seed=args.seed + ep * 100003,
                workers=n_workers,
                pin_memory=False,
                start_step=ep_start_step,
            )

            model.train()
            ep_t0 = time.monotonic()
            run_loss = run_gen = run_arb = run_ce = run_swap = run_rsw = 0.0
            n_done_ep = 0
            n_nan_ep = 0
            log_every = 250
            ckpt_every = 4000
            step_times = []

            for step_i, (batch, target, _col_ms) in stream:
                t_s = time.perf_counter()
                lr_now = _cosine_lr(global_step, total_steps, warmup_steps, args.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                batch = batch.to(device, non_blocking=(device.type == "cuda"))
                target = target.to(device, non_blocking=(device.type == "cuda"))
                do_swap = (step_i % max(1, args.swap_every)) == 0
                swap_perm = (
                    torch.roll(torch.arange(batch.cand_valid.shape[0], device=device), shifts=1) if do_swap else None
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=(device.type == "cuda"), dtype=amp_dtype):
                    if swap_perm is not None:
                        real, swapped = model(batch, rearrangement_branch=use_rearr, swap_bag_perm=swap_perm)
                    else:
                        real = model(batch, rearrangement_branch=use_rearr)
                        swapped = None
                    losses = unified_reader_loss(
                        real,
                        batch,
                        target,
                        swapped=swapped,
                        rearr_swap_weight=(0.50 if use_rearr else 0.0),
                    )
                    loss = losses["loss"]

                if not torch.isfinite(loss):
                    n_nan_ep += 1
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ema.update(model, global_step)
                global_step += 1
                n_done_ep += 1

                run_loss += float(loss.item())
                run_gen += float(losses["l_gen"].item())
                run_arb += float(losses["l_arb"].item())
                run_ce += float(losses["l_ce"].item())
                run_swap += float(losses["l_swap"].item())
                run_rsw += float(losses["l_rearr_swap"].item())
                step_times.append((time.perf_counter() - t_s) * 1000.0)

                s1 = step_i + 1
                if s1 in (10, 50, 100) or s1 % log_every == 0 or s1 == steps_per_ep:
                    d_n = float(max(1, n_done_ep))
                    med_ms = float(np.median(step_times[-min(100, len(step_times)):]))
                    vram_g = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                    rss_g, anon_g = _mem_gib()
                    print(
                        f"[ep {ep+1}/{total_epochs} {stage_name} {s1}/{steps_per_ep}] "
                        f"lr={lr_now:.2e} ms={med_ms:.1f} vram={vram_g:.2f}G anon={anon_g:.2f}G rss={rss_g:.2f}G "
                        f"loss={run_loss/d_n:.4f} gen={run_gen/d_n:.4f} arb={run_arb/d_n:.4f} "
                        f"ce={run_ce/d_n:.4f} swap={run_swap/d_n:.4f} rsw={run_rsw/d_n:.4f} nans={n_nan_ep}",
                        flush=True,
                    )
                if s1 % ckpt_every == 0 and s1 < steps_per_ep:
                    raw_mid = getattr(model, "_orig_mod", model)
                    save_unified_reader_checkpoint(
                        args.out_dir / "last.pt",
                        raw_mid,
                        ema_state=ema.state_dict_cpu(),
                        optimizer_state=optimizer.state_dict(),
                        meta={
                            "next_epoch": ep,
                            "next_step_in_epoch": s1,
                            "global_step": global_step,
                            "audit": source.audit,
                        },
                    )
                    print(f"[ckpt] saved mid-epoch last.pt at ep={ep+1} step={s1}/{steps_per_ep}", flush=True)

            ep_wall = time.monotonic() - ep_t0

            # Evaluate EMA model on internal val (streamed cleanly, freed immediately!)
            val_batches = _build_val_batches(
                source,
                mol_store,
                spectra,
                max_val_owners=512,
                batch_size=args.batch_size,
                k_cands=args.k_cands,
                max_scans=args.max_scans,
                max_bag_peaks=args.max_bag_peaks,
            )
            raw_m = getattr(model, "_orig_mod", model)
            eval_model = SpecWorldUnifiedReaderArbiter(cfg).to(device)
            eval_model.load_state_dict({k: v.to(device) for k, v in ema.shadow.items()}, strict=True)
            val_off = _evaluate_internal_val(eval_model, val_batches, device, rearrangement_branch=False, amp_dtype=amp_dtype)
            val_on = (
                _evaluate_internal_val(eval_model, val_batches, device, rearrangement_branch=True, amp_dtype=amp_dtype)
                if use_rearr
                else None
            )
            del eval_model, val_batches
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            active_val = val_on if use_rearr else val_off
            ep_rec = {
                "epoch": ep + 1,
                "stage": stage_name,
                "rearrangement_branch": use_rearr,
                "global_step": global_step,
                "ep_wall_s": round(ep_wall, 1),
                "step_ms_p50": round(float(np.median(step_times)), 2) if step_times else 0.0,
                "train_loss": round(run_loss / max(1, n_done_ep), 4),
                "train_gen": round(run_gen / max(1, n_done_ep), 4),
                "train_arb": round(run_arb / max(1, n_done_ep), 4),
                "train_ce": round(run_ce / max(1, n_done_ep), 4),
                "train_swap": round(run_swap / max(1, n_done_ep), 4),
                "train_rearr_swap": round(run_rsw / max(1, n_done_ep), 4),
                "n_nans": n_nan_ep,
                "val_rearr_off": val_off,
                "val_rearr_on": val_on,
                "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0,
            }
            with ledger_path.open("a") as f:
                f.write(json.dumps(ep_rec) + "\n")
            print(f"[epoch {ep+1} summary] {json.dumps(ep_rec)}", flush=True)

            # Save resumable checkpoint + stage checkpoints
            meta = {
                "next_epoch": ep + 1,
                "next_step_in_epoch": 0,
                "global_step": global_step,
                "epoch_rec": ep_rec,
                "audit": source.audit,
            }
            save_unified_reader_checkpoint(
                args.out_dir / "last.pt",
                raw_m,
                ema_state=ema.state_dict_cpu(),
                optimizer_state=optimizer.state_dict(),
                meta=meta,
            )
            if ep + 1 == args.stage3a_epochs:
                save_unified_reader_checkpoint(
                    args.out_dir / "stage3a_rearr_off.pt",
                    raw_m,
                    ema_state=ema.state_dict_cpu(),
                    meta=meta,
                )
            if ep + 1 == total_epochs:
                save_unified_reader_checkpoint(
                    args.out_dir / "stage3b_rearr_on.pt",
                    raw_m,
                    ema_state=ema.state_dict_cpu(),
                    meta=meta,
                )
            if active_val["val_mrr_arb"] > best_val_mrr:
                best_val_mrr = active_val["val_mrr_arb"]
                save_unified_reader_checkpoint(
                    args.out_dir / "best.pt",
                    raw_m,
                    ema_state=ema.state_dict_cpu(),
                    meta=meta,
                )

        # Final training receipt
        final_receipt = {
            "format": "specworld-unified-reader-train-receipt-v1",
            "total_wall_s": round(time.monotonic() - t_train_start, 1),
            "total_epochs": total_epochs,
            "global_step": global_step,
            "best_val_mrr_arb": best_val_mrr,
            "peak_vram_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0,
            "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved(device) / (1024**3), 3) if device.type == "cuda" else 0.0,
            "audit": source.audit,
            "usage": scope.report(),
        }
        (args.out_dir / "result.json").write_text(json.dumps(final_receipt, indent=2) + "\n")
        print(f"[DONE] {json.dumps(final_receipt, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
