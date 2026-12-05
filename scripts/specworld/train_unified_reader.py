"""Profile and train SpecWorld Unified Shared Spectrum Reader & Exact-Key Arbiter v2 on V4+H2-clean `library_open_v2`.

v2 Upgrades:
  - Self-owned pack (`data/tmp/specworld_unified_reader_v2_20261205/pack/`, NEVER touches `data/tmp/e2e_v3/`
    or sealed `H2`): 306,737 clean owners + COCONUT/LOTUS heavy-NP complexity-matched rivals +
    H2+V4-clean `lists-s3-strict` incumbent-mined/edit bags + H2+V4-clean `writer_hn_pack`.
  - Wider ~8.0M bond-conditioned trunk (`d=192, 6L`), whole-scan latent CE marginalization (`G=5`),
    Forward-v5 censored-floor log-space bilateral absence, domain-blind nonlinear emission, exact
    `[0, pmz+2]` rearrangement quadrature, unconstrained learnable `alpha_lik` (no Head-A chokehold),
    universal + finalist antisymmetric comparison, and reciprocal measured isomer comparison loss.
  - 5090 500W saturation: static fixed-shape buckets (`dynamic=False`), variable `K in {16, 32, 48}`
    with constant candidate budget, mass-matched reciprocal SwapGuard, and ZERO per-step `.item()` syncs!
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import mmap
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

from casmi import cache as casmi_cache  # noqa: E402
from casmi import compile_cache, usage  # noqa: E402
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
    """Compile all transformer blocks and hot per-row/fragment kernels ONCE with `dynamic=True` (zero recompiles!)."""
    if not enabled or not torch.cuda.is_available():
        return
    torch._dynamo.config.cache_size_limit = 64
    for i in range(len(model.graph_trunk.blocks)):
        model.graph_trunk.blocks[i] = torch.compile(model.graph_trunk.blocks[i], dynamic=True)
    for i in range(len(model.peak_trunk.blocks)):
        model.peak_trunk.blocks[i] = torch.compile(model.peak_trunk.blocks[i], dynamic=True)
    for i in range(len(model.arbiter.blocks)):
        model.arbiter.blocks[i] = torch.compile(model.arbiter.blocks[i], dynamic=True)
    # Compile hot elementwise/MLP reductions once for ALL sizes (`dynamic=True` -> 1 Triton kernel each!)
    model.graph_trunk.frag_proj = torch.compile(model.graph_trunk.frag_proj, dynamic=True)
    model.graph_trunk.formula_ctx = torch.compile(model.graph_trunk.formula_ctx, dynamic=True)
    model.chem_emission = torch.compile(model.chem_emission, dynamic=True)
    model._obs_s1_fn = torch.compile(model._obs_s1_fn, dynamic=True)
    model._obs_s2_fn = torch.compile(model._obs_s2_fn, dynamic=True)
    model._obs_s3_fn = torch.compile(model._obs_s3_fn, dynamic=True)
    model._obs_s3_raw_fn = torch.compile(model._obs_s3_raw_fn, dynamic=True)


def _build_step_plan(
    n_owners_total: int,
    *,
    base_batch_size: int,
    k_cands: int,
    var_k: bool,
    seed: int,
    max_steps: int = 0,
) -> list[tuple[int, int, int]]:
    """Precompute `(owner_offset, B_step, K_step)` schedule for one epoch (static `(B, K)` bucket pairs!)."""
    if not var_k:
        n_steps = n_owners_total // base_batch_size
        if max_steps > 0:
            n_steps = min(n_steps, max_steps)
        return [(s * base_batch_size, base_batch_size, k_cands) for s in range(n_steps)]

    # 3 static (B, K) buckets with matched candidate load (~768-1152 cands/step):
    #   K=16: B = base_batch_size (e.g. 48 -> 768 cands)
    #   K=32: B = round_even(base_batch_size * 2 / 3) (e.g. 32 -> 1024 cands)
    #   K=48: B = round_even(base_batch_size / 2) (e.g. 24 -> 1152 cands)
    b16 = max(4, int(base_batch_size))
    b32 = max(4, (int(base_batch_size * 2 // 3) // 2) * 2)
    b48 = max(4, (int(base_batch_size // 2) // 2) * 2)
    buckets = ((b16, 16), (b32, 32), (b48, 48))
    probs = (0.45, 0.35, 0.20)
    rng = np.random.default_rng(seed + 17)

    plan: list[tuple[int, int, int]] = []
    pos = 0
    while pos + b16 <= n_owners_total:
        bi = int(rng.choice(3, p=probs))
        b_s, k_s = buckets[bi]
        if pos + b_s > n_owners_total:
            break
        plan.append((pos, b_s, k_s))
        pos += b_s
        if max_steps > 0 and len(plan) >= max_steps:
            break
    return plan


def _drop_store_mmaps(*stores) -> None:
    """Release cold read-only mmap pages (`MADV_DONTNEED`) so cgroup MemoryHigh never stalls collation."""
    for st in stores:
        if st is None:
            continue
        sub_stores = (st.base, st.extra) if hasattr(st, "base") and hasattr(st, "extra") else (st,)
        for s in sub_stores:
            if s is None:
                continue
            for v in vars(s).values():
                mm = getattr(v, "_mmap", None)
                if mm is not None:
                    with contextlib.suppress(OSError):
                        mm.madvise(mmap.MADV_DONTNEED)


class PrefetchBatchStream:
    """Bounded background thread pool collating static-bucket `UnifiedBatch`es ahead of the GPU."""

    def __init__(
        self,
        source: LibOpen2UnifiedSource,
        mol_store,
        spectra,
        sec_mol,
        sec_spec,
        s3_spec,
        owner_schedule: np.ndarray,
        step_plan: list[tuple[int, int, int]],
        *,
        max_scans: int,
        max_bag_peaks: int,
        recip_frac: float,
        s3_frac: float,
        writer_frac: float,
        static_buckets: bool,
        seed: int,
        workers: int,
        prefetch_batches: int = 4,
        start_step: int = 0,
    ):
        self.source = source
        self.mol_store = mol_store
        self.spectra = spectra
        self.sec_mol = sec_mol
        self.sec_spec = sec_spec
        self.s3_spec = s3_spec
        self.owner_schedule = owner_schedule
        self.step_plan = step_plan
        self.max_scans = max_scans
        self.max_bag_peaks = max_bag_peaks
        self.recip_frac = max(0.0, float(recip_frac))
        self.s3_frac = s3_frac if (s3_spec is not None and source.n_s3_bags > 0) else 0.0
        self.writer_frac = writer_frac if (sec_mol is not None and len(source.writer_bags) > 0) else 0.0
        self.static_buckets = bool(static_buckets)
        self.seed = seed
        self.workers = max(1, workers)
        self.prefetch_batches = max(2, prefetch_batches)
        self.start_step = max(0, int(start_step))
        self._built_count = 0

    def _sample_step_bags(
        self, step_idx: int
    ) -> tuple[list[RawBagSpec], list[tuple[int, int, int, int]], int]:
        rng = np.random.default_rng(self.seed + step_idx * 9973)
        off, b_s, k_s = self.step_plan[step_idx]
        owners = self.owner_schedule[off : off + b_s]
        bags: list[RawBagSpec] = []
        recip_pairs: list[tuple[int, int, int, int]] = []
        # Exact per-draw trigger probabilities matching target bag shares (since recip adds 2 bags at once)
        r_cap = min(self.recip_frac, max(0.0, 1.0 - self.writer_frac - self.s3_frac))
        denom = max(1e-6, 1.0 - 0.5 * r_cap)
        p_w = self.writer_frac / denom
        p_s = self.s3_frac / denom
        p_r = (0.5 * r_cap) / denom

        i = 0
        n_own_arr = len(owners)
        while len(bags) < b_s:
            oi = int(owners[i % n_own_arr])
            i += 1
            rem = b_s - len(bags)
            u = float(rng.random())
            if p_w > 0.0 and u < p_w:
                bags.append(self.source.sample_writer_hn_bag(rng, k_cands=k_s, max_scans=self.max_scans))
            elif p_s > 0.0 and u < p_w + p_s:
                bags.append(self.source.sample_s3_incumbent_bag(rng, k_cands=k_s, max_scans=self.max_scans))
            elif p_r > 0.0 and rem >= 2 and u < p_w + p_s + p_r:
                pair = self.source.sample_reciprocal_pair(oi, rng, k_cands=k_s, max_scans=self.max_scans)
                if pair is not None:
                    bag_a, bag_b, slot_a, slot_b = pair
                    bi_a = len(bags)
                    bi_b = bi_a + 1
                    bags.append(bag_a)
                    bags.append(bag_b)
                    recip_pairs.append((bi_a, bi_b, slot_a, slot_b))
                    i += 1  # consume 2 owner slots to keep epoch scan rate aligned
                    continue
                bags.append(self.source.sample_bag(oi, rng, k_cands=k_s, max_scans=self.max_scans))
            else:
                bags.append(self.source.sample_bag(oi, rng, k_cands=k_s, max_scans=self.max_scans))
        return bags, recip_pairs, k_s

    def _build_from_bags(
        self,
        bags: list[RawBagSpec],
        recip_pairs: list[tuple[int, int, int, int]],
        k_s: int,
    ) -> tuple[UnifiedBatch, torch.Tensor, float, dict[str, float]]:
        t0 = time.perf_counter()
        batch, target = collate_unified_bags(
            bags,
            self.mol_store,
            self.spectra,
            secondary_mol_store=self.sec_mol,
            secondary_spectra=self.sec_spec,
            s3_spectra=self.s3_spec,
            max_bag_peaks=self.max_bag_peaks,
            static_k=k_s,
            static_buckets=self.static_buckets,
            recip_pairs=recip_pairs,
        )
        self._built_count += 1
        if self._built_count % 15 == 0:
            _drop_store_mmaps(self.mol_store, self.spectra, self.sec_mol, self.sec_spec, self.s3_spec)
        casmi_cache.release_random()
        n_s3 = sum(1 for bg in bags if bg.store_tag == 2)
        n_wr = sum(1 for bg in bags if bg.store_tag == 1)
        n_out = int((target >= k_s).sum().item())
        # Compute real mass-matched swap precursor delta for batch audit
        b_pmz = batch.scan_pmz[batch.bag_scan_off[:-1].clamp(0, max(0, batch.scan_pmz.shape[0] - 1))].numpy()
        sp = batch.swap_bag_perm.numpy() if batch.swap_bag_perm is not None else np.arange(len(bags))
        swap_med_dmz = float(np.median(np.abs(b_pmz - b_pmz[sp]))) if len(b_pmz) >= 2 else 0.0
        meta = {
            "n_bags": float(len(bags)),
            "k_step": float(k_s),
            "n_recip_pairs": float(len(recip_pairs)),
            "n_s3": float(n_s3),
            "n_writer": float(n_wr),
            "n_outside": float(n_out),
            "m_padded": float(batch.atom_mask.shape[0]),
            "m_real": float(batch.atom_mask.any(dim=-1).sum().item()),
            "swap_med_dmz": swap_med_dmz,
        }
        return batch, target, (time.perf_counter() - t0) * 1000.0, meta

    def __iter__(self):
        n_steps = len(self.step_plan)
        if n_steps == 0 or self.start_step >= n_steps:
            return
        q: Queue = Queue(maxsize=self.prefetch_batches)
        stop = Event()
        ahead = 3

        def producer():
            try:
                sampled_cache: dict[int, tuple[list[RawBagSpec], list[tuple[int, int, int, int]], int]] = {}

                def _prime_readahead(s_idx: int) -> None:
                    if s_idx >= n_steps or s_idx in sampled_cache:
                        return
                    bgs, rps, k_s = self._sample_step_bags(s_idx)
                    sampled_cache[s_idx] = (bgs, rps, k_s)
                    prim = [r for bg in bgs if bg.store_tag in (0, 2) for r in bg.cand_rows]
                    if prim and hasattr(self.mol_store, "read_ahead"):
                        self.mol_store.read_ahead(prim)

                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    for s_pre in range(self.start_step, min(n_steps, self.start_step + ahead + self.prefetch_batches)):
                        _prime_readahead(s_pre)
                    pending = []
                    next_s = self.start_step
                    while next_s < min(n_steps, self.start_step + self.prefetch_batches + self.workers):
                        _prime_readahead(next_s)
                        bgs_i, rps_i, k_i = sampled_cache.pop(next_s)
                        pending.append((next_s, pool.submit(self._build_from_bags, bgs_i, rps_i, k_i)))
                        next_s += 1
                    while pending and not stop.is_set():
                        s_i, fut = pending.pop(0)
                        item = fut.result()
                        if next_s < n_steps and not stop.is_set():
                            _prime_readahead(next_s + ahead)
                            _prime_readahead(next_s)
                            bgs_n, rps_n, k_n = sampled_cache.pop(next_s)
                            pending.append((next_s, pool.submit(self._build_from_bags, bgs_n, rps_n, k_n)))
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
        s_list, v_list = [], []
        for k, v in raw.state_dict().items():
            ck = k.replace("._orig_mod.", ".").replace("_orig_mod.", "")
            if v.is_floating_point():
                s_list.append(self.shadow[ck])
                v_list.append(v.detach().float())
            else:
                self.shadow[ck].copy_(v.detach())
        if s_list:
            torch._foreach_mul_(s_list, eff_decay)
            torch._foreach_add_(s_list, v_list, alpha=one_minus)

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.cpu() for k, v in self.shadow.items()}


def _build_val_batches(
    source: LibOpen2UnifiedSource,
    mol_store,
    spectra,
    *,
    max_val_owners: int = 512,
    batch_size: int = 16,
    k_cands: int = 32,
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
    sum_slm = 0.0
    sum_rshare = 0.0
    sum_rdelta = 0.0

    for batch, target in val_batches:
        bg = batch.to(device, non_blocking=device.type == "cuda")
        tg = target.to(device, non_blocking=device.type == "cuda")
        with torch.amp.autocast(device.type, enabled=device.type == "cuda", dtype=amp_dtype):
            out = model(bg, rearrangement_branch=rearrangement_branch, apply_training_dropout=False)

        lik = out.likelihood_score.float().cpu().numpy()
        arb = out.arbiter_logit.float().cpu().numpy()
        expl = out.observed_support.float().cpu().numpy()
        slm = out.smooth_log_m.float().cpu().numpy()
        rsh = out.rearr_share.float().cpu().numpy()
        rdel = out.rearr_delta.float().cpu().numpy()
        cval = bg.cand_valid.cpu().numpy()
        tg_np = tg.cpu().numpy()
        b_cnt, k_cnt = lik.shape
        for i in range(b_cnt):
            ti = int(tg_np[i])
            if not (0 <= ti < k_cnt) or not bool(cval[i, ti]):
                continue
            vm = cval[i]
            n_bags += 1
            sum_nll += float(-lik[i, ti])
            sum_expl += float(expl[i, ti])
            sum_slm += float(slm[i, ti])
            sum_rshare += float(rsh[i, ti])
            sum_rdelta += float(rdel[i, ti])
            l_gt = int((lik[i][vm] > lik[i, ti]).sum())
            a_gt = int((arb[i][vm] > arb[i, ti]).sum())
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
        "val_smooth_log_m": round(sum_slm / denom, 4),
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
    ap.add_argument("--batch-size", type=int, default=48, help="Base batch size at K=16 (scales down for K=32/48 under --var-k)")
    ap.add_argument("--k-cands", type=int, default=16, help="Fixed K when --no-var-k")
    ap.add_argument("--var-k", action=argparse.BooleanOptionalAction, default=True, help="Train on static K in {16, 32, 48}")
    ap.add_argument("--static-buckets", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-scans", type=int, default=2, help="Max scans per training bag in Stage 3a (Stage 3b uses --stage3b-max-scans)")
    ap.add_argument("--stage3b-max-scans", type=int, default=3, help="Max scans per training bag in Stage 3b")
    ap.add_argument("--max-bag-peaks", type=int, default=256)
    ap.add_argument("--recip-frac", type=float, default=0.40, help="Target bag share in reciprocal measured same-formula isomer pairs")
    ap.add_argument("--s3-frac", type=float, default=0.30, help="Fraction of incumbent-mined + edit lists-s3-strict bags")
    ap.add_argument("--writer-frac", type=float, default=0.08, help="Fraction of neural-writer hard-negative bags")
    ap.add_argument("--stage3a-epochs", type=int, default=3)
    ap.add_argument("--stage3b-epochs", type=int, default=2)
    ap.add_argument("--stop-after-epoch", type=int, default=0, help="If >0, stop cleanly after completing this 1-based epoch (preserving full cosine schedule for resume)")
    ap.add_argument("--max-steps-per-epoch", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--weight-decay", type=float, default=0.03)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--swap-every", type=int, default=2, help="Run mass-matched reciprocal SwapGuard pass every N steps")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--profile-steps", type=int, default=0)
    ap.add_argument("--profile-rearr", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--reset-schedule", action="store_true")
    ap.add_argument("--seed", type=int, default=20261205)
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
        mol_store, spectra, sec_mol, sec_spec, s3_spec = source.open_stores()
        init_s = time.monotonic() - t_init0
        print(f"[init] loaded clean v2 source in {init_s:.2f}s | audit={json.dumps(source.audit)}", flush=True)

        cfg = UnifiedReaderConfig()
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
        print(f"[model] SpecWorldUnifiedReaderArbiter v2 params={n_params:,} ({n_params/1e6:.2f}M) device={device}", flush=True)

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

        # --- Profile mode (Step 2 mandatory 50-step real-path qualification!) ---
        if args.profile_steps > 0:
            n_prof = args.profile_steps
            rng = np.random.default_rng(args.seed + 777)
            owners = rng.choice(
                source.train_indices,
                size=n_prof * max(args.batch_size, 48) + 64,
                replace=True,
                p=source.train_probs,
            )
            step_plan = _build_step_plan(
                len(owners),
                base_batch_size=args.batch_size,
                k_cands=args.k_cands,
                var_k=args.var_k,
                seed=args.seed + 777,
                max_steps=n_prof,
            )
            stream = PrefetchBatchStream(
                source,
                mol_store,
                spectra,
                sec_mol,
                sec_spec,
                s3_spec,
                owners,
                step_plan,
                max_scans=(args.stage3b_max_scans if args.profile_rearr else args.max_scans),
                max_bag_peaks=args.max_bag_peaks,
                recip_frac=args.recip_frac,
                s3_frac=args.s3_frac,
                writer_frac=args.writer_frac,
                static_buckets=args.static_buckets,
                seed=args.seed + 777,
                workers=n_workers,
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            wall_ms: list[float] = []
            cuda_ms: list[float] = []
            collate_ms: list[float] = []
            wait_ms: list[float] = []
            step_owners: list[int] = []
            k_counts: dict[int, int] = {}
            tot_recip_pairs = 0
            tot_s3 = 0
            tot_wr = 0
            tot_out = 0
            tot_bags = 0
            swap_dmz_list: list[float] = []
            m_real_list: list[float] = []
            m_pad_list: list[float] = []
            recip_loss_list: list[float] = []
            edge_retries = 0
            hit_retries = 0
            acc_nans = torch.zeros((), device=device, dtype=torch.int64)
            model.train()
            t_prev = time.perf_counter()
            for step_i, (batch, target, col_ms, bmeta) in stream:
                n_own_b = int(bmeta["n_bags"])
                k_step_i = int(bmeta["k_step"])
                k_counts[k_step_i] = k_counts.get(k_step_i, 0) + 1
                tot_recip_pairs += int(bmeta["n_recip_pairs"])
                tot_s3 += int(bmeta["n_s3"])
                tot_wr += int(bmeta["n_writer"])
                tot_out += int(bmeta["n_outside"])
                tot_bags += n_own_b
                swap_dmz_list.append(float(bmeta["swap_med_dmz"]))
                m_real_list.append(float(bmeta["m_real"]))
                m_pad_list.append(float(bmeta["m_padded"]))

                t_got = time.perf_counter()
                wait_ms.append((t_got - t_prev) * 1000.0)
                collate_ms.append(col_ms)
                step_owners.append(n_own_b)
                batch = batch.to(device, non_blocking=(device.type == "cuda"))
                target = target.to(device, non_blocking=(device.type == "cuda"))
                do_swap = (step_i % max(1, args.swap_every)) == 0
                swap_perm = batch.swap_bag_perm if do_swap else None

                if device.type == "cuda":
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                t_s0 = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=(device.type == "cuda"), dtype=amp_dtype):
                    if swap_perm is not None:
                        real, swapped = model(batch, rearrangement_branch=args.profile_rearr, swap_bag_perm=swap_perm)
                    else:
                        real = model(batch, rearrangement_branch=args.profile_rearr)
                        swapped = None
                    losses = unified_reader_loss(
                        real,
                        batch,
                        target,
                        swapped=swapped,
                        rearr_swap_weight=(0.50 if args.profile_rearr else 0.0),
                    )
                    loss = losses["loss"]
                acc_nans += (~torch.isfinite(loss)).long()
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
                recip_loss_list.append(float(losses["l_recip"].item()))
                edge_retries += int(real.match_stats.get("edge_overflow_retries", 0))
                hit_retries += int(real.match_stats.get("hit_overflow_retries", 0))
                if step_i in (0, 9, 24, n_prof - 1):
                    rss_g, anon_g = _mem_gib()
                    print(
                        f"[profile step {step_i+1}/{n_prof}] B={n_own_b} K={batch.cand_valid.shape[1]} "
                        f"rp={int(bmeta['n_recip_pairs'])} s3={int(bmeta['n_s3'])} wr={int(bmeta['n_writer'])} "
                        f"wall={wall_ms[-1]:.1f}ms cuda={cuda_ms[-1]:.1f}ms wait={wait_ms[-1]:.1f}ms "
                        f"col={col_ms:.1f}ms anon={anon_g:.2f}G loss={float(loss.item()):.4f} "
                        f"gen={float(losses['l_gen'].item()):.4f} arb={float(losses['l_arb'].item()):.4f} "
                        f"recip={recip_loss_list[-1]:.4f}",
                        flush=True,
                    )
                t_prev = time.perf_counter()

            warm_start = min(15, len(wall_ms) // 2)
            w_arr = np.array(wall_ms[warm_start:], dtype=np.float64)
            c_arr = np.array(cuda_ms[warm_start:], dtype=np.float64)
            wt_arr = np.array(wait_ms[warm_start:], dtype=np.float64)
            co_arr = np.array(collate_ms[warm_start:], dtype=np.float64)
            o_arr = np.array(step_owners[warm_start:], dtype=np.float64)
            owners_per_sec = float(o_arr.sum() / max(w_arr.sum() / 1000.0, 1e-9))
            dev_share = float(c_arr.sum() / max(w_arr.sum(), 1e-9))
            proj_ep_min = float(len(source.train_indices) / max(owners_per_sec, 1e-6) / 60.0)
            proj_5ep_hr = proj_ep_min * 5.0 / 60.0
            peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
            peak_res = round(torch.cuda.max_memory_reserved(device) / (1024**3), 3) if device.type == "cuda" else 0.0
            raw_m_p = getattr(model, "_orig_mod", model)
            rep = {
                "profile_steps": n_prof,
                "warm_steps": int(len(w_arr)),
                "base_batch_size": args.batch_size,
                "var_k": args.var_k,
                "static_buckets": args.static_buckets,
                "swap_every": args.swap_every,
                "rearrangement_branch": args.profile_rearr,
                "compile": args.compile,
                "workers": n_workers,
                "n_params": n_params,
                "owners_per_sec": round(owners_per_sec, 1),
                "wall_ms_p50": round(float(np.median(w_arr)), 2),
                "wall_ms_p90": round(float(np.percentile(w_arr, 90)), 2),
                "cuda_ms_p50": round(float(np.median(c_arr)), 2),
                "cuda_ms_p90": round(float(np.percentile(c_arr, 90)), 2),
                "wait_ms_p50": round(float(np.median(wt_arr)), 2),
                "collate_ms_p50": round(float(np.median(co_arr)), 2),
                "device_interval_share": round(dev_share, 4),
                "proj_epoch_min": round(proj_ep_min, 2),
                "proj_5epochs_gpu_hr": round(proj_5ep_hr, 2),
                "peak_vram_alloc_gib": peak_vram,
                "peak_vram_reserved_gib": peak_res,
                "edge_overflow_retries": edge_retries,
                "hit_overflow_retries": hit_retries,
                "n_nans": int(acc_nans.item()),
                "real_batch_audit": {
                    "k_bucket_step_counts": {str(k): v for k, v in sorted(k_counts.items())},
                    "total_bags": tot_bags,
                    "total_recip_pairs": tot_recip_pairs,
                    "recip_bag_share": round(2.0 * tot_recip_pairs / max(1, tot_bags), 4),
                    "s3_bag_share": round(tot_s3 / max(1, tot_bags), 4),
                    "writer_bag_share": round(tot_wr / max(1, tot_bags), 4),
                    "outside_bag_share": round(tot_out / max(1, tot_bags), 4),
                    "mean_m_real": round(float(np.mean(m_real_list)), 1),
                    "mean_m_padded": round(float(np.mean(m_pad_list)), 1),
                    "swap_med_dmz_p50": round(float(np.median(swap_dmz_list)), 3),
                    "swap_med_dmz_p90": round(float(np.percentile(swap_dmz_list, 90)), 3),
                    "mean_l_recip": round(float(np.mean(recip_loss_list)), 4),
                    "alpha_lik_final": round(float(raw_m_p.arbiter.effective_alpha_lik.item()), 4),
                },
                "audit": source.audit,
                "usage": scope.report(),
            }
            (args.out_dir / "profile_report.json").write_text(json.dumps(rep, indent=2) + "\n")
            print(f"[profile DONE] {json.dumps(rep, indent=2)}", flush=True)
            return

        # --- Full 2-Stage Training (Stage 3a rearr OFF -> Stage 3b rearr ON) ---
        total_epochs = args.stage3a_epochs + args.stage3b_epochs
        # Estimate total steps accurately across variable-K schedule
        sample_plan = _build_step_plan(
            len(source.train_indices),
            base_batch_size=args.batch_size,
            k_cands=args.k_cands,
            var_k=args.var_k,
            seed=args.seed,
            max_steps=args.max_steps_per_epoch,
        )
        est_steps_per_ep = len(sample_plan)
        total_steps = total_epochs * est_steps_per_ep
        warmup_steps = max(150, int(0.05 * total_steps))

        config_dump = {
            "model": asdict(cfg),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "n_params": n_params,
            "est_steps_per_epoch": est_steps_per_ep,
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
            owners = ep_rng.choice(
                source.train_indices,
                size=len(source.train_indices),
                replace=True,
                p=source.train_probs,
            )
            step_plan = _build_step_plan(
                len(owners),
                base_batch_size=args.batch_size,
                k_cands=args.k_cands,
                var_k=args.var_k,
                seed=args.seed + ep * 100003,
                max_steps=args.max_steps_per_epoch,
            )
            steps_per_ep = len(step_plan)
            ep_start_step = start_step_in_epoch if ep == start_epoch else 0
            stream = PrefetchBatchStream(
                source,
                mol_store,
                spectra,
                sec_mol,
                sec_spec,
                s3_spec,
                owners,
                step_plan,
                max_scans=(args.stage3b_max_scans if use_rearr else args.max_scans),
                max_bag_peaks=args.max_bag_peaks,
                recip_frac=args.recip_frac,
                s3_frac=args.s3_frac,
                writer_frac=args.writer_frac,
                static_buckets=args.static_buckets,
                seed=args.seed + ep * 100003,
                workers=n_workers,
                start_step=ep_start_step,
            )

            model.train()
            ep_t0 = time.monotonic()
            # ZERO per-step `.item()` syncs: accumulate all 8 scalars on GPU and copy ONCE per log window!
            acc_gpu = torch.zeros(8, device=device, dtype=torch.float64)
            win_owners = 0
            win_t0 = time.monotonic()
            n_done_ep = 0
            log_every = 150
            ckpt_every = 2000

            for step_i, (batch, target, _col_ms, bmeta) in stream:
                n_own_b = int(bmeta["n_bags"])
                lr_now = _cosine_lr(global_step, max(total_steps, global_step + 1), warmup_steps, args.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                batch = batch.to(device, non_blocking=(device.type == "cuda"))
                target = target.to(device, non_blocking=(device.type == "cuda"))
                do_swap = (step_i % max(1, args.swap_every)) == 0
                swap_perm = batch.swap_bag_perm if do_swap else None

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

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ema.update(model, global_step)
                global_step += 1
                n_done_ep += 1
                win_owners += n_own_b

                # On-device scalar accumulation (ZERO host sync!)
                with torch.no_grad():
                    acc_gpu[0] += loss.detach().double()
                    acc_gpu[1] += losses["l_gen"].double()
                    acc_gpu[2] += losses["l_arb"].double()
                    acc_gpu[3] += losses["l_recip"].double()
                    acc_gpu[4] += losses["l_ce"].double()
                    acc_gpu[5] += losses["l_swap"].double()
                    acc_gpu[6] += losses["l_rearr_swap"].double()
                    acc_gpu[7] += (~torch.isfinite(loss.detach())).double()

                s1 = step_i + 1
                if s1 in (25, 75) or s1 % log_every == 0 or s1 == steps_per_ep:
                    vals = acc_gpu.cpu().tolist()
                    d_n = float(max(1, n_done_ep))
                    dt_win = max(time.monotonic() - win_t0, 1e-6)
                    ops = win_owners / dt_win
                    vram_g = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                    rss_g, anon_g = _mem_gib()
                    raw_m_log = getattr(model, "_orig_mod", model)
                    alpha_v = float(raw_m_log.arbiter.effective_alpha_lik.item())
                    print(
                        f"[ep {ep+1}/{total_epochs} {stage_name} {s1}/{steps_per_ep}] "
                        f"lr={lr_now:.2e} own/s={ops:.1f} vram={vram_g:.2f}G anon={anon_g:.2f}G rss={rss_g:.2f}G "
                        f"alpha={alpha_v:.2f} loss={vals[0]/d_n:.4f} gen={vals[1]/d_n:.4f} arb={vals[2]/d_n:.4f} "
                        f"recip={vals[3]/d_n:.4f} ce={vals[4]/d_n:.4f} swap={vals[5]/d_n:.4f} rsw={vals[6]/d_n:.4f} "
                        f"nans={int(vals[7])}",
                        flush=True,
                    )
                    if int(vals[7]) > 0:
                        raise RuntimeError(f"NaN detected during training at ep={ep+1} step={s1}!")
                    win_owners = 0
                    win_t0 = time.monotonic()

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
            ep_vals = acc_gpu.cpu().tolist()
            d_n = float(max(1, n_done_ep))

            # Evaluate EMA model on formula-disjoint K=32 internal val
            val_batches = _build_val_batches(
                source,
                mol_store,
                spectra,
                max_val_owners=512,
                batch_size=16,
                k_cands=32,
                max_scans=args.max_scans,
                max_bag_peaks=args.max_bag_peaks,
            )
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
                "owners_per_sec": round(len(owners) / max(ep_wall, 1e-6), 1),
                "train_loss": round(ep_vals[0] / d_n, 4),
                "train_gen": round(ep_vals[1] / d_n, 4),
                "train_arb": round(ep_vals[2] / d_n, 4),
                "train_recip": round(ep_vals[3] / d_n, 4),
                "train_ce": round(ep_vals[4] / d_n, 4),
                "train_swap": round(ep_vals[5] / d_n, 4),
                "train_rearr_swap": round(ep_vals[6] / d_n, 4),
                "n_nans": int(ep_vals[7]),
                "val_rearr_off": val_off,
                "val_rearr_on": val_on,
                "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0,
            }
            with ledger_path.open("a") as f:
                f.write(json.dumps(ep_rec) + "\n")
            print(f"[epoch {ep+1} DONE] {json.dumps(ep_rec)}", flush=True)

            raw_m = getattr(model, "_orig_mod", model)
            ckpt_meta = {
                "next_epoch": ep + 1,
                "next_step_in_epoch": 0,
                "global_step": global_step,
                "stage": stage_name,
                "rearrangement_branch": use_rearr,
                "epoch_record": ep_rec,
                "audit": source.audit,
            }
            save_unified_reader_checkpoint(
                args.out_dir / "last.pt",
                raw_m,
                ema_state=ema.state_dict_cpu(),
                optimizer_state=optimizer.state_dict(),
                meta=ckpt_meta,
            )
            if ep + 1 == args.stage3a_epochs:
                save_unified_reader_checkpoint(
                    args.out_dir / "stage3a_rearr_off.pt",
                    raw_m,
                    ema_state=ema.state_dict_cpu(),
                    meta=ckpt_meta,
                )
            cur_mrr = float(active_val["val_mrr_arb"])
            if cur_mrr >= best_val_mrr or (use_rearr and ep == args.stage3a_epochs):
                best_val_mrr = max(best_val_mrr, cur_mrr)
                save_unified_reader_checkpoint(
                    args.out_dir / "best.pt",
                    raw_m,
                    ema_state=ema.state_dict_cpu(),
                    meta=ckpt_meta,
                )
            if args.stop_after_epoch > 0 and (ep + 1) >= args.stop_after_epoch:
                print(f"[stop-after-epoch] stopping cleanly after epoch {ep+1}/{total_epochs} (resume via last.pt)", flush=True)
                break

        summary = {
            "total_wall_s": round(time.monotonic() - t_train_start, 1),
            "global_step": global_step,
            "best_val_mrr_arb": best_val_mrr,
            "n_params": n_params,
            "audit": source.audit,
            "usage": scope.report(),
        }
        (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[TRAIN DONE] {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
