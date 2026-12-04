"""Part 3: 5-Min AF-Style Flipped Self-Distillation Throughput Audit for Frozen `Forward-v5-10xData-ZeroCE`.

Measures exact RTX 5090 throughput (structures/sec, spectra/sec, peak VRAM, GPU-hours for
500k structures / 1.5M spectra and 3.0M dual-polarity spectra) of frozen
`Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_fixed.pt`) simulating
`timsTOF 20/40/60 eV` `[M+H]+` and `[M-H]-` spectra on strictly V4-clean COCONUT+LOTUS NPs!

Key architectural optimization measured directly:
  - `MoleculeEncoder` (6L Graphormer) + `FragmentEncoding` + `2L FragmentCascadeBlock` are
    100% adduct-independent and energy-independent -> run ONCE per molecule (`trunk-once`),
    then decode all `(adduct x 3 CEs [20, 40, 60 eV])` in batched FiLM passes + `obs.transmission`
    + exact `item_mz` + Top-64 peak selection per spectrum!

Strict compliance: ZERO NIST, ZERO `pc_sids` column touched, strict V4 zero-exposure
(`_build_strict_v4_blocked`), NEVER touches sealed `H2`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.compile_cache import grant
from casmi.data.domains import DOMAINS
from casmi.e2s.gpumatch import columns, expand, item_mz
from casmi.e2s.kpack import (
    Costs,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
    pack_instances,
    pack_store,
)
from casmi.forward.data import ITEMS
from casmi.forward.model import INDEX_FIELDS
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config, safe_row_lse, segment_lse_2d
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import MAX_CE_VALUES
from casmi.specuni.data import ROOT
from casmi.specuni.train import _enable_cuda_fast_math
from casmi.specworld.data import check_unsealed

DEFAULT_FWD5_DIR = Path("runs/forward/v5_10x_zeroce")
TIMSTOF_DOMAIN_ID = DOMAINS.index("timstof")
CE_GRID = (20.0, 40.0, 60.0)
PROTON_MASS = 1.007276466621


def _sample_v4_clean_coconut_lotus(n_sample: int, seed: int = 20261203) -> tuple[list[str], dict[str, Any]]:
    """Sample `n_sample` strictly V4-clean COCONUT+LOTUS NPs (ZERO `pc_sids`, ZERO eval/V4/H2 keys)."""
    from casmi.treecross.bienc import _build_strict_v4_blocked

    blocked_keys, _, _, _, blk_receipt = _build_strict_v4_blocked(ROOT)
    # Read ONLY allowed columns (explicitly NEVER reading `pc_sids`)
    st_path = check_unsealed(ROOT / "data/db/structures.parquet")
    df = (
        pl.scan_parquet(st_path)
        .select("ik14", "smiles", "mono", "in_coconut", "in_lotus")
        .filter((pl.col("in_coconut") | pl.col("in_lotus")) & pl.col("mono").is_between(100.0, 1200.0))
        .collect()
    )
    n_total_cl = df.height
    clean = df.filter(~pl.col("ik14").is_in(list(blocked_keys)))
    n_clean_cl = clean.height

    # Also check how many of ALL V4-clean COCONUT+LOTUS NPs are already in persistent mol_cache()
    mc = mol_cache()
    sample_df = clean.sample(n=min(n_sample, n_clean_cl), seed=seed)
    smis = sample_df["smiles"].to_list()
    found_df = mc.found(pl.Series("smiles", smis, dtype=pl.String))
    cached_frac = float(found_df.height) / float(max(1, len(smis)))

    stats = {
        "total_coconut_lotus_100_1200da": int(n_total_cl),
        "v4_clean_coconut_lotus": int(n_clean_cl),
        "v4_blocked_removed": int(n_total_cl - n_clean_cl),
        "sample_size": len(smis),
        "sample_already_in_mol_cache_frac": round(cached_frac, 4),
        "v4_receipt": blk_receipt,
    }
    return smis, stats


def _make_dummy_spectra(adducts: list[str], mono_masses: np.ndarray, adduct_names: tuple[str, ...]) -> PackedSpectra:
    """Create a tiny zero-peak `PackedSpectra` holding `(timsTOF, 20/40/60 eV)` conditions per `(mol, adduct)`."""
    n_m = len(mono_masses)
    n_a = len(adduct_names)
    S = n_m * n_a
    add_to_id = {a: i for i, a in enumerate(adducts)}

    adduct_id = np.empty(S, dtype=np.int16)
    charge = np.empty(S, dtype=np.int8)
    carrier_mass = np.empty(S, dtype=np.float64)
    carrier_h = np.empty(S, dtype=np.int8)
    pmz = np.empty(S, dtype=np.float64)
    ce = np.full((S, MAX_CE_VALUES), np.nan, dtype=np.float32)
    ce[:, 0] = CE_GRID[0]
    ce[:, 1] = CE_GRID[1]
    ce[:, 2] = CE_GRID[2]

    for ai, aname in enumerate(adduct_names):
        sl = slice(ai * n_m, (ai + 1) * n_m)
        adduct_id[sl] = add_to_id[aname]
        if aname == "[M+H]+":
            charge[sl] = 1
            carrier_mass[sl] = PROTON_MASS
            carrier_h[sl] = 1
            pmz[sl] = mono_masses + PROTON_MASS
        elif aname == "[M-H]-":
            charge[sl] = -1
            carrier_mass[sl] = -PROTON_MASS
            carrier_h[sl] = -1
            pmz[sl] = mono_masses - PROTON_MASS
        else:
            raise ValueError(f"Unsupported adduct {aname}")

    return PackedSpectra(
        mz=np.zeros(0, dtype=np.float64),
        w=np.zeros(0, dtype=np.float32),
        off=np.zeros(S + 1, dtype=np.int64),
        feat=None,
        adduct_id=adduct_id,
        lib_id=np.zeros(S, dtype=np.int16),
        domain_id=np.full(S, TIMSTOF_DOMAIN_ID, dtype=np.int16),
        ce=ce,
        precursor_mz=pmz,
        charge=charge,
        carrier_mass=carrier_mass,
        carrier_h=carrier_h,
        kept=np.ones(S, dtype=np.bool_),
    )


@torch.inference_mode()
def _simulate_batch_trunk_once(
    model: ForwardPhysicsV5,
    raw: dict[str, torch.Tensor],
    shape,
    *,
    top_k: int = 64,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run trunk-once `Forward-v5` simulation returning `(top_mz (S, K_E, top_k), top_prob (S, K_E, top_k))`.

    `raw` packs `M` unique molecules paired with `n_adducts` spectra per molecule (total `S_valid`
    instances, each carrying `K_E = 3` energies `[20, 40, 60] eV`).
    The Graphormer + FragmentCascade trunk runs STRICTLY ONCE per unique molecule!
    """
    dev = raw["n"].device
    batch, physical = expand(raw, shape)
    indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
    row_spec = indexed["row_spec"]
    R = int(row_spec.shape[0])
    S = int(indexed["spec_valid"].shape[0])

    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
        # Calibrate [20, 40, 60] eV for timsTOF
        with torch.autocast(dev.type, enabled=False):
            ce_eff, live, _log_pi, has_ce = model.obs.calibrate_ce(
                indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
            )
        # Trunk runs ONCE per unique molecule; evaluates all 3 CEs for all (mol, adduct) pairs!
        row_logits_k, _glob, _cond = model.chem_energy_logits(indexed, ce_eff, has_ce, presorted=True)

    # Apply smooth 4-DOF timsTOF transmission and compute normalized probabilities per (spec, energy k)
    with torch.autocast(dev.type, enabled=False):
        K_E = int(row_logits_k.shape[0])
        trans = model.obs.transmission(
            physical["row_mass"], physical["spec_pmz"], row_spec, indexed["domain_id"], presorted=True
        )
        # Compute per-(spec, k) partition function Z(s, k) over all finite items
        fin = torch.isfinite(row_logits_k)
        lk = torch.where(fin, row_logits_k.float(), torch.zeros_like(row_logits_k, dtype=torch.float32)) + trans[None, :, None]
        row_lse_k = safe_row_lse(lk, fin)  # (K_E, R)
        spec_z = segment_lse_2d(row_lse_k.transpose(0, 1), row_spec, S, presorted=True, all_finite=False)  # (S, K_E)
        z_safe = torch.where(torch.isfinite(spec_z), spec_z, torch.zeros_like(spec_z))
        # Normalized item probabilities: (K_E, R, ITEMS)
        log_p_k = torch.where(fin, lk - z_safe[row_spec].transpose(0, 1)[:, :, None], -torch.inf)
        # Compute exact ion m/z for every (row, item)
        shift, loss, k_col = columns(dev)
        mz_ri = item_mz(
            physical["row_mass"][:, None].double(),
            physical["spec_charge"][row_spec][:, None].double(),
            physical["spec_carrier_mass"][row_spec][:, None].double(),
            shift[None, :],
            loss[None, :],
            k_col[None, :],
        )  # (R, ITEMS) float64

        # Fast per-spectrum top-K selection by thresholding / sorting per batch (measures realistic selector cost)
        # Pack (R, ITEMS) per spectrum into compact max_r_per_s grid for vectorized torch.topk!
        counts = torch.bincount(row_spec, minlength=S)
        max_r = int(counts[:-1].max().item()) if S > 1 else int(counts.max().item())
        max_r = max(1, max_r)
        # Exclude dummy padding spec S-1
        n_real_s = max(1, S - 1)
        # Gather dense (n_real_s, max_r) row indices
        r_start = torch.cumsum(counts, dim=0) - counts
        local_r = torch.arange(max_r, device=dev)[None, :]  # (1, max_r)
        r_valid = local_r < counts[:n_real_s, None]
        r_idx = (r_start[:n_real_s, None] + local_r).clamp(0, R - 1)

        # (K_E, n_real_s, max_r * ITEMS)
        lp_grid = log_p_k[:, r_idx, :].reshape(K_E, n_real_s, max_r * ITEMS)
        lp_grid = lp_grid.masked_fill(~r_valid[None, :, :, None].expand(K_E, n_real_s, max_r, ITEMS).reshape(K_E, n_real_s, -1), -1e9)
        k_eff = min(top_k, max_r * ITEMS)
        top_lp, top_pos = torch.topk(lp_grid, k=k_eff, dim=-1)  # (K_E, n_real_s, k_eff)
        mz_grid = mz_ri[r_idx, :].reshape(n_real_s, max_r * ITEMS)  # (n_real_s, max_r * ITEMS)
        top_mz = torch.gather(mz_grid[None, :, :].expand(K_E, -1, -1), dim=-1, index=top_pos)
        top_prob = torch.exp(top_lp.clamp(max=0.0))

    return top_mz.transpose(0, 1), top_prob.transpose(0, 1)  # (n_real_s, K_E, k_eff)


def run_benchmark(
    fwd5_dir: Path,
    out_dir: Path,
    *,
    n_mols: int = 2048,
    batch_mols: int = 64,
    top_k: int = 64,
    seed: int = 20261203,
) -> dict[str, Any]:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)

    # 1. Sample V4-clean COCONUT+LOTUS NPs
    smis, sample_stats = _sample_v4_clean_coconut_lotus(n_mols, seed=seed)

    # 2. Measure CPU mol_cache + pack_store cost separately
    t_cpu0 = time.monotonic()
    mc = mol_cache()
    n_workers = max(1, min(4, grant()))
    rows = mc.rows(pl.Series(smis, dtype=pl.String), workers=n_workers, chunk=256)
    ok_mask = rows >= 0
    ok_rows = rows[ok_mask].tolist()
    store_src = MolStore(mc)
    packed_dir = out_dir / "packed_cl"
    pack_store([(store_src, int(r)) for r in ok_rows], packed_dir, threads=n_workers)
    store = PackedStore(packed_dir)
    # Filter to status == 0 molecules
    valid_mols = [i for i in range(len(ok_rows)) if int(store.status[i]) == 0]
    t_cpu1 = time.monotonic()
    cpu_pack_s = t_cpu1 - t_cpu0

    # Compute exact monoisotopic masses from PackedStore formulas (parent intact formula = max mass)
    mono_masses = np.asarray(
        [float(store.formula_mass[int(store.formula_off[i]) : int(store.formula_off[i + 1])].max()) for i in valid_mols],
        dtype=np.float64,
    )
    n_valid = len(valid_mols)
    print(f"[bench_fwd5] packed {n_valid}/{len(smis)} valid V4-clean COCONUT+LOTUS NPs in {cpu_pack_s:.2f}s", flush=True)

    # 3. Load frozen Forward-v5-10xData-ZeroCE
    cfg_json = json.loads((fwd5_dir / "config.json").read_text())
    adducts = list(cfg_json["adducts"])
    ckpt_p = fwd5_dir / "ema_fixed.pt"
    if not ckpt_p.is_file():
        ckpt_p = fwd5_dir / "ema_best.pt"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    state_dict = ck["weights"] if "weights" in ck else ck["model"]
    model = ForwardPhysicsV5(PhysicsV5Config(**cfg_json["model"])).to(device).eval()
    model.load_state_dict(state_dict, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())

    def _bench_mode(adduct_names: tuple[str, ...], amp_dtype: torch.dtype, label: str) -> dict[str, Any]:
        n_a = len(adduct_names)
        sp = _make_dummy_spectra(adducts, mono_masses, adduct_names)

        # Native RaggedShape + RaggedCollator packing (exact Forward-v5 production zero-padding layout!)
        t_col0 = time.monotonic()
        i_mol = np.repeat(np.asarray(valid_mols, dtype=np.int64), n_a)
        i_spec = np.empty(n_valid * n_a, dtype=np.int64)
        for ai in range(n_a):
            i_spec[ai::n_a] = ai * n_valid + np.arange(n_valid, dtype=np.int64)
        costs = Costs.of(store, sp, i_mol, i_spec)
        shape = RaggedShape.fit(costs, pair_budget=int(batch_mols) * 4096, quantile=0.98, row_len=256, chunk_len=256)
        ends = pack_instances(costs, shape)
        collator = RaggedCollator(store, sp, shape)

        batches = []
        start = 0
        for end in ends.tolist():
            im_c = i_mol[start:end]
            is_c = i_spec[start:end]
            buf_dict = collator(im_c, is_c)
            raw_cpu = shape.views(buf_dict["buf"])
            n_uniq_m = int(len(np.unique(im_c)))
            n_spec_c = int(len(im_c)) * len(CE_GRID)
            batches.append((raw_cpu, shape, n_uniq_m, n_spec_c))
            start = end
        col_s = time.monotonic() - t_col0

        # Warmup first 2 batches
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        for raw_cpu, shape, _, _ in batches[:2]:
            raw_dev = {k: v.to(device, non_blocking=True) for k, v in raw_cpu.items()}
            _ = _simulate_batch_trunk_once(model, raw_dev, shape, top_k=top_k, amp_dtype=amp_dtype)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        # Timed measurement over ALL batches (repeat 2x for low-variance steady-state read)
        tot_mols = 0
        tot_specs = 0
        tot_nonempty_ions = 0
        t_gpu0 = time.monotonic()
        for _rep in range(2):
            for raw_cpu, shape, nm, ns in batches:
                raw_dev = {k: v.to(device, non_blocking=True) for k, v in raw_cpu.items()}
                top_mz, top_prob = _simulate_batch_trunk_once(model, raw_dev, shape, top_k=top_k, amp_dtype=amp_dtype)
                # Copy compact top-64 ions back to CPU (realistic end-to-end distillation write cost!)
                _mz_cpu = top_mz.to(torch.float32).cpu()
                _pr_cpu = top_prob.to(torch.float16).cpu()
                tot_nonempty_ions += int((_pr_cpu > 1e-4).sum().item())
                tot_mols += nm
                tot_specs += ns
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        gpu_s = time.monotonic() - t_gpu0
        peak_vram = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0

        mols_per_s = float(tot_mols) / max(1e-6, gpu_s)
        specs_per_s = float(tot_specs) / max(1e-6, gpu_s)
        gpu_h_500k_mols = (500_000.0 / mols_per_s) / 3600.0
        gpu_h_1p5m_specs = (1_500_000.0 / specs_per_s) / 3600.0

        rec = {
            "label": label,
            "adducts": list(adduct_names),
            "ce_grid_ev": list(CE_GRID),
            "spectra_per_mol": n_a * len(CE_GRID),
            "dtype": str(amp_dtype),
            "n_mols_timed": tot_mols,
            "n_spectra_timed": tot_specs,
            "gpu_wall_s": round(gpu_s, 3),
            "cpu_pack_batch_s_once": round(col_s, 3),
            "structures_per_sec": round(mols_per_s, 1),
            "spectra_per_sec": round(specs_per_s, 1),
            "mean_ions_gt_1e4_per_spec": round(tot_nonempty_ions / max(1, tot_specs), 1),
            "peak_vram_gib": peak_vram,
            "proj_gpu_hours_500k_structures": round(gpu_h_500k_mols, 4),
            "proj_gpu_hours_1p5m_spectra": round(gpu_h_1p5m_specs, 4),
        }
        print(
            f"[{label}] {mols_per_s:.1f} struct/s | {specs_per_s:.1f} spec/s | "
            f"500k struct = {gpu_h_500k_mols:.3f} GPU-h | 1.5M spec = {gpu_h_1p5m_specs:.3f} GPU-h | "
            f"VRAM {peak_vram:.2f} GiB",
            flush=True,
        )
        return rec

    modes = [
        _bench_mode(("[M+H]+",), torch.bfloat16, "pos_3ce_bf16"),
        _bench_mode(("[M+H]+", "[M-H]-"), torch.bfloat16, "dualpol_6ce_bf16"),
        _bench_mode(("[M+H]+", "[M-H]-"), torch.float16, "dualpol_6ce_fp16"),
    ]

    # Disk footprint estimate for 1.5M spectra x 64 peaks (mz float32 + prob float16 = 6 bytes/peak)
    disk_gb_1p5m = (1_500_000 * top_k * 6) / (1024**3)
    disk_gb_3p0m = (3_000_000 * top_k * 6) / (1024**3)

    report = {
        "fwd5_checkpoint": str(ckpt_p),
        "n_params": n_params,
        "sample_stats": sample_stats,
        "n_valid_packed": n_valid,
        "cpu_mol_cache_plus_pack_s": round(cpu_pack_s, 2),
        "batch_mols": batch_mols,
        "top_k": top_k,
        "modes": {m["label"]: m for m in modes},
        "storage_estimate_gib": {
            "1p5m_spectra_top64_fp32mz_fp16p": round(disk_gb_1p5m, 3),
            "3p0m_spectra_top64_fp32mz_fp16p": round(disk_gb_3p0m, 3),
        },
        "total_wall_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "throughput_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Part 3: Forward-v5 COCONUT+LOTUS Simulator Throughput Audit")
    p.add_argument("--fwd5-dir", type=Path, default=DEFAULT_FWD5_DIR)
    p.add_argument("--out-dir", type=Path, default=Path("data/tmp/atom_plddt_20261203/fwd5_throughput"))
    p.add_argument("--n-mols", type=int, default=2048)
    p.add_argument("--batch-mols", type=int, default=64)
    p.add_argument("--top-k", type=int, default=64)
    args = p.parse_args(argv)

    fwd5_p = args.fwd5_dir if args.fwd5_dir.is_absolute() else (ROOT / args.fwd5_dir)
    with usage.Scope(whole=True) as scope:
        report = run_benchmark(fwd5_p, args.out_dir, n_mols=args.n_mols, batch_mols=args.batch_mols, top_k=args.top_k)
    report["scope"] = scope.report()
    (args.out_dir / "throughput_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[bench_fwd5] DONE", flush=True)


if __name__ == "__main__":
    main()
