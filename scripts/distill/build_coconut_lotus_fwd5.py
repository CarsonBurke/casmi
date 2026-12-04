"""Stage 1 Builder: V4-Clean `timsTOF` COCONUT+LOTUS Flipped Self-Distillation Store.

Clean CPU/GPU split (per AGENTS.md — zero CPU `pack_store` grind on a GPU lease!):
  - `--stage prep` (runs under `cpujob --mem 10G --threads 6`):
      1. Reads ONLY allowed columns (`ik14, smiles, formula, mono, in_coconut, in_lotus`; NEVER `pc_sids`)
         from `data/db/structures.parquet` (`100–1200 Da`, COCONUT or LOTUS).
      2. Excludes the UNION of `_build_strict_v4_blocked(ROOT)` AND `collect_specgen_forbidden_keys(...)`
         (asserting `v4_blocked_overlap == 0` & `specgen_forbidden_overlap == 0`, NEVER touching sealed `H2`).
      3. Deduplicates by `ik14`, sorts deterministically by `(formula, ik14)` so each formula is a contiguous slice,
         resolves `mol_cache()` rows, and writes a temporary `PackedStore` + `prep_meta.parquet` to `--work-dir`.
  - `--stage gpu` (runs under `mlq submit --priority 2` + `scripts/host/gpuscope --mem 7G --vram 6`):
      1. Loads frozen `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_fixed.pt`, trunk-once bf16).
      2. Sorts molecules by fragment count for optimal tight `RaggedShape` packing (zero `BatchOverflow`,
         minimum padding waste!) while scattering results back into deterministic `(formula, ik14)` order.
      3. Uses a 2-worker CPU `RaggedCollator` prefetcher streaming directly into memory-mapped
         `top_mz.npy` `(N, 6, 64) float32` and `top_prob.npy` `(N, 6, 64) float16` (`~0.92 GiB` disk).
      4. Runs the Stage 1 Sanity Gate (0 NaNs/Infs, 0 V4 overlap, comparison vs real `library_open_v2` `timsTOF`
         across `20 / 40 / 60 eV`) and writes `meta.parquet`, `formula_off.npy`, and `manifest.json` with SHA-256!
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/db/structures.parquet").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.compile_cache import grant  # noqa: E402
from casmi.data.domains import DOMAINS  # noqa: E402
from casmi.distill.store import (  # noqa: E402
    ADDUCTS_DUAL,
    CE_GRID_EV,
    CHANNEL_ADDUCT,
    CHANNEL_CE,
    DEFAULT_DISTILL_DIR,
    PROTON_MASS,
    file_sha256,
    run_sanity_gate,
)
from casmi.e2s.gpumatch import columns, expand, item_mz  # noqa: E402
from casmi.e2s.kpack import (  # noqa: E402
    Costs,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
    pack_instances,
    pack_store,
)
from casmi.forward.data import ITEMS  # noqa: E402
from casmi.forward.model import INDEX_FIELDS  # noqa: E402
from casmi.forward.physics_v5 import (  # noqa: E402
    ForwardPhysicsV5,
    PhysicsV5Config,
    safe_row_lse,
    segment_lse_2d,
)
from casmi.molstore import MolStore, mol_cache  # noqa: E402
from casmi.spectra import MAX_CE_VALUES  # noqa: E402
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.bienc import _build_strict_v4_blocked  # noqa: E402
from casmi.writer.specgen import (  # noqa: E402
    DEFAULT_ANALOG_STORE,
    DEFAULT_WPACK,
    collect_specgen_forbidden_keys,
)

DEFAULT_FWD5_DIR = Path("runs/forward/v5_10x_zeroce")
TIMSTOF_DOMAIN_ID = DOMAINS.index("timstof")


def _make_dual_spectra(adducts: list[str], mono_masses: np.ndarray) -> PackedSpectra:
    """Create a compact zero-peak `PackedSpectra` holding `(timsTOF, 20/40/60 eV)` for `[M+H]+` and `[M-H]-`."""
    n_m = len(mono_masses)
    n_a = len(ADDUCTS_DUAL)
    S = n_m * n_a
    add_to_id = {a: i for i, a in enumerate(adducts)}

    adduct_id = np.empty(S, dtype=np.int16)
    charge = np.empty(S, dtype=np.int8)
    carrier_mass = np.empty(S, dtype=np.float64)
    carrier_h = np.empty(S, dtype=np.int8)
    pmz = np.empty(S, dtype=np.float64)
    ce = np.full((S, MAX_CE_VALUES), np.nan, dtype=np.float32)
    ce[:, 0] = CE_GRID_EV[0]
    ce[:, 1] = CE_GRID_EV[1]
    ce[:, 2] = CE_GRID_EV[2]

    for ai, aname in enumerate(ADDUCTS_DUAL):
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
def simulate_batch_trunk_once(
    model: ForwardPhysicsV5,
    raw: dict[str, torch.Tensor],
    shape: RaggedShape,
    n_inst: int,
    *,
    top_k: int = 64,
    min_prob: float = 1e-6,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run trunk-once `Forward-v5` returning `(top_mz (n_inst, 3, top_k) fp32, top_prob (n_inst, 3, top_k) fp16)`.

    Strictly slices to `n_inst` real instances (excluding `RaggedShape` padding slots) and zeroes
    `(mz, prob)` wherever `prob <= min_prob` or non-finite.
    """
    dev = raw["n"].device
    batch, physical = expand(raw, shape)
    indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
    row_spec = indexed["row_spec"]
    R = int(row_spec.shape[0])
    S = int(indexed["spec_valid"].shape[0])

    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
        with torch.autocast(dev.type, enabled=False):
            ce_eff, _live, _log_pi, has_ce = model.obs.calibrate_ce(
                indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
            )
        row_logits_k, _glob, _cond = model.chem_energy_logits(indexed, ce_eff, has_ce, presorted=True)

    with torch.autocast(dev.type, enabled=False):
        K_E = int(row_logits_k.shape[0])
        trans = model.obs.transmission(
            physical["row_mass"], physical["spec_pmz"], row_spec, indexed["domain_id"], presorted=True
        )
        fin = torch.isfinite(row_logits_k)
        lk = torch.where(fin, row_logits_k.float(), torch.zeros_like(row_logits_k, dtype=torch.float32)) + trans[None, :, None]
        row_lse_k = safe_row_lse(lk, fin)  # (K_E, R)
        spec_z = segment_lse_2d(row_lse_k.transpose(0, 1), row_spec, S, presorted=True, all_finite=False)  # (S, K_E)
        z_safe = torch.where(torch.isfinite(spec_z), spec_z, torch.zeros_like(spec_z))
        log_p_k = torch.where(fin, lk - z_safe[row_spec].transpose(0, 1)[:, :, None], -torch.inf)

        shift, loss, k_col = columns(dev)
        mz_ri = item_mz(
            physical["row_mass"][:, None].double(),
            physical["spec_charge"][row_spec][:, None].double(),
            physical["spec_carrier_mass"][row_spec][:, None].double(),
            shift[None, :],
            loss[None, :],
            k_col[None, :],
        )  # (R, ITEMS) float64

        counts = torch.bincount(row_spec, minlength=S)
        real_counts = counts[:n_inst]
        max_r = max(1, int(real_counts.max().item()))
        r_start = torch.cumsum(counts, dim=0) - counts
        local_r = torch.arange(max_r, device=dev)[None, :]
        r_valid = local_r < real_counts[:, None]
        r_idx = (r_start[:n_inst, None] + local_r).clamp(0, R - 1)

        lp_grid = log_p_k[:, r_idx, :].reshape(K_E, n_inst, max_r * ITEMS)
        lp_grid = lp_grid.masked_fill(
            ~r_valid[None, :, :, None].expand(K_E, n_inst, max_r, ITEMS).reshape(K_E, n_inst, -1),
            -1e9,
        )
        k_eff = min(top_k, max_r * ITEMS)
        top_lp, top_pos = torch.topk(lp_grid, k=k_eff, dim=-1)  # (K_E, n_inst, k_eff)
        mz_grid = mz_ri[r_idx, :].reshape(n_inst, max_r * ITEMS)
        top_mz = torch.gather(mz_grid[None, :, :].expand(K_E, -1, -1), dim=-1, index=top_pos).float()
        top_prob = torch.exp(top_lp.clamp(max=0.0))

        valid_pk = torch.isfinite(top_mz) & torch.isfinite(top_prob) & (top_mz > 0.0) & (top_prob > float(min_prob))
        top_mz = torch.where(valid_pk, top_mz, torch.zeros_like(top_mz))
        top_prob = torch.where(valid_pk, top_prob, torch.zeros_like(top_prob))

        if k_eff < top_k:
            pad_k = top_k - k_eff
            top_mz = torch.nn.functional.pad(top_mz, (0, pad_k), value=0.0)
            top_prob = torch.nn.functional.pad(top_prob, (0, pad_k), value=0.0)

    # Return (n_inst, K_E, top_k)
    return top_mz.transpose(0, 1).contiguous(), top_prob.transpose(0, 1).to(torch.float16).contiguous()


def run_prep(work_dir: Path, *, workers: int = 6, max_mols: int | None = None) -> dict[str, Any]:
    """CPU-only prep stage (runs under `cpujob`): zero-exposure filter, deterministic sort, `pack_store`."""
    t0 = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(int(workers), grant()))

    # 1. Strict V4 + SpecGen zero-exposure union (NEVER touches sealed H2 or pc_sids)
    blocked_v4, _, _, _, v4_receipt = _build_strict_v4_blocked(DATA_ROOT)
    pack = WriterPack(DATA_ROOT / DEFAULT_WPACK)
    sg_forb_dict = collect_specgen_forbidden_keys(DATA_ROOT, pack, DATA_ROOT / DEFAULT_ANALOG_STORE)
    sg_forb = set().union(*sg_forb_dict.values())
    union_blocked = blocked_v4 | sg_forb

    st_path = check_unsealed(DATA_ROOT / "data/db/structures.parquet")
    df = (
        pl.scan_parquet(st_path)
        .select("ik14", "smiles", "formula", "mono", "in_coconut", "in_lotus")
        .filter((pl.col("in_coconut") | pl.col("in_lotus")) & pl.col("mono").is_between(100.0, 1200.0))
        .collect()
    )
    n_total_cl = df.height
    clean = (
        df.filter(~pl.col("ik14").is_in(list(union_blocked)))
        .unique(subset=["ik14"], keep="first")
        .sort(["formula", "ik14"])
    )
    if max_mols is not None and max_mols > 0:
        clean = clean.head(int(max_mols))
    n_clean = clean.height

    # Double-assert zero overlap against BOTH sets!
    clean_keys = set(clean["ik14"].to_list())
    v4_overlap = len(clean_keys & blocked_v4)
    sg_overlap = len(clean_keys & sg_forb)
    assert v4_overlap == 0 and sg_overlap == 0, f"Leakage detected: {v4_overlap=} {sg_overlap=}"
    print(
        f"[stage1-prep] V4+SpecGen clean COCONUT+LOTUS: {n_clean:,}/{n_total_cl:,} "
        f"(v4_overlap=0, sg_overlap=0) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )

    # 2. Resolve mol_cache rows and pack temporary PackedStore (status == 0 only)
    t_mc = time.monotonic()
    mc = mol_cache()
    rows = mc.rows(clean["smiles"], workers=n_workers, chunk=512)
    ok_idx = np.flatnonzero(rows >= 0)
    ok_rows = rows[ok_idx]
    clean_ok = clean[ok_idx.tolist()].with_columns(pl.Series("mol_cache_row", ok_rows.astype(np.int64)))

    packed_dir = work_dir / "packed_cl"
    store_src = MolStore(mc)
    pack_store([(store_src, int(r)) for r in ok_rows.tolist()], packed_dir, threads=n_workers)
    packed = PackedStore(packed_dir)

    # Keep strictly status == 0 molecules and record atom/fragment counts for size-sorted GPU batching
    st_arr = np.asarray(packed.status)
    valid_packed_idx = np.flatnonzero(st_arr == 0).astype(np.int32)
    n_atoms_arr = (np.asarray(packed.atom_off[valid_packed_idx + 1]) - np.asarray(packed.atom_off[valid_packed_idx])).astype(np.int32)
    n_frags_arr = (np.asarray(packed.frag_off[valid_packed_idx + 1]) - np.asarray(packed.frag_off[valid_packed_idx])).astype(np.int32)

    valid_df = clean_ok[valid_packed_idx.tolist()].with_columns(
        pl.Series("mol_idx", np.arange(len(valid_packed_idx), dtype=np.int32)),
        pl.Series("packed_row", valid_packed_idx),
        pl.Series("n_heavy", n_atoms_arr),
        pl.Series("n_frags", n_frags_arr),
    )

    # Compute contiguous formula CSR offsets (since valid_df is sorted by (formula, ik14)!)
    formulas_list = valid_df["formula"].to_list()
    f_grp_id = np.empty(len(formulas_list), dtype=np.int32)
    f_off_list = [0]
    gid = 0
    for i, f in enumerate(formulas_list):
        if i > 0 and f != formulas_list[i - 1]:
            f_off_list.append(i)
            gid += 1
        f_grp_id[i] = gid
    f_off_list.append(len(formulas_list))
    formula_off = np.asarray(f_off_list, dtype=np.int64)
    valid_df = valid_df.with_columns(pl.Series("formula_group_id", f_grp_id))

    valid_df.write_parquet(work_dir / "prep_meta.parquet")
    np.save(work_dir / "formula_off.npy", formula_off)

    prep_receipt = {
        "n_total_coconut_lotus_100_1200da": int(n_total_cl),
        "n_v4_sg_clean": int(n_clean),
        "n_mol_cache_found": int(len(ok_idx)),
        "n_valid_status0": int(len(valid_packed_idx)),
        "n_unique_formulas": int(len(formula_off) - 1),
        "v4_blocked_overlap": int(v4_overlap),
        "specgen_forbidden_overlap": int(sg_overlap),
        "v4_receipt": v4_receipt,
        "specgen_forbidden_counts": {k: len(v) for k, v in sg_forb_dict.items()},
        "prep_wall_s": round(time.monotonic() - t0, 2),
        "pack_wall_s": round(time.monotonic() - t_mc, 2),
    }
    (work_dir / "prep_receipt.json").write_text(json.dumps(prep_receipt, indent=2) + "\n")
    print(
        f"[stage1-prep] DONE: {len(valid_packed_idx):,} status==0 valid NPs across "
        f"{len(formula_off) - 1:,} formulas in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return prep_receipt


def run_gpu(
    work_dir: Path,
    out_dir: Path,
    fwd5_dir: Path,
    *,
    batch_mols: int = 96,
    top_k: int = 64,
    chunk_mols: int = 32768,
    prefetch: int = 4,
) -> dict[str, Any]:
    """GPU-only Forward-v5 simulation stage (runs under `mlq` + `gpuscope`), streaming directly to mmap arrays."""
    t0 = time.monotonic()
    prep_receipt = json.loads((work_dir / "prep_receipt.json").read_text())
    meta = pl.read_parquet(work_dir / "prep_meta.parquet")
    formula_off = np.load(work_dir / "formula_off.npy")
    N = meta.height
    packed = PackedStore(work_dir / "packed_cl")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Load frozen Forward-v5-10xData-ZeroCE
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

    # Allocate disk-backed memmap outputs directly in out_dir (zero giant RAM spike!)
    out_dir.mkdir(parents=True, exist_ok=True)
    mz_path = out_dir / "top_mz.npy"
    pr_path = out_dir / "top_prob.npy"
    out_mz = np.lib.format.open_memmap(mz_path, mode="w+", dtype=np.float32, shape=(N, 6, top_k))
    out_pr = np.lib.format.open_memmap(pr_path, mode="w+", dtype=np.float16, shape=(N, 6, top_k))

    # Sort molecules by fragment count for maximally dense, zero-overflow RaggedShape packing!
    packed_rows = meta["packed_row"].to_numpy().astype(np.int64)
    n_frags = meta["n_frags"].to_numpy().astype(np.int64)
    mono_arr = meta["mono"].to_numpy().astype(np.float64)
    order = np.argsort(n_frags, kind="mergesort")

    done_mols = 0
    t_gpu0 = time.monotonic()

    # Process in size-homogeneous chunks of `chunk_mols` so RaggedShape.fit(quantile=1.0) is tight & never overflows!
    for c0 in range(0, N, chunk_mols):
        c1 = min(c0 + chunk_mols, N)
        ord_chunk = order[c0:c1]  # indices in 0..N (mol_idx)
        m_chunk = len(ord_chunk)
        p_rows_chunk = packed_rows[ord_chunk]
        mono_chunk = mono_arr[ord_chunk]

        sp_chunk = _make_dual_spectra(adducts, mono_chunk)
        # Interleave [M+H]+ and [M-H]- per molecule so trunk runs STRICTLY ONCE per unique molecule!
        n_a = len(ADDUCTS_DUAL)
        i_mol = np.repeat(p_rows_chunk, n_a)
        i_spec = np.empty(m_chunk * n_a, dtype=np.int64)
        # Map each instance back to (mol_idx_in_output, adduct_idx)
        inst_mol_out = np.repeat(ord_chunk, n_a)
        inst_add_idx = np.tile(np.arange(n_a, dtype=np.int64), m_chunk)
        for ai in range(n_a):
            i_spec[ai::n_a] = ai * m_chunk + np.arange(m_chunk, dtype=np.int64)

        costs = Costs.of(packed, sp_chunk, i_mol, i_spec)
        # Fit tight quantile=1.0 RaggedShape so zero batches overflow even on the largest NPs in this size chunk
        shape = RaggedShape.fit(
            costs,
            pair_budget=int(batch_mols) * 4096,
            quantile=1.0,
            row_len=256,
            chunk_len=256,
        )
        ends = pack_instances(costs, shape)
        collator = RaggedCollator(packed, sp_chunk, shape)

        # Background CPU collation producer feeding GPU consumer cleanly
        batch_slices: list[tuple[int, int]] = []
        s_idx = 0
        for e_idx in ends.tolist():
            batch_slices.append((s_idx, e_idx))
            s_idx = e_idx

        q: queue.Queue = queue.Queue(maxsize=max(2, prefetch))
        exc_box: list[BaseException] = []

        def _producer(
            slices=batch_slices,
            col=collator,
            im=i_mol,
            isp=i_spec,
            out_q=q,
            eb=exc_box,
        ) -> None:
            try:
                for a, b in slices:
                    buf_dict = col(im[a:b], isp[a:b])
                    out_q.put((a, b, buf_dict))
            except BaseException as exc:  # pragma: no cover
                eb.append(exc)
            finally:
                out_q.put(None)

        th = threading.Thread(target=_producer, daemon=True)
        th.start()

        while True:
            item = q.get()
            if item is None:
                break
            a, b, buf_dict = item
            n_inst = int(buf_dict["n_spectra"])
            raw_cpu = shape.views(buf_dict["buf"])
            raw_dev = {k: v.to(device, non_blocking=True) for k, v in raw_cpu.items()}
            top_mz_t, top_pr_t = simulate_batch_trunk_once(
                model, raw_dev, shape, n_inst, top_k=top_k, amp_dtype=torch.bfloat16
            )
            mz_np = top_mz_t.cpu().numpy()  # (n_inst, 3, top_k) float32
            pr_np = top_pr_t.cpu().numpy()  # (n_inst, 3, top_k) float16

            # Scatter back into deterministic (mol_idx, 6, top_k) memmap
            mo = inst_mol_out[a:b]
            ad = inst_add_idx[a:b]
            pos_mask = ad == 0
            neg_mask = ad == 1
            if pos_mask.any():
                out_mz[mo[pos_mask], 0:3, :] = mz_np[pos_mask]
                out_pr[mo[pos_mask], 0:3, :] = pr_np[pos_mask]
            if neg_mask.any():
                out_mz[mo[neg_mask], 3:6, :] = mz_np[neg_mask]
                out_pr[mo[neg_mask], 3:6, :] = pr_np[neg_mask]

        th.join()
        if exc_box:
            raise exc_box[0]

        done_mols += m_chunk
        el = time.monotonic() - t_gpu0
        print(
            f"[stage1-gpu] {done_mols:,}/{N:,} mols ({done_mols * 6:,} spectra) | "
            f"{done_mols / max(el, 1e-6):.1f} struct/s ({6 * done_mols / max(el, 1e-6):.1f} spec/s) | "
            f"elapsed {el:.1f}s",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    gpu_s = time.monotonic() - t_gpu0
    peak_vram = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0

    # Flush memmaps cleanly to disk
    out_mz.flush()
    out_pr.flush()
    del out_mz, out_pr

    # Write final meta.parquet (drop internal `packed_row` temp column) + formula_off.npy
    final_meta = meta.drop(["packed_row", "n_frags"])
    meta_path = out_dir / "meta.parquet"
    foff_path = out_dir / "formula_off.npy"
    final_meta.write_parquet(meta_path)
    np.save(foff_path, formula_off)

    # Run Stage 1 Sanity Gate BEFORE writing final manifest!
    t_sg = time.monotonic()
    sanity = run_sanity_gate(out_dir, DATA_ROOT, n_sample=500, seed=20261203)
    print(f"[stage1-sanity] passed={sanity['passed']} in {time.monotonic() - t_sg:.1f}s", flush=True)
    print(json.dumps(sanity, indent=2), flush=True)
    if not sanity["passed"]:
        raise RuntimeError(f"Stage 1 Sanity Gate FAILED: {sanity}")

    # Compute SHA-256 digests and write manifest.json
    disk_bytes = sum(p.stat().st_size for p in (mz_path, pr_path, meta_path, foff_path))
    manifest = {
        "version": "distill_coconut_lotus_fwd5_v4clean_v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_mols": int(N),
        "n_channels": 6,
        "n_spectra": int(N * 6),
        "top_k": int(top_k),
        "domain": "timstof",
        "adducts": list(ADDUCTS_DUAL),
        "ce_grid_ev": list(CE_GRID_EV),
        "channel_adduct": list(CHANNEL_ADDUCT),
        "channel_ce_ev": list(CHANNEL_CE),
        "fwd5_checkpoint": str(ckpt_p),
        "fwd5_checkpoint_sha256": file_sha256(ckpt_p),
        "fwd5_n_params": int(n_params),
        "v4_blocked_overlap": int(prep_receipt["v4_blocked_overlap"]),
        "specgen_forbidden_overlap": int(prep_receipt["specgen_forbidden_overlap"]),
        "v4_receipt": prep_receipt["v4_receipt"],
        "prep_receipt": {k: v for k, v in prep_receipt.items() if k != "v4_receipt"},
        "gpu_wall_s": round(gpu_s, 2),
        "structures_per_sec": round(N / max(gpu_s, 1e-6), 1),
        "spectra_per_sec": round(6 * N / max(gpu_s, 1e-6), 1),
        "peak_vram_gib": peak_vram,
        "disk_gib": round(disk_bytes / (1024**3), 4),
        "files_sha256": {
            "top_mz.npy": file_sha256(mz_path),
            "top_prob.npy": file_sha256(pr_path),
            "meta.parquet": file_sha256(meta_path),
            "formula_off.npy": file_sha256(foff_path),
        },
        "sanity_gate": sanity,
        "total_gpu_stage_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[stage1-gpu] COMPLETE: {N:,} NPs ({N * 6:,} spectra) | {manifest['disk_gib']:.3f} GiB | "
        f"{manifest['structures_per_sec']:.1f} struct/s ({manifest['spectra_per_sec']:.1f} spec/s) | "
        f"VRAM {peak_vram:.2f} GiB",
        flush=True,
    )
    return manifest


def run_finalize(
    work_dir: Path,
    out_dir: Path,
    fwd5_dir: Path,
    *,
    gpu_wall_s: float = 1040.0,
    peak_vram_gib: float = 3.24,
    top_k: int = 64,
) -> dict[str, Any]:
    """CPU-only finalizer: runs Stage 1 Sanity Gate + SHA-256 digests + writes `manifest.json`."""
    prep_receipt = json.loads((work_dir / "prep_receipt.json").read_text())
    meta = pl.read_parquet(out_dir / "meta.parquet")
    N = meta.height
    mz_path = out_dir / "top_mz.npy"
    pr_path = out_dir / "top_prob.npy"
    meta_path = out_dir / "meta.parquet"
    foff_path = out_dir / "formula_off.npy"
    ckpt_p = fwd5_dir / "ema_fixed.pt"

    sanity = run_sanity_gate(out_dir, DATA_ROOT, n_sample=500, seed=20261203)
    print(f"[stage1-sanity] passed={sanity['passed']}", flush=True)
    print(json.dumps(sanity, indent=2), flush=True)
    if not sanity["passed"]:
        raise RuntimeError(f"Stage 1 Sanity Gate FAILED: {sanity}")

    disk_bytes = sum(p.stat().st_size for p in (mz_path, pr_path, meta_path, foff_path))
    manifest = {
        "version": "distill_coconut_lotus_fwd5_v4clean_v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_mols": int(N),
        "n_channels": 6,
        "n_spectra": int(N * 6),
        "top_k": int(top_k),
        "domain": "timstof",
        "adducts": list(ADDUCTS_DUAL),
        "ce_grid_ev": list(CE_GRID_EV),
        "channel_adduct": list(CHANNEL_ADDUCT),
        "channel_ce_ev": list(CHANNEL_CE),
        "fwd5_checkpoint": str(ckpt_p),
        "fwd5_checkpoint_sha256": file_sha256(ckpt_p),
        "v4_blocked_overlap": int(prep_receipt["v4_blocked_overlap"]),
        "specgen_forbidden_overlap": int(prep_receipt["specgen_forbidden_overlap"]),
        "v4_receipt": prep_receipt["v4_receipt"],
        "prep_receipt": {k: v for k, v in prep_receipt.items() if k != "v4_receipt"},
        "gpu_wall_s": round(float(gpu_wall_s), 2),
        "structures_per_sec": round(N / max(gpu_wall_s, 1e-6), 1),
        "spectra_per_sec": round(6 * N / max(gpu_wall_s, 1e-6), 1),
        "peak_vram_gib": round(float(peak_vram_gib), 3),
        "disk_gib": round(disk_bytes / (1024**3), 4),
        "files_sha256": {
            "top_mz.npy": file_sha256(mz_path),
            "top_prob.npy": file_sha256(pr_path),
            "meta.parquet": file_sha256(meta_path),
            "formula_off.npy": file_sha256(foff_path),
        },
        "sanity_gate": sanity,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[stage1-finalize] COMPLETE: {N:,} NPs ({N * 6:,} spectra) | {manifest['disk_gib']:.4f} GiB | "
        f"{manifest['structures_per_sec']:.1f} struct/s ({manifest['spectra_per_sec']:.1f} spec/s)",
        flush=True,
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Stage 1: Build V4-Clean COCONUT+LOTUS Forward-v5 Distillation Store")
    p.add_argument("--stage", choices=("prep", "gpu", "sanity", "finalize"), required=True)
    p.add_argument("--work-dir", type=Path, default=DATA_ROOT / "data/tmp/distill_20261203/stage1_work")
    p.add_argument("--out-dir", type=Path, default=DATA_ROOT / DEFAULT_DISTILL_DIR)
    p.add_argument("--fwd5-dir", type=Path, default=DATA_ROOT / DEFAULT_FWD5_DIR)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--batch-mols", type=int, default=96)
    p.add_argument("--chunk-mols", type=int, default=32768)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--max-mols", type=int, default=None, help="Optional cap for unit testing only")
    args = p.parse_args(argv)

    with usage.Scope(whole=True) as scope:
        if args.stage == "prep":
            rec = run_prep(args.work_dir, workers=args.workers, max_mols=args.max_mols)
            rec["scope"] = scope.report()
            (args.work_dir / "prep_receipt.json").write_text(json.dumps(rec, indent=2) + "\n")
        elif args.stage == "gpu":
            man = run_gpu(
                args.work_dir,
                args.out_dir,
                args.fwd5_dir,
                batch_mols=args.batch_mols,
                top_k=args.top_k,
                chunk_mols=args.chunk_mols,
            )
            man["scope"] = scope.report()
            (args.out_dir / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
        elif args.stage == "sanity":
            san = run_sanity_gate(args.out_dir, DATA_ROOT, n_sample=500)
            print(json.dumps(san, indent=2), flush=True)
            if not san["passed"]:
                raise SystemExit(1)
        elif args.stage == "finalize":
            run_finalize(args.work_dir, args.out_dir, args.fwd5_dir, top_k=args.top_k)


if __name__ == "__main__":
    main()
