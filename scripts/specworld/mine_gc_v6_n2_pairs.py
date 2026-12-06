"""Mine strictly `split == 0` (V4+H2+val-clean) N^2 structural-edit pairs on GPU in ONE matmul pass.

Reads a digest-bound CSR prep (`mol_key.npy` present, `v4_overlap == 0`, `h2_lib_overlap == 0`,
`train_val_overlap == 0`) and its aligned Morgan2-2048 packed sidecar, then mines in a single
chunked FP16 Tensor Core pass (~65-95s on RTX 5090):
  1. `xform_nbrs_v6/`: cross-formula training analogs (`formula(D) != formula(T)`, `Tan in [0.35, 0.95]`, `K=24`),
     strictly `split == 0` queries and `split == 0` neighbors.
  2. `same_form_nbrs_v6/`: same-formula regioisomer training pairs (`formula(D) == formula(T)`,
     `key(D) != key(T)`, `Tan in [0.45, 0.97]`, `K=16`), strictly `split == 0` queries and `split == 0` neighbors.
  3. `val_real_donors_v6/`: held-val (`split == 1`) diagnostic donors drawn strictly from `split == 0`
     (`key(D) != key(T)`) for measuring true real-donor `spec_gap_real_regio_wb` during validation
     (NEVER accessed by training!).

Queue via `mlq submit --priority 2` + `scripts/host/gpuscope --mem 10G --vram 14`.
ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO sealed `H2` access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/library_open_v2").exists() else ROOT.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import usage  # noqa: E402
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specworld.graph_completion_data import compute_prep_molecule_split_digests  # noqa: E402


def _formula_hashes(formulas: np.ndarray) -> np.ndarray:
    """Fast deterministic 64-bit hash per `(N, 16)` int16 formula vector."""
    f = np.asarray(formulas, dtype=np.uint64)
    h = np.zeros(f.shape[0], dtype=np.uint64)
    mult = np.uint64(1315423911)
    for j in range(f.shape[1]):
        h = h * mult + (f[:, j] + np.uint64(1))
    return h


def _key_hashes(keys: np.ndarray) -> np.ndarray:
    """Deterministic 64-bit hash per 14-char canonical structure key."""
    out = np.empty(len(keys), dtype=np.uint64)
    for i, k in enumerate(keys.tolist()):
        out[i] = int.from_bytes(hashlib.blake2s(str(k)[:14].encode("utf-8"), digest_size=8).digest(), "little")
    return out


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


@torch.inference_mode()
def mine_n2_pairs(
    prep_dir: Path,
    fp_path: Path,
    out_root: Path,
    device: torch.device,
    *,
    k_xform: int = 24,
    min_tan_xform: float = 0.35,
    max_tan_xform: float = 0.95,
    k_same: int = 16,
    min_tan_same: float = 0.45,
    max_tan_same: float = 0.97,
    chunk: int = 512,
) -> dict:
    t0 = time.monotonic()
    prep_manifest = json.loads((prep_dir / "manifest.json").read_text())
    assert int(prep_manifest["v4_overlap"]) == 0, "Prep store has v4_overlap != 0!"
    assert int(prep_manifest["h2_lib_overlap"]) == 0, "Prep store has h2_lib_overlap != 0!"
    assert int(prep_manifest["train_val_overlap"]) == 0, "Prep store has train_val_overlap != 0!"

    split = np.asarray(np.load(prep_dir / "mol_split.npy", mmap_mode="r"))
    formula = np.asarray(np.load(prep_dir / "mol_formula.npy", mmap_mode="r"))
    mass = np.asarray(np.load(prep_dir / "mol_mass.npy", mmap_mode="r"))
    n_heavy = np.asarray(np.load(prep_dir / "mol_n_heavy.npy", mmap_mode="r"))
    source = np.asarray(np.load(prep_dir / "mol_source.npy", mmap_mode="r"))
    mol_key = np.asarray(np.load(prep_dir / "mol_key.npy", mmap_mode="r"))
    fp_packed = np.load(fp_path, mmap_mode="r")
    n_total = len(split)
    assert len(fp_packed) == n_total
    assert len(mol_key) == n_total

    train_idx = np.flatnonzero(split == 0).astype(np.int32)
    val_idx = np.flatnonzero(split == 1).astype(np.int32)
    n_tr = len(train_idx)
    n_val = len(val_idx)

    fhash_all = _formula_hashes(formula).view(np.int64)
    khash_all = _key_hashes(mol_key).view(np.int64)
    fhash_tr = fhash_all[train_idx]
    khash_tr = khash_all[train_idx]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    fp_gpu = torch.empty((n_tr, 2048), device=device, dtype=torch.float16)
    pop_gpu = torch.empty((n_tr,), device=device, dtype=torch.float32)
    for c0 in range(0, n_tr, 16384):
        c1 = min(c0 + 16384, n_tr)
        bits = np.unpackbits(np.asarray(fp_packed[train_idx[c0:c1]], dtype=np.uint8), axis=-1)
        t_b = torch.from_numpy(bits).to(device=device, dtype=torch.float16, non_blocking=True)
        fp_gpu[c0:c1] = t_b
        pop_gpu[c0:c1] = t_b.float().sum(dim=-1).clamp_min(1.0)
    fhash_gpu = torch.from_numpy(fhash_tr).to(device=device, dtype=torch.int64)
    khash_gpu = torch.from_numpy(khash_tr).to(device=device, dtype=torch.int64)
    nh_gpu = torch.from_numpy(n_heavy[train_idx].astype(np.int16)).to(device=device)

    print(
        f"[n2_mine] loaded {n_tr:,} split==0 train FP16 fingerprints "
        f"(vram={torch.cuda.memory_allocated(device)/1024**3:.2f} GiB, {time.monotonic()-t0:.1f}s)",
        flush=True,
    )

    xf_idx = np.full((n_total, k_xform), -1, dtype=np.int32)
    xf_tan = np.zeros((n_total, k_xform), dtype=np.float16)
    xf_cnt = np.zeros((n_total,), dtype=np.uint8)

    sf_idx = np.full((n_total, k_same), -1, dtype=np.int32)
    sf_tan = np.zeros((n_total, k_same), dtype=np.float16)
    sf_cnt = np.zeros((n_total,), dtype=np.uint8)

    t_m = time.monotonic()
    k_band = max(1, k_xform // 3)
    k_near = k_xform - 2 * k_band
    k_mid = k_band
    k_far = k_band
    k_sf_fetch = k_same + 4
    small_cand = nh_gpu[None, :] < 4
    for c0 in range(0, n_tr, chunk):
        c1 = min(c0 + chunk, n_tr)
        inter = torch.matmul(fp_gpu[c0:c1], fp_gpu.T).float()  # (C, N_tr)
        denom = (pop_gpu[c0:c1, None] + pop_gpu[None, :] - inter).clamp_min(1.0)
        tan = inter / denom

        same_f = fhash_gpu[c0:c1, None].eq(fhash_gpu[None, :])
        same_k = khash_gpu[c0:c1, None].eq(khash_gpu[None, :])
        base_bad_xf = same_f | same_k | small_cand

        # 1. 3-Band Stratified Cross-Formula N^2 Pairs:
        #    Near [0.65, max_tan_xform], Mid [0.45, 0.65), Far [min_tan_xform, 0.45)
        #    Addresses the 84.5% z_np far-scaffold regime (Tan < 0.65)!
        tv_near, ti_near = torch.topk(
            tan.masked_fill(base_bad_xf | (tan < 0.65) | (tan > float(max_tan_xform)), -1.0),
            k=k_near + 2, dim=-1, largest=True, sorted=True,
        )
        tv_near_np, ti_near_np = tv_near.cpu().numpy(), ti_near.cpu().numpy()
        del tv_near, ti_near

        tv_mid, ti_mid = torch.topk(
            tan.masked_fill(base_bad_xf | (tan < 0.45) | (tan >= 0.65), -1.0),
            k=k_mid + 2, dim=-1, largest=True, sorted=True,
        )
        tv_mid_np, ti_mid_np = tv_mid.cpu().numpy(), ti_mid.cpu().numpy()
        del tv_mid, ti_mid

        tv_far, ti_far = torch.topk(
            tan.masked_fill(base_bad_xf | (tan < float(min_tan_xform)) | (tan >= 0.45), -1.0),
            k=k_far + 2, dim=-1, largest=True, sorted=True,
        )
        tv_far_np, ti_far_np = tv_far.cpu().numpy(), ti_far.cpu().numpy()
        del tv_far, ti_far

        # 2. Same-formula regioisomer top-K (same formula, DIFFERENT key, Tan in [min_tan_same, max_tan_same])
        bad_sf = (~same_f) | same_k | (tan > float(max_tan_same)) | (tan < float(min_tan_same)) | small_cand
        tv_sf, ti_sf = torch.topk(tan.masked_fill(bad_sf, -1.0), k=k_sf_fetch, dim=-1, largest=True, sorted=True)
        tv_sf_np = tv_sf.cpu().numpy()
        ti_sf_np = ti_sf.cpu().numpy()
        del inter, denom, tan, tv_sf, ti_sf, bad_sf, base_bad_xf, same_f, same_k

        for li in range(c1 - c0):
            g_q = int(train_idx[c0 + li])
            cnt = 0
            for tv_b, ti_b, lo_b, cap_b in (
                (tv_near_np, ti_near_np, 0.65, k_near),
                (tv_mid_np, ti_mid_np, 0.45, k_mid),
                (tv_far_np, ti_far_np, float(min_tan_xform), k_far),
            ):
                for j in range(min(tv_b.shape[1], cap_b)):
                    v = float(tv_b[li, j])
                    if v < lo_b or cnt >= k_xform:
                        break
                    xf_idx[g_q, cnt] = int(train_idx[int(ti_b[li, j])])
                    xf_tan[g_q, cnt] = np.float16(v)
                    cnt += 1
            xf_cnt[g_q] = cnt

            cnt_s = 0
            for j in range(k_sf_fetch):
                v = float(tv_sf_np[li, j])
                if v < min_tan_same:
                    break
                sf_idx[g_q, cnt_s] = int(train_idx[int(ti_sf_np[li, j])])
                sf_tan[g_q, cnt_s] = np.float16(v)
                cnt_s += 1
                if cnt_s >= k_same:
                    break
            sf_cnt[g_q] = cnt_s

        if (c0 // chunk) % 200 == 0 or c1 == n_tr:
            el = time.monotonic() - t_m
            print(
                f"[n2_mine] {c1:,}/{n_tr:,} ({c1 / max(el, 1e-3):,.0f} mol/s, {el:.1f}s)",
                flush=True,
            )

    # 3. Held-val diagnostic donors strictly from split==0 (NEVER used in training!)
    val_sf_idx = np.full((n_val, 4), -1, dtype=np.int32)
    val_sf_cnt = np.zeros((n_val,), dtype=np.uint8)
    val_xf_idx = np.full((n_val, 4), -1, dtype=np.int32)
    val_xf_cnt = np.zeros((n_val,), dtype=np.uint8)
    for vc0 in range(0, n_val, chunk):
        vc1 = min(vc0 + chunk, n_val)
        v_bits = np.unpackbits(np.asarray(fp_packed[val_idx[vc0:vc1]], dtype=np.uint8), axis=-1)
        v_fp = torch.from_numpy(v_bits).to(device=device, dtype=torch.float16)
        v_pop = v_fp.float().sum(dim=-1).clamp_min(1.0)
        v_fh = torch.from_numpy(fhash_all[val_idx[vc0:vc1]]).to(device=device, dtype=torch.int64)
        v_kh = torch.from_numpy(khash_all[val_idx[vc0:vc1]]).to(device=device, dtype=torch.int64)
        inter_v = torch.matmul(v_fp, fp_gpu.T).float()
        tan_v = inter_v / (v_pop[:, None] + pop_gpu[None, :] - inter_v).clamp_min(1.0)
        same_fv = v_fh[:, None].eq(fhash_gpu[None, :])
        same_kv = v_kh[:, None].eq(khash_gpu[None, :])

        tv_vsf, ti_vsf = torch.topk(
            tan_v.masked_fill((~same_fv) | same_kv | (tan_v < min_tan_same) | (tan_v > max_tan_same) | small_cand, -1.0),
            k=4,
            dim=-1,
        )
        tv_vxf, ti_vxf = torch.topk(
            tan_v.masked_fill(same_fv | same_kv | (tan_v < 0.40) | (tan_v > 0.94) | small_cand, -1.0),
            k=4,
            dim=-1,
        )
        tv_vsf_np, ti_vsf_np = tv_vsf.cpu().numpy(), ti_vsf.cpu().numpy()
        tv_vxf_np, ti_vxf_np = tv_vxf.cpu().numpy(), ti_vxf.cpu().numpy()
        for li in range(vc1 - vc0):
            vi = vc0 + li
            cs = 0
            for j in range(4):
                if float(tv_vsf_np[li, j]) < min_tan_same:
                    break
                val_sf_idx[vi, cs] = int(train_idx[int(ti_vsf_np[li, j])])
                cs += 1
            val_sf_cnt[vi] = cs
            cx = 0
            for j in range(4):
                if float(tv_vxf_np[li, j]) < 0.40:
                    break
                val_xf_idx[vi, cx] = int(train_idx[int(ti_vxf_np[li, j])])
                cx += 1
            val_xf_cnt[vi] = cx
        del v_fp, v_pop, v_fh, v_kh, inter_v, tan_v, same_fv, same_kv, tv_vsf, ti_vsf, tv_vxf, ti_vxf

    # Airtight leakage & structural assertions!
    val_mask = split != 0
    assert int(xf_cnt[val_mask].sum()) == 0, "LEAK: held-val rows received xform neighbors!"
    assert int(sf_cnt[val_mask].sum()) == 0, "LEAK: held-val rows received same-form neighbors!"
    xf_valid = xf_idx[xf_idx >= 0]
    sf_valid = sf_idx[sf_idx >= 0]
    assert int((split[xf_valid] != 0).sum()) == 0, "LEAK: xform neighbor in split != 0!"
    assert int((split[sf_valid] != 0).sum()) == 0, "LEAK: same-form neighbor in split != 0!"

    tr_has_xf = train_idx[xf_cnt[train_idx] > 0]
    xf_same_f_check = int(np.all(formula[tr_has_xf] == formula[xf_idx[tr_has_xf, 0]], axis=-1).sum())
    assert xf_same_f_check == 0, f"BUG: {xf_same_f_check} xform neighbors share same formula!"

    tr_has_sf = train_idx[sf_cnt[train_idx] > 0]
    sf_diff_f_check = int((~np.all(formula[tr_has_sf] == formula[sf_idx[tr_has_sf, 0]], axis=-1)).sum())
    sf_same_k_check = int((mol_key[tr_has_sf] == mol_key[sf_idx[tr_has_sf, 0]]).sum())
    assert sf_diff_f_check == 0, f"BUG: {sf_diff_f_check} same-form neighbors have different formula!"
    assert sf_same_k_check == 0, f"BUG: {sf_same_k_check} same-form neighbors have identical key!"

    prep_digests = compute_prep_molecule_split_digests(prep_dir)
    peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    wall_s = round(time.monotonic() - t0, 2)

    tr_heavy = mass[train_idx] >= 500.0
    tr_real = source[train_idx] == 0
    tr_dist = source[train_idx] == 1

    # Save xform_nbrs_v6
    xf_dir = out_root / "xform_nbrs_v6"
    xf_dir.mkdir(parents=True, exist_ok=True)
    np.save(xf_dir / "xform_nbr_idx.npy", xf_idx)
    np.save(xf_dir / "xform_nbr_tan.npy", xf_tan)
    np.save(xf_dir / "xform_nbr_cnt.npy", xf_cnt)
    xf_man = {
        "format": "gc_v6_xform_train_neighbors_v1",
        "prep_dir": str(prep_dir),
        "n_total_mols": int(n_total),
        **prep_digests,
        "h2_mask_sha256": prep_manifest["h2_mask_sha256"],
        "v4_overlap": 0,
        "h2_lib_overlap": 0,
        "val_nbr_leak": 0,
        "same_formula_check": xf_same_f_check,
        "k": int(k_xform),
        "min_tan": float(min_tan_xform),
        "max_tan": float(max_tan_xform),
        "n_train": int(n_tr),
        "total_directed_pairs": int(xf_cnt[train_idx].sum()),
        "train_cov_ge1": round(float((xf_cnt[train_idx] > 0).mean()), 4),
        "train_heavy500_cov_ge1": round(float((xf_cnt[train_idx][tr_heavy] > 0).mean()), 4),
        "train_real_cov_ge1": round(float((xf_cnt[train_idx][tr_real] > 0).mean()), 4),
        "train_distill_cov_ge1": round(float((xf_cnt[train_idx][tr_dist] > 0).mean()), 4),
        "mean_nbrs_when_present": round(float(xf_cnt[tr_has_xf].mean()), 2) if len(tr_has_xf) else 0.0,
        "median_top1_tan": round(float(np.median(xf_tan[tr_has_xf, 0].astype(np.float32))), 4) if len(tr_has_xf) else 0.0,
        "peak_vram_reserved_gib": peak_vram,
        "wall_s": wall_s,
        "idx_sha256": _sha256_file(xf_dir / "xform_nbr_idx.npy"),
        "cnt_sha256": _sha256_file(xf_dir / "xform_nbr_cnt.npy"),
    }
    (xf_dir / "manifest.json").write_text(json.dumps(xf_man, indent=2) + "\n")

    # Save same_form_nbrs_v6
    sf_dir = out_root / "same_form_nbrs_v6"
    sf_dir.mkdir(parents=True, exist_ok=True)
    np.save(sf_dir / "same_form_nbr_idx.npy", sf_idx)
    np.save(sf_dir / "same_form_nbr_tan.npy", sf_tan)
    np.save(sf_dir / "same_form_nbr_cnt.npy", sf_cnt)
    sf_man = {
        "format": "gc_v6_same_form_train_neighbors_v1",
        "prep_dir": str(prep_dir),
        "n_total_mols": int(n_total),
        **prep_digests,
        "h2_mask_sha256": prep_manifest["h2_mask_sha256"],
        "v4_overlap": 0,
        "h2_lib_overlap": 0,
        "val_nbr_leak": 0,
        "diff_formula_check": sf_diff_f_check,
        "same_key_check": sf_same_k_check,
        "k": int(k_same),
        "min_tan": float(min_tan_same),
        "max_tan": float(max_tan_same),
        "n_train": int(n_tr),
        "total_directed_pairs": int(sf_cnt[train_idx].sum()),
        "train_cov_ge1": round(float((sf_cnt[train_idx] > 0).mean()), 4),
        "train_heavy500_cov_ge1": round(float((sf_cnt[train_idx][tr_heavy] > 0).mean()), 4),
        "train_real_cov_ge1": round(float((sf_cnt[train_idx][tr_real] > 0).mean()), 4),
        "train_distill_cov_ge1": round(float((sf_cnt[train_idx][tr_dist] > 0).mean()), 4),
        "mean_nbrs_when_present": round(float(sf_cnt[tr_has_sf].mean()), 2) if len(tr_has_sf) else 0.0,
        "median_top1_tan": round(float(np.median(sf_tan[tr_has_sf, 0].astype(np.float32))), 4) if len(tr_has_sf) else 0.0,
        "peak_vram_reserved_gib": peak_vram,
        "wall_s": wall_s,
        "idx_sha256": _sha256_file(sf_dir / "same_form_nbr_idx.npy"),
        "cnt_sha256": _sha256_file(sf_dir / "same_form_nbr_cnt.npy"),
    }
    (sf_dir / "manifest.json").write_text(json.dumps(sf_man, indent=2) + "\n")

    # Save val_real_donors_v6 (strictly for held-val diagnostics)
    vd_dir = out_root / "val_real_donors_v6"
    vd_dir.mkdir(parents=True, exist_ok=True)
    np.save(vd_dir / "val_mol_idx.npy", val_idx)
    np.save(vd_dir / "val_sf_idx.npy", val_sf_idx)
    np.save(vd_dir / "val_sf_cnt.npy", val_sf_cnt)
    np.save(vd_dir / "val_xf_idx.npy", val_xf_idx)
    np.save(vd_dir / "val_xf_cnt.npy", val_xf_cnt)
    vd_man = {
        "format": "gc_v6_val_real_donors_v1",
        "prep_dir": str(prep_dir),
        **prep_digests,
        "n_val": int(n_val),
        "val_sf_cov_ge1": round(float((val_sf_cnt > 0).mean()), 4) if n_val else 0.0,
        "val_xf_cov_ge1": round(float((val_xf_cnt > 0).mean()), 4) if n_val else 0.0,
        "val_sf_n_covered": int((val_sf_cnt > 0).sum()),
        "val_xf_n_covered": int((val_xf_cnt > 0).sum()),
    }
    (vd_dir / "manifest.json").write_text(json.dumps(vd_man, indent=2) + "\n")

    summary = {"xform": xf_man, "same_form": sf_man, "val_donors": vd_man}
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prep-dir", type=Path, required=True)
    ap.add_argument("--fp-path", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--k-xform", type=int, default=24)
    ap.add_argument("--min-tan-xform", type=float, default=0.28)
    ap.add_argument("--max-tan-xform", type=float, default=0.95)
    ap.add_argument("--k-same", type=int, default=16)
    ap.add_argument("--min-tan-same", type=float, default=0.45)
    ap.add_argument("--max-tan-same", type=float, default=0.97)
    ap.add_argument("--chunk", type=int, default=256)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    with usage.Scope() as sc:
        mine_n2_pairs(
            args.prep_dir,
            args.fp_path,
            args.out_root,
            device,
            k_xform=args.k_xform,
            min_tan_xform=args.min_tan_xform,
            max_tan_xform=args.max_tan_xform,
            k_same=args.k_same,
            min_tan_same=args.min_tan_same,
            max_tan_same=args.max_tan_same,
            chunk=args.chunk,
        )
    print(f"[scope] {sc.report()}", flush=True)


if __name__ == "__main__":
    main()
