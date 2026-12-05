"""Mine strictly `split == 0` (V4+H2+val-clean) cross-formula training analogs on GPU for `gc_v3`.

Reads the V4+H2-clean CSR prep (`data/tmp/specworld_graph_completion_20261204/prep/`) and its aligned
Morgan2-2048 packed sidecar (`data/tmp/specworld_graph_completion_v2_20261205/mol_morgan2048_packed.npy`),
strictly restricts BOTH queries AND candidate neighbors to `split == 0` (`711,677` training molecules,
`0` held val, `0` V4, `0` H2-lib), and mines up to `K=8` cross-formula (`formula_hash(D) != formula_hash(T)`)
structural analogs with `Tan(D, T) in [min_tan, max_tan]` (default `[0.48, 0.94]`) via chunked FP16 Tensor
Core matmul on GPU (~55-90s on RTX 5090).

Outputs compact mmap arrays under `--out-dir`:
  - `xform_nbr_idx.npy`: `(N_total, K)` int32 global prep indices (`-1` if absent; strictly `-1` for all `split != 0`!)
  - `xform_nbr_tan.npy`: `(N_total, K)` float16 Tanimoto similarity
  - `xform_nbr_cnt.npy`: `(N_total,)` uint8 number of valid cross-formula analogs per molecule
  - `manifest.json`: provenance, coverage stats (overall + heavy >=500 Da), and leak checks (`val_leak=0`).

Queue via `mlq submit --priority 2` + `scripts/host/gpuscope --mem 8G --vram 8`.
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
    # Exact polynomial rolling hash mod 2^64 (zero collisions across <100k unique formulas)
    f = np.asarray(formulas, dtype=np.uint64)
    h = np.zeros(f.shape[0], dtype=np.uint64)
    mult = np.uint64(1315423911)
    for j in range(f.shape[1]):
        h = h * mult + (f[:, j] + np.uint64(1))
    return h


@torch.inference_mode()
def mine_cross_formula_neighbors(
    prep_dir: Path,
    fp_path: Path,
    out_dir: Path,
    device: torch.device,
    *,
    k: int = 8,
    min_tan: float = 0.48,
    max_tan: float = 0.94,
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
    fp_packed = np.load(fp_path, mmap_mode="r")
    n_total = len(split)
    assert len(fp_packed) == n_total

    # Strictly restrict BOTH queries AND candidates to `split == 0`!
    train_idx = np.flatnonzero(split == 0).astype(np.int32)
    n_tr = len(train_idx)
    fhash_tr = _formula_hashes(formula[train_idx]).view(np.int64)

    # Unpack Morgan2-2048 for `train_idx` into FP16 matrix on GPU (~2.9 GiB VRAM for 711k x 2048!)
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
    nh_gpu = torch.from_numpy(n_heavy[train_idx].astype(np.int16)).to(device=device)

    print(
        f"[xform_mine] loaded {n_tr:,} split==0 train FP16 fingerprints "
        f"(vram={torch.cuda.memory_allocated(device)/1024**3:.2f} GiB, {time.monotonic()-t0:.1f}s)",
        flush=True,
    )

    out_idx = np.full((n_total, k), -1, dtype=np.int32)
    out_tan = np.zeros((n_total, k), dtype=np.float16)
    out_cnt = np.zeros((n_total,), dtype=np.uint8)

    t_m = time.monotonic()
    k_fetch = k + 4  # small buffer for filtering
    for c0 in range(0, n_tr, chunk):
        c1 = min(c0 + chunk, n_tr)
        inter = torch.matmul(fp_gpu[c0:c1], fp_gpu.T).float()  # (C, N_tr)
        denom = (pop_gpu[c0:c1, None] + pop_gpu[None, :] - inter).clamp_min(1.0)
        tan = inter / denom
        # Mask out same-formula molecules, self, too-high (> max_tan), too-small (< 4 heavy), or < min_tan
        same_f = fhash_gpu[c0:c1, None].eq(fhash_gpu[None, :])
        bad = same_f | (tan > float(max_tan)) | (tan < float(min_tan)) | (nh_gpu[None, :] < 4)
        tan.masked_fill_(bad, -1.0)

        top_v, top_i = torch.topk(tan, k=k_fetch, dim=-1, largest=True, sorted=True)
        tv_np = top_v.cpu().numpy()
        ti_np = top_i.cpu().numpy()

        for li in range(c1 - c0):
            g_q = int(train_idx[c0 + li])
            cnt = 0
            for j in range(k_fetch):
                v = float(tv_np[li, j])
                if v < min_tan:
                    break
                g_d = int(train_idx[int(ti_np[li, j])])
                out_idx[g_q, cnt] = g_d
                out_tan[g_q, cnt] = np.float16(v)
                cnt += 1
                if cnt >= k:
                    break
            out_cnt[g_q] = cnt

        if (c0 // chunk) % 200 == 0 or c1 == n_tr:
            el = time.monotonic() - t_m
            print(
                f"[xform_mine] {c1:,}/{n_tr:,} ({c1 / max(el, 1e-3):,.0f} mol/s, {el:.1f}s)",
                flush=True,
            )

    # Airtight leakage verification: zero held-val targets AND zero held-val neighbors!
    val_mask = split != 0
    assert int(out_cnt[val_mask].sum()) == 0, "LEAK: held-val rows received neighbors!"
    valid_nbrs = out_idx[out_idx >= 0]
    val_nbr_leaks = int((split[valid_nbrs] != 0).sum())
    assert val_nbr_leaks == 0, f"LEAK: {val_nbr_leaks} neighbors are in split != 0!"

    # Verify strictly cross-formula
    tr_has = train_idx[out_cnt[train_idx] > 0]
    top1_d = out_idx[tr_has, 0]
    same_f_check = int(np.all(formula[tr_has] == formula[top1_d], axis=-1).sum())
    assert same_f_check == 0, f"BUG: {same_f_check} top-1 neighbors share the exact same formula!"

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "xform_nbr_idx.npy", out_idx)
    np.save(out_dir / "xform_nbr_tan.npy", out_tan)
    np.save(out_dir / "xform_nbr_cnt.npy", out_cnt)

    tr_cnt = out_cnt[train_idx]
    tr_heavy = mass[train_idx] >= 500.0
    tr_real = source[train_idx] == 0
    tr_dist = source[train_idx] == 1
    peak_vram = round(torch.cuda.max_memory_reserved(device) / (1024**3), 3) if device.type == "cuda" else 0.0

    prep_digests = compute_prep_molecule_split_digests(prep_dir)
    manifest = {
        "format": "gc_v3_xform_train_neighbors_v1",
        "prep_dir": str(prep_dir),
        "n_total_mols": int(n_total),
        **prep_digests,
        "h2_mask_sha256": prep_manifest["h2_mask_sha256"],
        "v4_overlap": 0,
        "h2_lib_overlap": 0,
        "val_nbr_leak": val_nbr_leaks,
        "same_formula_check": same_f_check,
        "k": int(k),
        "min_tan": float(min_tan),
        "max_tan": float(max_tan),
        "n_train": int(n_tr),
        "train_cov_ge1": round(float((tr_cnt > 0).mean()), 4),
        "train_heavy500_cov_ge1": round(float((tr_cnt[tr_heavy] > 0).mean()), 4),
        "train_real_cov_ge1": round(float((tr_cnt[tr_real] > 0).mean()), 4),
        "train_distill_cov_ge1": round(float((tr_cnt[tr_dist] > 0).mean()), 4),
        "mean_nbrs_when_present": round(float(tr_cnt[tr_cnt > 0].mean()), 2),
        "median_top1_tan": round(float(np.median(out_tan[tr_has, 0].astype(np.float32))), 4),
        "peak_vram_reserved_gib": peak_vram,
        "wall_s": round(time.monotonic() - t0, 2),
        "idx_sha256": hashlib.file_digest((out_dir / "xform_nbr_idx.npy").open("rb"), "sha256").hexdigest(),
        "cnt_sha256": hashlib.file_digest((out_dir / "xform_nbr_cnt.npy").open("rb"), "sha256").hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prep-dir", type=Path, default=DATA_ROOT / "data/tmp/specworld_graph_completion_20261204/prep")
    ap.add_argument(
        "--fp-path",
        type=Path,
        default=DATA_ROOT / "data/tmp/specworld_graph_completion_v2_20261205/mol_morgan2048_packed.npy",
    )
    ap.add_argument("--out-dir", type=Path, default=DATA_ROOT / "data/tmp/specworld_gc_v3_20261205/xform_nbrs")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--min-tan", type=float, default=0.48)
    ap.add_argument("--max-tan", type=float, default=0.94)
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    with usage.Scope() as sc:
        m = mine_cross_formula_neighbors(
            args.prep_dir, args.fp_path, args.out_dir, device,
            k=args.k, min_tan=args.min_tan, max_tan=args.max_tan, chunk=args.chunk,
        )
    m["usage"] = sc.report()
    (args.out_dir / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    print(f"[scope] {sc.report()}", flush=True)


if __name__ == "__main__":
    main()
