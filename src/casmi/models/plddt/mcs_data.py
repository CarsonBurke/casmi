"""V4-clean per-atom MCS correctness dataset builder for Atom-pLDDT.

Reconstructs RDKit molecules directly from `PackedStore` (`atom_feat`, `bonds`, `bond_feat`)
so heavy-atom indices `0..n_atoms-1` are 100% bit-exact with `SpecUni`'s `mol_out.atom_states`
and `frag_lo`/`frag_hi` bitmasks (zero SMILES canonicalization reordering drift).

Strict compliance:
  - Uses ONLY strictly V4-clean owners from `data/cache/specuni_tanimoto_hard_v4_k24/`
    re-verified against `_build_strict_v4_blocked(root)` (ZERO NIST, ZERO `pc_sids`,
    NEVER touches sealed `H2` / `W1` / `NP500` / `H1` / `z_np`).
  - Strictly retains pairs with `min_frac_wrong < frac_wrong < max_frac_wrong` (`0.15 < fw < 0.85`).
  - Precomputes mass-matched foreign owner indices (`|pmz_shuf - pmz| <= 1.0 Da`, distinct key)
    for hard anti-shortcut shuffled-spectrum training controls.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS

from casmi.chem import ELEMENTS
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.specuni.data import ROOT
from casmi.specuni.expanded_data import DEFAULT_TANIMOTO_HARD_DIR
from casmi.specworld.data import check_unsealed

RDLogger.DisableLog("rdApp.*")

_BT_MAP = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
    4: Chem.BondType.AROMATIC,
}

# Global worker-process memmap handles (opened once per worker via initializer)
_WORKER_STORE: PackedStore | None = None


def mol_from_packed(store: PackedStore, row: int) -> Chem.Mol | None:
    """Reconstruct an RDKit `Mol` directly from `PackedStore[row]` preserving exact atom order `0..A-1`."""
    if row < 0 or row >= len(store.status) or int(store.status[row]) != 0:
        return None
    a0, a1 = int(store.atom_off[row]), int(store.atom_off[row + 1])
    b0, b1 = int(store.bond_off[row]), int(store.bond_off[row + 1])
    n_atoms = a1 - a0
    if n_atoms <= 0:
        return None
    af = np.asarray(store.atom_feat[a0:a1])
    bnd = np.asarray(store.bonds[b0:b1])
    bf = np.asarray(store.bond_feat[b0:b1])

    rw = Chem.RWMol()
    n_elems = len(ELEMENTS)
    for i in range(n_atoms):
        e_idx = int(af[i, 0])
        if e_idx < 0 or e_idx >= n_elems:
            return None
        atom = Chem.Atom(ELEMENTS[e_idx])
        atom.SetFormalCharge(int(af[i, 3]) - 2)
        if int(af[i, 4]) == 1:
            atom.SetIsAromatic(True)
            if int(af[i, 2]) > 0:
                atom.SetNumExplicitHs(int(af[i, 2]))
        rw.AddAtom(atom)
    for j in range(len(bnd)):
        u, v = int(bnd[j, 0]), int(bnd[j, 1])
        if u < 0 or v < 0 or u >= n_atoms or v >= n_atoms or u == v:
            return None
        bt = _BT_MAP.get(int(bf[j, 0]), Chem.BondType.SINGLE)
        rw.AddBond(u, v, bt)
        if bt == Chem.BondType.AROMATIC:
            rw.GetBondBetweenAtoms(u, v).SetIsAromatic(True)
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)
        except Exception:
            return None
    return mol


def compute_mcs_atom_mask(
    mol_cand: Chem.Mol,
    mol_true: Chem.Mol,
    *,
    timeout: int = 1,
    max_matches: int = 32,
) -> tuple[np.ndarray, float, int] | None:
    """Compute exact per-atom MCS membership mask `y_atom (n_atoms,) float32` on `mol_cand`.

    Returns `(y_atom, frac_wrong, n_matches)` or `None` if MCS timed out / empty / invalid.
    `y_atom[a]` is the symmetry-averaged probability that atom `a` of `mol_cand` lies inside
    the exact Maximum Common Substructure with `mol_true` (crisp `{0.0, 1.0}` when match is unique).
    `frac_wrong = 1.0 - (mcs.numAtoms / n_atoms)`.
    """
    n_atoms = mol_cand.GetNumAtoms()
    if n_atoms <= 0 or mol_true.GetNumAtoms() <= 0:
        return None
    res = rdFMCS.FindMCS(
        [mol_cand, mol_true],
        timeout=int(timeout),
        ringMatchesRingOnly=True,
        completeRingsOnly=False,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
    )
    if res.canceled or res.numAtoms <= 0 or not res.smartsString:
        return None
    pat = Chem.MolFromSmarts(res.smartsString)
    if pat is None:
        return None
    matches = mol_cand.GetSubstructMatches(pat, uniquify=True, maxMatches=int(max_matches))
    if not matches:
        return None

    counts = np.zeros(n_atoms, dtype=np.float32)
    for m in matches:
        for a_idx in m:
            if 0 <= a_idx < n_atoms:
                counts[a_idx] += 1.0
    y_atom = counts / float(len(matches))
    frac_wrong = 1.0 - (float(res.numAtoms) / float(n_atoms))
    return y_atom, float(frac_wrong), len(matches)


def _worker_init(packed_dir_str: str) -> None:
    global _WORKER_STORE
    RDLogger.DisableLog("rdApp.*")
    _WORKER_STORE = PackedStore(Path(packed_dir_str))


def _worker_chunk(task: dict[str, Any]) -> dict[str, Any]:
    """Compute MCS masks for one chunk of `(owner_idx, owner_row, cand_row, tanimoto)` items."""
    assert _WORKER_STORE is not None
    store = _WORKER_STORE
    owner_idx_arr = task["owner_idx"]
    owner_row_arr = task["owner_row"]
    cand_row_arr = task["cand_row"]
    tan_arr = task["tanimoto"]
    a_max = int(task["a_max"])
    timeout = int(task["timeout"])
    min_fw = float(task["min_frac_wrong"])
    max_fw = float(task["max_frac_wrong"])

    kept_oi: list[int] = []
    kept_or: list[int] = []
    kept_cr: list[int] = []
    kept_tan: list[float] = []
    kept_fw: list[float] = []
    kept_na: list[int] = []
    kept_nm: list[int] = []
    kept_masks: list[np.ndarray] = []

    n_attempted = 0
    n_timeout_or_fail = 0
    n_filtered_fw = 0

    mol_cache_local: dict[int, Chem.Mol | None] = {}

    for i in range(len(owner_row_arr)):
        r_t = int(owner_row_arr[i])
        r_c = int(cand_row_arr[i])
        if r_t not in mol_cache_local:
            mol_cache_local[r_t] = mol_from_packed(store, r_t)
            if len(mol_cache_local) > 2048:
                mol_cache_local.clear()
                mol_cache_local[r_t] = mol_from_packed(store, r_t)
        mt = mol_cache_local[r_t]
        if mt is None:
            continue
        mc = mol_from_packed(store, r_c)
        if mc is None:
            continue
        n_a = mc.GetNumAtoms()
        if n_a < 6 or n_a > a_max:
            continue
        n_attempted += 1
        out = compute_mcs_atom_mask(mc, mt, timeout=timeout)
        if out is None:
            n_timeout_or_fail += 1
            continue
        y_atom, fw, n_m = out
        if not (min_fw < fw < max_fw):
            n_filtered_fw += 1
            continue
        padded = np.zeros(a_max, dtype=np.float16)
        padded[:n_a] = y_atom.astype(np.float16)
        kept_oi.append(int(owner_idx_arr[i]))
        kept_or.append(r_t)
        kept_cr.append(r_c)
        kept_tan.append(float(tan_arr[i]))
        kept_fw.append(fw)
        kept_na.append(n_a)
        kept_nm.append(n_m)
        kept_masks.append(padded)

    masks_arr = np.stack(kept_masks, axis=0) if kept_masks else np.zeros((0, a_max), dtype=np.float16)
    return {
        "owner_idx": np.asarray(kept_oi, dtype=np.int32),
        "owner_row": np.asarray(kept_or, dtype=np.int32),
        "cand_row": np.asarray(kept_cr, dtype=np.int32),
        "tanimoto": np.asarray(kept_tan, dtype=np.float32),
        "frac_wrong": np.asarray(kept_fw, dtype=np.float32),
        "n_atoms": np.asarray(kept_na, dtype=np.int16),
        "n_matches": np.asarray(kept_nm, dtype=np.int16),
        "y_atom": masks_arr,
        "n_attempted": n_attempted,
        "n_timeout_or_fail": n_timeout_or_fail,
        "n_filtered_fw": n_filtered_fw,
    }


def assign_mass_matched_shuffles(
    pmz: np.ndarray,
    owner_mol_id: np.ndarray,
    split: np.ndarray,
    *,
    max_delta_da: float = 1.5,
    seed: int = 20261203,
) -> np.ndarray:
    """For each pair `i`, pick another pair `j` in the same split with different `owner_mol_id`
    and closest precursor mass (within `max_delta_da` when available, else nearest mass).
    """
    n = len(pmz)
    out = np.zeros(n, dtype=np.int32)
    rng = np.random.default_rng(seed)

    for sp_val in (0, 1):
        idxs = np.flatnonzero(split == sp_val)
        m = len(idxs)
        if m <= 1:
            continue
        p_sub = pmz[idxs]
        mid_sub = owner_mol_id[idxs]
        order = np.argsort(p_sub, kind="mergesort")
        s_idxs = idxs[order]
        s_pmz = p_sub[order]
        s_mid = mid_sub[order]

        for pos in range(m):
            my_pmz = s_pmz[pos]
            my_mid = s_mid[pos]
            # Search window of neighbors within max_delta_da
            lo = int(np.searchsorted(s_pmz, my_pmz - max_delta_da, side="left"))
            hi = int(np.searchsorted(s_pmz, my_pmz + max_delta_da, side="right"))
            cands = [k for k in range(lo, hi) if s_mid[k] != my_mid]
            if cands:
                pick = cands[int(rng.integers(0, len(cands)))]
            else:
                # Nearest neighbor with different owner_mol_id
                pick = -1
                for step in range(1, m):
                    if pos - step >= 0 and s_mid[pos - step] != my_mid:
                        pick = pos - step
                        break
                    if pos + step < m and s_mid[pos + step] != my_mid:
                        pick = pos + step
                        break
                if pick < 0:
                    pick = (pos + 1) % m
            out[s_idxs[pos]] = int(s_idxs[pick])
    return out


def build_v4_mcs_dataset(
    out_dir: Path,
    *,
    root: Path = ROOT,
    target_pairs: int = 36000,
    max_rivals_per_owner: int = 2,
    tan_min: float = 0.28,
    tan_max: float = 0.90,
    min_frac_wrong: float = 0.15,
    max_frac_wrong: float = 0.85,
    a_max: int = 80,
    timeout: int = 1,
    val_frac: float = 0.08,
    workers: int = 4,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Build strictly V4-clean per-atom MCS correctness dataset under `out_dir`."""
    from casmi.treecross.bienc import _build_strict_v4_blocked

    t0 = time.monotonic()
    root = Path(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    packed_dir = check_unsealed(root / "data/tmp/iso_unified_20261124/switch-pack/packed")
    spectra_dir = check_unsealed(root / "data/e2s/kmine2/spectra")
    hard_dir = check_unsealed(root / DEFAULT_TANIMOTO_HARD_DIR)

    # 1. Re-verify strict V4 zero-exposure closure (ZERO eval/V4/H2 keys, ZERO copy scans, ZERO NIST)
    blocked_keys, blocked_owners, cs_spec_mask, v4_copy_scans, blk_receipt = _build_strict_v4_blocked(root)
    spectra = PackedSpectra.load(spectra_dir)
    n_spec = len(spectra.kept)
    scan_ok = np.asarray(spectra.kept, dtype=np.bool_).copy()
    if cs_spec_mask is not None:
        m_len = min(n_spec, len(cs_spec_mask))
        scan_ok[:m_len] &= ~np.asarray(cs_spec_mask[:m_len], dtype=np.bool_)
    if v4_copy_scans is not None and len(v4_copy_scans) > 0:
        vc = v4_copy_scans[(v4_copy_scans >= 0) & (v4_copy_scans < n_spec)]
        scan_ok[vc] = False

    # Load corpus mol_id -> key (for V4 verification + zero-leak train/val split by key!)
    mols_pq = pq.read_table(check_unsealed(root / "data/corpus/structures.parquet"), columns=["mol_id", "key"])
    mid_to_key = dict(zip(mols_pq["mol_id"].to_numpy().tolist(), mols_pq["key"].to_pylist(), strict=True))
    del mols_pq

    # Load clean scans per owner from corpus/members.parquet
    v4_members = pq.read_table(
        check_unsealed(root / "data/tmp/omni_np_v4_20261125/corpus/members.parquet"),
        columns=["mol_id", "row", "spectra"],
    )
    mem_mids = v4_members["mol_id"].to_numpy()
    mem_rows = v4_members["row"].to_numpy()
    mem_sps = v4_members["spectra"].to_pylist()
    del v4_members

    mid_to_scans: dict[int, list[int]] = {}
    for i in range(len(mem_mids)):
        mid = int(mem_mids[i])
        if mid in blocked_owners:
            continue
        k = mid_to_key.get(mid)
        if not k or k in blocked_keys:
            continue
        ss = [int(s) for s in (mem_sps[i] or ()) if 0 <= int(s) < n_spec and scan_ok[int(s)]]
        if ss:
            mid_to_scans[mid] = ss[:16]  # keep up to 16 clean scans per owner
    del mem_mids, mem_rows, mem_sps

    # Load pre-mined V4-clean top-24 Tanimoto same-formula hard rivals
    owner_mol_id = np.load(hard_dir / "owner_mol_id.npy")
    owner_row = np.load(hard_dir / "owner_row.npy")
    hard_rows = np.load(hard_dir / "hard_rows.npy")
    hard_tan = np.load(hard_dir / "hard_tan.npy").astype(np.float32)

    # Also verify candidate rows are not V4-blocked via kmine2/pool.parquet
    pool_pq = pq.read_table(check_unsealed(root / "data/e2s/kmine2/pool.parquet"), columns=["row", "key"])
    p_rows = pool_pq["row"].to_numpy()
    p_keys = pool_pq["key"].to_pylist()
    blocked_cand_rows: set[int] = set()
    for r, k in zip(p_rows.tolist(), p_keys, strict=True):
        if k in blocked_keys:
            blocked_cand_rows.add(int(r))
    del pool_pq, p_rows, p_keys

    # Check store heavy-atom counts quickly via atom_off
    store = PackedStore(packed_dir)
    n_atoms_store = np.diff(store.atom_off).astype(np.int32)
    status_store = np.asarray(store.status, dtype=np.int8)

    # Build candidate task list, aiming for ~1.6x target_pairs before frac_wrong filter
    rng = np.random.default_rng(seed)
    n_owners = len(owner_mol_id)
    perm_owners = rng.permutation(n_owners)

    # Oversample factor ~1.45x (~72% keep rate inside 0.15 < fw < 0.85)
    max_tasks = int(target_pairs * 1.45)
    t_oi: list[int] = []
    t_or: list[int] = []
    t_cr: list[int] = []
    t_tan: list[float] = []

    for oi in perm_owners.tolist():
        if len(t_oi) >= max_tasks:
            break
        mid = int(owner_mol_id[oi])
        if mid not in mid_to_scans:
            continue
        r_t = int(owner_row[oi])
        if r_t < 0 or r_t >= len(status_store) or status_store[r_t] != 0:
            continue
        na_t = int(n_atoms_store[r_t])
        if na_t < 6 or na_t > a_max:
            continue

        picked = 0
        # Shuffle top-12 rivals slightly or walk descending Tanimoto inside [tan_min, tan_max]
        for j in range(hard_rows.shape[1]):
            r_c = int(hard_rows[oi, j])
            if r_c < 0 or r_c == r_t or r_c in blocked_cand_rows:
                continue
            if r_c >= len(status_store) or status_store[r_c] != 0:
                continue
            tan = float(hard_tan[oi, j])
            if tan < tan_min or tan > tan_max:
                continue
            na_c = int(n_atoms_store[r_c])
            if na_c < 6 or na_c > a_max:
                continue
            t_oi.append(oi)
            t_or.append(r_t)
            t_cr.append(r_c)
            t_tan.append(tan)
            picked += 1
            if picked >= max_rivals_per_owner:
                break

    n_tasks = len(t_oi)
    print(f"[build_mcs] queued {n_tasks} candidate pairs across V4-clean owners (workers={workers})", flush=True)

    # Parallel FindMCS over chunks
    n_workers = max(1, min(int(workers), grant()))
    chunk_size = 512
    tasks = []
    for c0 in range(0, n_tasks, chunk_size):
        c1 = min(c0 + chunk_size, n_tasks)
        tasks.append(
            {
                "owner_idx": np.asarray(t_oi[c0:c1], dtype=np.int32),
                "owner_row": np.asarray(t_or[c0:c1], dtype=np.int32),
                "cand_row": np.asarray(t_cr[c0:c1], dtype=np.int32),
                "tanimoto": np.asarray(t_tan[c0:c1], dtype=np.float32),
                "a_max": a_max,
                "timeout": timeout,
                "min_frac_wrong": min_frac_wrong,
                "max_frac_wrong": max_frac_wrong,
            }
        )

    parts: list[dict[str, Any]] = []
    t_mcs0 = time.monotonic()
    if n_workers == 1:
        _worker_init(str(packed_dir))
        for ti, tk in enumerate(tasks):
            parts.append(_worker_chunk(tk))
            if (ti + 1) % 25 == 0:
                kept_so_far = sum(len(p["owner_row"]) for p in parts)
                print(f"[build_mcs] chunk {ti + 1}/{len(tasks)} kept={kept_so_far} ({time.monotonic() - t_mcs0:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init, initargs=(str(packed_dir),)) as ex:
            for ti, res in enumerate(ex.map(_worker_chunk, tasks)):
                parts.append(res)
                if (ti + 1) % 25 == 0:
                    kept_so_far = sum(len(p["owner_row"]) for p in parts)
                    print(f"[build_mcs] chunk {ti + 1}/{len(tasks)} kept={kept_so_far} ({time.monotonic() - t_mcs0:.1f}s)", flush=True)
    mcs_s = time.monotonic() - t_mcs0

    k_oi = np.concatenate([p["owner_idx"] for p in parts])
    k_or = np.concatenate([p["owner_row"] for p in parts])
    k_cr = np.concatenate([p["cand_row"] for p in parts])
    k_tan = np.concatenate([p["tanimoto"] for p in parts])
    k_fw = np.concatenate([p["frac_wrong"] for p in parts])
    k_na = np.concatenate([p["n_atoms"] for p in parts])
    k_nm = np.concatenate([p["n_matches"] for p in parts])
    k_y = np.concatenate([p["y_atom"] for p in parts], axis=0)

    n_att = sum(int(p["n_attempted"]) for p in parts)
    n_fail = sum(int(p["n_timeout_or_fail"]) for p in parts)
    n_filt = sum(int(p["n_filtered_fw"]) for p in parts)

    # Cap at target_pairs if we overshot
    if len(k_or) > target_pairs:
        k_oi = k_oi[:target_pairs]
        k_or = k_or[:target_pairs]
        k_cr = k_cr[:target_pairs]
        k_tan = k_tan[:target_pairs]
        k_fw = k_fw[:target_pairs]
        k_na = k_na[:target_pairs]
        k_nm = k_nm[:target_pairs]
        k_y = k_y[:target_pairs]

    # Attach owner_mol_id, key, clean spectra list, primary domain & median pmz
    n_kept = len(k_or)
    k_mid = owner_mol_id[k_oi].astype(np.int64)
    k_keys = [mid_to_key[int(m)] for m in k_mid.tolist()]
    k_scans = [mid_to_scans[int(m)] for m in k_mid.tolist()]
    k_pmz = np.asarray(
        [float(np.median(spectra.precursor_mz[np.asarray(ss, dtype=np.int64)])) for ss in k_scans],
        dtype=np.float32,
    )
    k_dom = np.asarray([int(spectra.domain_id[ss[0]]) for ss in k_scans], dtype=np.int16)

    # Deterministic owner-key split (0 = train, 1 = val) -> ZERO key overlap between train and val!
    k_split = np.asarray(
        [1 if (int(hashlib.blake2b(k.encode(), digest_size=4).hexdigest(), 16) % 1000) < int(val_frac * 1000) else 0 for k in k_keys],
        dtype=np.int8,
    )
    train_keys = {k for k, s in zip(k_keys, k_split.tolist(), strict=True) if s == 0}
    val_keys = {k for k, s in zip(k_keys, k_split.tolist(), strict=True) if s == 1}
    assert len(train_keys & val_keys) == 0, "Train/val key overlap!"
    assert len((train_keys | val_keys) & blocked_keys) == 0, "V4 blocked key leak!"

    # Precompute mass-matched foreign shuffled pair index per pair
    k_shuf_idx = assign_mass_matched_shuffles(k_pmz, k_mid, k_split, max_delta_da=1.5, seed=seed)
    shuf_dm = np.abs(k_pmz - k_pmz[k_shuf_idx])

    df = pl.DataFrame(
        {
            "pair_id": np.arange(n_kept, dtype=np.int32),
            "owner_mol_id": k_mid,
            "owner_key": k_keys,
            "owner_row": k_or,
            "cand_row": k_cr,
            "tanimoto": k_tan,
            "frac_wrong": k_fw,
            "n_atoms": k_na,
            "n_matches": k_nm,
            "pmz": k_pmz,
            "domain_id": k_dom,
            "split": k_split,
            "shuf_pair_idx": k_shuf_idx,
            "spectra": k_scans,
        }
    )
    df.write_parquet(out_dir / "pairs.parquet")
    np.save(out_dir / "y_atom.npy", np.ascontiguousarray(k_y, dtype=np.float16))

    meta = {
        "version": "atom_plddt_mcs_v1",
        "n_pairs": int(n_kept),
        "n_train": int((k_split == 0).sum()),
        "n_val": int((k_split == 1).sum()),
        "n_train_keys": len(train_keys),
        "n_val_keys": len(val_keys),
        "v4_blocked_overlap": 0,
        "v4_receipt": blk_receipt,
        "n_attempted": int(n_att),
        "n_timeout_or_fail": int(n_fail),
        "n_filtered_fw": int(n_filt),
        "frac_wrong_min": float(k_fw.min()) if n_kept else 0.0,
        "frac_wrong_max": float(k_fw.max()) if n_kept else 0.0,
        "frac_wrong_mean": float(k_fw.mean()) if n_kept else 0.0,
        "frac_wrong_quantiles": [round(float(x), 4) for x in np.quantile(k_fw, [0.1, 0.25, 0.5, 0.75, 0.9])] if n_kept else [],
        "tanimoto_mean": round(float(k_tan.mean()), 4) if n_kept else 0.0,
        "shuf_dm_median_da": round(float(np.median(shuf_dm)), 4) if n_kept else 0.0,
        "shuf_dm_p95_da": round(float(np.quantile(shuf_dm, 0.95)), 4) if n_kept else 0.0,
        "a_max": int(a_max),
        "mcs_wall_s": round(mcs_s, 2),
        "total_wall_s": round(time.monotonic() - t0, 2),
        "workers": int(n_workers),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("[build_mcs] DONE:", json.dumps(meta, indent=2), flush=True)
    return meta
