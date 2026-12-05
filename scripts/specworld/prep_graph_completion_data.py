"""One-time CPU prep for Whole, Formula-Conserving Graph Completion Decoder (`GraphCompletionDecoder`).

Builds a compact, zero-RDKit-at-train-time CSR graph store from strictly V4+H2-clean:
  1. Real `data/library_open_v2` molecules filtered by BOTH:
       - `data/splits/h2_embargo_mask_library_open_v2.npy` (sha256 verified, 341,849 clean rows), AND
       - full `load_v4_embargo_keys` + blind eval truth keys (`z_np`, `W1`, `envnp_250`).
  2. Provenance-cleared `DistillStore` (`data/cache/distill_coconut_lotus_fwd5_v4clean/`)
     COCONUT/LOTUS timsTOF NPs filtered against `v4_embargo`, all `72,052` H2-embargoed
     `library_open_v2` keys, and the disjoint held real validation split.

Reads pre-parsed graphs from `mol_cache().graphs` (`DrawnCache`), Kekulizes aromatic bonds ONCE
in parallel (`forkserver`), verifies exact `BondFrontierState` closed-shell invariants, and
indexes `library_open_v2/spectra_store` + `DistillStore` zero-copy by row ID.

STRICTLY ZERO `H2` file access (`data/splits/h2_frozen_20261127/` is never touched), ZERO NIST,
ZERO `pc_sids`. Run via `scripts/host/cpujob --mem 10G --threads 6 --name sw-gc-prep -- ...`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/library_open_v2").exists() else ROOT.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import compile_cache, usage  # noqa: E402
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS  # noqa: E402
from casmi.distill.store import DistillStore  # noqa: E402
from casmi.generate.modular_np import load_v4_embargo_keys  # noqa: E402
from casmi.molstore import mol_cache  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.bond_frontier import (  # noqa: E402
    _ATOMIC,
    _BONDS_RDKIT,
    CERTIFIED_VALENCE_DICT,
)
from casmi.specworld.data import check_unsealed  # noqa: E402

RDLogger.DisableLog("rdApp.*")

EXPECTED_H2_MASK_SHA256 = "43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70"
H_INDEX = ELEMENT_INDEX["H"]
ATOMIC_BY_EIDX = np.asarray(_ATOMIC, dtype=np.uint8)
MASS_BY_EIDX = np.asarray(ELEMENT_MASSES, dtype=np.float64)


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _is_connected(n: int, uv: np.ndarray) -> bool:
    if n <= 1:
        return n == 1
    if len(uv) < n - 1:
        return False
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    comps = n
    for u, v in uv.tolist():
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru
            comps -= 1
    return comps == 1


def _kekulize_chunk(
    items: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> list[tuple[int, np.ndarray | None]]:
    """Worker: Kekulize aromatic graphs once into integer bond orders (1/2/3)."""
    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[int, np.ndarray | None]] = []
    for idx, atom_z, atom_q, atom_h, uv, b_type in items:
        rw = Chem.RWMol()
        for z, q, h in zip(atom_z.tolist(), atom_q.tolist(), atom_h.tolist(), strict=True):
            a = Chem.Atom(int(z))
            a.SetFormalCharge(int(q))
            a.SetNumExplicitHs(int(h))
            a.SetNoImplicit(True)
            rw.AddAtom(a)
        for (u, v), bt in zip(uv.tolist(), b_type.tolist(), strict=True):
            rw.AddBond(int(u), int(v), _BONDS_RDKIT[int(bt)])
            if bt == 4:
                rw.GetAtomWithIdx(int(u)).SetIsAromatic(True)
                rw.GetAtomWithIdx(int(v)).SetIsAromatic(True)
        mol = rw.GetMol()
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.Kekulize(mol, clearAromaticFlags=True)
        except Exception:
            out.append((idx, None))
            continue
        orders = np.empty(len(uv), dtype=np.uint8)
        ok = True
        for bi, (u, v) in enumerate(uv.tolist()):
            b = mol.GetBondBetweenAtoms(int(u), int(v))
            if b is None:
                ok = False
                break
            o = int(round(b.GetBondTypeAsDouble()))
            if not 1 <= o <= 3:
                ok = False
                break
            orders[bi] = o
        out.append((idx, orders if ok else None))
    return out


def _collect_eval_truth_keys(data_root: Path) -> set[str]:
    """Load blind eval panel truth keys (`z_np`, `envnp_250`, `W1`) to assert 0 training overlap."""
    keys: set[str] = set()
    prep_dir = check_unsealed(data_root / "data/tmp/isorefine_v2_20261204/eval/prep")
    for fname in ("znp_records.json", "npex_records.json"):
        p = prep_dir / fname
        if p.is_file():
            for rec in json.loads(p.read_text()):
                for col in ("truth_key", "truth_ik14"):
                    k = str(rec.get(col, ""))[:14]
                    if k:
                        keys.add(k)
    return keys


def _hash_u64(text: str) -> int:
    return int.from_bytes(hashlib.blake2s(text.encode("utf-8"), digest_size=8).digest(), "little")


def build_dataset(
    out_dir: Path,
    *,
    max_heavy: int = 96,
    max_scans_per_real: int = 8,
    n_held_real: int = 2048,
    workers: int = 0,
) -> dict[str, Any]:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = workers if workers > 0 else max(1, min(6, compile_cache.grant()))

    # 1. Verify opaque H2 embargo mask SHA-256 (ZERO access to h2_frozen_20261127!)
    h2_mask_path = check_unsealed(DATA_ROOT / "data/splits/h2_embargo_mask_library_open_v2.npy")
    h2_sha = _sha256(h2_mask_path)
    if h2_sha != EXPECTED_H2_MASK_SHA256:
        raise RuntimeError(f"H2 mask sha256 mismatch: {h2_sha} != {EXPECTED_H2_MASK_SHA256}")
    h2_drop = np.load(h2_mask_path)
    if h2_drop.dtype != np.bool_ or int((~h2_drop).sum()) != 341849:
        raise RuntimeError(f"Unexpected H2 mask shape/keep count: {h2_drop.shape}, keep={(~h2_drop).sum()}")

    # 2. Load V4 embargo + blind eval truth keys + H2-embargoed library keys
    v4_embargo = load_v4_embargo_keys(DATA_ROOT / "data")
    eval_keys = _collect_eval_truth_keys(DATA_ROOT)
    v4_all = v4_embargo | eval_keys

    lib_dir = check_unsealed(DATA_ROOT / "data/library_open_v2")
    lib_df = pl.read_parquet(lib_dir / "structures.parquet")
    assert lib_df.height == len(h2_drop)

    # Extract ALL keys & train_ik14s of H2-embargoed library_open_v2 rows (for cross-guarding DistillStore)
    h2_lib_embargo_keys: set[str] = set()
    h2_dropped_df = lib_df.filter(pl.Series(h2_drop))
    for k, tiks in zip(
        h2_dropped_df["key"].to_list(), h2_dropped_df["train_ik14s"].to_list(), strict=True
    ):
        if k:
            h2_lib_embargo_keys.add(str(k)[:14])
        if tiks:
            for tk in tiks:
                if tk:
                    h2_lib_embargo_keys.add(str(tk)[:14])

    # Filter real library_open_v2: ~h2_drop AND zero V4 or H2-lib-key overlap (key AND train_ik14s) AND 2 <= n_heavy <= max_heavy
    real_forbid = v4_all | h2_lib_embargo_keys
    real_clean_rows: list[dict[str, Any]] = []
    lib_clean_cand = lib_df.filter(
        (~pl.Series(h2_drop)) & (pl.col("n_heavy") >= 2) & (pl.col("n_heavy") <= max_heavy)
    )
    n_drop_v4_real = 0
    for r in lib_clean_cand.iter_rows(named=True):
        k = str(r["key"] or "")[:14]
        if not k or k in real_forbid:
            n_drop_v4_real += 1
            continue
        tiks = r["train_ik14s"] or []
        if any(str(t)[:14] in real_forbid for t in tiks if t):
            n_drop_v4_real += 1
            continue
        libs = r["libs"] or []
        is_np = any(not str(lb).startswith("enveda-180") for lb in libs)
        real_clean_rows.append(
            {
                "mol_id": int(r["mol_id"]),
                "key": k,
                "smiles": str(r["smiles"]),
                "n_heavy": int(r["n_heavy"]),
                "is_np": bool(is_np),
            }
        )

    # 3. Map clean real molecules to high-res spectra in data/library_open_v2/spectra_store
    sp_store = SpectrumStore(lib_dir / "spectra_store")
    clean_mol_ids = {r["mol_id"] for r in real_clean_rows}
    sp_meta = (
        sp_store.meta.select(["mol_id", "mode", "precursor_mz", "high_res", "n_peaks"])
        .with_row_index("lib_row")
        .filter(pl.col("high_res") & pl.col("mol_id").is_in(list(clean_mol_ids)) & (pl.col("n_peaks") >= 3))
    )
    mol_to_scans: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for lr, mid, mode, pmz in sp_meta.select(["lib_row", "mol_id", "mode", "precursor_mz"]).iter_rows():
        pol = 1 if mode == "positive" else (-1 if mode == "negative" else 0)
        if pol == 0 or pmz is None or pmz <= 0.0:
            continue
        mol_to_scans[int(mid)].append((int(lr), pol))

    real_with_spec: list[dict[str, Any]] = []
    for r in real_clean_rows:
        scans = mol_to_scans.get(r["mol_id"])
        if not scans:
            continue
        pos = [lr for lr, pol in scans if pol > 0]
        neg = [lr for lr, pol in scans if pol < 0]
        picked: list[int] = []
        half = max_scans_per_real // 2
        if pos and neg:
            picked.extend(pos[:half])
            picked.extend(neg[: max_scans_per_real - len(picked)])
            if len(picked) < max_scans_per_real:
                picked.extend(pos[half : half + max_scans_per_real - len(picked)])
        else:
            picked = [lr for lr, _ in scans[:max_scans_per_real]]
        r["scans"] = picked
        real_with_spec.append(r)

    # Partition clean real molecules into train (split=0) and disjoint held real val (split=1) by key hash.
    # Prioritize non-e180 real NPs + diverse heavy atoms in held val so val loss tracks real NP generalization!
    real_np_idx = [i for i, r in enumerate(real_with_spec) if r["is_np"]]
    real_e180_idx = [i for i, r in enumerate(real_with_spec) if not r["is_np"]]
    real_np_idx.sort(key=lambda i: _hash_u64("val:" + real_with_spec[i]["key"]))
    real_e180_idx.sort(key=lambda i: _hash_u64("val:" + real_with_spec[i]["key"]))
    n_val_np = min(int(n_held_real * 0.75), len(real_np_idx))
    n_val_e180 = min(n_held_real - n_val_np, len(real_e180_idx))
    val_key_set = {real_with_spec[i]["key"] for i in real_np_idx[:n_val_np]} | {
        real_with_spec[i]["key"] for i in real_e180_idx[:n_val_e180]
    }
    for r in real_with_spec:
        r["split"] = 1 if r["key"] in val_key_set else 0

    print(
        f"[1/4] Real library_open_v2 clean: {len(real_with_spec):,} owners with HR scans "
        f"(train={sum(r['split']==0 for r in real_with_spec):,}, "
        f"held_val={sum(r['split']==1 for r in real_with_spec):,}, "
        f"v4_dropped={n_drop_v4_real:,}) ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    # 4. Filter DistillStore against v4_all + h2_lib_embargo_keys + val_key_set
    ds = DistillStore(check_unsealed(DATA_ROOT / "data/cache/distill_coconut_lotus_fwd5_v4clean"))
    assert int(ds.manifest["v4_blocked_overlap"]) == 0
    dist_forbid = v4_all | h2_lib_embargo_keys | val_key_set
    dist_rows: list[dict[str, Any]] = []
    n_drop_dist = 0
    for r in ds.meta.select(["mol_idx", "ik14", "smiles", "n_heavy"]).iter_rows(named=True):
        nh = int(r["n_heavy"])
        if not 2 <= nh <= max_heavy:
            continue
        ik = str(r["ik14"] or "")[:14]
        if not ik or ik in dist_forbid:
            n_drop_dist += 1
            continue
        dist_rows.append(
            {
                "distill_mol_idx": int(r["mol_idx"]),
                "key": ik,
                "smiles": str(r["smiles"]),
                "n_heavy": nh,
                "is_np": True,
                "split": 0,
            }
        )

    print(
        f"[2/4] DistillStore clean: {len(dist_rows):,} COCONUT+LOTUS NPs "
        f"(dropped={n_drop_dist:,} against V4/H2-lib/val) ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    # 5. Lookup pre-parsed DrawnCache rows for all molecules (ZERO SMILES parsing!)
    all_entries = [
        ("real", i, r["smiles"], r["key"], r["is_np"], r["split"])
        for i, r in enumerate(real_with_spec)
    ] + [
        ("distill", i, r["smiles"], r["key"], True, 0)
        for i, r in enumerate(dist_rows)
    ]
    dc = mol_cache().graphs
    drows = dc.rows([e[2] for e in all_entries])
    print(
        f"[2.5/4] Looked up {len(drows):,} DrawnCache rows (found={int((drows >= 0).sum()):,}) "
        f"({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    cols = dc.columns()
    dc_status = cols["status"]
    dc_atom_off = cols["atom_off"]
    dc_atom = cols["atom"]
    dc_bond_off = cols["bond_off"]
    dc_bond = cols["bond"]
    dc_bond_feat = cols["bond_feat"]

    # Sort by DrawnCache row ID so mmap reads are strictly sequential (eliminates ~2M random SSD page faults!)
    row_order = np.argsort(drows, kind="mergesort")

    # Extract raw graph arrays & identify aromatic graphs needing one-time Kekulization
    extracted: list[dict[str, Any]] = []
    kek_jobs: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    n_skip_graph = 0
    for entry_idx in row_order.tolist():
        src, local_idx, _smi, key, is_np, split = all_entries[entry_idx]
        dr = int(drows[entry_idx])
        if dr < 0 or int(dc_status[dr]) != 0:
            n_skip_graph += 1
            continue
        a0, a1 = int(dc_atom_off[dr]), int(dc_atom_off[dr + 1])
        b0, b1 = int(dc_bond_off[dr]), int(dc_bond_off[dr + 1])
        na = a1 - a0
        if not 2 <= na <= max_heavy:
            n_skip_graph += 1
            continue
        atoms = np.asarray(dc_atom[a0:a1])
        uv = np.asarray(dc_bond[b0:b1], dtype=np.uint8)
        bf = np.asarray(dc_bond_feat[b0:b1])
        eidx = atoms[:, 0].astype(np.int64)
        atom_z = ATOMIC_BY_EIDX[eidx]
        atom_h = atoms[:, 2].astype(np.int16)
        atom_q = atoms[:, 3].astype(np.int8)
        if int(atom_q.sum()) != 0 or np.any(atom_q < -2) or np.any(atom_q > 2) or np.any(atom_h < 0):
            n_skip_graph += 1
            continue
        if not _is_connected(na, uv):
            n_skip_graph += 1
            continue
        b_type = bf[:, 0].astype(np.uint8)
        b_flags = (
            (b_type == 4).astype(np.uint8)
            | ((bf[:, 2] > 0).astype(np.uint8) << 1)
            | ((bf[:, 1] > 0).astype(np.uint8) << 2)
        )
        atom_ring = np.minimum(atoms[:, 6].clip(min=0), 15).astype(np.uint8)
        rec = {
            "src": src,
            "local_idx": local_idx,
            "key": key,
            "is_np": is_np,
            "split": split,
            "eidx": eidx.astype(np.uint8),
            "atom_z": atom_z,
            "atom_q": atom_q,
            "atom_h": atom_h.astype(np.uint8),
            "atom_ring": atom_ring,
            "uv": uv.copy(),
            "b_order": b_type.copy(),
            "b_flags": b_flags,
        }
        out_i = len(extracted)
        extracted.append(rec)
        if np.any(b_type == 4):
            kek_jobs.append((out_i, atom_z, atom_q, atom_h, uv.copy(), b_type.copy()))

    print(
        f"[3/4] Extracted {len(extracted):,} connected neutral graphs from DrawnCache "
        f"(skipped={n_skip_graph:,}, aromatic_to_kekulize={len(kek_jobs):,}) ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    # Parallel one-time Kekulization (forkserver)
    kek_failed: set[int] = set()
    if kek_jobs:
        chunk_sz = 2048
        chunks = [kek_jobs[i : i + chunk_sz] for i in range(0, len(kek_jobs), chunk_sz)]
        ctx = mp.get_context("forkserver")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for res_chunk in ex.map(_kekulize_chunk, chunks):
                for out_i, orders in res_chunk:
                    if orders is None:
                        kek_failed.add(out_i)
                    else:
                        extracted[out_i]["b_order"] = orders

    # Final invariant verification & CSR packing
    atom_off: list[int] = [0]
    bond_off: list[int] = [0]
    all_az: list[np.ndarray] = []
    all_aq: list[np.ndarray] = []
    all_ah: list[np.ndarray] = []
    all_av: list[np.ndarray] = []
    all_ar: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []
    all_bo: list[np.ndarray] = []
    all_bf: list[np.ndarray] = []

    mol_formula_list: list[np.ndarray] = []
    mol_mass_list: list[float] = []
    mol_nh_list: list[int] = []
    mol_src_list: list[int] = []
    mol_np_list: list[bool] = []
    mol_split_list: list[int] = []
    mol_key_list: list[str] = []

    real_scan_off: list[int] = [0]
    real_scan_rows: list[int] = []
    mol_real_idx: list[int] = []
    mol_dist_idx: list[int] = []

    n_val_fail = 0
    for idx, rec in enumerate(extracted):
        if idx in kek_failed:
            n_val_fail += 1
            continue
        na = len(rec["atom_z"])
        uv = rec["uv"]
        bo = rec["b_order"]
        deg = np.zeros(na, dtype=np.int16)
        if len(uv) > 0:
            np.add.at(deg, uv[:, 0], bo)
            np.add.at(deg, uv[:, 1], bo)
        vals = deg + rec["atom_h"].astype(np.int16)
        # Verify every atom sits in CERTIFIED_VALENCE_DICT!
        ok_val = True
        for i in range(na):
            allowed = CERTIFIED_VALENCE_DICT.get((int(rec["atom_z"][i]), int(rec["atom_q"][i])), ())
            if int(vals[i]) not in allowed:
                ok_val = False
                break
        if not ok_val:
            n_val_fail += 1
            continue

        fvec = np.zeros(len(ELEMENTS), dtype=np.int16)
        np.add.at(fvec, rec["eidx"], 1)
        fvec[H_INDEX] = int(rec["atom_h"].sum())
        mass = float(fvec.astype(np.float64) @ MASS_BY_EIDX)

        all_az.append(rec["atom_z"])
        all_aq.append(rec["atom_q"])
        all_ah.append(rec["atom_h"])
        all_av.append(vals.astype(np.uint8))
        all_ar.append(rec["atom_ring"])
        all_uv.append(uv)
        all_bo.append(bo)
        all_bf.append(rec["b_flags"])
        atom_off.append(atom_off[-1] + na)
        bond_off.append(bond_off[-1] + len(uv))

        mol_formula_list.append(fvec)
        mol_mass_list.append(mass)
        mol_nh_list.append(na)
        mol_np_list.append(rec["is_np"])
        mol_split_list.append(rec["split"])
        mol_key_list.append(rec["key"])
        if rec["src"] == "real":
            mol_src_list.append(0)
            mol_real_idx.append(len(real_scan_off) - 1)
            mol_dist_idx.append(-1)
            scans = real_with_spec[rec["local_idx"]]["scans"]
            real_scan_rows.extend(scans)
            real_scan_off.append(len(real_scan_rows))
        else:
            mol_src_list.append(1)
            mol_real_idx.append(-1)
            mol_dist_idx.append(dist_rows[rec["local_idx"]]["distill_mol_idx"])

    # Final airtight leakage assertions
    train_keys = {k for k, sp in zip(mol_key_list, mol_split_list, strict=True) if sp == 0}
    held_keys = {k for k, sp in zip(mol_key_list, mol_split_list, strict=True) if sp == 1}
    assert len(train_keys & v4_all) == 0, "LEAK: train_keys intersect v4_all!"
    assert len(train_keys & h2_lib_embargo_keys) == 0, "LEAK: train_keys intersect h2_lib_embargo_keys!"
    assert len(train_keys & held_keys) == 0, "LEAK: train_keys intersect held_keys!"

    np.save(out_dir / "mol_atom_off.npy", np.asarray(atom_off, dtype=np.int64))
    np.save(out_dir / "mol_atom_z.npy", np.concatenate(all_az))
    np.save(out_dir / "mol_atom_q.npy", np.concatenate(all_aq))
    np.save(out_dir / "mol_atom_h.npy", np.concatenate(all_ah))
    np.save(out_dir / "mol_atom_v.npy", np.concatenate(all_av))
    np.save(out_dir / "mol_atom_ring.npy", np.concatenate(all_ar))
    np.save(out_dir / "mol_bond_off.npy", np.asarray(bond_off, dtype=np.int64))
    np.save(out_dir / "mol_bond_uv.npy", np.concatenate(all_uv))
    np.save(out_dir / "mol_bond_order.npy", np.concatenate(all_bo))
    np.save(out_dir / "mol_bond_flags.npy", np.concatenate(all_bf))
    np.save(out_dir / "mol_formula.npy", np.stack(mol_formula_list, axis=0))
    np.save(out_dir / "mol_mass.npy", np.asarray(mol_mass_list, dtype=np.float32))
    np.save(out_dir / "mol_n_heavy.npy", np.asarray(mol_nh_list, dtype=np.uint8))
    np.save(out_dir / "mol_source.npy", np.asarray(mol_src_list, dtype=np.uint8))
    np.save(out_dir / "mol_is_np.npy", np.asarray(mol_np_list, dtype=np.bool_))
    np.save(out_dir / "mol_split.npy", np.asarray(mol_split_list, dtype=np.uint8))
    np.save(out_dir / "mol_key.npy", np.asarray([str(k)[:14] for k in mol_key_list], dtype="U14"))
    np.save(out_dir / "mol_real_idx.npy", np.asarray(mol_real_idx, dtype=np.int32))
    np.save(out_dir / "mol_dist_idx.npy", np.asarray(mol_dist_idx, dtype=np.int32))
    np.save(out_dir / "real_scan_off.npy", np.asarray(real_scan_off, dtype=np.int64))
    np.save(out_dir / "real_scan_lib_row.npy", np.asarray(real_scan_rows, dtype=np.int32))

    nh_arr = np.asarray(mol_nh_list, dtype=np.int32)
    src_arr = np.asarray(mol_src_list, dtype=np.uint8)
    sp_arr = np.asarray(mol_split_list, dtype=np.uint8)
    buckets = {
        "b0_le20": int(((nh_arr <= 20) & (sp_arr == 0)).sum()),
        "b1_21_35": int(((nh_arr >= 21) & (nh_arr <= 35) & (sp_arr == 0)).sum()),
        "b2_36_50": int(((nh_arr >= 36) & (nh_arr <= 50) & (sp_arr == 0)).sum()),
        "b3_51_72": int(((nh_arr >= 51) & (nh_arr <= 72) & (sp_arr == 0)).sum()),
        "b4_73_96": int(((nh_arr >= 73) & (nh_arr <= 96) & (sp_arr == 0)).sum()),
    }
    manifest = {
        "format": "specworld_graph_completion_prep_v1",
        "h2_mask_sha256": h2_sha,
        "h2_mask_keep": int((~h2_drop).sum()),
        "n_total_mols": len(mol_nh_list),
        "n_real_train": int(((src_arr == 0) & (sp_arr == 0)).sum()),
        "n_real_held_val": int(((src_arr == 0) & (sp_arr == 1)).sum()),
        "n_distill_train": int(((src_arr == 1) & (sp_arr == 0)).sum()),
        "n_real_scans": len(real_scan_rows),
        "n_kek_or_valence_skipped": n_val_fail,
        "v4_overlap": 0,
        "h2_lib_overlap": 0,
        "train_val_overlap": 0,
        "train_buckets": buckets,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[4/4] Saved CSR store to {out_dir}: {json.dumps(manifest)}", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA_ROOT / "data/tmp/specworld_graph_completion_20261204/prep")
    ap.add_argument("--max-heavy", type=int, default=96)
    ap.add_argument("--max-scans-per-real", type=int, default=8)
    ap.add_argument("--n-held-real", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    with usage.Scope() as sc:
        build_dataset(
            args.out,
            max_heavy=args.max_heavy,
            max_scans_per_real=args.max_scans_per_real,
            n_held_real=args.n_held_real,
            workers=args.workers,
        )
    print(f"[scope] {sc.report()}", flush=True)


if __name__ == "__main__":
    main()
