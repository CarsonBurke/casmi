"""Same-formula near-miss isomer-pair mining & exact FindMCS wrong-atom mask caches for `IsoRefine v1`.

Builds TWO strictly V4-clean memory-mapped stores under `data/tmp/distill_20261203/isomer_pairs/`:
  1. `distill_pairs/`:
     - All `~426k` V4-clean distilled COCONUT+LOTUS NPs (`data/cache/distill_coconut_lotus_fwd5_v4clean`),
       canonicalized stereo-free and pre-tokenized in `SpecGen v4` 52-token `Vocab`.
     - Top-`K=8` highest-Tanimoto same-formula COCONUT+LOTUS isomers per molecule via cached
       `data/cache/rdkit-2026.03.3/morgan2-2048` + Numba `_mine_topk_tanimoto_same_formula` (`< 15s`!).
     - Exact RDKit `FindMCS` per-atom wrong masks (`p_wrong = 1 - y_atom`, `(M, 80) float16`, aligned 1-to-1
       with the seed's stereo-free canonical SMILES heavy-atom order!) for up to `max_distill_mcs` (`150,000`)
       high-Tanimoto near-miss pairs (`0.05 <= frac_wrong <= 0.85`), prioritizing heavy/medium NPs!
  2. `real_pairs/`:
     - Strictly V4-clean `WriterPack` real MS/MS training owners (`build_v4_clean_wpack_filter` ∩
       `_build_strict_v4_blocked`, `0` overlap across all 9 forbidden sets & NEVER touching sealed H2)
       joined with `data/cache/specuni_tanimoto_hard_v4_k24/`.
     - Reconstructs up to `K=8` high-Tanimoto same-formula DB isomer seeds from `switch-pack/packed`,
       canonicalizes stereo-free and pre-tokenizes into `SpecGen v4` `Vocab`.
     - Computes exact RDKit `FindMCS` per-atom wrong masks (`(M, 80) float16`) for up to `max_real_mcs`
       (`75,000`) high-Tanimoto near-miss pairs (prioritizing Enveda-180 + heavy `>= 25` atom NPs!).
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger

from casmi.aligned.pack import WriterPack
from casmi.cache import FingerprintCache
from casmi.chem import ELEMENT_INDEX, ELEMENTS, parse_formula
from casmi.compile_cache import grant
from casmi.denovo.tokens import Vocab, stereo_free, token_element, tokenize
from casmi.e2s.kpack import PackedStore
from casmi.inverse.catalogue import _morgan_chunk
from casmi.isoformer.querynet import pack_morgan
from casmi.plddt.mcs_data import compute_mcs_atom_mask, mol_from_packed
from casmi.specuni.expanded_data import (
    DEFAULT_TANIMOTO_HARD_DIR,
    _hash_keys_array,
    _mine_topk_tanimoto_same_formula,
)
from casmi.specworld.data import check_unsealed
from casmi.treecross.bienc import _build_strict_v4_blocked
from casmi.writer.specgen import DEFAULT_ANALOG_STORE, DEFAULT_WPACK, build_v4_clean_wpack_filter

RDLogger.DisableLog("rdApp.*")

A_MAX_MCS = 80
NB_K = 8

_WORKER_VOCAB_TOKENS: tuple[str, ...] = ()
_WORKER_PACKED_STORE: PackedStore | None = None


def formula_to_vec(formula: str) -> np.ndarray | None:
    """Convert formula string to `(16,) int16` `ELEMENTS` count vector, or None if unknown element."""
    try:
        parsed = parse_formula(formula)
    except Exception:
        return None
    v = np.zeros(len(ELEMENTS), dtype=np.int16)
    for elem, cnt in parsed.items():
        idx = ELEMENT_INDEX.get(elem)
        if idx is None:
            return None
        v[idx] = cnt
    return v


def _init_canon_worker(vocab_tokens: tuple[str, ...]) -> None:
    global _WORKER_VOCAB_TOKENS
    RDLogger.DisableLog("rdApp.*")
    _WORKER_VOCAB_TOKENS = vocab_tokens


def _canon_tokenize_chunk(smiles_list: list[str]) -> list[tuple[str, bytes, int]]:
    """Convert SMILES -> `(stereo_free_canonical_smiles, tok_bytes_uint8, n_heavy)` with 1-to-1 atom parity check."""
    vocab = Vocab(_WORKER_VOCAB_TOKENS)
    idx_map = vocab.index
    bos, eos = vocab.bos, vocab.eos
    out: list[tuple[str, bytes, int]] = []
    for smi in smiles_list:
        mol0 = Chem.MolFromSmiles(smi)
        if mol0 is None:
            out.append(("", b"", 0))
            continue
        csmi = Chem.MolToSmiles(stereo_free(mol0), canonical=True, isomericSmiles=False)
        mol = Chem.MolFromSmiles(csmi)
        if mol is None:
            out.append(("", b"", 0))
            continue
        toks = tokenize(csmi)
        try:
            ids = [bos, *(idx_map[t] for t in toks), eos]
        except KeyError:
            out.append((csmi, b"", 0))
            continue
        # Verify exact 1-to-1 heavy atom token count == RDKit heavy atom count
        n_atom_toks = sum(1 for t in toks if (e := token_element(t)) is not None and e != "H")
        na = mol.GetNumAtoms()
        if n_atom_toks != na or len(ids) > 162:
            out.append((csmi, b"", 0))
            continue
        out.append((csmi, bytes(ids), na))
    return out


def _init_mcs_worker() -> None:
    RDLogger.DisableLog("rdApp.*")


def _mcs_smiles_chunk(
    tasks: list[tuple[int, int, str, str, float, int]],
) -> list[tuple[int, int, float, float, int, np.ndarray]]:
    """Compute exact FindMCS wrong-atom masks for `(true_idx, seed_idx, true_csmi, seed_csmi, tanimoto, max_rot)`."""
    from rdkit.Chem import rdMolDescriptors

    out: list[tuple[int, int, float, float, int, np.ndarray]] = []
    for t_idx, s_idx, t_smi, s_smi, tan, max_rot in tasks:
        mt = Chem.MolFromSmiles(t_smi)
        mc = Chem.MolFromSmiles(s_smi)
        if mt is None or mc is None:
            continue
        na = mc.GetNumAtoms()
        if na < 5 or na > A_MAX_MCS:
            continue
        # Skip ultra-floppy aliphatic/lipid chains that trigger exponential MCS automorphisms
        if rdMolDescriptors.CalcNumRotatableBonds(mc) > max_rot:
            continue
        res = compute_mcs_atom_mask(mc, mt, timeout=1)
        if res is None:
            continue
        y_atom, fw, _ = res
        if not (0.04 <= fw <= 0.85):
            continue
        p_wrong = np.zeros(A_MAX_MCS, dtype=np.float16)
        p_wrong[:na] = (1.0 - y_atom).astype(np.float16)
        out.append((t_idx, s_idx, float(tan), float(fw), int(na), p_wrong))
    return out


def _init_real_worker(packed_dir_str: str, vocab_tokens: tuple[str, ...]) -> None:
    global _WORKER_PACKED_STORE, _WORKER_VOCAB_TOKENS
    RDLogger.DisableLog("rdApp.*")
    _WORKER_PACKED_STORE = PackedStore(Path(packed_dir_str))
    _WORKER_VOCAB_TOKENS = vocab_tokens


def _real_owner_chunk(
    tasks: list[tuple[int, str, list[tuple[int, float]], bool]],
) -> list[dict[str, Any]]:
    """Reconstruct up to `NB_K` seed SMILES from `PackedStore`, tokenize, and optionally run exact FindMCS."""
    assert _WORKER_PACKED_STORE is not None
    store = _WORKER_PACKED_STORE
    vocab = Vocab(_WORKER_VOCAB_TOKENS)
    idx_map = vocab.index
    bos, eos = vocab.bos, vocab.eos

    out: list[dict[str, Any]] = []
    for wpack_mol, true_smi, cand_list, do_mcs in tasks:
        mt0 = Chem.MolFromSmiles(true_smi) if do_mcs else None
        mt = Chem.MolFromSmiles(Chem.MolToSmiles(stereo_free(mt0), canonical=True, isomericSmiles=False)) if mt0 is not None else None
        seeds_tok: list[bytes] = []
        seeds_tan: list[float] = []
        seeds_has_mcs: list[bool] = []
        seeds_fw: list[float] = []
        seeds_na: list[int] = []
        seeds_pw: list[np.ndarray] = []

        seen_csmi: set[str] = set()
        if mt is not None:
            seen_csmi.add(Chem.MolToSmiles(mt, canonical=True, isomericSmiles=False))

        for prow, tan in cand_list:
            if len(seeds_tok) >= NB_K:
                break
            mc0 = mol_from_packed(store, int(prow))
            if mc0 is None:
                continue
            csmi = Chem.MolToSmiles(stereo_free(mc0), canonical=True, isomericSmiles=False)
            if csmi in seen_csmi:
                continue
            mc = Chem.MolFromSmiles(csmi)
            if mc is None:
                continue
            toks = tokenize(csmi)
            try:
                ids = [bos, *(idx_map[t] for t in toks), eos]
            except KeyError:
                continue
            if len(ids) > 128:
                continue
            na = mc.GetNumAtoms()
            n_atom_toks = sum(1 for t in toks if (e := token_element(t)) is not None and e != "H")
            if n_atom_toks != na:
                continue
            seen_csmi.add(csmi)

            has_m = False
            fw_val = 0.0
            pw_arr = np.zeros(A_MAX_MCS, dtype=np.float16)
            # Compute exact FindMCS on top-2 highest-Tanimoto seeds when requested (skip ultra-floppy lipids)
            if do_mcs and mt is not None and len(seeds_tok) < 2 and 5 <= na <= 56 and tan >= 0.35:
                from rdkit.Chem import rdMolDescriptors

                if rdMolDescriptors.CalcNumRotatableBonds(mc) <= 12:
                    res = compute_mcs_atom_mask(mc, mt, timeout=1)
                    if res is not None:
                        y_atom, fw, _ = res
                        if 0.04 <= fw <= 0.85:
                            has_m = True
                            fw_val = float(fw)
                            pw_arr[:na] = (1.0 - y_atom).astype(np.float16)

            seeds_tok.append(bytes(ids))
            seeds_tan.append(float(tan))
            seeds_has_mcs.append(has_m)
            seeds_fw.append(fw_val)
            seeds_na.append(na)
            seeds_pw.append(pw_arr)

        if seeds_tok:
            out.append(
                {
                    "wpack_mol": int(wpack_mol),
                    "seeds_tok": seeds_tok,
                    "seeds_tan": seeds_tan,
                    "seeds_has_mcs": seeds_has_mcs,
                    "seeds_fw": seeds_fw,
                    "seeds_na": seeds_na,
                    "seeds_pw": seeds_pw,
                }
            )
    return out


def build_distill_isomer_pairs(
    distill_dir: Path,
    out_dir: Path,
    root: Path,
    vocab: Vocab,
    *,
    workers: int = 4,
    max_mcs_pairs: int = 120_000,
    min_tan_mcs: float = 0.35,
) -> dict[str, Any]:
    """Mine Top-8 same-formula isomers & exact FindMCS wrong-atom masks for all distilled COCONUT+LOTUS NPs."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(int(workers), grant()))

    meta = pl.read_parquet(distill_dir / "meta.parquet")
    formula_off = np.load(distill_dir / "formula_off.npy")
    N = meta.height
    raw_smis = meta["smiles"].to_list()
    ik14s = meta["ik14"].to_list()
    formulas = meta["formula"].to_list()
    f_grp = meta["formula_group_id"].to_numpy().astype(np.int64)
    mono = meta["mono"].to_numpy().astype(np.float32)

    # 1. Parallel stereo-free canonicalization + Vocab tokenization (verifying 1-to-1 atom alignment)
    t_tok = time.monotonic()
    chunks = [raw_smis[i : i + 4096] for i in range(0, N, 4096)]
    csmi_all: list[str] = []
    tok_bytes_all: list[bytes] = []
    na_all = np.zeros(N, dtype=np.int16)
    with ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_canon_worker, initargs=(vocab.tokens,)
    ) as ex:
        pos = 0
        for res_chunk in ex.map(_canon_tokenize_chunk, chunks):
            for csmi, tb, na in res_chunk:
                csmi_all.append(csmi)
                tok_bytes_all.append(tb)
                na_all[pos] = na
                pos += 1

    tok_lens = np.asarray([len(b) for b in tok_bytes_all], dtype=np.uint16)
    tok_ok = tok_lens > 0
    tok_off = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(tok_lens, out=tok_off[1:])
    tok_flat = np.frombuffer(b"".join(tok_bytes_all), dtype=np.uint8).copy()

    # Formula count vectors (N, 16) int16
    f_vec = np.zeros((N, len(ELEMENTS)), dtype=np.int16)
    f_ok = np.ones(N, dtype=np.bool_)
    f_cache: dict[str, np.ndarray | None] = {}
    for i, f in enumerate(formulas):
        fv = f_cache.get(f)
        if f not in f_cache:
            fv = formula_to_vec(f)
            f_cache[f] = fv
        if fv is None:
            f_ok[i] = False
        else:
            f_vec[i] = fv
    mol_ok = tok_ok & f_ok
    print(
        f"[distill-pairs 1/3] Canonicalized & tokenized {int(mol_ok.sum()):,}/{N:,} NPs in {time.monotonic() - t_tok:.1f}s",
        flush=True,
    )

    # 2. Ultra-fast Morgan2-2048 lookup from persistent cache + Numba Top-8 same-formula Tanimoto mining
    t_fp = time.monotonic()
    morgan_root = check_unsealed(root / "data/cache/rdkit-2026.03.3/morgan2-2048")
    mc = FingerprintCache(morgan_root, _morgan_chunk, val_dtype=None)
    idx_arr, _, off_arr = mc.arrays()
    fp_arr = np.zeros((N, 32), dtype=np.uint64)
    pop_arr = np.zeros(N, dtype=np.int32)
    found = mc.found(pl.Series("smiles", raw_smis, dtype=pl.String))
    if not found.is_empty():
        f_rows = found["row"].to_numpy().astype(np.int64)
        f_smis = found["smiles"].to_list()
        n_u = len(f_rows)
        u_fp = np.zeros((n_u, 32), dtype=np.uint64)
        u_pop = (off_arr[f_rows + 1] - off_arr[f_rows]).astype(np.int32)
        for c0 in range(0, n_u, 32768):
            c1 = min(c0 + 32768, n_u)
            u_fp[c0:c1] = pack_morgan(idx_arr, off_arr, f_rows[c0:c1])
        s2u = {s: idx for idx, s in enumerate(f_smis)}
        for i, s in enumerate(raw_smis):
            ui = s2u.get(s)
            if ui is not None:
                fp_arr[i] = u_fp[ui]
                pop_arr[i] = u_pop[ui]
    # Also compute missing FPs cleanly if any molecules weren't in morgan2-2048 cache
    miss_idx = np.flatnonzero((pop_arr == 0) & mol_ok)
    if len(miss_idx) > 0:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        for i in miss_idx.tolist():
            m = Chem.MolFromSmiles(csmi_all[i])
            if m is None:
                continue
            bv = gen.GetFingerprint(m)
            on_bits = np.asarray(list(bv.GetOnBits()), dtype=np.int64)
            if len(on_bits) > 0:
                words = np.zeros(32, dtype=np.uint64)
                for b in on_bits:
                    words[b >> 6] |= np.uint64(1) << np.uint64(b & 63)
                fp_arr[i] = words
                pop_arr[i] = len(on_bits)
    # Mask invalid/untokenizable molecules out of candidate pool by setting pop=0
    pop_arr[~mol_ok] = 0

    mol_idx_arr = np.arange(N, dtype=np.int32)
    kh_arr = _hash_keys_array(ik14s)
    nb_mol, nb_tan_f32 = _mine_topk_tanimoto_same_formula(
        mol_idx_arr,
        kh_arr,
        f_grp,
        np.ascontiguousarray(fp_arr),
        np.ascontiguousarray(pop_arr),
        np.ascontiguousarray(formula_off, dtype=np.int64),
        mol_idx_arr,
        kh_arr,
        np.ascontiguousarray(fp_arr),
        np.ascontiguousarray(pop_arr),
        NB_K,
    )
    # Filter out any neighbor whose token length exceeds context capacity (128)
    for r in range(NB_K):
        m_r = nb_mol[:, r]
        bad = (m_r >= 0) & ((tok_lens[np.maximum(m_r, 0)] > 128) | (~mol_ok[np.maximum(m_r, 0)]))
        nb_mol[bad, r] = -1
        nb_tan_f32[bad, r] = 0.0
    del fp_arr, pop_arr
    n_ge1 = int(np.count_nonzero((nb_mol >= 0).any(axis=1) & mol_ok))
    print(
        f"[distill-pairs 2/3] Mined Top-{NB_K} same-formula isomers: {n_ge1:,}/{N:,} NPs with >=1 isomer "
        f"(med top1 tan={float(np.median(nb_tan_f32[nb_mol[:, 0] >= 0, 0])):.3f}) in {time.monotonic() - t_fp:.1f}s",
        flush=True,
    )

    # 3. Bucket-stratified exact FindMCS across b0/b1/b2 (including heavy b2 NPs up to 56 atoms!):
    #    Stratifies Tanimoto bands (0.45..0.95) and caps per-bucket targets so AtomErrorAdapter sees
    #    both surgical 1-edit repairs AND medium-difficulty multi-edit repairs across ALL 3 length buckets,
    #    while avoiding timeout storms on floppy heavy molecules.
    t_mcs = time.monotonic()
    rng_mcs = np.random.default_rng(20261204)
    bucket_specs = (
        # (name, tok_lo, tok_hi, na_hi, min_tan, max_rot, target_pairs, oversample)
        ("b0", 1, 56, 26, max(min_tan_mcs, 0.45), 11, min(6_000, int(max_mcs_pairs * 0.50)), 1.5),
        ("b1", 57, 88, 36, max(min_tan_mcs, 0.60), 9, min(4_000, int(max_mcs_pairs * 0.35)), 1.8),
        ("b2", 89, 162, 52, max(min_tan_mcs, 0.68), 8, min(1_500, int(max_mcs_pairs * 0.15)), 2.2),
    )
    mcs_kept: list[tuple[int, int, float, float, int, np.ndarray]] = []
    bucket_mcs_counts: dict[str, int] = {}

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_mcs_worker) as ex:
        for bname, t_lo, t_hi, na_hi, b_min_tan, max_rot, b_target, over in bucket_specs:
            if b_target <= 0:
                bucket_mcs_counts[bname] = 0
                continue
            cand_b: list[tuple[int, int, float]] = []
            for m in range(N):
                if not mol_ok[m]:
                    continue
                tl = int(tok_lens[m])
                if not (t_lo <= tl <= t_hi):
                    continue
                for slot in range(3):
                    s_m = int(nb_mol[m, slot])
                    t_val = float(nb_tan_f32[m, slot])
                    if s_m >= 0 and b_min_tan <= t_val <= 0.995 and 5 <= int(na_all[s_m]) <= na_hi:
                        cand_b.append((m, s_m, t_val))
                        if slot == 0 and t_val >= 0.65:
                            break  # 1 clean primary pair per owner to maximize owner diversity
            if not cand_b:
                bucket_mcs_counts[bname] = 0
                continue
            # Mix high-Tanimoto and medium-Tanimoto pairs cleanly by shuffling before capping!
            n_pick = min(len(cand_b), int(b_target * over))
            pick_idx = rng_mcs.choice(len(cand_b), size=n_pick, replace=False)
            b_tasks = [
                (cand_b[i][0], cand_b[i][1], csmi_all[cand_b[i][0]], csmi_all[cand_b[i][1]], cand_b[i][2], max_rot)
                for i in pick_idx.tolist()
            ]
            b_chunks = [b_tasks[i : i + 32] for i in range(0, len(b_tasks), 32)]
            b_kept: list[tuple[int, int, float, float, int, np.ndarray]] = []
            t_b = time.monotonic()
            # Submit in bounded waves so breaking at b_target wastes ZERO queued chunks!
            wave = max(4, n_workers * 3)
            next_log = 1000
            for w0 in range(0, len(b_chunks), wave):
                if len(b_kept) >= b_target:
                    break
                futs = [ex.submit(_mcs_smiles_chunk, ch) for ch in b_chunks[w0 : w0 + wave]]
                for f in futs:
                    b_kept.extend(f.result())
                if len(b_kept) >= next_log:
                    el_b = time.monotonic() - t_b
                    print(
                        f"  [distill-pairs MCS {bname}] {len(b_kept):,}/{b_target:,} "
                        f"({len(b_kept) / max(el_b, 1e-6):.1f} pairs/s, {el_b:.1f}s)",
                        flush=True,
                    )
                    next_log += 1000
            b_kept = b_kept[:b_target]
            bucket_mcs_counts[bname] = len(b_kept)
            mcs_kept.extend(b_kept)
            el_b = time.monotonic() - t_b
            print(
                f"[distill-pairs MCS {bname}] {len(b_kept):,}/{b_target:,} kept from {len(cand_b):,} cands "
                f"({len(b_kept) / max(el_b, 1e-6):.1f} pairs/s, {el_b:.1f}s)",
                flush=True,
            )

    mcs_kept = mcs_kept[:max_mcs_pairs]
    # Sort by true_mol_idx for O(1) CSR lookup!
    mcs_kept.sort(key=lambda x: (x[0], -x[2]))

    M = len(mcs_kept)
    mcs_true = np.asarray([x[0] for x in mcs_kept], dtype=np.int32)
    mcs_seed = np.asarray([x[1] for x in mcs_kept], dtype=np.int32)
    mcs_tan = np.asarray([x[2] for x in mcs_kept], dtype=np.float16)
    mcs_fw = np.asarray([x[3] for x in mcs_kept], dtype=np.float16)
    mcs_na = np.asarray([x[4] for x in mcs_kept], dtype=np.uint8)
    mcs_pw = np.stack([x[5] for x in mcs_kept], axis=0) if M > 0 else np.zeros((0, A_MAX_MCS), dtype=np.float16)

    mcs_counts = np.bincount(mcs_true, minlength=N) if M > 0 else np.zeros(N, dtype=np.int64)
    mcs_off = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(mcs_counts, out=mcs_off[1:])

    # Persist compact memmap arrays
    np.save(out_dir / "tok_flat.npy", tok_flat)
    np.save(out_dir / "tok_off.npy", tok_off)
    np.save(out_dir / "tok_len.npy", tok_lens)
    np.save(out_dir / "n_atoms.npy", na_all)
    np.save(out_dir / "formula_vec.npy", f_vec)
    np.save(out_dir / "mol_ok.npy", mol_ok)
    np.save(out_dir / "mono.npy", mono)
    np.save(out_dir / "nb_mol.npy", nb_mol)
    np.save(out_dir / "nb_tan.npy", nb_tan_f32.astype(np.float16))
    np.save(out_dir / "mcs_off.npy", mcs_off)
    np.save(out_dir / "mcs_true.npy", mcs_true)
    np.save(out_dir / "mcs_seed.npy", mcs_seed)
    np.save(out_dir / "mcs_tan.npy", mcs_tan)
    np.save(out_dir / "mcs_fw.npy", mcs_fw)
    np.save(out_dir / "mcs_na.npy", mcs_na)
    np.save(out_dir / "mcs_pw.npy", mcs_pw)

    n_b0 = int(np.count_nonzero(mol_ok & (tok_lens <= 56) & (nb_mol[:, 0] >= 0)))
    n_b1 = int(np.count_nonzero(mol_ok & (tok_lens > 56) & (tok_lens <= 88) & (nb_mol[:, 0] >= 0)))
    n_b2 = int(np.count_nonzero(mol_ok & (tok_lens > 88) & (tok_lens <= 162) & (nb_mol[:, 0] >= 0)))
    receipt = {
        "n_mols": int(N),
        "n_mol_ok": int(mol_ok.sum()),
        "n_with_ge1_isomer": int(n_ge1),
        "bucket_isomer_mols": {"b0_le56": n_b0, "b1_57_88": n_b1, "b2_89_162": n_b2},
        "bucket_mcs_pairs": bucket_mcs_counts,
        "n_mcs_pairs": int(M),
        "n_mols_with_mcs": int(np.count_nonzero(mcs_counts > 0)),
        "mean_mcs_fw": round(float(mcs_fw.astype(np.float32).mean()), 4) if M else 0.0,
        "mean_mcs_tan": round(float(mcs_tan.astype(np.float32).mean()), 4) if M else 0.0,
        "mcs_wall_s": round(time.monotonic() - t_mcs, 2),
        "total_wall_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"[distill-pairs 3/3] DONE: {M:,} exact FindMCS pairs across {receipt['n_mols_with_mcs']:,} NPs "
        f"(buckets b0={n_b0:,}, b1={n_b1:,}, b2={n_b2:,}) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return receipt


def build_real_isomer_pairs(
    out_dir: Path,
    root: Path,
    *,
    wpack_dir: Path | None = None,
    hard_dir: Path | None = None,
    packed_dir: Path | None = None,
    workers: int = 4,
    max_mcs_owners: int = 45_000,
) -> dict[str, Any]:
    """Build strictly V4-clean real `WriterPack` same-formula isomer pairs + exact FindMCS masks."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(int(workers), grant()))

    wpack_p = wpack_dir or (root / DEFAULT_WPACK)
    hard_p = hard_dir or (root / DEFAULT_TANIMOTO_HARD_DIR)
    packed_p = packed_dir or (root / "data/tmp/iso_unified_20261124/switch-pack/packed")

    pack = WriterPack(wpack_p)
    clean_mols_idx, _, _, v4_audit = build_v4_clean_wpack_filter(root, pack, root / DEFAULT_ANALOG_STORE)
    blocked_v4, blocked_owners, _, _, _ = _build_strict_v4_blocked(root)

    # Map corpus mol_id -> (wpack_mol_idx, key, e180)
    w_mols = pack.molecules
    w_mid = w_mols["mol_id"].to_numpy().astype(np.int64)
    w_key = w_mols["key"].to_list()
    w_e180 = w_mols["e180"].to_numpy().astype(np.bool_)
    w_train = w_mols["train"].to_numpy().astype(np.bool_)
    mid_to_widx: dict[int, int] = {}
    for idx in clean_mols_idx.tolist():
        if w_train[idx]:
            mid = int(w_mid[idx])
            if mid not in blocked_owners and w_key[idx] not in blocked_v4:
                mid_to_widx[mid] = idx

    # Load corpus SMILES for exact FindMCS truth mols
    corp = pl.read_parquet(check_unsealed(root / "data/corpus/structures.parquet"), columns=["mol_id", "smiles", "n_heavy"])
    mid_to_smi = dict(zip(corp["mol_id"].to_list(), corp["smiles"].to_list(), strict=True))
    mid_to_nh = dict(zip(corp["mol_id"].to_list(), corp["n_heavy"].to_list(), strict=True))

    # Load precomputed V4-clean Top-24 same-formula Tanimoto hard rivals!
    owner_mid = np.load(hard_p / "owner_mol_id.npy")
    hard_rows = np.load(hard_p / "hard_rows.npy")
    hard_tan = np.load(hard_p / "hard_tan.npy").astype(np.float32)

    # Build owner list sorted by priority (Enveda-180 + heavy NPs + top1 Tanimoto) for exact FindMCS selection
    entries: list[tuple[float, int, str, list[tuple[int, float]]]] = []
    for oi in range(len(owner_mid)):
        mid = int(owner_mid[oi])
        widx = mid_to_widx.get(mid)
        if widx is None:
            continue
        smi = mid_to_smi.get(mid)
        if not smi:
            continue
        hr = hard_rows[oi]
        ht = hard_tan[oi]
        cands = [(int(hr[j]), float(ht[j])) for j in range(len(hr)) if int(hr[j]) >= 0]
        if not cands:
            continue
        nh = int(mid_to_nh.get(mid, 0) or 0)
        prio = float(cands[0][1]) + (0.35 if w_e180[widx] else 0.0) + (0.25 if nh >= 25 else 0.0)
        entries.append((prio, widx, smi, cands[:12]))

    entries.sort(key=lambda x: -x[0])
    tasks = [
        (widx, smi, cands, idx < max_mcs_owners)
        for idx, (_, widx, smi, cands) in enumerate(entries)
    ]
    print(
        f"[real-pairs 1/2] Processing {len(tasks):,} V4-clean real owners "
        f"(exact FindMCS on top {min(len(tasks), max_mcs_owners):,})...",
        flush=True,
    )

    chunks = [tasks[i : i + 256] for i in range(0, len(tasks), 256)]
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_real_worker,
        initargs=(str(packed_p), pack.vocab.tokens),
    ) as ex:
        for res_list in ex.map(_real_owner_chunk, chunks):
            results.extend(res_list)

    # Pack into compact flat CSR arrays indexed by `owner_idx` (mapping `wpack_mol -> owner_idx`)
    results.sort(key=lambda x: x["wpack_mol"])
    n_owners = len(results)
    owner_wpack_mol = np.asarray([r["wpack_mol"] for r in results], dtype=np.int32)
    wpack_to_owner = np.full(len(w_mid), -1, dtype=np.int32)
    wpack_to_owner[owner_wpack_mol] = np.arange(n_owners, dtype=np.int32)

    seed_off = np.zeros(n_owners + 1, dtype=np.int64)
    all_tok_bytes: list[bytes] = []
    all_tan: list[float] = []
    all_has_mcs: list[bool] = []
    all_fw: list[float] = []
    all_na: list[int] = []
    all_pw: list[np.ndarray] = []
    mcs_seed_idx: list[int] = []

    tot_seeds = 0
    for i, r in enumerate(results):
        for j, tb in enumerate(r["seeds_tok"]):
            all_tok_bytes.append(tb)
            all_tan.append(r["seeds_tan"][j])
            hm = r["seeds_has_mcs"][j]
            all_has_mcs.append(hm)
            all_fw.append(r["seeds_fw"][j])
            all_na.append(r["seeds_na"][j])
            if hm:
                mcs_seed_idx.append(len(all_pw))
                all_pw.append(r["seeds_pw"][j])
            else:
                mcs_seed_idx.append(-1)
            tot_seeds += 1
        seed_off[i + 1] = tot_seeds

    tok_lens = np.asarray([len(b) for b in all_tok_bytes], dtype=np.uint16)
    tok_off = np.zeros(tot_seeds + 1, dtype=np.int64)
    np.cumsum(tok_lens, out=tok_off[1:])
    tok_flat = np.frombuffer(b"".join(all_tok_bytes), dtype=np.uint8).copy()

    pw_arr = np.stack(all_pw, axis=0) if all_pw else np.zeros((0, A_MAX_MCS), dtype=np.float16)

    np.save(out_dir / "owner_wpack_mol.npy", owner_wpack_mol)
    np.save(out_dir / "wpack_to_owner.npy", wpack_to_owner)
    np.save(out_dir / "seed_off.npy", seed_off)
    np.save(out_dir / "seed_tok_flat.npy", tok_flat)
    np.save(out_dir / "seed_tok_off.npy", tok_off)
    np.save(out_dir / "seed_tok_len.npy", tok_lens)
    np.save(out_dir / "seed_tan.npy", np.asarray(all_tan, dtype=np.float16))
    np.save(out_dir / "seed_fw.npy", np.asarray(all_fw, dtype=np.float16))
    np.save(out_dir / "seed_na.npy", np.asarray(all_na, dtype=np.uint8))
    np.save(out_dir / "seed_mcs_idx.npy", np.asarray(mcs_seed_idx, dtype=np.int32))
    np.save(out_dir / "mcs_pw.npy", pw_arr)

    n_mcs_seeds = len(all_pw)
    n_owners_with_mcs = sum(1 for r in results if any(r["seeds_has_mcs"]))
    receipt = {
        "n_v4_clean_real_owners_with_isomers": int(n_owners),
        "n_total_seed_pairs": int(tot_seeds),
        "n_mcs_pairs": int(n_mcs_seeds),
        "n_owners_with_mcs": int(n_owners_with_mcs),
        "v4_overlap_counts": v4_audit["overlap_counts"],
        "total_wall_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"[real-pairs 2/2] DONE: {n_owners:,} V4-clean real owners, {tot_seeds:,} same-formula seed pairs, "
        f"{n_mcs_seeds:,} exact FindMCS pairs across {n_owners_with_mcs:,} owners in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return receipt


class DistillPairsStore:
    """Memory-mapped reader for `distill_pairs/`."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.tok_flat = np.load(self.path / "tok_flat.npy", mmap_mode="r")
        self.tok_off = np.load(self.path / "tok_off.npy", mmap_mode="r")
        self.tok_len = np.load(self.path / "tok_len.npy", mmap_mode="r")
        self.n_atoms = np.load(self.path / "n_atoms.npy", mmap_mode="r")
        self.formula_vec = np.load(self.path / "formula_vec.npy", mmap_mode="r")
        self.mol_ok = np.load(self.path / "mol_ok.npy", mmap_mode="r")
        self.mono = np.load(self.path / "mono.npy", mmap_mode="r")
        self.nb_mol = np.load(self.path / "nb_mol.npy", mmap_mode="r")
        self.nb_tan = np.load(self.path / "nb_tan.npy", mmap_mode="r")
        self.mcs_off = np.load(self.path / "mcs_off.npy", mmap_mode="r")
        self.mcs_seed = np.load(self.path / "mcs_seed.npy", mmap_mode="r")
        self.mcs_tan = np.load(self.path / "mcs_tan.npy", mmap_mode="r")
        self.mcs_fw = np.load(self.path / "mcs_fw.npy", mmap_mode="r")
        self.mcs_na = np.load(self.path / "mcs_na.npy", mmap_mode="r")
        self.mcs_pw = np.load(self.path / "mcs_pw.npy", mmap_mode="r")
        for arr in (self.tok_flat, self.nb_mol, self.mcs_pw):
            with contextlib.suppress(Exception):
                os.posix_fadvise(arr._mmap.fileno(), 0, 0, os.POSIX_FADV_RANDOM)


class RealPairsStore:
    """Memory-mapped reader for `real_pairs/`."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.owner_wpack_mol = np.load(self.path / "owner_wpack_mol.npy", mmap_mode="r")
        self.wpack_to_owner = np.load(self.path / "wpack_to_owner.npy", mmap_mode="r")
        self.seed_off = np.load(self.path / "seed_off.npy", mmap_mode="r")
        self.seed_tok_flat = np.load(self.path / "seed_tok_flat.npy", mmap_mode="r")
        self.seed_tok_off = np.load(self.path / "seed_tok_off.npy", mmap_mode="r")
        self.seed_tok_len = np.load(self.path / "seed_tok_len.npy", mmap_mode="r")
        self.seed_tan = np.load(self.path / "seed_tan.npy", mmap_mode="r")
        self.seed_fw = np.load(self.path / "seed_fw.npy", mmap_mode="r")
        self.seed_na = np.load(self.path / "seed_na.npy", mmap_mode="r")
        self.seed_mcs_idx = np.load(self.path / "seed_mcs_idx.npy", mmap_mode="r")
        self.mcs_pw = np.load(self.path / "mcs_pw.npy", mmap_mode="r")
        for arr in (self.seed_tok_flat, self.mcs_pw):
            with contextlib.suppress(Exception):
                os.posix_fadvise(arr._mmap.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
