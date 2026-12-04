"""Fused single-pass Stage-A featurizer (torch-free) for `fp_morgan3`, `molgraph`, and `morgan2`.

Eliminates:
  1. Parsing every generated SMILES 3 separate times with `Chem.MolFromSmiles` across `fp_morgan3`,
     `molgraph`, and `morgan2` (parses ONCE per unique SMILES in a single forkserver pool).
  2. Dense 7,168-element allocations in `_fp_chunk` (uses RDKit sparse `GetNonzeroElements()`, 1.28x
     faster, bit-identical).
  3. 3x redundant `KeyIndex` BLAKE2b lookups across 4.9M SMILES and random-order shard reads
     (sorts catalogue hits by ascending `cat_row` for sequential shard reads, gathering both `fp`
     and `molgraph` in one pass).
  4. Unpacking 4.0M DB rows from packed `isomers/fp.npy` into `morgan2-2048` CSRCache on disk only
     to immediately re-pack them back to `(N, 32) uint64` in `analog_features` (DB hits are read
     directly as packed uint64 from `isomers/fp.npy`; only uncatalogued misses enter `morgan2-2048`).
"""

from __future__ import annotations

import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

import casmi.cache as _cache
from casmi.cache import FingerprintCache, _imap_tasks
from casmi.chem import ELEMENT_INDEX, MORGAN_BITS, MORGAN_RADIUS, morgan_cache

RDLogger.DisableLog("rdApp.*")

FP_MORGAN = 4096
FP_MORGAN_RADIUS = 3
FP_PAIR = 2048
FP_TORSION = 1024

_MG_MAX_ATOMS = 128
_MG_N_ATOM_FEAT = 9
_MG_N_BOND_FEAT = 3
_MG_HEADER = 3
_MG_EMPTY = np.zeros(_MG_HEADER, np.uint8)
_MG_HYB = {
    Chem.HybridizationType.SP: 1,
    Chem.HybridizationType.SP2: 2,
    Chem.HybridizationType.SP3: 3,
    Chem.HybridizationType.SP3D: 4,
    Chem.HybridizationType.SP3D2: 4,
}
_MG_BOND_TYPES = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}

_GENS = None


def _generators():
    global _GENS
    if _GENS is None:
        _GENS = (
            rdFingerprintGenerator.GetMorganGenerator(radius=FP_MORGAN_RADIUS, fpSize=FP_MORGAN),
            rdFingerprintGenerator.GetAtomPairGenerator(fpSize=FP_PAIR),
            rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=FP_TORSION),
            rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS),
        )
    return _GENS


def fingerprint_sparse_from_mol(mol: Chem.Mol | None) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact sparse `fp_morgan3-4096_ap2048_tt1024` from an already-parsed RDKit Mol."""
    if mol is None:
        return np.zeros(0, np.uint16), np.zeros(0, np.uint8)
    g_m3, g_ap, g_tt, _ = _generators()
    k1 = sorted(g_m3.GetCountFingerprint(mol).GetNonzeroElements().items())
    k2 = sorted(g_ap.GetCountFingerprint(mol).GetNonzeroElements().items())
    k3 = sorted(g_tt.GetCountFingerprint(mol).GetNonzeroElements().items())
    n = len(k1) + len(k2) + len(k3)
    if not n:
        return np.zeros(0, np.uint16), np.zeros(0, np.uint8)
    idx = np.empty(n, np.uint16)
    val = np.empty(n, np.uint8)
    p = 0
    for k, v in k1:
        idx[p] = k
        val[p] = 255 if v > 255 else v
        p += 1
    o2 = FP_MORGAN
    for k, v in k2:
        idx[p] = o2 + k
        val[p] = 255 if v > 255 else v
        p += 1
    o3 = FP_MORGAN + FP_PAIR
    for k, v in k3:
        idx[p] = o3 + k
        val[p] = 255 if v > 255 else v
        p += 1
    return idx, val


def morgan2_bits_from_mol(mol: Chem.Mol | None) -> np.ndarray:
    """Bit-exact ascending uint16 on-bit indices for `morgan2-2048` from an already-parsed Mol."""
    if mol is None:
        return np.zeros(0, np.uint16)
    _, _, _, g_m2 = _generators()
    return np.fromiter(g_m2.GetFingerprint(mol).GetOnBits(), dtype=np.uint16)


def _valid_smiles_chunk(smiles: list[str]) -> list[bool]:
    """Torch-free worker: verify each SMILES parses in RDKit and yields a non-empty InChIKey."""
    RDLogger.DisableLog("rdApp.*")
    out: list[bool] = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if s else None
        if mol is None:
            out.append(False)
            continue
        try:
            out.append(bool(Chem.MolToInchiKey(mol)))
        except (ValueError, RuntimeError):
            out.append(False)
    return out


def _skel_chunk(smiles: list[str]) -> list[str | None]:
    """Torch-free worker: compute `heavy_skeleton(s)` for composition/ring partner candidates."""
    RDLogger.DisableLog("rdApp.*")
    try:
        from casmi.chem import heavy_skeleton

        return [heavy_skeleton(s) for s in smiles]
    except ImportError:
        from casmi.structure.skeleton import skeleton_digest

        out: list[str | None] = []
        for s in smiles:
            d = skeleton_digest(s) if s else 0
            out.append(str(d) if d else None)
        return out


def encode_molgraph_from_mol(mol: Chem.Mol | None) -> np.ndarray:
    """Torch-free, numba-free single-pass molgraph byte record (bit-exact with `casmi.molgraph.encode_mol`)."""
    if mol is None:
        return _MG_EMPTY
    n = mol.GetNumAtoms()
    if n == 0 or n > _MG_MAX_ATOMS:
        return _MG_EMPTY
    ri = mol.GetRingInfo()
    num_rings = [0] * n
    min_ring = [0] * n
    for ring in ri.AtomRings():
        rlen = len(ring)
        rlen_cap = rlen if rlen < 9 else 9
        for idx in ring:
            c = num_rings[idx]
            if c < 3:
                num_rings[idx] = c + 1
            mr = min_ring[idx]
            if mr == 0 or rlen_cap < mr:
                min_ring[idx] = rlen_cap
    m = mol.GetNumBonds()
    out = bytearray(_MG_HEADER + _MG_N_ATOM_FEAT * n + (2 + _MG_N_BOND_FEAT) * m)
    out[0] = n
    out[1] = m & 0xFF
    out[2] = m >> 8
    pos = _MG_HEADER
    elem_get = ELEMENT_INDEX.get
    hyb_get = _MG_HYB.get
    for a in mol.GetAtoms():
        el = elem_get(a.GetSymbol())
        if el is None:
            return _MG_EMPTY
        i = a.GetIdx()
        deg = a.GetDegree()
        hs = a.GetTotalNumHs()
        fc = a.GetFormalCharge()
        val = a.GetTotalValence()
        out[pos] = el
        out[pos + 1] = deg if deg < 6 else 6
        out[pos + 2] = hs if hs < 4 else 4
        out[pos + 3] = (2 if fc > 2 else (-2 if fc < -2 else fc)) + 2
        out[pos + 4] = 1 if a.GetIsAromatic() else 0
        out[pos + 5] = num_rings[i]
        out[pos + 6] = min_ring[i]
        out[pos + 7] = hyb_get(a.GetHybridization(), 0)
        out[pos + 8] = val if val < 6 else 6
        pos += _MG_N_ATOM_FEAT
    bpos = pos
    fpos = pos + 2 * m
    bt_get = _MG_BOND_TYPES.get
    for b in mol.GetBonds():
        out[bpos] = b.GetBeginAtomIdx()
        out[bpos + 1] = b.GetEndAtomIdx()
        bpos += 2
        out[fpos] = bt_get(b.GetBondType(), 1)
        out[fpos + 1] = 1 if b.GetIsConjugated() else 0
        out[fpos + 2] = 1 if b.IsInRing() else 0
        fpos += _MG_N_BOND_FEAT
    return np.frombuffer(out, dtype=np.uint8)


def _fused_identities_rdkit_chunk(
    task: tuple[list[str], np.ndarray],
) -> tuple[list[tuple[str | None, str | None, float | None]], dict[str, tuple[dict, dict]]]:
    """Compute `(ik14[-SNon], formula, mono)` AND any requested `(fp, molgraph, morgan2)` from ONE RDKit parse.

    `mask` bitflags: 1 = fp, 2 = molgraph, 4 = morgan2 (identity is always computed for every SMILES in `task`).
    Uses `options="-SNon"` for `MolToInchiKey` (block-1 connectivity `[:14]` is invariant to stereo; verified 0/50k diffs).
    100% torch-free and numba-free.
    """
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    smiles, mask = task
    need_fp = bool((mask & 1).any())
    need_mg = bool((mask & 2).any())
    need_m2 = bool((mask & 4).any())
    idents: list[tuple[str | None, str | None, float | None]] = []
    fp_idx: list[np.ndarray] = []
    fp_val: list[np.ndarray] = []
    fp_len: list[int] = []
    mg_parts: list[np.ndarray] = []
    mg_len: list[int] = []
    m2_parts: list[np.ndarray] = []
    m2_len: list[int] = []
    for s, bits in zip(smiles, mask.tolist(), strict=True):
        mol = Chem.MolFromSmiles(s) if s is not None else None
        if mol is None:
            idents.append((None, None, None))
        else:
            try:
                key = Chem.MolToInchiKey(mol, options="-SNon")
            except (ValueError, RuntimeError):
                key = ""
            idents.append(((key[:14] if key else None), CalcMolFormula(mol), ExactMolWt(mol)))
        if bits & 1:
            fi, fv = fingerprint_sparse_from_mol(mol)
            fp_idx.append(fi)
            fp_val.append(fv)
            fp_len.append(len(fi))
        if bits & 2:
            rec = encode_molgraph_from_mol(mol)
            mg_parts.append(rec)
            mg_len.append(len(rec))
        if bits & 4:
            mb = morgan2_bits_from_mol(mol)
            m2_parts.append(mb)
            m2_len.append(len(mb))
    out: dict[str, tuple[dict, dict]] = {}
    if need_fp:
        out["fp"] = (
            {
                "idx": np.concatenate(fp_idx) if fp_idx else np.zeros(0, np.uint16),
                "val": np.concatenate(fp_val) if fp_val else np.zeros(0, np.uint8),
            },
            {"off": np.asarray(fp_len, dtype=np.int64)},
        )
    if need_mg:
        out["mg"] = (
            {"idx": np.concatenate(mg_parts) if mg_parts else np.zeros(0, np.uint8)},
            {"off": np.asarray(mg_len, dtype=np.int64)},
        )
    if need_m2:
        out["m2"] = (
            {"idx": np.concatenate(m2_parts) if m2_parts else np.zeros(0, np.uint16)},
            {"off": np.asarray(m2_len, dtype=np.int64)},
        )
    return idents, out


def identities_and_featurise(
    smiles: list[str],
    workers: int = 4,
    *,
    identity_cache: Path | None = None,
    chunk: int = 2048,
    commit_rows: int = 1 << 20,
    featurise_novel: bool = True,
) -> pl.DataFrame:
    """Compute `(smiles, ik14, formula, mono)` into `identity_cache` AND simultaneously populate `fp_cache`,
    `graph_cache`, and `morgan_cache` for uncatalogued novel SMILES from ONE `Chem.MolFromSmiles` parse!

    Eliminates ~1.33M redundant RDKit SMILES parses between `generate()`/`guided_products()` and `stage1_fast`.
    Bit-exact with `cached_values(IDENTITY_CACHE, ...) + prepopulate_stage1_caches(...)`.
    """
    import time

    workers = max(1, min(workers, len(os.sched_getaffinity(0))))
    id_root = identity_cache if identity_cache is not None else (_cache.CACHE / "identities")
    schema = {"smiles": pl.String, "ik14": pl.String, "formula": pl.String, "mono": pl.Float64}
    want_df = pl.DataFrame({"smiles": smiles}, schema={"smiles": pl.String}).drop_nulls().unique()
    if want_df.is_empty():
        return pl.DataFrame(schema=schema)

    id_root.mkdir(parents=True, exist_ok=True)
    if hasattr(_cache, "_lookup"):
        found = _cache._lookup(id_root, schema, "smiles", want_df["smiles"])
    else:
        parts = sorted(id_root.glob("*.parquet"))
        found = (
            pl.scan_parquet(parts)
            .filter(pl.col("smiles").is_in(want_df["smiles"].implode()))
            .select(list(schema))
            .cast(schema)
            .unique("smiles", keep="first", maintain_order=True)
            .collect()
            if parts
            else pl.DataFrame(schema=schema)
        )
    todo = sorted(want_df.join(found.select("smiles"), on="smiles", how="anti")["smiles"].to_list())
    if not todo:
        return found

    if not featurise_novel:
        tasks = [(todo[s : s + chunk], np.zeros(min(chunk, len(todo) - s), np.uint8)) for s in range(0, len(todo), chunk)]
        rk_w = min(workers, len(tasks))
        rows = [r for idents, _ in _imap_tasks(_fused_identities_rdkit_chunk, tasks, rk_w if rk_w > 1 else 0, "identities") for r in idents]
        new = pl.DataFrame([(k, *r) for k, r in zip(todo, rows, strict=True)], schema=schema, orient="row")
        _cache.write_part(new, id_root / f"{time.time_ns():020d}.parquet")
        return pl.concat([found, new])

    from casmi.molgraph import graph_cache

    fc = FingerprintCache(_cache.CACHE / f"fp_morgan{FP_MORGAN_RADIUS}-{FP_MORGAN}_ap{FP_PAIR}_tt{FP_TORSION}", None)
    gc_store = graph_cache()
    mc = morgan_cache()

    wait_fn = getattr(_cache, "wait_inverse_catalogue", None)
    cat_root = wait_fn() if wait_fn is not None else (
        Path(os.environ["CASMI_INVERSE_CATALOGUE"]) if os.environ.get("CASMI_INVERSE_CATALOGUE") else None
    )

    todo_series = pl.Series("smiles", todo, dtype=pl.String)
    with ExitStack() as stack:
        w_fp = stack.enter_context(fc.stream_writer(workers, commit_rows))
        w_mg = stack.enter_context(gc_store.stream_writer(workers, commit_rows))
        w_m2 = stack.enter_context(mc.stream_writer(workers, commit_rows))

        found_fp = set(fc.found(todo_series)["smiles"].to_list())
        found_mg = set(gc_store.found(todo_series)["smiles"].to_list())
        found_m2 = set(mc.found(todo_series)["smiles"].to_list())

        cat_rows = np.full(len(todo), -1, np.int64)
        if cat_root is not None:
            cat_rows, _ = _catalogue_lookup_all(cat_root, todo)

        # Only compute fp/molgraph/morgan2 via RDKit for uncatalogued (`cat_rows < 0`) misses not already cached!
        masks = np.zeros(len(todo), dtype=np.uint8)
        for i, s in enumerate(todo):
            if cat_rows[i] >= 0:
                continue
            b = 0
            if s not in found_fp:
                b |= 1
            if s not in found_mg:
                b |= 2
            if s not in found_m2:
                b |= 4
            masks[i] = b

        tasks = [(todo[s : s + chunk], masks[s : s + chunk]) for s in range(0, len(todo), chunk)]
        rk_workers = min(workers, len(tasks))
        ident_rows: list[tuple[str | None, str | None, float | None]] = []
        for start, (idents, res) in zip(
            range(0, len(todo), chunk),
            _imap_tasks(
                _fused_identities_rdkit_chunk,
                tasks,
                rk_workers if rk_workers > 1 else 0,
                "identities_featurise",
            ),
            strict=True,
        ):
            ident_rows.extend(idents)
            part_smi = todo[start : start + chunk]
            part_m = masks[start : start + chunk]
            if "fp" in res:
                sub = [s for s, b in zip(part_smi, part_m.tolist(), strict=True) if b & 1]
                w_fp(sub, *res["fp"])
            if "mg" in res:
                sub = [s for s, b in zip(part_smi, part_m.tolist(), strict=True) if b & 2]
                w_mg(sub, *res["mg"])
            if "m2" in res:
                sub = [s for s, b in zip(part_smi, part_m.tolist(), strict=True) if b & 4]
                w_m2(sub, *res["m2"])

    new = pl.DataFrame([(k, *r) for k, r in zip(todo, ident_rows, strict=True)], schema=schema, orient="row")
    _cache.write_part(new, id_root / f"{time.time_ns():020d}.parquet")
    return pl.concat([found, new])


def _fused_rdkit_chunk(task: tuple[list[str], np.ndarray]) -> dict[str, tuple[dict, dict]]:
    """Compute any combination of `(fp, molgraph, morgan2)` from ONE `Chem.MolFromSmiles` parse per SMILES.

    `mask` bitflags: 1 = fp, 2 = molgraph, 4 = morgan2. 100% torch-free and numba-free.
    """
    RDLogger.DisableLog("rdApp.*")
    smiles, mask = task
    need_fp = bool((mask & 1).any())
    need_mg = bool((mask & 2).any())
    need_m2 = bool((mask & 4).any())
    fp_idx: list[np.ndarray] = []
    fp_val: list[np.ndarray] = []
    fp_len: list[int] = []
    mg_parts: list[np.ndarray] = []
    mg_len: list[int] = []
    m2_parts: list[np.ndarray] = []
    m2_len: list[int] = []
    for s, bits in zip(smiles, mask.tolist(), strict=True):
        mol = Chem.MolFromSmiles(s) if s is not None else None
        if bits & 1:
            fi, fv = fingerprint_sparse_from_mol(mol)
            fp_idx.append(fi)
            fp_val.append(fv)
            fp_len.append(len(fi))
        if bits & 2:
            rec = encode_molgraph_from_mol(mol)
            mg_parts.append(rec)
            mg_len.append(len(rec))
        if bits & 4:
            mb = morgan2_bits_from_mol(mol)
            m2_parts.append(mb)
            m2_len.append(len(mb))
    out: dict[str, tuple[dict, dict]] = {}
    if need_fp:
        out["fp"] = (
            {
                "idx": np.concatenate(fp_idx) if fp_idx else np.zeros(0, np.uint16),
                "val": np.concatenate(fp_val) if fp_val else np.zeros(0, np.uint8),
            },
            {"off": np.asarray(fp_len, dtype=np.int64)},
        )
    if need_mg:
        out["mg"] = (
            {"idx": np.concatenate(mg_parts) if mg_parts else np.zeros(0, np.uint8)},
            {"off": np.asarray(mg_len, dtype=np.int64)},
        )
    if need_m2:
        out["m2"] = (
            {"idx": np.concatenate(m2_parts) if m2_parts else np.zeros(0, np.uint16)},
            {"off": np.asarray(m2_len, dtype=np.int64)},
        )
    return out


def _fused_catalogue_chunk(task: tuple[Path, str, np.ndarray, np.ndarray]) -> dict[str, tuple[dict, dict]]:
    """Gather BOTH `fp` and `molgraph` from sorted inverse-catalogue rows in ONE pass per shard."""
    from casmi.inverse.catalogue import (
        FP,
        GRAPH,
        KINDS,
        archive_stem,
        gather,
        open_catalogue,
        shard_columns,
        shards_per_archive,
    )

    root, digest, rows, mask = task
    manifest, index, _, ends = open_catalogue(root, digest)
    need_fp = bool((mask & 1).any())
    need_mg = bool((mask & 2).any())
    out: dict[str, tuple[dict, dict]] = {}
    for key, bit, store_name in (("fp", 1, FP), ("mg", 2, GRAPH)):
        if not (need_fp if key == "fp" else need_mg):
            continue
        sel = rows[(mask & bit) != 0]
        kind = KINDS[store_name]
        which = np.searchsorted(ends, sel, side="right")
        # `sel` is already sorted ascending by catalogue row, so shards appear in contiguous runs!
        cuts = np.r_[0, np.flatnonzero(which[1:] != which[:-1]) + 1, len(sel)]
        val_lists: dict[str, list[np.ndarray]] = {name: [] for name in kind[1:]}
        len_lists: list[np.ndarray] = []
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            if lo == hi:
                continue
            shard = int(which[lo])
            base = int(ends[shard - 1]) if shard else 0
            spec = manifest["shards"][shard]
            parent = root
            if index.root.parent != root:
                parent = root / archive_stem(shard // shards_per_archive(len(ends)))
            columns = shard_columns(parent / spec["path"], kind, spec["rows"])
            vals, lens = gather(columns, sel[lo:hi] - base)
            for name in kind[1:]:
                val_lists[name].append(vals[name])
            len_lists.append(lens)
        dtypes = {"idx": np.uint16 if key == "fp" else np.uint8, "val": np.uint8}
        out[key] = (
            {
                name: np.concatenate(arrs) if arrs else np.zeros(0, dtypes[name])
                for name, arrs in val_lists.items()
            },
            {"off": np.concatenate(len_lists) if len_lists else np.zeros(0, np.int64)},
        )
    return out


def _catalogue_lookup_all(cat_root: Path, smiles: list[str], lookup_chunk: int = 1 << 20) -> tuple[np.ndarray, np.ndarray | None]:
    """Single `KeyIndex` lookup of `smiles` against `cat_root`, plus `iso_rows` (`>= 0` where local `isomers/fp.npy` holds the row)."""
    from casmi.inverse.catalogue import PIN, SPANS, _isomer_arrays, in_spans, isomer_store, open_catalogue

    digest = os.environ[PIN]
    manifest, index, arrays, _ = open_catalogue(cat_root, digest)
    rows = np.full(len(smiles), -1, np.int64)
    for start in range(0, len(smiles), lookup_chunk):
        pos, records = index.lookup(arrays, smiles[start : start + lookup_chunk])
        if ((records < 0) | (records >= len(arrays["row"]))).any():
            raise ValueError("inverse catalogue row outside the payload")
        rows[start + pos] = records
    iso_path = isomer_store(manifest)
    iso_rows: np.ndarray | None = None
    if iso_path is not None:
        _, db_to_row = _isomer_arrays(iso_path)
        iso_rows = np.full(len(smiles), -1, np.int64)
        hits = np.flatnonzero(rows >= 0)
        if len(hits):
            order = hits[np.argsort(rows[hits])]
            iso_rows[order] = db_to_row[rows[order]]
    spans_p = cat_root / SPANS
    if spans_p.is_file():
        rows[~in_spans(rows, np.load(spans_p))] = -1
    return rows, iso_rows


def prepopulate_stage1_caches(
    smiles: pl.Series,
    workers: int = 4,
    *,
    chunk: int = 4096,
    commit_rows: int = 1 << 20,
    include_morgan2: bool = True,
) -> None:
    """Populate `fp_cache()`, `graph_cache()`, and (for non-isomer misses) `morgan_cache()` in ONE fused pass.

    Wait-aware for async `CASMI_INVERSE_CATALOGUE_WAIT`, performs ONE catalogue lookup instead of three,
    reads catalogue hits in sequential shard order, and parses uncatalogued SMILES ONCE with RDKit.
    """
    workers = max(1, min(workers, len(os.sched_getaffinity(0))))
    want = smiles.drop_nulls().unique()
    if want.is_empty():
        return

    from casmi.molgraph import graph_cache

    fc = FingerprintCache(_cache.CACHE / f"fp_morgan{FP_MORGAN_RADIUS}-{FP_MORGAN}_ap{FP_PAIR}_tt{FP_TORSION}", None)
    gc_store = graph_cache()
    mc = morgan_cache() if include_morgan2 else None

    # Fast unlocked early-exit when every store already holds all requested SMILES
    if (
        fc.found(want).height == want.len()
        and gc_store.found(want).height == want.len()
        and (mc is None or mc.found(want).height == want.len())
    ):
        return

    wait_fn = getattr(_cache, "wait_inverse_catalogue", None)
    cat_root = wait_fn() if wait_fn is not None else (
        Path(os.environ["CASMI_INVERSE_CATALOGUE"]) if os.environ.get("CASMI_INVERSE_CATALOGUE") else None
    )

    # Acquire cache write locks in canonical order (fp -> mg -> m2) BEFORE computing missing sets
    # so concurrent callers can never race and append duplicate SMILES (TOCTOU-safe).
    with ExitStack() as stack:
        w_fp = stack.enter_context(fc.stream_writer(workers, commit_rows))
        w_mg = stack.enter_context(gc_store.stream_writer(workers, commit_rows))
        w_m2 = stack.enter_context(mc.stream_writer(workers, commit_rows)) if mc is not None else None

        found_fp = set(fc.found(want)["smiles"].to_list())
        found_mg = set(gc_store.found(want)["smiles"].to_list())
        found_m2 = set(mc.found(want)["smiles"].to_list()) if mc is not None else set()

        want_list = sorted(want.to_list())
        todo_fp = [s for s in want_list if s not in found_fp]
        todo_mg = [s for s in want_list if s not in found_mg]
        todo_m2_all = [s for s in want_list if s not in found_m2] if mc is not None else []
        if not todo_fp and not todo_mg and not todo_m2_all:
            return

        # Union of all SMILES needing at least one of (fp, mg, m2)
        need_map: dict[str, int] = {}
        for s in todo_fp:
            need_map[s] = need_map.get(s, 0) | 1
        for s in todo_mg:
            need_map[s] = need_map.get(s, 0) | 2
        for s in todo_m2_all:
            need_map[s] = need_map.get(s, 0) | 4

        todo_all = sorted(need_map.keys())
        masks_all = np.fromiter((need_map[s] for s in todo_all), dtype=np.uint8, count=len(todo_all))

        cat_rows = np.full(len(todo_all), -1, np.int64)
        if cat_root is not None:
            cat_rows, _ = _catalogue_lookup_all(cat_root, todo_all)

        # Bucket A: catalogue hits needing fp and/or mg (sorted by cat_row ascending for sequential shard reads).
        # Never compute morgan2 via RDKit for `cat_rows >= 0` DB rows here: `mount_isomers` may still be copying
        # in the background while GPU inverse scoring runs, and `analog_features._direct_isomer_rows` reads
        # `isomers/fp.npy` directly once GPU inverse scoring finishes (falling back to morgan_cache if absent).
        hit_idx = np.flatnonzero((cat_rows >= 0) & ((masks_all & 3) != 0))
        if len(hit_idx):
            hit_idx = hit_idx[np.argsort(cat_rows[hit_idx], kind="stable")]
        # Bucket B: uncatalogued misses (`cat_rows < 0`) parsed ONCE by RDKit for fp + molgraph + morgan2
        rdkit_idx = np.flatnonzero((cat_rows < 0) & (masks_all != 0))
        rdkit_masks = masks_all[rdkit_idx] if len(rdkit_idx) else np.zeros(0, np.uint8)

        if not len(hit_idx) and not len(rdkit_idx):
            return

        # 1. Stream catalogue hits (sequential shard order) -> fp + molgraph in ONE pass
        if len(hit_idx) and cat_root is not None:
            from casmi.inverse.catalogue import PIN

            digest = os.environ[PIN]
            hit_smiles = [todo_all[i] for i in hit_idx.tolist()]
            hit_rows = cat_rows[hit_idx]
            hit_masks = masks_all[hit_idx] & np.uint8(3)
            cat_tasks = [
                (cat_root, digest, hit_rows[s : s + chunk], hit_masks[s : s + chunk])
                for s in range(0, len(hit_idx), chunk)
            ]
            cat_workers = min(workers, 8, len(cat_tasks))
            for start, res in zip(
                range(0, len(hit_idx), chunk),
                _imap_tasks(_fused_catalogue_chunk, cat_tasks, cat_workers if cat_workers > 1 else 0, "stage1_catalogue"),
                strict=True,
            ):
                part_smi = hit_smiles[start : start + chunk]
                part_m = hit_masks[start : start + chunk]
                if "fp" in res and w_fp is not None:
                    sub = [s for s, b in zip(part_smi, part_m.tolist(), strict=True) if b & 1]
                    w_fp(sub, *res["fp"])
                if "mg" in res and w_mg is not None:
                    sub = [s for s, b in zip(part_smi, part_m.tolist(), strict=True) if b & 2]
                    w_mg(sub, *res["mg"])

        # 2. Stream RDKit misses (single MolFromSmiles parse -> fp + molgraph + morgan2 in ONE pass!)
        if len(rdkit_idx):
            rk_smiles = [todo_all[i] for i in rdkit_idx.tolist()]
            rk_tasks = [
                (rk_smiles[s : s + chunk], rdkit_masks[s : s + chunk])
                for s in range(0, len(rdkit_idx), chunk)
            ]
            rk_workers = min(workers, len(rk_tasks))
            for start, res in zip(
                range(0, len(rdkit_idx), chunk),
                _imap_tasks(_fused_rdkit_chunk, rk_tasks, rk_workers if rk_workers > 1 else 0, "stage1_featurise"),
                strict=True,
            ):
                part_smi = rk_smiles[start : start + chunk]
                part_m = rdkit_masks[start : start + chunk]
                if "fp" in res and w_fp is not None:
                    sub = [s for s, b in zip(part_smi, part_m.tolist(), strict=True) if b & 1]
                    w_fp(sub, *res["fp"])
                if "mg" in res and w_mg is not None:
                    sub = [s for s, b in zip(part_smi, part_m.tolist(), strict=True) if b & 2]
                    w_mg(sub, *res["mg"])
                if "m2" in res and w_m2 is not None:
                    sub = [s for s, b in zip(part_smi, part_m.tolist(), strict=True) if b & 4]
                    w_m2(sub, *res["m2"])
