from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import math
import mmap
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi.core.cache import CACHE, locked, random_access, release_random
from casmi.core.chem import ELEMENT_MASSES, MetricKeys, formula_vector, metric_key_mol, parse_formula
from casmi.core.spectra import AdductVocab
from casmi.core.structure.fingerprint import fingerprint_mol
from casmi.core.structure.skeleton import skeleton_digest
from casmi.models.inverse.annotate import ion_deltas
from casmi.models.writer.annotate import (
    ABSENT,
    adduct_carrier_table,
    align_peaks_lossless,
    annotate_row_iso,
    fill_peak_analog_slot,
)
from casmi.models.writer.model import (
    FP_BITS,
    FP_BYTES,
    N_ELEMENTS,
    WriterConfig,
    c_feat_dim,
    context_len,
)
from casmi.models.writer.vocab import Vocab, random_smiles, stereo_free
from casmi.nn.batchbuf import layout as buf_layout
from casmi.nn.batchbuf import views as buf_views
from casmi.pipeline.crossfit import ROOT, folds, pack, roster

RDLogger.DisableLog("rdApp.*")

WRITER_DATA_SCHEMA = "c3_writer_s2_v1"
WRITER_DATA_SCHEMA_V2 = "c3_writer_s2_v2"
WRITER_TOKEN_CACHE_SCHEMA = "c3_writer_tok_v1"
WRITER_DISTILL_CACHE_SCHEMA = "c3_writer_distill_tok_v1"
WRITER_NP_PRIOR_SCHEMA = "c3_writer_np_prior_v1"
WRITER_CORPUS_SCAF_SCHEMA = "c3_writer_corpus_scaf2_v1"
WRITER_CORPUS_FP_SCHEMA = "c3_writer_corpus_fp16k_v1"
WRITER_NP_PRIOR_FP_SCHEMA = "c3_writer_np_prior_fp16k_v1"
WRITER_NP_TAN_GUARD_SCHEMA = "c3_writer_np_tan_guard_v1"
WRITER_REAL_OOF_FP_SCHEMA = "c3_writer_real_oof_fp_v1"
WRITER_DISTILL_FP_SCHEMA = "c3_writer_distill_fp16k_v1"
WRITER_STRUCT_NBRS_SCHEMA = "c3_writer_struct_nbrs_v1"
EMPTY_STRUCT_NBR = -2147483648
STRUCT_NBR_SLOTS = 8
HARD_ANALOG_MAX_TAN = 0.65
NP_PRIOR_MAX_HELD_TAN = 0.85
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

_M2_GEN = None

_UNSET = "__UNSET__"

def _data_root() -> Path:
    data_dir = ROOT / "data"
    if data_dir.exists() or data_dir.is_symlink():
        return ROOT
    git_marker = ROOT / ".git"
    if git_marker.is_file():
        with contextlib.suppress(OSError):
            line = git_marker.read_text(encoding="utf-8").strip()
            if line.startswith("gitdir:"):
                gd = Path(line.split(":", 1)[1].strip())
                gd = (ROOT / gd).resolve() if not gd.is_absolute() else gd.resolve()
                if gd.parent.name == "worktrees" and gd.parent.parent.name == ".git":
                    main_root = gd.parent.parent.parent
                    if (main_root / "data").is_dir():
                        return main_root
    return ROOT


DATA_ROOT = _data_root()
DEFAULT_FOLDS = DATA_ROOT / "data/tmp/crossfit_20261212/folds.parquet"
DEFAULT_ROSTER = DATA_ROOT / "data/tmp/crossfit_20261212/roster.parquet"
DEFAULT_PACK_DIR = DATA_ROOT / "data/tmp/crossfit_20261212/pack"
DEFAULT_STRUCTURES = DATA_ROOT / "data/corpus/structures.parquet"
DEFAULT_ADDUCTS = DATA_ROOT / "data/corpus/spectra_store/adducts.txt"
DEFAULT_ANALOG_IDX_F0 = DATA_ROOT / "data/tmp/isophys_analog_idx_f0_s2_v1.mmap"
DEFAULT_ANALOG_NBRS_F0 = DATA_ROOT / "data/tmp/isophys_analog_fit_nbrs_f0_s2_v1.mmap"
DEFAULT_DISTILL_DIR = DATA_ROOT / "data/cache/distill_coconut_lotus_fwd5_v4clean"
DEFAULT_DB_STRUCTURES = DATA_ROOT / "data/db/structures.parquet"
DEFAULT_ISOMERS_DIR = DATA_ROOT / "data/e2s/isomers"
DEFAULT_RELATIONS = DATA_ROOT / "data/tmp/crossfit_20261212/relations.npz"
DEFAULT_EXT_CANDIDATES: tuple[Path, ...] = (
    DATA_ROOT / "data/tmp/crossfit_20261212/catalogue_v2/ext_meta.parquet",
    DATA_ROOT / "data/tmp/crossfit_20261212/catalogue_v2/ext.parquet",
    DATA_ROOT / "data/tmp/crossfit_20261212/catalogue/ext_meta.parquet",
    DATA_ROOT / "data/tmp/crossfit_20261212/catalogue/ext.parquet",
)
DEFAULT_WRITER_CACHE = CACHE.parent / "c3_writer"


def _resolve_default_ext_path() -> Path | None:
    for p in DEFAULT_EXT_CANDIDATES:
        if p.is_file():
            return p
    return None


@dataclass(frozen=True)
class Bucket:
    length: int
    queries: int
    alone: int
    synth: int = 0
    alone_ctx: bool = False
    use_oof_fp: bool = False

    @property
    def evidence(self) -> int:
        return self.queries + self.synth

    @property
    def rows(self) -> int:
        return self.evidence + self.alone

    @property
    def ctx_rows(self) -> int:
        return self.evidence

    def fields(self, c: WriterConfig) -> dict:
        b, s, t, a = self.evidence, c.spectra, c.peaks, c.alts
        out = {
            "tokens": (np.uint8, (self.rows, self.length)),
            "formula": (np.int16, (self.rows, N_ELEMENTS)),
            "source": (np.uint8, (b,)),
            "s_adduct": (np.int16, (b, s)),
            "s_ce": (np.float32, (b, s, c.energies)),
            "s_pmz": (np.float32, (b, s)),
            "p_slot": (np.uint8, (b, t)),
            "p_mz": (np.float32, (b, t)),
            "p_w": (np.float32, (b, t)),
            "p_n": (np.uint8, (b, t)),
            "p_alt": (np.uint8, (b, t, a, N_ELEMENTS)),
            "p_err": (np.int16, (b, t, a)),
            "p_kind": (np.uint8, (b, t, a)),
        }
        if c.lossless:
            out["p_sw"] = (np.float32, (b, t, s))
        if c.context > 0:
            bc = self.ctx_rows
            la = min(context_len(self.length), c.max_len)
            out |= {
                "c_idx": (np.int64, (bc,)),
                "p_analog": (np.float32, (bc, t, c.context, 4)),
                "c_tok": (np.uint8, (bc, c.context, la)),
                "c_formula": (np.int16, (bc, c.context, N_ELEMENTS)),
                "c_feat": (np.float32, (bc, c.context, c_feat_dim(c))),
            }
            if self.alone_ctx:
                if c.fp_cond:
                    out["c_fp256"] = (np.uint8, (bc, c.context, 256))
                if self.alone > 0:
                    out |= {
                        "alone_c_tok": (np.uint8, (self.alone, c.context, la)),
                        "alone_c_formula": (np.int16, (self.alone, c.context, N_ELEMENTS)),
                        "alone_c_feat": (np.float32, (self.alone, c.context, c_feat_dim(c))),
                    }
                    if c.fp_cond:
                        out["alone_c_fp256"] = (np.uint8, (self.alone, c.context, 256))
        if c.fp_cond:
            out["fp_bits"] = (np.uint8, (self.rows, c.fp_bits // 8))
            if self.use_oof_fp and self.queries > 0:
                out["q_oof_fp"] = (np.uint8, (self.queries, c.fp_bits))
        return out


def make_buckets(
    base_buckets: tuple[Bucket, ...],
    alone_weight: float = -1.0,
    *,
    alone_ctx: bool = False,
    use_oof_fp: bool = False,
) -> tuple[Bucket, ...]:
    if alone_weight < 0.0 and not alone_ctx and not use_oof_fp:
        return base_buckets
    if alone_weight >= 0.0 and not (0.0 <= alone_weight < 1.0):
        raise ValueError(f"alone_weight must be in [0.0, 1.0), got {alone_weight!r}")
    out: list[Bucket] = []
    for b in base_buckets:
        if alone_weight < 0.0:
            out.append(
                Bucket(
                    b.length,
                    b.queries,
                    b.alone,
                    b.synth,
                    alone_ctx=bool(alone_ctx or b.alone_ctx),
                    use_oof_fp=bool(use_oof_fp or b.use_oof_fp),
                )
            )
            continue
        total = b.rows
        alone = int(round(total * alone_weight))
        ev = max(1, total - alone)
        alone = total - ev
        if b.synth > 0:
            synth = max(1, int(round(ev * b.synth / max(b.evidence, 1))))
            queries = max(1, ev - synth)
            synth = ev - queries
        else:
            queries = ev
            synth = 0
        out.append(
            Bucket(
                b.length,
                queries,
                alone,
                synth,
                alone_ctx=bool(alone_ctx or b.alone_ctx),
                use_oof_fp=bool(use_oof_fp or b.use_oof_fp),
            )
        )
    return tuple(out)


MEASURED_BUCKETS: tuple[Bucket, ...] = (
    Bucket(56, 192, 64, 0),
    Bucket(88, 120, 40, 0),
    Bucket(162, 48, 32, 0),
)

SYNTH_BUCKETS: tuple[Bucket, ...] = (
    Bucket(56, 128, 64, 64),
    Bucket(88, 80, 40, 40),
    Bucket(162, 32, 32, 32),
)


@dataclass(frozen=True)
class BatchShape:
    bucket: Bucket
    config: WriterConfig

    def layout(self):
        return buf_layout(self.bucket.fields(self.config))

    def views(self, buf):
        return buf_views(buf, self.layout()[0])

    def empty(self, pad: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        buf = np.zeros(self.layout()[1], np.uint8)
        v = self.views(buf)
        v["tokens"][:] = pad
        v["s_adduct"][:] = -1
        v["s_ce"][:] = np.nan
        v["p_slot"][:] = ABSENT
        if "c_tok" in v:
            v["c_tok"][:] = pad
            v["c_idx"][:] = np.arange(len(v["c_idx"]), dtype=np.int64)
        if "alone_c_tok" in v:
            v["alone_c_tok"][:] = pad
        return buf, v


@dataclass(frozen=True)
class FoldGuard:
    held: tuple[int, ...]
    fit_mask: np.ndarray
    held_mask: np.ndarray
    buf_mask: np.ndarray
    held_clusters: frozenset[int]


def compute_fold_guard(
    fold_arr: np.ndarray,
    buf_arr: np.ndarray,
    cluster_arr: np.ndarray,
    held: tuple[int, ...] | int,
) -> FoldGuard:
    held_t = (int(held),) if isinstance(held, (int, np.integer)) else tuple(int(x) for x in held)
    active_held = tuple(h for h in held_t if h >= 0)
    f_arr = np.asarray(fold_arr, dtype=np.int8)
    b_arr = np.asarray(buf_arr, dtype=np.uint8)
    c_arr = np.asarray(cluster_arr, dtype=np.int64)
    if active_held:
        fit = folds.fit_mask(f_arr, b_arr, active_held)
        held_m = np.isin(f_arr, active_held)
        buf_m = (~held_m) & (~fit)
        held_clusters = frozenset(int(c) for c in np.unique(c_arr[held_m]).tolist())
        fit_clusters = set(int(c) for c in np.unique(c_arr[fit]).tolist())
        overlap = fit_clusters & held_clusters
        if overlap:
            raise RuntimeError(f"crossfit fold guard cluster overlap detected: {len(overlap)} clusters")
    else:
        fit = np.ones(len(f_arr), dtype=bool)
        held_m = np.zeros(len(f_arr), dtype=bool)
        buf_m = np.zeros(len(f_arr), dtype=bool)
        held_clusters = frozenset()
    return FoldGuard(
        held=held_t,
        fit_mask=fit,
        held_mask=held_m,
        buf_mask=buf_m,
        held_clusters=held_clusters,
    )


def filter_analog_edges(
    target_mol_id: int,
    target_keys: frozenset[str],
    candidate_nb_indices: np.ndarray,
    candidate_nb_sims: np.ndarray,
    idx_mol_id: np.ndarray,
    idx_cluster: np.ndarray,
    guard: FoldGuard,
    mol_all_keys: list[frozenset[str]],
    max_k: int,
    *,
    max_sim: float | None = None,
) -> tuple[list[int], list[int], list[float]]:
    out_idx: list[int] = []
    out_mol: list[int] = []
    out_sim: list[float] = []
    seen_mols: set[int] = {int(target_mol_id)}
    n_idx = len(idx_mol_id)
    for raw_i, raw_s in zip(candidate_nb_indices.tolist(), candidate_nb_sims.tolist(), strict=True):
        ci = int(raw_i)
        if ci < 0 or ci >= n_idx:
            continue
        sim = float(raw_s)
        if max_sim is not None and (not math.isfinite(sim) or sim >= max_sim):
            continue
        m = int(idx_mol_id[ci])
        if m < 0 or m >= len(guard.fit_mask):
            continue
        if not bool(guard.fit_mask[m]):
            continue
        if int(idx_cluster[ci]) in guard.held_clusters:
            continue
        if m in seen_mols:
            continue
        if not target_keys.isdisjoint(mol_all_keys[m]):
            continue
        seen_mols.add(m)
        out_idx.append(ci)
        out_mol.append(m)
        out_sim.append(sim)
        if len(out_idx) >= max_k:
            break
    return out_idx, out_mol, out_sim


def assert_no_fold_leakage(
    target_mols: np.ndarray,
    neighbor_mols: np.ndarray,
    fold_arr: np.ndarray,
    buf_arr: np.ndarray,
    cluster_arr: np.ndarray,
    held: tuple[int, ...] | int,
) -> None:
    guard = compute_fold_guard(fold_arr, buf_arr, cluster_arr, held)
    c_arr = np.asarray(cluster_arr, dtype=np.int64)
    t_arr = np.asarray(target_mols, dtype=np.int64).reshape(-1)
    t_valid = t_arr[t_arr >= 0]
    if len(t_valid) > 0:
        if not bool(guard.fit_mask[t_valid].all()):
            bad = int((~guard.fit_mask[t_valid]).sum())
            raise AssertionError(f"fold leakage: {bad} target molecules outside fit_mask({guard.held})")
        if any(int(c) in guard.held_clusters for c in np.unique(c_arr[t_valid]).tolist()):
            raise AssertionError(f"fold leakage: target cluster overlaps held_clusters({guard.held})")
    n_arr = np.asarray(neighbor_mols, dtype=np.int64)
    n_flat = n_arr.reshape(-1)
    n_valid = n_flat[n_flat >= 0]
    if len(n_valid) > 0:
        if not bool(guard.fit_mask[n_valid].all()):
            bad = int((~guard.fit_mask[n_valid]).sum())
            raise AssertionError(f"fold leakage: {bad} analog neighbors outside fit_mask({guard.held})")
        if any(int(c) in guard.held_clusters for c in np.unique(c_arr[n_valid]).tolist()):
            raise AssertionError(f"fold leakage: analog neighbor cluster overlaps held_clusters({guard.held})")
    if n_arr.ndim == 2 and len(n_arr) == len(t_arr):
        self_hits = (n_arr == t_arr[:, None]) & (n_arr >= 0)
        if bool(self_hits.any()):
            raise AssertionError(f"self leakage: {int(self_hits.sum())} analog edges match their target mol_id")


def _fadvise_dontneed(arr: np.ndarray) -> None:
    mm: object = arr
    while mm is not None and not isinstance(mm, np.memmap):
        mm = getattr(mm, "base", None)
    if not isinstance(mm, np.memmap):
        return
    mapped = getattr(mm, "_mmap", None)
    if mapped is not None and not mapped.closed:
        with contextlib.suppress(OSError, ValueError):
            mapped.madvise(mmap.MADV_DONTNEED)
    if hasattr(os, "posix_fadvise") and mm.filename:
        with contextlib.suppress(OSError, ValueError):
            fd = os.open(mm.filename, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)


def _m2_gen():
    global _M2_GEN
    if _M2_GEN is None:
        _M2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return _M2_GEN


def pack_fp16384_mol(mol: Chem.Mol | None) -> np.ndarray:
    out = np.zeros(FP_BYTES, dtype=np.uint8)
    if mol is None or mol.GetNumAtoms() == 0:
        return out
    out[:256] = np.packbits(_m2_gen().GetFingerprintAsNumPy(mol).astype(np.uint8))
    fi, fv = fingerprint_mol(mol)
    if len(fi) > 0:
        b1 = 2048 + fi.astype(np.int32)
        np.bitwise_or.at(out, b1 >> 3, (1 << (b1 & 7)).astype(np.uint8))
        c2 = fi[fv >= 2]
        if len(c2) > 0:
            b2 = 9216 + c2.astype(np.int32)
            np.bitwise_or.at(out, b2 >> 3, (1 << (b2 & 7)).astype(np.uint8))
    return out


def pack_fp16384_smiles(smiles: str) -> np.ndarray:
    if not smiles:
        return np.zeros(FP_BYTES, dtype=np.uint8)
    return pack_fp16384_mol(Chem.MolFromSmiles(smiles))


def _fp16k_smiles_chunk(smiles_list: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.*")
    n = len(smiles_list)
    out = np.zeros((n, FP_BYTES), dtype=np.uint8)
    for i, smi in enumerate(smiles_list):
        if smi:
            out[i] = pack_fp16384_smiles(smi)
    return out


def _fp16k_tok_chunk(args: tuple[np.ndarray, np.ndarray, tuple[str, ...]]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.*")
    tok_slice, local_off, tokens = args
    vocab = Vocab(tokens)
    n = len(local_off) - 1
    out = np.zeros((n, FP_BYTES), dtype=np.uint8)
    for i in range(n):
        a = int(local_off[i])
        b = int(local_off[i + 1])
        if b > a:
            smi = vocab.decode(tok_slice[a:b])
            if smi:
                out[i] = pack_fp16384_smiles(smi)
    return out


def _write_fp16k_memmap(
    fp_p: Path,
    meta_p: Path,
    n_total: int,
    chunk_iter,
    schema: str,
    extra_meta: dict[str, object] | None = None,
) -> None:
    tmp_p = fp_p.with_name(f".{fp_p.name}.{os.getpid()}.tmp.npy")
    t0 = time.monotonic()
    try:
        mm = np.lib.format.open_memmap(tmp_p, mode="w+", dtype=np.uint8, shape=(n_total, FP_BYTES))
        pos = 0
        for part in chunk_iter:
            k = len(part)
            if k > 0:
                mm[pos : pos + k] = part
                pos += k
        if pos != n_total:
            raise RuntimeError(f"fp16k build count mismatch: wrote {pos}, expected {n_total}")
        mm.flush()
        _fadvise_dontneed(mm)
        del mm
        fd = os.open(tmp_p, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_p, fp_p)
        _fsync_dir(fp_p.parent)
    except BaseException:
        tmp_p.unlink(missing_ok=True)
        raise
    payload: dict[str, object] = {
        "schema": schema,
        "count": int(n_total),
        "fp_bits": FP_BITS,
        "build_s": round(time.monotonic() - t0, 3),
    }
    if extra_meta:
        payload.update(extra_meta)
    _atomic_write_json(meta_p, payload)


def load_or_build_smiles_fp16k_cache(
    smiles_list: list[str],
    source_path: Path,
    *,
    schema: str = WRITER_CORPUS_FP_SCHEMA,
    cache_dir: Path = DEFAULT_WRITER_CACHE,
    workers: int = 8,
) -> np.ndarray:
    stat = source_path.stat()
    tag = f"{schema}.{source_path.stem}.{stat.st_size}.{stat.st_mtime_ns}"
    fp_p = cache_dir / f"{tag}.fp16k.npy"
    meta_p = cache_dir / f"{tag}.meta.json"
    n_total = len(smiles_list)

    def _is_valid() -> bool:
        if not (fp_p.is_file() and meta_p.is_file()):
            return False
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (
            meta.get("schema") == schema
            and int(meta.get("count", -1)) == n_total
            and int(meta.get("fp_bits", -1)) == FP_BITS
        )

    if _is_valid():
        arr = np.load(fp_p, mmap_mode="r")
        random_access(arr)
        return arr
    cache_dir.mkdir(parents=True, exist_ok=True)
    with locked(cache_dir / f".{tag}.lock"):
        if not _is_valid():
            chunk = 4096
            tasks = [smiles_list[i : i + chunk] for i in range(0, n_total, chunk)]
            eff_workers = min(max(1, int(workers)), 12, max(1, len(tasks)))
            if not tasks:
                _write_fp16k_memmap(fp_p, meta_p, 0, (), schema)
            elif eff_workers <= 1 or len(tasks) <= 1:
                _write_fp16k_memmap(fp_p, meta_p, n_total, map(_fp16k_smiles_chunk, tasks), schema)
            else:
                with mp.get_context("forkserver").Pool(eff_workers) as pool:
                    _write_fp16k_memmap(fp_p, meta_p, n_total, pool.imap(_fp16k_smiles_chunk, tasks), schema)
    arr = np.load(fp_p, mmap_mode="r")
    random_access(arr)
    return arr


def load_or_build_tok_fp16k_cache(
    tok: np.ndarray,
    tok_off: np.ndarray,
    vocab: Vocab,
    *,
    source_dir: Path,
    schema: str = WRITER_NP_PRIOR_FP_SCHEMA,
    cache_dir: Path = DEFAULT_WRITER_CACHE,
    workers: int = 8,
) -> np.ndarray:
    n_total = max(0, len(tok_off) - 1)
    tag = f"{schema}.{source_dir.name}.n{n_total}.v{len(vocab)}"
    fp_p = cache_dir / f"{tag}.fp16k.npy"
    meta_p = cache_dir / f"{tag}.meta.json"

    def _is_valid() -> bool:
        if not (fp_p.is_file() and meta_p.is_file()):
            return False
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (
            meta.get("schema") == schema
            and int(meta.get("count", -1)) == n_total
            and int(meta.get("fp_bits", -1)) == FP_BITS
        )

    if _is_valid():
        arr = np.load(fp_p, mmap_mode="r")
        random_access(arr)
        return arr
    cache_dir.mkdir(parents=True, exist_ok=True)
    with locked(cache_dir / f".{tag}.lock"):
        if not _is_valid():
            chunk = 4096
            n_tasks = (n_total + chunk - 1) // chunk if n_total > 0 else 0
            eff_workers = min(max(1, int(workers)), 12, max(1, n_tasks))
            off_arr = np.asarray(tok_off, dtype=np.int64)

            def _task_iter():
                for start in range(0, n_total, chunk):
                    stop = min(start + chunk, n_total)
                    a0 = int(off_arr[start])
                    b0 = int(off_arr[stop])
                    yield (
                        np.asarray(tok[a0:b0], dtype=np.uint8).copy(),
                        (off_arr[start : stop + 1] - a0).copy(),
                        vocab.tokens,
                    )

            if n_tasks == 0:
                _write_fp16k_memmap(fp_p, meta_p, 0, (), schema, {"source_dir": source_dir.name})
            elif eff_workers <= 1 or n_tasks <= 1:
                _write_fp16k_memmap(
                    fp_p, meta_p, n_total, map(_fp16k_tok_chunk, _task_iter()), schema, {"source_dir": source_dir.name}
                )
            else:
                with mp.get_context("forkserver").Pool(eff_workers) as pool:
                    _write_fp16k_memmap(
                        fp_p,
                        meta_p,
                        n_total,
                        pool.imap(_fp16k_tok_chunk, _task_iter()),
                        schema,
                        {"source_dir": source_dir.name},
                    )
    arr = np.load(fp_p, mmap_mode="r")
    random_access(arr)
    return arr


def _encode_smiles_chunk(args: tuple[list[str], tuple[str, ...], int]) -> tuple[list[bytes], list[int]]:
    smiles_list, tokens, max_len = args
    vocab = Vocab(tokens)
    out_bytes: list[bytes] = []
    out_lens: list[int] = []
    for smi in smiles_list:
        if not smi:
            out_bytes.append(b"")
            out_lens.append(0)
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out_bytes.append(b"")
            out_lens.append(0)
            continue
        canon = Chem.MolToSmiles(stereo_free(mol))
        ids = vocab.encode(canon)
        if ids is None or len(ids) > max_len:
            out_bytes.append(b"")
            out_lens.append(0)
        else:
            arr = ids.astype(np.uint8)
            out_bytes.append(arr.tobytes())
            out_lens.append(len(arr))
    return out_bytes, out_lens


def load_or_build_token_cache(
    smiles_list: list[str],
    source_path: Path,
    vocab: Vocab,
    *,
    max_len: int = 162,
    schema: str = WRITER_TOKEN_CACHE_SCHEMA,
    cache_dir: Path = DEFAULT_WRITER_CACHE,
    workers: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    stat = source_path.stat()
    tag = f"{schema}.{source_path.stem}.{stat.st_size}.{stat.st_mtime_ns}.v{len(vocab)}.l{max_len}"
    tok_p = cache_dir / f"{tag}.tok.npy"
    off_p = cache_dir / f"{tag}.off.npy"
    meta_p = cache_dir / f"{tag}.meta.json"
    if tok_p.is_file() and off_p.is_file() and meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("schema") == schema and int(meta.get("count", -1)) == len(smiles_list):
            tok = np.load(tok_p, mmap_mode="r")
            off = np.load(off_p, mmap_mode="r")
            random_access(tok)
            return tok, off
    cache_dir.mkdir(parents=True, exist_ok=True)
    with locked(cache_dir / f"{tag}.lock"):
        if not (tok_p.is_file() and off_p.is_file() and meta_p.is_file()):
            chunk = 8192
            tasks = [(smiles_list[i : i + chunk], vocab.tokens, max_len) for i in range(0, len(smiles_list), chunk)]
            if workers <= 1 or len(tasks) <= 1:
                parts = [_encode_smiles_chunk(t) for t in tasks]
            else:
                with mp.get_context("forkserver").Pool(workers) as pool:
                    parts = list(pool.map(_encode_smiles_chunk, tasks))
            lens = np.array([ln for _, ls in parts for ln in ls], dtype=np.int64)
            off = np.zeros(len(lens) + 1, dtype=np.int64)
            np.cumsum(lens, out=off[1:])
            raw = b"".join(b for bs, _ in parts for b in bs)
            tok = np.frombuffer(raw, dtype=np.uint8).copy()
            np.save(tok_p.with_suffix(".tmp.npy"), tok)
            np.save(off_p.with_suffix(".tmp.npy"), off)
            os.replace(tok_p.with_suffix(".tmp.npy"), tok_p)
            os.replace(off_p.with_suffix(".tmp.npy"), off_p)
            tmp_meta = meta_p.with_suffix(".tmp.json")
            with open(tmp_meta, "w", encoding="utf-8") as f:
                f.write(
                    json.dumps({"schema": schema, "count": len(smiles_list), "max_len": max_len, "vocab": len(vocab)})
                    + "\n"
                )
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_meta, meta_p)
    tok = np.load(tok_p, mmap_mode="r")
    off = np.load(off_p, mmap_mode="r")
    random_access(tok)
    return tok, off


class CrossfitAnalogStore:
    def __init__(
        self,
        idx_dir: Path,
        nbrs_dir: Path,
        guard: FoldGuard,
    ):
        self.idx_dir = Path(idx_dir)
        self.nbrs_dir = Path(nbrs_dir)
        self.mol_id = np.load(self.idx_dir / "mol_id.npy", mmap_mode="r")
        self.cluster = np.load(self.idx_dir / "cluster.npy", mmap_mode="r")
        self.mass = np.load(self.idx_dir / "mass.npy", mmap_mode="r")
        self.adduct_id = np.load(self.idx_dir / "adduct_id.npy", mmap_mode="r")
        self.pol = np.load(self.idx_dir / "pol.npy", mmap_mode="r")
        self.ref_mz = np.load(self.idx_dir / "ref_mz.npy", mmap_mode="r")
        self.ref_w = np.load(self.idx_dir / "ref_w.npy", mmap_mode="r")
        self.pos_idx = np.load(self.nbrs_dir / "pos_idx.npy", mmap_mode="r")
        self.pos_sim = np.load(self.nbrs_dir / "pos_sim.npy", mmap_mode="r")
        self.neg_idx = np.load(self.nbrs_dir / "neg_idx.npy", mmap_mode="r")
        self.neg_sim = np.load(self.nbrs_dir / "neg_sim.npy", mmap_mode="r")
        self._mmaps = (
            self.mol_id,
            self.cluster,
            self.mass,
            self.adduct_id,
            self.pol,
            self.ref_mz,
            self.ref_w,
            self.pos_idx,
            self.pos_sim,
            self.neg_idx,
            self.neg_sim,
        )
        for arr in self._mmaps:
            random_access(arr)
        if not bool(guard.fit_mask[np.asarray(self.mol_id)].all()):
            raise RuntimeError(f"analog index {self.idx_dir} contains molecules outside fit_mask({guard.held})")
        idx_clusters = set(int(c) for c in np.unique(np.asarray(self.cluster)).tolist())
        if idx_clusters & guard.held_clusters:
            raise RuntimeError(f"analog index {self.idx_dir} overlaps held_clusters({guard.held})")

    def release_cache(self) -> None:
        for arr in self._mmaps:
            _fadvise_dontneed(arr)


class DistillSynthStore:
    def __init__(
        self,
        path: Path,
        blocked_keys: set[str],
        vocab: Vocab,
        adduct_vocab: AdductVocab,
        *,
        held: tuple[int, ...] = (),
        max_len: int = 162,
        cache_dir: Path = DEFAULT_WRITER_CACHE,
        workers: int = 8,
        use_fp: bool = False,
    ):
        self.path = Path(path)
        if any(h >= 0 for h in held):
            man_p = self.path / "manifest.json"
            if not man_p.is_file():
                raise ValueError(
                    f"use_synth=True with held={held} requires an S2 fold-clean distill manifest at {man_p}"
                )
            man = json.loads(man_p.read_text(encoding="utf-8"))
            held_covered = set(int(x) for x in man.get("held_folds", ()))
            if (
                man.get("crossfit_generation") != "s2"
                or not bool(man.get("scaffold_filtered", False))
                or not set(held).issubset(held_covered)
            ):
                raise ValueError(
                    f"distill store {self.path} is not certified S2 fold/scaffold-clean for held={held}"
                )
        meta_p = self.path / "meta.parquet"
        df = pl.read_parquet(meta_p, columns=["ik14", "smiles", "formula", "mono", "formula_group_id"])
        self.ik14 = df["ik14"].to_list()
        self.smiles = df["smiles"].to_list()
        self.mono = df["mono"].to_numpy().astype(np.float64)
        self.fgroup = df["formula_group_id"].to_numpy().astype(np.int64)
        self.formula_off = np.load(self.path / "formula_off.npy")
        self.top_mz = np.load(self.path / "top_mz.npy", mmap_mode="r")
        self.top_prob = np.load(self.path / "top_prob.npy", mmap_mode="r")
        random_access(self.top_mz)
        random_access(self.top_prob)

        self.tok, self.tok_off = load_or_build_token_cache(
            self.smiles,
            meta_p,
            vocab,
            max_len=max_len,
            schema=WRITER_DISTILL_CACHE_SCHEMA,
            cache_dir=cache_dir,
            workers=workers,
        )
        tok_len = np.diff(np.asarray(self.tok_off))
        f_strs = df["formula"].to_list()
        uniq_f, inv_f = np.unique(np.asarray(f_strs, dtype=object).astype(str), return_inverse=True)
        uniq_vec = np.zeros((len(uniq_f), N_ELEMENTS), dtype=np.int16)
        uniq_ok = np.zeros(len(uniq_f), dtype=bool)
        for i, fs in enumerate(uniq_f.tolist()):
            with contextlib.suppress(KeyError, ValueError):
                uniq_vec[i] = formula_vector(parse_formula(fs))
                uniq_ok[i] = True
        self.formulas = uniq_vec[inv_f.ravel()]
        in_blocked = df["ik14"].is_in(list(blocked_keys)).to_numpy()
        self.clean_mask = (~in_blocked) & (tok_len > 0) & uniq_ok[inv_f.ravel()]
        self.tok_len = tok_len
        self.ch_adduct = np.array(
            [
                adduct_vocab.index["[M+H]+"],
                adduct_vocab.index["[M+H]+"],
                adduct_vocab.index["[M+H]+"],
                adduct_vocab.index["[M-H]-"],
                adduct_vocab.index["[M-H]-"],
                adduct_vocab.index["[M-H]-"],
            ],
            dtype=np.int16,
        )
        self.ch_ce = np.array([20.0, 40.0, 60.0, 20.0, 40.0, 60.0], dtype=np.float32)
        self.fp: np.ndarray | None = (
            load_or_build_smiles_fp16k_cache(
                self.smiles,
                meta_p,
                schema=WRITER_DISTILL_FP_SCHEMA,
                cache_dir=cache_dir,
                workers=workers,
            )
            if use_fp
            else None
        )

    def release_cache(self) -> None:
        _fadvise_dontneed(self.top_mz)
        _fadvise_dontneed(self.top_prob)
        _fadvise_dontneed(self.tok)
        if self.fp is not None:
            _fadvise_dontneed(self.fp)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            np.save(fh, arr)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _norm_key_bytes(raw: str | bytes | np.bytes_ | None) -> bytes:
    if raw is None:
        return b""
    if isinstance(raw, str):
        return raw.strip().upper()[:14].encode("ascii", errors="ignore")
    return bytes(raw).rstrip(b"\x00").strip().upper()[:14]


def _as_upper_s14(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if len(a) == 0:
        return np.zeros(0, dtype="S14")
    if a.dtype == np.dtype("S14"):
        out = np.ascontiguousarray(a).copy()
        u8 = out.view(np.uint8)
        if not bool(((u8 == 32) | (u8 == 9) | (u8 == 10) | (u8 == 13)).any()):
            lo = (u8 >= 97) & (u8 <= 122)
            if bool(lo.any()):
                u8[lo] -= 32
            return out
    return np.array([_norm_key_bytes(x) for x in a.reshape(-1).tolist()], dtype="S14")


def _sorted_s14_keys(keys: set[str] | frozenset[str] | list[str] | tuple[str, ...]) -> np.ndarray:
    vals = sorted({_norm_key_bytes(k) for k in keys} - {b""})
    if not vals:
        return np.zeros(0, dtype="S14")
    return np.array(vals, dtype="S14")


def _sorted_nonzero_u64(vals: set[int] | frozenset[int] | np.ndarray) -> np.ndarray:
    if isinstance(vals, np.ndarray):
        arr = np.asarray(vals, dtype=np.uint64).reshape(-1)
        arr = arr[arr != np.uint64(0)]
        return np.unique(arr) if len(arr) else np.zeros(0, dtype=np.uint64)
    nz = sorted(int(x) for x in vals if int(x) != 0)
    if not nz:
        return np.zeros(0, dtype=np.uint64)
    return np.array(nz, dtype=np.uint64)


def _in_sorted_s14(arr: np.ndarray, sorted_keys: np.ndarray) -> np.ndarray:
    if len(sorted_keys) == 0 or len(arr) == 0:
        return np.zeros(len(arr), dtype=bool)
    pos = np.searchsorted(sorted_keys, arr)
    safe = np.minimum(pos, len(sorted_keys) - 1)
    return (arr != b"") & (pos < len(sorted_keys)) & (sorted_keys[safe] == arr)


def _in_sorted_nonzero_u64(arr: np.ndarray, sorted_u64: np.ndarray) -> np.ndarray:
    if len(sorted_u64) == 0 or len(arr) == 0:
        return np.zeros(len(arr), dtype=bool)
    pos = np.searchsorted(sorted_u64, arr)
    safe = np.minimum(pos, len(sorted_u64) - 1)
    return (arr != np.uint64(0)) & (pos < len(sorted_u64)) & (sorted_u64[safe] == arr)


def murcko_scaffold_hash_mol(mol: Chem.Mol, *, min_rings: int = 2) -> int:
    try:
        m = stereo_free(mol)
        scaf = MurckoScaffold.GetScaffoldForMol(m)
        if scaf is None or scaf.GetRingInfo().NumRings() < min_rings:
            return 0
        smi = Chem.MolToSmiles(scaf)
        if not smi:
            return 0
        return int.from_bytes(hashlib.blake2b(smi.encode("utf-8"), digest_size=8).digest(), "little") or 1
    except (ValueError, RuntimeError):
        return 0


def murcko_scaffold_hash(smiles: str, *, min_rings: int = 2) -> int:
    if not smiles:
        return 0
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    return murcko_scaffold_hash_mol(mol, min_rings=min_rings)


def _corpus_scaf_chunk(smiles_list: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.*")
    return np.array([murcko_scaffold_hash(s, min_rings=2) for s in smiles_list], dtype=np.uint64)


def load_or_build_corpus_scaf_cache(
    smiles_list: list[str],
    source_path: Path,
    *,
    schema: str = WRITER_CORPUS_SCAF_SCHEMA,
    cache_dir: Path = DEFAULT_WRITER_CACHE,
    workers: int = 8,
) -> np.ndarray:
    stat = source_path.stat()
    tag = f"{schema}.{source_path.stem}.{stat.st_size}.{stat.st_mtime_ns}"
    scaf_p = cache_dir / f"{tag}.scaf.npy"
    meta_p = cache_dir / f"{tag}.meta.json"

    def _is_valid_scaf() -> bool:
        if not (scaf_p.is_file() and meta_p.is_file()):
            return False
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return meta.get("schema") == schema and int(meta.get("count", -1)) == len(smiles_list)

    if _is_valid_scaf():
        arr = np.load(scaf_p, mmap_mode="r")
        random_access(arr)
        return arr
    cache_dir.mkdir(parents=True, exist_ok=True)
    with locked(cache_dir / f".{tag}.lock"):
        if not _is_valid_scaf():
            chunk = 8192
            tasks = [smiles_list[i : i + chunk] for i in range(0, len(smiles_list), chunk)]
            if not tasks:
                out = np.zeros(0, dtype=np.uint64)
            elif workers <= 1 or len(tasks) <= 1:
                out = np.concatenate([_corpus_scaf_chunk(t) for t in tasks])
            else:
                with mp.get_context("forkserver").Pool(min(workers, len(tasks))) as pool:
                    out = np.concatenate(list(pool.imap(_corpus_scaf_chunk, tasks)))
            _atomic_save_npy(scaf_p, out)
            _atomic_write_json(meta_p, {"schema": schema, "count": len(smiles_list)})
    arr = np.load(scaf_p, mmap_mode="r")
    random_access(arr)
    return arr


def _encode_np_prior_chunk(
    args: tuple[list[str], list[bytes], list[bytes], np.ndarray, tuple[str, ...], int],
) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    RDLogger.DisableLog("rdApp.*")
    smiles_list, ik_list, mk_list, skel_hints, tokens, max_len = args
    vocab = Vocab(tokens)
    tok_parts: list[bytes] = []
    lens: list[int] = []
    formulas: list[np.ndarray] = []
    iks: list[bytes] = []
    mks: list[bytes] = []
    skels: list[int] = []
    scafs: list[int] = []
    for smi, ik_b, mk_b, sk_h in zip(smiles_list, ik_list, mk_list, skel_hints.tolist(), strict=True):
        if not smi or "." in smi or not ik_b:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        sf = stereo_free(mol)
        canon = Chem.MolToSmiles(sf)
        ids = vocab.encode(canon)
        if ids is None or len(ids) > max_len:
            continue
        try:
            fvec = formula_vector(parse_formula(CalcMolFormula(sf)))
        except (KeyError, ValueError):
            continue
        sk = int(sk_h) if int(sk_h) != 0 else int(skeleton_digest(canon))
        mk = mk_b if mk_b else _norm_key_bytes(metric_key_mol(sf))
        sc = murcko_scaffold_hash_mol(sf, min_rings=2)
        arr = ids.astype(np.uint8)
        tok_parts.append(arr.tobytes())
        lens.append(len(arr))
        formulas.append(fvec)
        iks.append(ik_b)
        mks.append(mk)
        skels.append(sk)
        scafs.append(sc)
    if not lens:
        return (
            b"",
            np.zeros(0, dtype=np.int64),
            np.zeros((0, N_ELEMENTS), dtype=np.int16),
            np.zeros(0, dtype="S14"),
            np.zeros(0, dtype="S14"),
            np.zeros(0, dtype=np.uint64),
            np.zeros(0, dtype=np.uint64),
        )
    return (
        b"".join(tok_parts),
        np.array(lens, dtype=np.int64),
        np.stack(formulas, axis=0).astype(np.int16, copy=False),
        np.array(iks, dtype="S14"),
        np.array(mks, dtype="S14"),
        np.array(skels, dtype=np.uint64),
        np.array(scafs, dtype=np.uint64),
    )


def _np_prior_cache_tag(
    *,
    schema: str,
    structures_db_path: Path,
    ext_path: Path | None,
    vocab: Vocab,
    max_len: int,
    max_mono: float,
) -> str:
    db_st = structures_db_path.stat()
    key_obj: dict[str, object] = {
        "schema": schema,
        "db_name": structures_db_path.name,
        "db_size": db_st.st_size,
        "db_mtime": db_st.st_mtime_ns,
        "vocab": len(vocab),
        "max_len": int(max_len),
        "max_mono": round(float(max_mono), 3),
    }
    if ext_path is not None and ext_path.is_file():
        ex_st = ext_path.stat()
        key_obj.update(
            {
                "ext_parent": ext_path.parent.name,
                "ext_name": ext_path.name,
                "ext_size": ex_st.st_size,
                "ext_mtime": ex_st.st_mtime_ns,
            }
        )
    else:
        key_obj["ext_name"] = ""
    digest = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return f"{schema}.{digest}.v{len(vocab)}.l{max_len}"


def load_or_build_np_prior_cache(
    *,
    structures_db_path: Path = DEFAULT_DB_STRUCTURES,
    ext_path: Path | None | object = _UNSET,
    isomers_dir: Path | None | object = _UNSET,
    vocab: Vocab | None = None,
    max_len: int = 162,
    max_mono: float = 1500.0,
    schema: str = WRITER_NP_PRIOR_SCHEMA,
    cache_dir: Path = DEFAULT_WRITER_CACHE,
    workers: int = 8,
    use_global_metric_keys: bool | None = None,
) -> dict[str, object]:
    vocab = vocab or Vocab.default()
    db_p = Path(structures_db_path)
    is_default_db = db_p.resolve() == DEFAULT_DB_STRUCTURES.resolve() if db_p.exists() and DEFAULT_DB_STRUCTURES.exists() else (db_p == DEFAULT_DB_STRUCTURES)
    if ext_path == _UNSET:
        ext_p: Path | None = _resolve_default_ext_path() if is_default_db else None
    else:
        ext_p = Path(ext_path) if ext_path is not None else None
    if isomers_dir == _UNSET:
        iso_d: Path | None = DEFAULT_ISOMERS_DIR if is_default_db else None
    else:
        iso_d = Path(isomers_dir) if isomers_dir is not None else None
    if use_global_metric_keys is None:
        use_global_metric_keys = is_default_db

    tag = _np_prior_cache_tag(
        schema=schema,
        structures_db_path=db_p,
        ext_path=ext_p,
        vocab=vocab,
        max_len=max_len,
        max_mono=max_mono,
    )
    out_dir = Path(cache_dir) / tag
    req_files = ("tok.npy", "off.npy", "formula.npy", "ik14.npy", "metric_key.npy", "skel.npy", "scaf.npy")
    meta_p = out_dir / "meta.json"

    def _is_valid_cache() -> bool:
        if not meta_p.is_file() or not all((out_dir / fn).is_file() for fn in req_files):
            return False
        try:
            m = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (
            m.get("schema") == schema
            and int(m.get("vocab", -1)) == len(vocab)
            and int(m.get("max_len", -1)) == int(max_len)
        )

    if not _is_valid_cache():
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        with locked(Path(cache_dir) / f".{tag}.lock"):
            if not _is_valid_cache():
                t0 = time.monotonic()
                out_dir.mkdir(parents=True, exist_ok=True)
                db_schema = pl.read_parquet_schema(db_p)
                total_db_rows = int(pl.scan_parquet(db_p).select(pl.len()).collect().item())
                np_expr = pl.lit(False)
                if "in_coconut" in db_schema:
                    np_expr = np_expr | pl.col("in_coconut").fill_null(False)
                if "in_lotus" in db_schema:
                    np_expr = np_expr | pl.col("in_lotus").fill_null(False)
                db_cols = ["db_idx", "ik14", "smiles", "formula", "mono"]
                if "metric_key" in db_schema:
                    db_cols.append("metric_key")
                db_df = (
                    pl.scan_parquet(db_p)
                    .with_row_index("db_idx")
                    .filter(
                        np_expr
                        & pl.col("ik14").is_not_null()
                        & (pl.col("ik14") != "")
                        & pl.col("smiles").is_not_null()
                        & (pl.col("smiles") != "")
                        & (~pl.col("smiles").str.contains(".", literal=True))
                        & pl.col("formula").is_not_null()
                        & (pl.col("formula") != "")
                        & pl.col("mono").is_not_null()
                        & (pl.col("mono") > 0.0)
                        & (pl.col("mono") <= float(max_mono))
                    )
                    .select(db_cols)
                    .with_columns(pl.col("ik14").str.strip_chars().str.to_uppercase().str.slice(0, 14))
                    .unique(subset=["ik14"], keep="first", maintain_order=True)
                    .collect(engine="streaming")
                )
                n_db = db_df.height
                db_idx = db_df["db_idx"].to_numpy().astype(np.int64)
                db_smiles = db_df["smiles"].to_list()
                db_ik = [_norm_key_bytes(x) for x in db_df["ik14"].to_list()]
                db_mk = (
                    [_norm_key_bytes(x) for x in db_df["metric_key"].to_list()]
                    if "metric_key" in db_df.columns
                    else [b""] * n_db
                )
                del db_df
                db_skel = np.zeros(n_db, dtype=np.uint64)

                if iso_d is not None and (iso_d / "db_to_row.npy").is_file() and (iso_d / "skel.npy").is_file():
                    db_to_row = np.load(iso_d / "db_to_row.npy", mmap_mode="r")
                    store_skel = np.load(iso_d / "skel.npy", mmap_mode="r")
                    try:
                        if len(db_to_row) == total_db_rows and n_db > 0:
                            srow = np.asarray(db_to_row[db_idx], dtype=np.int64)
                            in_store = (srow >= 0) & (srow < len(store_skel))
                            if bool(in_store.any()):
                                db_skel[in_store] = np.asarray(store_skel[srow[in_store]], dtype=np.uint64)
                                key_p = iso_d / "key.npy"
                                kr_p = iso_d / "key_rows.npy"
                                if key_p.is_file() and kr_p.is_file():
                                    s_key = np.load(key_p, mmap_mode="r")
                                    s_kr = np.load(kr_p, mmap_mode="r")
                                    try:
                                        if len(s_kr) > 0:
                                            in_idx = np.flatnonzero(in_store)
                                            sr_in = srow[in_idx]
                                            pos = np.searchsorted(s_kr, sr_in)
                                            safe = np.minimum(pos, len(s_kr) - 1)
                                            hit = (pos < len(s_kr)) & (s_kr[safe] == sr_in)
                                            for hi in np.flatnonzero(hit).tolist():
                                                row_local = int(in_idx[hi])
                                                if not db_mk[row_local]:
                                                    db_mk[row_local] = _norm_key_bytes(s_key[int(pos[hi])])
                                    finally:
                                        _fadvise_dontneed(s_key)
                                        _fadvise_dontneed(s_kr)
                    finally:
                        _fadvise_dontneed(db_to_row)
                        _fadvise_dontneed(store_skel)

                if use_global_metric_keys and n_db > 0 and (CACHE / MetricKeys.NAME).is_dir():
                    miss_idx = [i for i, mk in enumerate(db_mk) if not mk]
                    if miss_idx:
                        miss_ser = pl.Series("smiles", [db_smiles[i] for i in miss_idx], dtype=pl.String)
                        mk_store = MetricKeys()
                        held_mk = mk_store.held(miss_ser.unique())
                        if held_mk.height > 0:
                            mk_map = {
                                smi: _norm_key_bytes(k)
                                for smi, k in zip(held_mk["smiles"].to_list(), held_mk["key"].to_list(), strict=True)
                                if k
                            }
                            for i in miss_idx:
                                got = mk_map.get(db_smiles[i])
                                if got:
                                    db_mk[i] = got
                            del mk_map
                        del held_mk, miss_ser
                        for col_arr in mk_store.columns().values():
                            _fadvise_dontneed(col_arr)
                        del mk_store

                del db_idx
                seen_ik = set(db_ik)
                all_smiles = db_smiles
                all_ik = db_ik
                all_mk = db_mk
                skel_parts = [db_skel]
                del db_smiles, db_ik, db_mk, db_skel
                n_ext_added = 0

                if ext_p is not None and ext_p.is_file():
                    ext_df = pl.read_parquet(ext_p)
                    n_ext_raw = ext_df.height
                    if n_ext_raw > 0:
                        ext_ok_mask = np.ones(n_ext_raw, dtype=bool)
                        ext_ok_p = ext_p.parent / "ext_ok.npy"
                        if ext_ok_p.is_file():
                            ok_arr = np.load(ext_ok_p)
                            if len(ok_arr) == n_ext_raw:
                                ext_ok_mask &= np.asarray(ok_arr, dtype=bool)
                        ext_mass_p = ext_p.parent / "ext_mass.npy"
                        if ext_mass_p.is_file():
                            m_arr = np.load(ext_mass_p)
                            if len(m_arr) == n_ext_raw:
                                ext_ok_mask &= np.isfinite(m_arr) & (m_arr > 0.0) & (m_arr <= float(max_mono))
                        elif "mono" in ext_df.columns:
                            m_arr = ext_df["mono"].fill_null(np.nan).to_numpy().astype(np.float64)
                            ext_ok_mask &= np.isfinite(m_arr) & (m_arr > 0.0) & (m_arr <= float(max_mono))
                        elif "charge_adj_mass" in ext_df.columns:
                            m_arr = ext_df["charge_adj_mass"].fill_null(np.nan).to_numpy().astype(np.float64)
                            ext_ok_mask &= np.isfinite(m_arr) & (m_arr > 0.0) & (m_arr <= float(max_mono))

                        ext_skel_raw: np.ndarray | None = None
                        ext_skel_p = ext_p.parent / "ext_skel.npy"
                        if ext_skel_p.is_file():
                            es = np.load(ext_skel_p)
                            if len(es) == n_ext_raw:
                                ext_skel_raw = np.asarray(es, dtype=np.uint64)

                        ext_ik_col = ext_df["ik14"].to_list() if "ik14" in ext_df.columns else [None] * n_ext_raw
                        ext_mk_col = ext_df["metric_key"].to_list() if "metric_key" in ext_df.columns else [None] * n_ext_raw
                        ext_smi_col = ext_df["smiles"].to_list()
                        has_ext_form = "formula" in ext_df.columns
                        ext_form_col = ext_df["formula"].to_list() if has_ext_form else None
                        ext_skels_new: list[int] = []
                        for ei in np.flatnonzero(ext_ok_mask).tolist():
                            smi = ext_smi_col[ei]
                            if not smi or "." in smi or (has_ext_form and not ext_form_col[ei]):
                                continue
                            ik_b = _norm_key_bytes(ext_ik_col[ei])
                            mk_b = _norm_key_bytes(ext_mk_col[ei])
                            if not ik_b:
                                ik_b = mk_b
                            if not ik_b or ik_b in seen_ik:
                                continue
                            seen_ik.add(ik_b)
                            all_smiles.append(smi)
                            all_ik.append(ik_b)
                            all_mk.append(mk_b)
                            ext_skels_new.append(int(ext_skel_raw[ei]) if ext_skel_raw is not None else 0)
                        n_ext_added = len(ext_skels_new)
                        if n_ext_added > 0:
                            skel_parts.append(np.array(ext_skels_new, dtype=np.uint64))
                    del ext_df

                del seen_ik
                all_skel_hints = np.concatenate(skel_parts) if skel_parts else np.zeros(0, dtype=np.uint64)
                del skel_parts
                gc.collect()
                chunk = 8192
                n_total = len(all_smiles)
                n_tasks = (n_total + chunk - 1) // chunk if n_total > 0 else 0
                task_iter = (
                    (
                        all_smiles[i : i + chunk],
                        all_ik[i : i + chunk],
                        all_mk[i : i + chunk],
                        all_skel_hints[i : i + chunk],
                        vocab.tokens,
                        int(max_len),
                    )
                    for i in range(0, n_total, chunk)
                )
                tok_chunks: list[bytes] = []
                len_chunks: list[np.ndarray] = []
                form_chunks: list[np.ndarray] = []
                ik_chunks: list[np.ndarray] = []
                mk_chunks: list[np.ndarray] = []
                sk_chunks: list[np.ndarray] = []
                sc_chunks: list[np.ndarray] = []

                if n_tasks > 0:
                    if workers <= 1 or n_tasks <= 1:
                        for tb, ln, fm, ik_a, mk_a, sk_a, sc_a in map(_encode_np_prior_chunk, task_iter):
                            if len(ln) > 0:
                                tok_chunks.append(tb)
                                len_chunks.append(ln)
                                form_chunks.append(fm)
                                ik_chunks.append(ik_a)
                                mk_chunks.append(mk_a)
                                sk_chunks.append(sk_a)
                                sc_chunks.append(sc_a)
                    else:
                        with mp.get_context("forkserver").Pool(min(workers, n_tasks)) as pool:
                            for tb, ln, fm, ik_a, mk_a, sk_a, sc_a in pool.imap(_encode_np_prior_chunk, task_iter):
                                if len(ln) > 0:
                                    tok_chunks.append(tb)
                                    len_chunks.append(ln)
                                    form_chunks.append(fm)
                                    ik_chunks.append(ik_a)
                                    mk_chunks.append(mk_a)
                                    sk_chunks.append(sk_a)
                                    sc_chunks.append(sc_a)
                del all_smiles, all_ik, all_mk, all_skel_hints

                if len_chunks:
                    lens_all = np.concatenate(len_chunks)
                    off = np.zeros(len(lens_all) + 1, dtype=np.int64)
                    np.cumsum(lens_all, out=off[1:])
                    tok = np.frombuffer(b"".join(tok_chunks), dtype=np.uint8).copy()
                    formula_arr = np.concatenate(form_chunks, axis=0)
                    ik_arr = np.concatenate(ik_chunks, axis=0)
                    mk_arr = np.concatenate(mk_chunks, axis=0)
                    sk_arr = np.concatenate(sk_chunks, axis=0)
                    sc_arr = np.concatenate(sc_chunks, axis=0)
                else:
                    off = np.zeros(1, dtype=np.int64)
                    tok = np.zeros(0, dtype=np.uint8)
                    formula_arr = np.zeros((0, N_ELEMENTS), dtype=np.int16)
                    ik_arr = np.zeros(0, dtype="S14")
                    mk_arr = np.zeros(0, dtype="S14")
                    sk_arr = np.zeros(0, dtype=np.uint64)
                    sc_arr = np.zeros(0, dtype=np.uint64)

                _atomic_save_npy(out_dir / "tok.npy", tok)
                _atomic_save_npy(out_dir / "off.npy", off)
                _atomic_save_npy(out_dir / "formula.npy", formula_arr)
                _atomic_save_npy(out_dir / "ik14.npy", ik_arr)
                _atomic_save_npy(out_dir / "metric_key.npy", mk_arr)
                _atomic_save_npy(out_dir / "skel.npy", sk_arr)
                _atomic_save_npy(out_dir / "scaf.npy", sc_arr)
                _atomic_write_json(
                    meta_p,
                    {
                        "schema": schema,
                        "count": int(len(off) - 1),
                        "raw_db_count": int(n_db),
                        "raw_ext_count": int(n_ext_added),
                        "max_len": int(max_len),
                        "max_mono": float(max_mono),
                        "vocab": len(vocab),
                        "build_s": round(time.monotonic() - t0, 3),
                        "db_path": str(db_p),
                        "ext_path": str(ext_p) if ext_p is not None else "",
                    },
                )

    out: dict[str, object] = {}
    for name in ("tok", "off", "formula", "ik14", "metric_key", "skel", "scaf"):
        arr = np.load(out_dir / f"{name}.npy", mmap_mode="r")
        random_access(arr)
        out[name] = arr
    out["meta"] = json.loads(meta_p.read_text(encoding="utf-8"))
    out["cache_dir"] = out_dir
    return out


def filter_np_prior_mask(
    ik14: np.ndarray,
    metric_key: np.ndarray,
    skel: np.ndarray,
    scaf: np.ndarray,
    blocked_keys: set[str] | frozenset[str],
    blocked_skels: set[int] | frozenset[int] | np.ndarray,
    blocked_scafs: set[int] | frozenset[int] | np.ndarray = frozenset(),
) -> tuple[np.ndarray, dict[str, int]]:
    ik_u = _as_upper_s14(ik14)
    mk_u = _as_upper_s14(metric_key)
    sk_u = np.asarray(skel, dtype=np.uint64).reshape(-1)
    sc_u = np.asarray(scaf, dtype=np.uint64).reshape(-1)
    sorted_keys = _sorted_s14_keys(blocked_keys)
    sorted_skels = _sorted_nonzero_u64(blocked_skels)
    sorted_scafs = _sorted_nonzero_u64(blocked_scafs)
    hit_ik = _in_sorted_s14(ik_u, sorted_keys)
    hit_mk = _in_sorted_s14(mk_u, sorted_keys)
    hit_sk = _in_sorted_nonzero_u64(sk_u, sorted_skels)
    hit_sc = _in_sorted_nonzero_u64(sc_u, sorted_scafs)
    blocked = hit_ik | hit_mk | hit_sk | hit_sc
    clean = ~blocked
    stats = {
        "total": int(len(clean)),
        "kept": int(clean.sum()),
        "excl_ik14": int(hit_ik.sum()),
        "excl_metric_key": int(hit_mk.sum()),
        "excl_skel": int(hit_sk.sum()),
        "excl_scaf": int(hit_sc.sum()),
        "excl_total": int(blocked.sum()),
    }
    return clean, stats


def assert_np_prior_fold_disjoint(
    ik14: np.ndarray,
    metric_key: np.ndarray,
    skel: np.ndarray,
    scaf: np.ndarray,
    keep_mask: np.ndarray,
    blocked_keys: set[str] | frozenset[str],
    blocked_skels: set[int] | frozenset[int] | np.ndarray,
    blocked_scafs: set[int] | frozenset[int] | np.ndarray = frozenset(),
) -> None:
    km = np.asarray(keep_mask, dtype=bool).reshape(-1)
    if not bool(km.any()):
        return
    ik_k = _as_upper_s14(ik14[km])
    mk_k = _as_upper_s14(metric_key[km])
    sk_k = np.asarray(skel[km], dtype=np.uint64).reshape(-1)
    sc_k = np.asarray(scaf[km], dtype=np.uint64).reshape(-1)
    sorted_keys = _sorted_s14_keys(blocked_keys)
    sorted_skels = _sorted_nonzero_u64(blocked_skels)
    sorted_scafs = _sorted_nonzero_u64(blocked_scafs)
    ov_ik = int(_in_sorted_s14(ik_k, sorted_keys).sum())
    if ov_ik != 0:
        raise AssertionError(f"np_prior fold leakage: {ov_ik} kept molecules match blocked ik14")
    ov_mk = int(_in_sorted_s14(mk_k, sorted_keys).sum())
    if ov_mk != 0:
        raise AssertionError(f"np_prior fold leakage: {ov_mk} kept molecules match blocked metric_key")
    ov_sk = int(_in_sorted_nonzero_u64(sk_k, sorted_skels).sum())
    if ov_sk != 0:
        raise AssertionError(f"np_prior fold leakage: {ov_sk} kept molecules match blocked non-zero skeleton")
    ov_sc = int(_in_sorted_nonzero_u64(sc_k, sorted_scafs).sum())
    if ov_sc != 0:
        raise AssertionError(f"np_prior fold leakage: {ov_sc} kept molecules match blocked non-zero scaffold")


def compute_m2_tan_blocked_mask(
    cand_fp: np.ndarray,
    blocked_fp: np.ndarray,
    *,
    max_tan: float = NP_PRIOR_MAX_HELD_TAN,
    active_mask: np.ndarray | None = None,
    device: str | torch.device | None = None,
) -> np.ndarray:
    n_cand = len(cand_fp)
    hit = np.zeros(n_cand, dtype=bool)
    if n_cand == 0 or len(blocked_fp) == 0 or max_tan <= 0.0 or max_tan >= 1.0:
        return hit
    active_idx = (
        np.flatnonzero(np.asarray(active_mask, dtype=bool).reshape(-1))
        if active_mask is not None
        else np.arange(n_cand, dtype=np.int64)
    )
    if len(active_idx) == 0:
        return hit

    b_m2_all = np.ascontiguousarray(blocked_fp[:, :256], dtype=np.uint8)
    b_pop_all = _POPCOUNT_LUT[b_m2_all].sum(axis=1, dtype=np.int32)
    b_nz = np.flatnonzero(b_pop_all > 0)
    if len(b_nz) == 0:
        return hit
    b_ord_local = np.argsort(b_pop_all[b_nz], kind="mergesort")
    b_sel = b_nz[b_ord_local]
    b_m2 = np.ascontiguousarray(b_m2_all[b_sel], dtype=np.uint8)
    b_pop = b_pop_all[b_sel]

    q_m2_act = np.ascontiguousarray(cand_fp[active_idx, :256], dtype=np.uint8)
    q_pop_act = _POPCOUNT_LUT[q_m2_act].sum(axis=1, dtype=np.int32)
    q_nz = np.flatnonzero(q_pop_act > 0)
    if len(q_nz) == 0:
        return hit
    q_ord_local = np.argsort(q_pop_act[q_nz], kind="mergesort")
    q_sel = q_nz[q_ord_local]
    q_m2 = np.ascontiguousarray(q_m2_act[q_sel], dtype=np.uint8)
    q_pop = q_pop_act[q_sel]
    q_orig = active_idx[q_sel]

    if device is None:
        use_auto_cuda = torch.cuda.is_available() and (int(len(q_orig)) * int(len(b_pop)) >= 2_000_000)
        dev = torch.device("cuda" if use_auto_cuda else "cpu")
    else:
        dev = torch.device(device)
    use_cuda = dev.type == "cuda"
    mm_dtype = torch.float16 if use_cuda else torch.float32
    q_block = 2048 if use_cuda else 512
    b_chunk = 16384 if use_cuda else 4096
    thr = float(max_tan) - 1e-6
    shifts = torch.arange(8, device=dev, dtype=torch.uint8)

    def _unpack_m2(u8_arr: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.from_numpy(np.ascontiguousarray(u8_arr)).to(dev)
        bits = ((t[..., None] >> shifts) & 1).flatten(-2).to(mm_dtype)
        pop = bits.float().sum(dim=-1)
        return bits, pop

    n_q = len(q_orig)
    with torch.inference_mode():
        for qs in range(0, n_q, q_block):
            qe = min(qs + q_block, n_q)
            p_lo = int(math.floor(float(q_pop[qs]) * float(max_tan)))
            p_hi = int(math.ceil(float(q_pop[qe - 1]) / float(max_tan)))
            b_lo = int(np.searchsorted(b_pop, p_lo, side="left"))
            b_hi = int(np.searchsorted(b_pop, p_hi, side="right"))
            if b_hi <= b_lo:
                continue
            q_bits, q_p = _unpack_m2(q_m2[qs:qe])
            hit_q = torch.zeros(qe - qs, device=dev, dtype=torch.bool)
            for bs in range(b_lo, b_hi, b_chunk):
                be = min(bs + b_chunk, b_hi)
                b_bits, b_p = _unpack_m2(b_m2[bs:be])
                inter = torch.matmul(q_bits, b_bits.T).float()
                denom = (q_p[:, None] + b_p[None, :] - inter).clamp(min=1.0)
                hit_q |= ((inter / denom) >= thr).any(dim=1)
                if bool(hit_q.all()):
                    break
            hit[q_orig[qs:qe]] = hit_q.cpu().numpy()
    if use_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return hit


def load_or_build_np_prior_tan_mask(
    cand_fp: np.ndarray,
    blocked_fp: np.ndarray,
    *,
    held: tuple[int, ...],
    np_cache_name: str,
    active_mask: np.ndarray | None = None,
    max_tan: float = NP_PRIOR_MAX_HELD_TAN,
    cache_dir: Path = DEFAULT_WRITER_CACHE,
    device: str | torch.device | None = None,
    schema: str = WRITER_NP_TAN_GUARD_SCHEMA,
) -> np.ndarray:
    n_cand = len(cand_fp)
    if n_cand == 0 or len(blocked_fp) == 0 or max_tan <= 0.0 or max_tan >= 1.0:
        return np.zeros(n_cand, dtype=bool)
    b_m2 = np.ascontiguousarray(blocked_fp[:, :256], dtype=np.uint8)
    b_digest = hashlib.blake2b(b_m2.tobytes(), digest_size=16).hexdigest()
    if active_mask is not None:
        act_b = np.ascontiguousarray(np.asarray(active_mask, dtype=bool).reshape(-1))
        n_act = int(act_b.sum())
        act_digest = hashlib.blake2b(np.packbits(act_b).tobytes(), digest_size=16).hexdigest()
    else:
        n_act = n_cand
        act_digest = "all"
    key_obj = {
        "schema": schema,
        "held": list(held),
        "max_tan_bp": int(round(float(max_tan) * 10_000)),
        "np_dir": str(np_cache_name),
        "n_cand": int(n_cand),
        "n_active": int(n_act),
        "active_digest": act_digest,
        "n_blocked": int(len(b_m2)),
        "blocked_digest": b_digest,
    }
    digest = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    tag = f"{schema}.{digest}"
    mask_p = Path(cache_dir) / f"{tag}.npy"
    meta_p = Path(cache_dir) / f"{tag}.meta.json"

    def _is_valid() -> bool:
        if not (mask_p.is_file() and meta_p.is_file()):
            return False
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (
            meta.get("schema") == schema
            and int(meta.get("n_cand", -1)) == n_cand
            and int(meta.get("n_active", -1)) == n_act
            and meta.get("active_digest") == act_digest
            and int(meta.get("n_blocked", -1)) == int(len(b_m2))
            and meta.get("blocked_digest") == b_digest
            and int(meta.get("max_tan_bp", -1)) == int(round(float(max_tan) * 10_000))
        )

    if not _is_valid():
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        with locked(Path(cache_dir) / f".{tag}.lock"):
            if not _is_valid():
                t0 = time.monotonic()
                hit = compute_m2_tan_blocked_mask(
                    cand_fp,
                    b_m2,
                    max_tan=max_tan,
                    active_mask=active_mask,
                    device=device,
                )
                _atomic_save_npy(mask_p, hit)
                _atomic_write_json(
                    meta_p,
                    {
                        **key_obj,
                        "n_hit": int(hit.sum()),
                        "build_s": round(time.monotonic() - t0, 3),
                    },
                )
    return np.asarray(np.load(mask_p), dtype=bool)


def assert_np_prior_tan_disjoint(
    cand_fp: np.ndarray,
    keep_mask: np.ndarray,
    blocked_fp: np.ndarray,
    *,
    max_tan: float = NP_PRIOR_MAX_HELD_TAN,
    device: str | torch.device | None = None,
) -> None:
    hit = compute_m2_tan_blocked_mask(
        cand_fp,
        blocked_fp,
        max_tan=max_tan,
        active_mask=keep_mask,
        device=device,
    )
    n_hit = int(hit.sum())
    if n_hit != 0:
        raise AssertionError(f"np_prior tan leakage: {n_hit} kept molecules have Morgan2 tan >= {max_tan}")


class NpPriorStore:
    def __init__(
        self,
        *,
        blocked_keys: set[str] | frozenset[str],
        blocked_skels: set[int] | frozenset[int] | np.ndarray,
        blocked_scafs: set[int] | frozenset[int] | np.ndarray = frozenset(),
        blocked_fp: np.ndarray | None = None,
        max_held_tan: float = NP_PRIOR_MAX_HELD_TAN,
        tan_guard_device: str | torch.device | None = None,
        vocab: Vocab,
        held: tuple[int, ...] | int = (),
        max_len: int = 162,
        max_mono: float = 1500.0,
        structures_db_path: Path = DEFAULT_DB_STRUCTURES,
        ext_path: Path | None | object = _UNSET,
        isomers_dir: Path | None | object = _UNSET,
        cache_dir: Path = DEFAULT_WRITER_CACHE,
        workers: int = 8,
        use_global_metric_keys: bool | None = None,
        use_fp: bool = False,
    ):
        built = load_or_build_np_prior_cache(
            structures_db_path=structures_db_path,
            ext_path=ext_path,
            isomers_dir=isomers_dir,
            vocab=vocab,
            max_len=max_len,
            max_mono=max_mono,
            cache_dir=cache_dir,
            workers=workers,
            use_global_metric_keys=use_global_metric_keys,
        )
        self.tok: np.ndarray = built["tok"]
        self.tok_off: np.ndarray = built["off"]
        self.formulas: np.ndarray = built["formula"]
        self.ik14: np.ndarray = built["ik14"]
        self.metric_key: np.ndarray = built["metric_key"]
        self.skel: np.ndarray = built["skel"]
        self.scaf: np.ndarray = built["scaf"]
        self.meta: dict = built["meta"]
        self.cache_dir: Path = built["cache_dir"]
        held_t = (int(held),) if isinstance(held, (int, np.integer)) else tuple(int(x) for x in held)
        active_held = tuple(h for h in held_t if h >= 0)
        want_tan_guard = bool(
            active_held
            and blocked_fp is not None
            and len(blocked_fp) > 0
            and 0.0 < float(max_held_tan) < 1.0
        )
        self.fp: np.ndarray | None = (
            load_or_build_tok_fp16k_cache(
                self.tok,
                self.tok_off,
                vocab,
                source_dir=self.cache_dir,
                schema=WRITER_NP_PRIOR_FP_SCHEMA,
                cache_dir=cache_dir,
                workers=workers,
            )
            if (use_fp or want_tan_guard)
            else None
        )
        mmaps: list[np.ndarray] = [
            self.tok,
            self.tok_off,
            self.formulas,
            self.ik14,
            self.metric_key,
            self.skel,
            self.scaf,
        ]
        if self.fp is not None:
            mmaps.append(self.fp)
        self._mmaps = tuple(mmaps)
        self.tok_len = np.diff(np.asarray(self.tok_off))
        if active_held:
            clean, stats = filter_np_prior_mask(
                self.ik14,
                self.metric_key,
                self.skel,
                self.scaf,
                blocked_keys,
                blocked_skels,
                blocked_scafs,
            )
            clean &= self.tok_len > 0
            n_excl_tan = 0
            if want_tan_guard and self.fp is not None and blocked_fp is not None:
                tan_hit = load_or_build_np_prior_tan_mask(
                    self.fp,
                    blocked_fp,
                    held=active_held,
                    np_cache_name=self.cache_dir.name,
                    active_mask=clean,
                    max_tan=float(max_held_tan),
                    cache_dir=cache_dir,
                    device=tan_guard_device,
                )
                n_excl_tan = int((clean & tan_hit).sum())
                clean &= ~tan_hit
            assert_np_prior_fold_disjoint(
                self.ik14,
                self.metric_key,
                self.skel,
                self.scaf,
                clean,
                blocked_keys,
                blocked_skels,
                blocked_scafs,
            )
            stats["excl_tan"] = n_excl_tan
            stats["max_held_tan"] = float(max_held_tan) if want_tan_guard else 1.0
            stats["excl_total"] = int(stats["excl_total"]) + n_excl_tan
            stats["kept"] = int(clean.sum())
            self.clean_mask = clean
            self.stats = stats
        else:
            self.clean_mask = self.tok_len > 0
            self.stats = {
                "total": int(len(self.tok_len)),
                "kept": int(self.clean_mask.sum()),
                "excl_ik14": 0,
                "excl_metric_key": 0,
                "excl_skel": 0,
                "excl_scaf": 0,
                "excl_tan": 0,
                "max_held_tan": 1.0,
                "excl_total": 0,
            }

    def release_cache(self) -> None:
        for arr in self._mmaps:
            _fadvise_dontneed(arr)


def _s14_to_i64_hash(arr: np.ndarray) -> np.ndarray:
    u = _as_upper_s14(arr)
    if len(u) == 0:
        return np.zeros(0, dtype=np.int64)
    raw = np.ascontiguousarray(u).view(np.uint8).reshape(len(u), 14)
    pad = np.zeros((len(u), 16), dtype=np.uint8)
    pad[:, :14] = raw
    words = pad.view(np.uint64).reshape(len(u), 2)
    h = words[:, 0] ^ (words[:, 1] * np.uint64(0x9E3779B97F4A7C15))
    h ^= h >> np.uint64(30)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(27)
    empty = raw[:, 0] == 0
    out = h.view(np.int64)
    out[empty] = 0
    return out


def _pick_diverse_nbrs(
    scores: np.ndarray,
    pos: np.ndarray,
    bank_ref: np.ndarray,
    bank_scaf: np.ndarray,
    n_slots: int,
    *,
    max_per_scaf: int,
    used_refs: set[int],
) -> tuple[list[int], list[float]]:
    out_ref: list[int] = []
    out_tan: list[float] = []
    scaf_counts: dict[int, int] = {}
    for sc_v, p_v in zip(scores.tolist(), pos.tolist(), strict=True):
        if sc_v <= 0.0 or p_v < 0:
            continue
        ref = int(bank_ref[p_v])
        if ref in used_refs:
            continue
        sf = int(bank_scaf[p_v])
        if sf != 0 and scaf_counts.get(sf, 0) >= max_per_scaf:
            continue
        used_refs.add(ref)
        if sf != 0:
            scaf_counts[sf] = scaf_counts.get(sf, 0) + 1
        out_ref.append(ref)
        out_tan.append(float(sc_v))
        if len(out_ref) >= n_slots:
            break
    return out_ref, out_tan


def assert_struct_nbrs_fold_disjoint(
    corpus_nbr_ref: np.ndarray,
    np_nbr_ref: np.ndarray,
    guard: FoldGuard,
    np_clean_mask: np.ndarray | None = None,
) -> None:
    for arr_name, arr in (("corpus", corpus_nbr_ref), ("np_prior", np_nbr_ref)):
        if arr.size == 0:
            continue
        flat = np.asarray(arr, dtype=np.int32).reshape(-1)
        valid = flat[flat != EMPTY_STRUCT_NBR]
        if valid.size == 0:
            continue
        corp_refs = valid[valid >= 0]
        if corp_refs.size > 0:
            if not bool(guard.fit_mask[corp_refs].all()):
                bad = int((~guard.fit_mask[corp_refs]).sum())
                raise AssertionError(f"struct_nbrs fold leakage ({arr_name}): {bad} corpus refs outside fit_mask")
        np_refs = valid[valid < 0]
        if np_refs.size > 0:
            if np_clean_mask is None:
                raise AssertionError(f"struct_nbrs leakage ({arr_name}): np refs present without np_clean_mask")
            rids = (-np_refs) - 1
            if not bool(np_clean_mask[rids].all()):
                bad = int((~np_clean_mask[rids]).sum())
                raise AssertionError(f"struct_nbrs fold leakage ({arr_name}): {bad} np refs outside clean_mask")
    if corpus_nbr_ref.size > 0:
        ids = np.arange(len(corpus_nbr_ref), dtype=np.int32)[:, None]
        if bool((corpus_nbr_ref == ids).any()):
            raise AssertionError("struct_nbrs self leakage in corpus_nbr_ref")
    if np_nbr_ref.size > 0:
        nids = -(np.arange(len(np_nbr_ref), dtype=np.int32)[:, None] + 1)
        if bool((np_nbr_ref == nids).any()):
            raise AssertionError("struct_nbrs self leakage in np_nbr_ref")


def _compute_struct_nbrs_blocked(
    q_m2: np.ndarray,
    q_mass: np.ndarray,
    q_ref: np.ndarray,
    q_k64: np.ndarray,
    q_scaf: np.ndarray,
    b_m2: np.ndarray,
    b_mass: np.ndarray,
    b_ref: np.ndarray,
    b_k64: np.ndarray,
    b_scaf: np.ndarray,
    *,
    mass_window: float = 160.0,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n_q = len(q_ref)
    n_b = len(b_ref)
    out_ref = np.full((n_q, STRUCT_NBR_SLOTS), EMPTY_STRUCT_NBR, dtype=np.int32)
    out_tan = np.zeros((n_q, STRUCT_NBR_SLOTS), dtype=np.float16)
    if n_q == 0 or n_b == 0:
        return out_ref, out_tan

    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    use_cuda = dev.type == "cuda"
    mm_dtype = torch.float16 if use_cuda else torch.float32
    q_block = 1024 if use_cuda else 256
    b_chunk = 32768 if use_cuda else 8192
    k_buf = min(16, n_b)
    half_slots = STRUCT_NBR_SLOTS // 2

    b_ord = np.argsort(b_mass, kind="mergesort")
    bm_s = np.ascontiguousarray(b_mass[b_ord], dtype=np.float64)
    bref_s = np.ascontiguousarray(b_ref[b_ord], dtype=np.int32)
    bk64_s = np.ascontiguousarray(b_k64[b_ord], dtype=np.int64)
    bscaf_s = np.ascontiguousarray(b_scaf[b_ord], dtype=np.int64)

    q_ord = np.argsort(q_mass, kind="mergesort")
    qm_s = np.ascontiguousarray(q_mass[q_ord], dtype=np.float64)
    qref_s = np.ascontiguousarray(q_ref[q_ord], dtype=np.int32)
    qk64_s = np.ascontiguousarray(q_k64[q_ord], dtype=np.int64)
    qscaf_s = np.ascontiguousarray(q_scaf[q_ord], dtype=np.int64)

    shifts = torch.arange(8, device=dev, dtype=torch.uint8)

    def _unpack_m2(u8_arr: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.from_numpy(np.ascontiguousarray(u8_arr)).to(dev)
        bits = ((t[..., None] >> shifts) & 1).flatten(-2).to(mm_dtype)
        pop = bits.float().sum(dim=-1)
        return bits, pop

    with torch.inference_mode():
        for qs in range(0, n_q, q_block):
            qe = min(qs + q_block, n_q)
            q_len = qe - qs
            m_lo = float(qm_s[qs]) - mass_window
            m_hi = float(qm_s[qe - 1]) + mass_window
            b_lo = int(np.searchsorted(bm_s, m_lo, side="left"))
            b_hi = int(np.searchsorted(bm_s, m_hi, side="right"))
            if b_hi <= b_lo:
                continue

            q_bits, q_pop = _unpack_m2(q_m2[q_ord[qs:qe]])
            q_ref_t = torch.from_numpy(qref_s[qs:qe]).to(dev)
            q_k64_t = torch.from_numpy(qk64_s[qs:qe]).to(dev)
            q_scaf_t = torch.from_numpy(qscaf_s[qs:qe]).to(dev)

            c_scores = torch.full((q_len, k_buf), -1.0, device=dev, dtype=torch.float32)
            c_pos = torch.full((q_len, k_buf), -1, device=dev, dtype=torch.int64)
            h_scores = torch.full((q_len, k_buf), -1.0, device=dev, dtype=torch.float32)
            h_pos = torch.full((q_len, k_buf), -1, device=dev, dtype=torch.int64)

            for bs in range(b_lo, b_hi, b_chunk):
                be = min(bs + b_chunk, b_hi)
                b_bits, b_pop = _unpack_m2(b_m2[b_ord[bs:be]])
                b_ref_t = torch.from_numpy(bref_s[bs:be]).to(dev)
                b_k64_t = torch.from_numpy(bk64_s[bs:be]).to(dev)
                b_scaf_t = torch.from_numpy(bscaf_s[bs:be]).to(dev)

                inter = torch.matmul(q_bits, b_bits.T).float()
                denom = (q_pop[:, None] + b_pop[None, :] - inter).clamp(min=1.0)
                tan = inter / denom

                same_ref = b_ref_t[None, :] == q_ref_t[:, None]
                same_k = (q_k64_t[:, None] != 0) & (b_k64_t[None, :] == q_k64_t[:, None])
                invalid = same_ref | same_k | (tan >= 0.995)

                k_cur = min(k_buf, be - bs)
                t_close = tan.masked_fill(invalid | (tan < 0.40), -1.0)
                cv, ci = torch.topk(t_close, k=k_cur, dim=1)
                ci = ci + bs
                m_cv = torch.cat([c_scores, cv], dim=1)
                m_ci = torch.cat([c_pos, ci], dim=1)
                c_scores, top_c = torch.topk(m_cv, k=k_buf, dim=1)
                c_pos = torch.gather(m_ci, 1, top_c)

                diff_scaf = (q_scaf_t[:, None] == 0) | (b_scaf_t[None, :] == 0) | (b_scaf_t[None, :] != q_scaf_t[:, None])
                t_hard = tan.masked_fill(invalid | (~diff_scaf) | (tan >= 0.62) | (tan < 0.22), -1.0)
                hv, hi = torch.topk(t_hard, k=k_cur, dim=1)
                hi = hi + bs
                m_hv = torch.cat([h_scores, hv], dim=1)
                m_hi = torch.cat([h_pos, hi], dim=1)
                h_scores, top_h = torch.topk(m_hv, k=k_buf, dim=1)
                h_pos = torch.gather(m_hi, 1, top_h)

            cs_np = c_scores.cpu().numpy()
            cp_np = c_pos.cpu().numpy()
            hs_np = h_scores.cpu().numpy()
            hp_np = h_pos.cpu().numpy()
            for loc_i in range(q_len):
                orig_qi = int(q_ord[qs + loc_i])
                used: set[int] = set()
                cr, ct = _pick_diverse_nbrs(
                    cs_np[loc_i], cp_np[loc_i], bref_s, bscaf_s, half_slots, max_per_scaf=2, used_refs=used
                )
                for k, (rv, tv) in enumerate(zip(cr, ct, strict=True)):
                    out_ref[orig_qi, k] = rv
                    out_tan[orig_qi, k] = np.float16(tv)
                hr, ht = _pick_diverse_nbrs(
                    hs_np[loc_i], hp_np[loc_i], bref_s, bscaf_s, half_slots, max_per_scaf=1, used_refs=used
                )
                for k, (rv, tv) in enumerate(zip(hr, ht, strict=True)):
                    out_ref[orig_qi, half_slots + k] = rv
                    out_tan[orig_qi, half_slots + k] = np.float16(tv)
    if use_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_ref, out_tan


class StructNbrStore:
    def __init__(
        self,
        *,
        corpus_fp: np.ndarray,
        corpus_mass: np.ndarray,
        corpus_keys: list[str],
        corpus_scaf: np.ndarray,
        corpus_tok_len: np.ndarray,
        guard: FoldGuard,
        structures_path: Path,
        np_prior: NpPriorStore | None = None,
        cache_dir: Path = DEFAULT_WRITER_CACHE,
        device: str | torch.device | None = None,
        schema: str = WRITER_STRUCT_NBRS_SCHEMA,
    ):
        n_corp = len(corpus_keys)
        n_np = int(len(np_prior.tok_len)) if (np_prior is not None and np_prior.fp is not None) else 0
        st = structures_path.stat()
        key_obj: dict[str, object] = {
            "schema": schema,
            "held": list(guard.held),
            "n_corp": n_corp,
            "n_fit": int(guard.fit_mask.sum()),
            "n_np": n_np,
            "n_np_clean": int(np_prior.clean_mask.sum()) if n_np > 0 and np_prior is not None else 0,
            "st_size": st.st_size,
            "st_mtime": st.st_mtime_ns,
            "np_dir": np_prior.cache_dir.name if n_np > 0 and np_prior is not None else "",
        }
        digest = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        out_dir = Path(cache_dir) / f"{schema}.{digest}"
        req = ("corpus_nbr_ref.npy", "corpus_nbr_tan.npy", "np_nbr_ref.npy", "np_nbr_tan.npy")
        meta_p = out_dir / "meta.json"

        def _is_valid() -> bool:
            if not meta_p.is_file() or not all((out_dir / fn).is_file() for fn in req):
                return False
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            return (
                m.get("schema") == schema
                and int(m.get("n_corp", -1)) == n_corp
                and int(m.get("n_np", -1)) == n_np
                and list(m.get("held", ())) == list(guard.held)
            )

        if not _is_valid():
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            with locked(Path(cache_dir) / f".{schema}.{digest}.lock"):
                if not _is_valid():
                    t0 = time.monotonic()
                    out_dir.mkdir(parents=True, exist_ok=True)
                    fit_ids = np.flatnonzero(guard.fit_mask & (corpus_tok_len > 0))
                    q_corp_ids = np.flatnonzero((guard.fit_mask | guard.held_mask) & (corpus_tok_len > 0))
                    corp_k_s14 = _as_upper_s14(np.asarray(corpus_keys, dtype=object))
                    corp_k64 = _s14_to_i64_hash(corp_k_s14)
                    corp_sc_i64 = np.asarray(corpus_scaf, dtype=np.uint64).view(np.int64)

                    b_m2_parts = [np.asarray(corpus_fp[fit_ids, :256], dtype=np.uint8)]
                    b_mass_parts = [np.asarray(corpus_mass[fit_ids], dtype=np.float64)]
                    b_ref_parts = [fit_ids.astype(np.int32)]
                    b_k64_parts = [corp_k64[fit_ids]]
                    b_scaf_parts = [corp_sc_i64[fit_ids]]

                    np_clean_ids = np.zeros(0, dtype=np.int64)
                    np_mass_clean = np.zeros(0, dtype=np.float64)
                    np_k64_clean = np.zeros(0, dtype=np.int64)
                    np_scaf_clean = np.zeros(0, dtype=np.int64)
                    np_m2_clean = np.zeros((0, 256), dtype=np.uint8)
                    if n_np > 0 and np_prior is not None and np_prior.fp is not None:
                        np_clean_ids = np.flatnonzero(np_prior.clean_mask & (np_prior.tok_len > 0))
                        if len(np_clean_ids) > 0:
                            np_m2_clean = np.asarray(np_prior.fp[np_clean_ids, :256], dtype=np.uint8)
                            np_mass_clean = (
                                np.asarray(np_prior.formulas[np_clean_ids], dtype=np.float64) @ ELEMENT_MASSES
                            )
                            np_mk = _as_upper_s14(np.asarray(np_prior.metric_key[np_clean_ids]))
                            np_ik = _as_upper_s14(np.asarray(np_prior.ik14[np_clean_ids]))
                            np_key_use = np.where(np_mk != b"", np_mk, np_ik)
                            np_k64_clean = _s14_to_i64_hash(np_key_use)
                            np_scaf_clean = np.asarray(np_prior.scaf[np_clean_ids], dtype=np.uint64).view(np.int64)
                            b_m2_parts.append(np_m2_clean)
                            b_mass_parts.append(np_mass_clean)
                            b_ref_parts.append(-(np_clean_ids.astype(np.int32) + 1))
                            b_k64_parts.append(np_k64_clean)
                            b_scaf_parts.append(np_scaf_clean)

                    b_m2 = np.concatenate(b_m2_parts, axis=0)
                    b_mass = np.concatenate(b_mass_parts, axis=0)
                    b_ref = np.concatenate(b_ref_parts, axis=0)
                    b_k64 = np.concatenate(b_k64_parts, axis=0)
                    b_scaf = np.concatenate(b_scaf_parts, axis=0)

                    q_m2 = np.concatenate(
                        [np.asarray(corpus_fp[q_corp_ids, :256], dtype=np.uint8), np_m2_clean], axis=0
                    )
                    q_mass = np.concatenate([np.asarray(corpus_mass[q_corp_ids], dtype=np.float64), np_mass_clean])
                    q_ref = np.concatenate([q_corp_ids.astype(np.int32), -(np_clean_ids.astype(np.int32) + 1)])
                    q_k64 = np.concatenate([corp_k64[q_corp_ids], np_k64_clean])
                    q_scaf = np.concatenate([corp_sc_i64[q_corp_ids], np_scaf_clean])

                    all_ref, all_tan = _compute_struct_nbrs_blocked(
                        q_m2,
                        q_mass,
                        q_ref,
                        q_k64,
                        q_scaf,
                        b_m2,
                        b_mass,
                        b_ref,
                        b_k64,
                        b_scaf,
                        device=device,
                    )

                    corp_ref = np.full((n_corp, STRUCT_NBR_SLOTS), EMPTY_STRUCT_NBR, dtype=np.int32)
                    corp_tan = np.zeros((n_corp, STRUCT_NBR_SLOTS), dtype=np.float16)
                    n_qc = len(q_corp_ids)
                    if n_qc > 0:
                        corp_ref[q_corp_ids] = all_ref[:n_qc]
                        corp_tan[q_corp_ids] = all_tan[:n_qc]

                    np_ref = np.full((n_np, STRUCT_NBR_SLOTS), EMPTY_STRUCT_NBR, dtype=np.int32)
                    np_tan = np.zeros((n_np, STRUCT_NBR_SLOTS), dtype=np.float16)
                    if len(np_clean_ids) > 0:
                        np_ref[np_clean_ids] = all_ref[n_qc:]
                        np_tan[np_clean_ids] = all_tan[n_qc:]

                    assert_struct_nbrs_fold_disjoint(
                        corp_ref,
                        np_ref,
                        guard,
                        np_prior.clean_mask if n_np > 0 and np_prior is not None else None,
                    )
                    _atomic_save_npy(out_dir / "corpus_nbr_ref.npy", corp_ref)
                    _atomic_save_npy(out_dir / "corpus_nbr_tan.npy", corp_tan)
                    _atomic_save_npy(out_dir / "np_nbr_ref.npy", np_ref)
                    _atomic_save_npy(out_dir / "np_nbr_tan.npy", np_tan)
                    _atomic_write_json(
                        meta_p,
                        {
                            "schema": schema,
                            "held": list(guard.held),
                            "n_corp": n_corp,
                            "n_np": n_np,
                            "n_bank": int(len(b_ref)),
                            "build_s": round(time.monotonic() - t0, 3),
                        },
                    )

        self.cache_dir = out_dir
        self.corpus_nbr_ref = np.load(out_dir / "corpus_nbr_ref.npy", mmap_mode="r")
        self.corpus_nbr_tan = np.load(out_dir / "corpus_nbr_tan.npy", mmap_mode="r")
        self.np_nbr_ref = np.load(out_dir / "np_nbr_ref.npy", mmap_mode="r")
        self.np_nbr_tan = np.load(out_dir / "np_nbr_tan.npy", mmap_mode="r")
        self._mmaps = (self.corpus_nbr_ref, self.corpus_nbr_tan, self.np_nbr_ref, self.np_nbr_tan)
        for arr in self._mmaps:
            random_access(arr)
        assert_struct_nbrs_fold_disjoint(
            self.corpus_nbr_ref,
            self.np_nbr_ref,
            guard,
            np_prior.clean_mask if n_np > 0 and np_prior is not None else None,
        )

    def release_cache(self) -> None:
        for arr in self._mmaps:
            _fadvise_dontneed(arr)


def bucket_of(lengths: np.ndarray, buckets: tuple[Bucket, ...]) -> np.ndarray:
    return np.searchsorted(np.array([b.length for b in buckets]), lengths, side="left")


def _draw_aug(rng: np.random.Generator, k: int, cap: int = 96, aug_rate: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() < aug_rate:
        caps = np.rint(np.exp(rng.uniform(np.log(12.0), np.log(float(cap)), size=k))).astype(np.int64)
        floors = np.sqrt(np.exp(rng.uniform(np.log(1e-4), np.log(2e-2), size=k))).astype(np.float32)
        return caps, floors
    return np.full(k, cap, np.int64), np.zeros(k, np.float32)


def _fill_measured_row(
    v: dict[str, np.ndarray],
    i: int,
    scan_rows: np.ndarray,
    formula: np.ndarray,
    pk: dict[str, np.ndarray],
    deltas: np.ndarray,
    config: WriterConfig,
    rng: np.random.Generator | None,
    *,
    aug_rate: float = 0.5,
    ce_drop_p: float = 0.15,
) -> None:
    k = min(len(scan_rows), config.spectra)
    if k <= 0:
        return
    use = scan_rows[:k]
    if rng is not None:
        caps, floors = _draw_aug(rng, k, cap=int(pk["mz"].shape[1]), aug_rate=aug_rate)
    else:
        caps = np.full(k, int(pk["mz"].shape[1]), dtype=np.int64)
        floors = np.zeros(k, dtype=np.float32)
    cand_slot_parts: list[np.ndarray] = []
    cand_mz_parts: list[np.ndarray] = []
    cand_w_parts: list[np.ndarray] = []
    drop_ce = bool(rng is not None and rng.random() < ce_drop_p)
    for sl in range(k):
        r = int(use[sl])
        ad = int(pk["adduct"][r])
        v["s_adduct"][i, sl] = ad
        v["s_pmz"][i, sl] = float(pk["precursor"][r])
        if not drop_ce and bool(pk["has_ce"][r]):
            ce_v = np.asarray(pk["ce"][r], dtype=np.float32)[: config.energies]
            v["s_ce"][i, sl, : len(ce_v)] = np.where(ce_v > 0.0, ce_v, np.nan)
        cnt = int(pk["count"][r])
        if cnt <= 0:
            continue
        mz = np.asarray(pk["mz"][r, :cnt], dtype=np.float64)
        inten = np.asarray(pk["inten"][r, :cnt], dtype=np.float32)
        w = np.sqrt(np.clip(inten, 0.0, 1.0)).astype(np.float32)
        lim = min(cnt, int(caps[sl]))
        if lim < cnt or floors[sl] > 0.0:
            ord_w = np.argsort(-w, kind="mergesort")[:lim]
            min_keep = min(len(ord_w), 6)
            keep_mask = (np.arange(len(ord_w)) < min_keep) | (w[ord_w] >= floors[sl])
            sel = ord_w[keep_mask]
            mz = mz[sel]
            w = w[sel]
        if len(mz) > 0:
            cand_slot_parts.append(np.full(len(mz), sl, dtype=np.int64))
            cand_mz_parts.append(mz)
            cand_w_parts.append(w)
    if cand_mz_parts:
        c_slot = np.concatenate(cand_slot_parts)
        c_mz = np.concatenate(cand_mz_parts)
        c_w = np.concatenate(cand_w_parts)
        p_sw = v["p_sw"] if "p_sw" in v else np.zeros((v["p_slot"].shape[0], config.peaks, config.spectra), dtype=np.float32)
        align_peaks_lossless(
            i,
            k,
            v["s_adduct"],
            c_slot,
            c_mz,
            c_w,
            len(c_mz),
            v["p_slot"],
            v["p_mz"],
            v["p_w"],
            p_sw,
        )
        if config.annotated:
            annotate_row_iso(
                i,
                np.asarray(formula, dtype=np.int64),
                deltas,
                v["s_adduct"],
                v["p_slot"],
                v["p_mz"],
                v["p_n"],
                v["p_alt"],
                v["p_err"],
                v["p_kind"],
            )


def _fill_synth_row(
    v: dict[str, np.ndarray],
    i: int,
    row_id: int,
    synth: DistillSynthStore,
    deltas: np.ndarray,
    config: WriterConfig,
    rng: np.random.Generator,
    *,
    ce_drop_p: float = 0.25,
) -> None:
    v["source"][i] = 1
    pol_mode = rng.random()
    if pol_mode < 0.55:
        avail = np.array([0, 1, 2], dtype=np.int64)
    elif pol_mode < 0.85:
        avail = np.array([3, 4, 5], dtype=np.int64)
    else:
        avail = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    n_ch = int(rng.integers(1, len(avail) + 1))
    chosen = np.sort(rng.choice(avail, size=n_ch, replace=False))
    drop_ce = bool(rng.random() < ce_drop_p)
    cand_slot_parts: list[np.ndarray] = []
    cand_mz_parts: list[np.ndarray] = []
    cand_w_parts: list[np.ndarray] = []
    mono = float(synth.mono[row_id])
    for sl, ch in enumerate(chosen.tolist()):
        ad = int(synth.ch_adduct[ch])
        v["s_adduct"][i, sl] = ad
        pmz = mono + 1.0072764667 if ch < 3 else mono - 1.0072764667
        pmz *= 1.0 + float(rng.normal(0.0, 2.5e-6))
        v["s_pmz"][i, sl] = float(pmz)
        if not drop_ce:
            v["s_ce"][i, sl, 0] = float(synth.ch_ce[ch])
        mz_r = np.asarray(synth.top_mz[row_id, ch], dtype=np.float64)
        pr_r = np.asarray(synth.top_prob[row_id, ch], dtype=np.float32)
        ok = (mz_r > 1.0) & (pr_r > 1e-4) & np.isfinite(mz_r) & np.isfinite(pr_r)
        if not ok.any():
            continue
        mz_k = mz_r[ok] * (1.0 + rng.normal(0.0, 2.0e-6, size=int(ok.sum())))
        pr_k = pr_r[ok]
        top = float(pr_k.max())
        w_k = np.sqrt(np.clip(pr_k / max(top, 1e-12), 0.0, 1.0)).astype(np.float32)
        cap = int(rng.integers(12, min(len(mz_k), 64) + 1)) if len(mz_k) > 12 else len(mz_k)
        if cap < len(mz_k):
            keep = np.argsort(-w_k, kind="mergesort")[:cap]
            mz_k, w_k = mz_k[keep], w_k[keep]
        cand_slot_parts.append(np.full(len(mz_k), sl, dtype=np.int64))
        cand_mz_parts.append(mz_k)
        cand_w_parts.append(w_k)
    if cand_mz_parts:
        c_slot = np.concatenate(cand_slot_parts)
        c_mz = np.concatenate(cand_mz_parts)
        c_w = np.concatenate(cand_w_parts)
        p_sw = v["p_sw"] if "p_sw" in v else np.zeros((v["p_slot"].shape[0], config.peaks, config.spectra), dtype=np.float32)
        align_peaks_lossless(
            i,
            len(chosen),
            v["s_adduct"],
            c_slot,
            c_mz,
            c_w,
            len(c_mz),
            v["p_slot"],
            v["p_mz"],
            v["p_w"],
            p_sw,
        )
        if config.annotated:
            annotate_row_iso(
                i,
                np.asarray(synth.formulas[row_id], dtype=np.int64),
                deltas,
                v["s_adduct"],
                v["p_slot"],
                v["p_mz"],
                v["p_n"],
                v["p_alt"],
                v["p_err"],
                v["p_kind"],
            )


class CrossfitWriterCorpus:
    def __init__(
        self,
        *,
        held: tuple[int, ...] | int = (0,),
        vocab: Vocab | None = None,
        max_len: int = 162,
        structures_path: Path = DEFAULT_STRUCTURES,
        adducts_path: Path = DEFAULT_ADDUCTS,
        analog_idx_dir: Path | None = None,
        analog_nbrs_dir: Path | None = None,
        distill_dir: Path | None = DEFAULT_DISTILL_DIR,
        use_synth: bool = False,
        use_np_prior: bool = False,
        np_prior_max_held_tan: float = NP_PRIOR_MAX_HELD_TAN,
        use_fp: bool = False,
        use_struct_nbrs: bool = False,
        struct_nbrs_device: str | None = None,
        oof_fp_path: Path | None = None,
        np_prior_db_path: Path = DEFAULT_DB_STRUCTURES,
        np_prior_ext_path: Path | None | object = _UNSET,
        np_prior_isomers_dir: Path | None | object = _UNSET,
        relations_path: Path | None | object = _UNSET,
        cache_dir: Path = DEFAULT_WRITER_CACHE,
        workers: int = 8,
    ):
        self.vocab = vocab or Vocab.default()
        self.adduct_vocab = AdductVocab(adducts_path.read_text(encoding="utf-8").splitlines())
        self.adduct_carrier = adduct_carrier_table(self.adduct_vocab.names)
        self.deltas = np.stack(
            [
                ion_deltas(int(self.adduct_vocab.charge[i]), float(self.adduct_vocab.carrier_mass[i]))
                for i in range(len(self.adduct_vocab))
            ],
            axis=0,
        )

        ft = (folds.load() if DATA_ROOT == ROOT else pl.read_parquet(DEFAULT_FOLDS)).sort("mol_id")
        self.fold_arr = ft["fold"].to_numpy().astype(np.int8)
        self.buf_arr = ft["buffer"].to_numpy().astype(np.uint8)
        self.cluster_arr = ft["cluster"].to_numpy().astype(np.int64)
        self.guard = compute_fold_guard(self.fold_arr, self.buf_arr, self.cluster_arr, held)

        st = pl.read_parquet(
            structures_path, columns=["mol_id", "key", "smiles", "formula", "mass", "train_ik14s"]
        ).sort("mol_id")
        self.mol_keys = st["key"].to_list()
        self.mol_smiles = st["smiles"].to_list()
        self.mol_mass = st["mass"].to_numpy().astype(np.float64)
        aliases = st["train_ik14s"].to_list()
        self.mol_all_keys: list[frozenset[str]] = []
        for k, al in zip(self.mol_keys, aliases, strict=True):
            s = {str(k)}
            if al:
                s.update(str(x) for x in al)
            self.mol_all_keys.append(frozenset(s))

        self.blocked_keys: set[str] = set()
        for m in np.flatnonzero(~self.guard.fit_mask).tolist():
            self.blocked_keys.update(self.mol_all_keys[m])

        f_strs = st["formula"].to_list()
        uniq_f, inv_f = np.unique(np.asarray(f_strs, dtype=object).astype(str), return_inverse=True)
        uniq_vec = np.zeros((len(uniq_f), N_ELEMENTS), dtype=np.int16)
        uniq_ok = np.zeros(len(uniq_f), dtype=bool)
        for i, fs in enumerate(uniq_f.tolist()):
            with contextlib.suppress(KeyError, ValueError):
                uniq_vec[i] = formula_vector(parse_formula(fs))
                uniq_ok[i] = True
        self.mol_formula = uniq_vec[inv_f.ravel()]
        self.mol_formula_ok = uniq_ok[inv_f.ravel()]

        self.mol_tok, self.mol_tok_off = load_or_build_token_cache(
            self.mol_smiles,
            structures_path,
            self.vocab,
            max_len=max_len,
            cache_dir=cache_dir,
            workers=workers,
        )
        self.mol_tok_len = np.diff(np.asarray(self.mol_tok_off))
        active_held_fp = tuple(h for h in self.guard.held if h >= 0)
        want_np_tan = bool(use_np_prior and active_held_fp and 0.0 < float(np_prior_max_held_tan) < 1.0)
        need_fp = bool(use_fp or use_struct_nbrs or want_np_tan)
        self.mol_fp: np.ndarray | None = (
            load_or_build_smiles_fp16k_cache(
                self.mol_smiles,
                structures_path,
                schema=WRITER_CORPUS_FP_SCHEMA,
                cache_dir=cache_dir,
                workers=workers,
            )
            if need_fp
            else None
        )

        if DATA_ROOT == ROOT:
            self.pk = pack.load(mmap=True)
        else:
            self.pk = {p.stem: np.load(p, mmap_mode="r") for p in sorted(DEFAULT_PACK_DIR.glob("*.npy"))}
            self.pk["manifest"] = json.loads((DEFAULT_PACK_DIR / "manifest.json").read_text(encoding="utf-8"))
        for arr in self.pk.values():
            if isinstance(arr, np.ndarray):
                random_access(arr)
        row_of = np.asarray(self.pk["row_of"])
        clean_scan = ~np.asarray(self.pk["shared"])

        rt = (roster.load() if DATA_ROOT == ROOT else pl.read_parquet(DEFAULT_ROSTER)).sort("bag")
        bag_mol = rt["mol_id"].to_numpy().astype(np.int64)
        bag_np = rt["np"].to_numpy().astype(bool)
        bag_synth = rt["synth"].to_numpy().astype(bool)
        bag_src = rt["source"].to_list()
        store_dropped = rt["store_dropped"].to_numpy().astype(bool)
        raw_scans = rt["all_scans"].to_list() if "all_scans" in rt.columns else rt["scans"].to_list()

        fit_rows_list: list[np.ndarray] = []
        fit_mols_list: list[int] = []
        fit_weights_list: list[float] = []
        held_rows_list: list[np.ndarray] = []
        held_mols_list: list[int] = []
        for bi, (m, s_list) in enumerate(zip(bag_mol.tolist(), raw_scans, strict=True)):
            if store_dropped[bi] or not s_list or self.mol_tok_len[m] <= 0 or not self.mol_formula_ok[m]:
                continue
            arr = np.asarray(s_list, dtype=np.int64)
            rows = row_of[arr]
            ok = (rows >= 0) & clean_scan[np.clip(rows, 0, len(clean_scan) - 1)]
            kept = rows[ok]
            if len(kept) == 0:
                continue
            if self.guard.fit_mask[m]:
                fit_rows_list.append(kept.astype(np.int32))
                fit_mols_list.append(m)
                is_np = bool(bag_np[bi]) and not bool(bag_synth[bi])
                w = 3.0 if is_np else (0.5 if bag_src[bi] == "enveda-180" else 1.0)
                fit_weights_list.append(w)
            elif self.guard.held_mask[m]:
                held_rows_list.append(kept.astype(np.int32))
                held_mols_list.append(m)

        self.fit_mols = np.asarray(fit_mols_list, dtype=np.int64)
        self.fit_scans = fit_rows_list
        self.fit_weights = np.asarray(fit_weights_list, dtype=np.float64)
        self.held_mols = np.asarray(held_mols_list, dtype=np.int64)
        self.held_scans = held_rows_list
        self.fit_oof_fp: np.ndarray | None = None
        if oof_fp_path is not None:
            oof_p = Path(oof_fp_path)
            if not oof_p.is_file():
                raise FileNotFoundError(f"oof_fp_path not found: {oof_p}")
            meta_oof_p = oof_p.with_suffix(".meta.json")
            if meta_oof_p.is_file():
                meta_oof = json.loads(meta_oof_p.read_text(encoding="utf-8"))
                if meta_oof.get("schema") != WRITER_REAL_OOF_FP_SCHEMA:
                    raise ValueError(f"unexpected oof_fp schema: {meta_oof.get('schema')!r}")
                if list(meta_oof.get("held", ())) != list(self.guard.held):
                    raise ValueError(
                        f"oof_fp held mismatch: file has {meta_oof.get('held')!r}, expected {list(self.guard.held)!r}"
                    )
            oof_arr = np.load(oof_p, mmap_mode="r")
            if oof_arr.ndim != 2 or oof_arr.shape != (len(self.fit_mols), FP_BITS) or oof_arr.dtype != np.uint8:
                raise ValueError(
                    f"oof_fp shape/dtype mismatch: got {oof_arr.shape}/{oof_arr.dtype}, expected {(len(self.fit_mols), FP_BITS)}/uint8"
                )
            random_access(oof_arr)
            self.fit_oof_fp = oof_arr

        if analog_idx_dir is None and analog_nbrs_dir is None and self.guard.held == (0,):
            analog_idx_dir = DEFAULT_ANALOG_IDX_F0
            analog_nbrs_dir = DEFAULT_ANALOG_NBRS_F0
        self.analog: CrossfitAnalogStore | None = None
        if (
            analog_idx_dir is not None
            and analog_nbrs_dir is not None
            and Path(analog_idx_dir).is_dir()
            and Path(analog_nbrs_dir).is_dir()
        ):
            self.analog = CrossfitAnalogStore(analog_idx_dir, analog_nbrs_dir, self.guard)

        self.distill: DistillSynthStore | None = None
        if use_synth:
            if distill_dir is None or not Path(distill_dir).is_dir():
                raise ValueError(f"use_synth=True requires an existing distill_dir, got {distill_dir!r}")
            self.distill = DistillSynthStore(
                distill_dir,
                self.blocked_keys,
                self.vocab,
                self.adduct_vocab,
                held=self.guard.held,
                max_len=max_len,
                cache_dir=cache_dir,
                workers=workers,
                use_fp=use_fp,
            )

        self._corpus_scaf: np.ndarray | None = None
        self.np_prior: NpPriorStore | None = None
        if use_np_prior:
            active_held = tuple(h for h in self.guard.held if h >= 0)
            blocked_skels: set[int] | np.ndarray = set()
            blocked_scafs: set[int] | np.ndarray = set()
            blocked_fp: np.ndarray | None = None
            if active_held:
                blocked_mols = np.flatnonzero(~self.guard.fit_mask)
                if self.mol_fp is not None and len(blocked_mols) > 0 and 0.0 < float(np_prior_max_held_tan) < 1.0:
                    blocked_fp = np.ascontiguousarray(self.mol_fp[blocked_mols, :256], dtype=np.uint8)
                is_default_struct = (
                    Path(structures_path).resolve() == DEFAULT_STRUCTURES.resolve()
                    if Path(structures_path).exists() and DEFAULT_STRUCTURES.exists()
                    else (Path(structures_path) == DEFAULT_STRUCTURES)
                )
                rel_p = (
                    (DEFAULT_RELATIONS if is_default_struct else None)
                    if relations_path == _UNSET
                    else (Path(relations_path) if relations_path is not None else None)
                )
                rel_skel: np.ndarray | None = None
                if rel_p is not None and rel_p.is_file():
                    with np.load(rel_p, allow_pickle=False) as rel_z:
                        if "skeleton" in rel_z.files and len(rel_z["skeleton"]) == len(self.mol_smiles):
                            rel_skel = np.asarray(rel_z["skeleton"][blocked_mols], dtype=np.uint64)
                if rel_skel is not None:
                    blocked_skels = rel_skel
                else:
                    blocked_skels = np.array(
                        [skeleton_digest(self.mol_smiles[m]) for m in blocked_mols.tolist()],
                        dtype=np.uint64,
                    )
                self._corpus_scaf = load_or_build_corpus_scaf_cache(
                    self.mol_smiles,
                    structures_path,
                    cache_dir=cache_dir,
                    workers=workers,
                )
                blocked_scafs = np.asarray(self._corpus_scaf[blocked_mols], dtype=np.uint64)
            self.np_prior = NpPriorStore(
                blocked_keys=self.blocked_keys,
                blocked_skels=blocked_skels,
                blocked_scafs=blocked_scafs,
                blocked_fp=blocked_fp,
                max_held_tan=float(np_prior_max_held_tan),
                tan_guard_device=struct_nbrs_device,
                vocab=self.vocab,
                held=self.guard.held,
                max_len=max_len,
                structures_db_path=np_prior_db_path,
                ext_path=np_prior_ext_path,
                isomers_dir=np_prior_isomers_dir,
                cache_dir=cache_dir,
                workers=workers,
                use_fp=bool(use_fp or use_struct_nbrs),
            )

        self.struct_nbrs: StructNbrStore | None = None
        if use_struct_nbrs:
            if self._corpus_scaf is None:
                self._corpus_scaf = load_or_build_corpus_scaf_cache(
                    self.mol_smiles,
                    structures_path,
                    cache_dir=cache_dir,
                    workers=workers,
                )
            assert self.mol_fp is not None
            self.struct_nbrs = StructNbrStore(
                corpus_fp=self.mol_fp,
                corpus_mass=self.mol_mass,
                corpus_keys=self.mol_keys,
                corpus_scaf=self._corpus_scaf,
                corpus_tok_len=self.mol_tok_len,
                guard=self.guard,
                structures_path=structures_path,
                np_prior=self.np_prior,
                cache_dir=cache_dir,
                device=struct_nbrs_device,
            )

        assert_no_fold_leakage(
            self.fit_mols,
            np.empty(0, dtype=np.int64),
            self.fold_arr,
            self.buf_arr,
            self.cluster_arr,
            self.guard.held,
        )

    def release_cache(self) -> None:
        release_random()
        for arr in self.pk.values():
            if isinstance(arr, np.ndarray):
                _fadvise_dontneed(arr)
        _fadvise_dontneed(self.mol_tok)
        if self.mol_fp is not None:
            _fadvise_dontneed(self.mol_fp)
        if self.fit_oof_fp is not None:
            _fadvise_dontneed(self.fit_oof_fp)
        if self._corpus_scaf is not None:
            _fadvise_dontneed(self._corpus_scaf)
        if self.analog is not None:
            self.analog.release_cache()
        if self.distill is not None:
            self.distill.release_cache()
        if self.np_prior is not None:
            self.np_prior.release_cache()
        if self.struct_nbrs is not None:
            self.struct_nbrs.release_cache()


def _fill_analog_context_row(
    v: dict[str, np.ndarray],
    ev_i: int,
    mol_id: int,
    corpus: CrossfitWriterCorpus,
    config: WriterConfig,
    rng: np.random.Generator | None,
    *,
    ctx_drop_p: float = 0.0,
    hard_analog_curriculum: bool = False,
    hard_max_tan: float = HARD_ANALOG_MAX_TAN,
    max_slots: int | None = None,
    slot_start: int = 0,
    skip_drop: bool = False,
) -> int:
    an = corpus.analog
    if an is None or config.context <= 0:
        return 0
    max_sim: float | None = None
    if rng is not None and not skip_drop:
        if hard_analog_curriculum:
            mode = rng.random()
            if mode < 0.30:
                return 0
            if mode < 0.75:
                max_sim = float(hard_max_tan)
        elif ctx_drop_p > 0.0 and rng.random() < ctx_drop_p:
            return 0
    elif rng is not None and hard_analog_curriculum and rng.random() < 0.65:
        max_sim = float(hard_max_tan)
    k_slots = min(config.context - slot_start, config.context if max_slots is None else int(max_slots))
    if k_slots <= 0:
        return 0
    la = v["c_tok"].shape[2]
    ad0 = int(v["s_adduct"][ev_i, 0])
    is_neg = ad0 >= 0 and corpus.adduct_carrier[ad0] == 3
    nb_idx_row = an.neg_idx[mol_id] if is_neg else an.pos_idx[mol_id]
    nb_sim_row = an.neg_sim[mol_id] if is_neg else an.pos_sim[mol_id]
    c_idxs, c_mols, _ = filter_analog_edges(
        mol_id,
        corpus.mol_all_keys[mol_id],
        np.asarray(nb_idx_row),
        np.asarray(nb_sim_row, dtype=np.float32),
        an.mol_id,
        an.cluster,
        corpus.guard,
        corpus.mol_all_keys,
        k_slots * 2,
        max_sim=max_sim,
    )
    if not c_idxs:
        return 0
    n_pick = min(len(c_idxs), k_slots)
    if rng is not None and len(c_idxs) > n_pick and rng.random() < 0.5:
        perm = rng.choice(len(c_idxs), size=n_pick, replace=False)
    else:
        perm = np.arange(n_pick)
    q_mass = float(corpus.mol_mass[mol_id])
    q_peaks = int((v["p_slot"][ev_i] != ABSENT).sum())
    is_v2 = config.context_v2
    written = 0
    for p_i in perm.tolist():
        slot_r = slot_start + written
        ci = c_idxs[p_i]
        nm = c_mols[p_i]
        a0, b0 = int(corpus.mol_tok_off[nm]), int(corpus.mol_tok_off[nm + 1])
        ln = b0 - a0
        if ln <= 0 or ln > la:
            continue
        v["c_tok"][ev_i, slot_r, :ln] = corpus.mol_tok[a0:b0]
        v["c_formula"][ev_i, slot_r] = corpus.mol_formula[nm]
        if q_peaks > 0:
            rmz = np.asarray(an.ref_mz[ci], dtype=np.float32)
            rw = np.asarray(an.ref_w[ci], dtype=np.float32)
            ok = (rmz > 0.0) & (rw > 0.0)
            rmz_k, rw_k = rmz[ok], rw[ok]
            if len(rw_k) > 0:
                rw_max = float(rw_k.max())
                if rw_max > 0.0:
                    rw_k = rw_k / rw_max
            if len(rmz_k) > 1 and (rmz_k[1:] < rmz_k[:-1]).any():
                ord_m = np.argsort(rmz_k, kind="mergesort")
                rmz_k, rw_k = rmz_k[ord_m], rw_k[ord_m]
            a_ad = int(an.adduct_id[ci])
            a_cc = int(corpus.adduct_carrier[a_ad]) if 0 <= a_ad < len(corpus.adduct_carrier) else -1
            cos_d, cos_m, fd, fs, fabs = fill_peak_analog_slot(
                ev_i,
                ev_i,
                slot_r,
                q_peaks,
                v["p_slot"],
                v["p_mz"],
                v["p_w"],
                v["s_adduct"],
                corpus.adduct_carrier,
                q_mass,
                float(an.mass[ci]),
                a_cc,
                rmz_k,
                rw_k,
                len(rmz_k),
                v["p_analog"],
            )
        else:
            cos_d, cos_m, fd, fs, fabs = 0.0, 0.0, 0.0, 0.0, 0.0
        v["c_feat"][ev_i, slot_r, 0] = cos_d
        v["c_feat"][ev_i, slot_r, 1] = cos_m
        v["c_feat"][ev_i, slot_r, 2] = fd
        v["c_feat"][ev_i, slot_r, 3] = fs
        if is_v2:
            v["c_feat"][ev_i, slot_r, 4] = fabs
            v["c_feat"][ev_i, slot_r, 5] = 0.0
        written += 1
    return written


def _pick_struct_nbr_refs(
    nbr_row: np.ndarray,
    k_want: int,
    rng: np.random.Generator | None,
    *,
    mode: str = "auto",
) -> list[int]:
    half = STRUCT_NBR_SLOTS // 2
    close_refs = [int(x) for x in nbr_row[:half].tolist() if int(x) != EMPTY_STRUCT_NBR]
    hard_refs = [int(x) for x in nbr_row[half:].tolist() if int(x) != EMPTY_STRUCT_NBR]
    if not close_refs and not hard_refs:
        return []
    if rng is None:
        if mode == "hard":
            pool = hard_refs + close_refs
        elif mode == "mix":
            n_h = min(len(hard_refs), k_want // 2)
            n_c = min(len(close_refs), k_want - n_h)
            pool = close_refs[:n_c] + hard_refs[:n_h]
            rem = [x for x in close_refs[n_c:] + hard_refs[n_h:] if x not in pool]
            pool = (pool + rem)[:k_want]
        else:
            pool = close_refs + hard_refs
        return pool[:k_want]
    if mode == "auto":
        r = rng.random()
        if r < 0.45:
            mode = "close"
        elif r < 0.80:
            mode = "hard"
        else:
            mode = "mix"
    if mode == "close":
        pool = list(close_refs) if close_refs else list(hard_refs)
    elif mode == "hard":
        pool = list(hard_refs) if hard_refs else list(close_refs)
    else:
        c_p = list(close_refs)
        h_p = list(hard_refs)
        if len(c_p) > 1:
            rng.shuffle(c_p)
        if len(h_p) > 1:
            rng.shuffle(h_p)
        n_c = min(len(c_p), max(1, k_want // 2))
        n_h = min(len(h_p), k_want - n_c)
        pool = c_p[:n_c] + h_p[:n_h]
        extra = [x for x in c_p[n_c:] + h_p[n_h:] if x not in pool]
        pool.extend(extra)
        return pool[:k_want]
    if len(pool) > 1 and rng.random() < 0.7:
        rng.shuffle(pool)
    if len(pool) > k_want:
        pool = pool[:k_want]
    elif len(pool) < k_want:
        other = hard_refs if mode == "close" else close_refs
        for x in other:
            if x not in pool:
                pool.append(x)
                if len(pool) >= k_want:
                    break
    return pool[:k_want]


def _fill_struct_nbr_slots(
    tok_arr: np.ndarray,
    form_arr: np.ndarray,
    feat_arr: np.ndarray,
    fp256_arr: np.ndarray | None,
    row_i: int,
    q_formula: np.ndarray,
    nbr_row: np.ndarray,
    corpus: CrossfitWriterCorpus,
    config: WriterConfig,
    rng: np.random.Generator | None,
    *,
    slot_start: int = 0,
    max_slots: int | None = None,
    mode: str = "auto",
) -> int:
    k_cap = min(config.context - slot_start, config.context if max_slots is None else int(max_slots))
    if k_cap <= 0:
        return 0
    if rng is not None and k_cap > 1 and rng.random() < 0.25:
        k_want = int(rng.integers(1, k_cap + 1))
    else:
        k_want = k_cap
    refs = _pick_struct_nbr_refs(nbr_row, k_want, rng, mode=mode)
    if not refs:
        return 0
    la = tok_arr.shape[2]
    is_v2 = config.context_v2
    q_heavy = float(max(int(q_formula[0]) + int(q_formula[2:].sum()), 1))
    written = 0
    for ref in refs:
        slot_r = slot_start + written
        if ref >= 0:
            a0, b0 = int(corpus.mol_tok_off[ref]), int(corpus.mol_tok_off[ref + 1])
            ln = b0 - a0
            if ln <= 0 or ln > la:
                continue
            tok_arr[row_i, slot_r, :ln] = corpus.mol_tok[a0:b0]
            nf = corpus.mol_formula[ref]
            form_arr[row_i, slot_r] = nf
            if fp256_arr is not None and corpus.mol_fp is not None:
                fp256_arr[row_i, slot_r] = corpus.mol_fp[ref, :256]
        else:
            np_s = corpus.np_prior
            if np_s is None:
                continue
            rid = -ref - 1
            a0, b0 = int(np_s.tok_off[rid]), int(np_s.tok_off[rid + 1])
            ln = b0 - a0
            if ln <= 0 or ln > la:
                continue
            tok_arr[row_i, slot_r, :ln] = np_s.tok[a0:b0]
            nf = np_s.formulas[rid]
            form_arr[row_i, slot_r] = nf
            if fp256_arr is not None and np_s.fp is not None:
                fp256_arr[row_i, slot_r] = np_s.fp[rid, :256]
        n_heavy = float(max(int(nf[0]) + int(nf[2:].sum()), 1))
        feat_arr[row_i, slot_r, 0] = 0.0
        feat_arr[row_i, slot_r, 1] = 0.0
        feat_arr[row_i, slot_r, 2] = 0.0
        feat_arr[row_i, slot_r, 3] = min(q_heavy, n_heavy) / max(q_heavy, n_heavy)
        if is_v2:
            feat_arr[row_i, slot_r, 4] = 0.0
            feat_arr[row_i, slot_r, 5] = 1.0
        written += 1
    return written


def _fill_synth_isomer_context_row(
    v: dict[str, np.ndarray],
    ev_i: int,
    row_id: int,
    corpus: CrossfitWriterCorpus,
    config: WriterConfig,
    rng: np.random.Generator,
    *,
    ctx_drop_p: float = 0.0,
) -> None:
    s = corpus.distill
    if s is None or config.context <= 0 or (ctx_drop_p > 0.0 and rng.random() < ctx_drop_p):
        return
    fg = int(s.fgroup[row_id])
    lo, hi = int(s.formula_off[fg]), int(s.formula_off[fg + 1])
    if hi - lo <= 1:
        return
    k_slots = config.context
    la = v["c_tok"].shape[2]
    q_mass = float(s.mono[row_id])
    q_peaks = int((v["p_slot"][ev_i] != ABSENT).sum())
    is_v2 = config.context_v2
    target_ik = s.ik14[row_id]
    span = hi - lo
    trials = min(span, k_slots * 4)
    picks = lo + rng.choice(span, size=trials, replace=False) if span > trials else np.arange(lo, hi)
    slot_r = 0
    ad0 = int(v["s_adduct"][ev_i, 0])
    ch = 4 if (ad0 >= 0 and corpus.adduct_carrier[ad0] == 3) else 1
    a_cc = 3 if ch >= 3 else 0
    for cand in picks.tolist():
        if slot_r >= k_slots:
            break
        if cand == row_id or not bool(s.clean_mask[cand]) or s.ik14[cand] == target_ik:
            continue
        a0, b0 = int(s.tok_off[cand]), int(s.tok_off[cand + 1])
        ln = b0 - a0
        if ln <= 0 or ln > la:
            continue
        v["c_tok"][ev_i, slot_r, :ln] = s.tok[a0:b0]
        v["c_formula"][ev_i, slot_r] = s.formulas[cand]
        if q_peaks > 0:
            mz_r = np.asarray(s.top_mz[cand, ch], dtype=np.float32)
            pr_r = np.asarray(s.top_prob[cand, ch], dtype=np.float32)
            ok = (mz_r > 1.0) & (pr_r > 1e-4)
            mz_k, pr_k = mz_r[ok], pr_r[ok]
            if len(mz_k) > 0:
                w_k = np.sqrt(np.clip(pr_k / max(float(pr_k.max()), 1e-12), 0.0, 1.0)).astype(np.float32)
                if len(mz_k) > 1 and (mz_k[1:] < mz_k[:-1]).any():
                    ord_m = np.argsort(mz_k, kind="mergesort")
                    mz_k, w_k = mz_k[ord_m], w_k[ord_m]
                cos_d, _, fd, _, fabs = fill_peak_analog_slot(
                    ev_i,
                    ev_i,
                    slot_r,
                    q_peaks,
                    v["p_slot"],
                    v["p_mz"],
                    v["p_w"],
                    v["s_adduct"],
                    corpus.adduct_carrier,
                    q_mass,
                    float(s.mono[cand]),
                    a_cc,
                    mz_k,
                    w_k,
                    len(mz_k),
                    v["p_analog"],
                )
            else:
                cos_d, fd, fabs = 0.0, 0.0, 0.0
        else:
            cos_d, fd, fabs = 0.0, 0.0, 0.0
        v["c_feat"][ev_i, slot_r, 0] = cos_d
        v["c_feat"][ev_i, slot_r, 1] = cos_d
        v["c_feat"][ev_i, slot_r, 2] = fd
        v["c_feat"][ev_i, slot_r, 3] = 0.0
        if is_v2:
            v["c_feat"][ev_i, slot_r, 4] = fabs
            v["c_feat"][ev_i, slot_r, 5] = 1.0
        slot_r += 1


class WriterBatchDataset(torch.utils.data.IterableDataset):
    def __init__(
        self,
        corpus: CrossfitWriterCorpus | None,
        config: WriterConfig,
        *,
        corpus_kwargs: dict | None = None,
        buckets: tuple[Bucket, ...] | None = None,
        seed: int = 0,
        aug_rate: float = 0.5,
        ce_drop_p: float = 0.15,
        ctx_drop_p: float = 0.20,
        random_smiles_p: float = 0.50,
        np_prior_alone_frac: float = 0.80,
        np_random_smiles_p: float = 0.0,
        hard_analog_curriculum: bool = False,
        use_struct_nbrs: bool = False,
        alone_ctx_p: float = 0.65,
    ):
        if corpus is None and corpus_kwargs is None:
            raise ValueError("either corpus or corpus_kwargs must be provided")
        self._corpus = corpus
        self.corpus_kwargs = dict(corpus_kwargs) if corpus_kwargs is not None else None
        self.config = config
        self._explicit_buckets = buckets
        self.seed = int(seed)
        self.aug_rate = float(aug_rate)
        self.ce_drop_p = float(ce_drop_p)
        self.ctx_drop_p = float(ctx_drop_p)
        self.random_smiles_p = float(random_smiles_p)
        self.np_prior_alone_frac = float(np_prior_alone_frac)
        self.np_random_smiles_p = float(np_random_smiles_p)
        self.hard_analog_curriculum = bool(hard_analog_curriculum)
        self.use_struct_nbrs = bool(use_struct_nbrs)
        self.alone_ctx_p = float(alone_ctx_p)
        self._ready = False
        if corpus is not None:
            self._prepare()

    def __getstate__(self) -> dict:
        if self.corpus_kwargs is None:
            return dict(self.__dict__)
        return {
            "_corpus": None,
            "corpus_kwargs": self.corpus_kwargs,
            "config": self.config,
            "_explicit_buckets": self._explicit_buckets,
            "seed": self.seed,
            "aug_rate": self.aug_rate,
            "ce_drop_p": self.ce_drop_p,
            "ctx_drop_p": self.ctx_drop_p,
            "random_smiles_p": self.random_smiles_p,
            "np_prior_alone_frac": self.np_prior_alone_frac,
            "np_random_smiles_p": self.np_random_smiles_p,
            "hard_analog_curriculum": self.hard_analog_curriculum,
            "use_struct_nbrs": self.use_struct_nbrs,
            "alone_ctx_p": self.alone_ctx_p,
            "_ready": False,
        }

    @property
    def corpus(self) -> CrossfitWriterCorpus:
        if not self._ready:
            self._prepare()
        assert self._corpus is not None
        return self._corpus

    def _prepare(self) -> None:
        if self._corpus is None:
            assert self.corpus_kwargs is not None
            self._corpus = CrossfitWriterCorpus(**self.corpus_kwargs)
        corpus = self._corpus
        self.buckets = self._explicit_buckets or (SYNTH_BUCKETS if corpus.distill is not None else MEASURED_BUCKETS)

        lens = corpus.mol_tok_len[corpus.fit_mols]
        b_idx = bucket_of(lens, self.buckets)
        self.fit_by_bucket: list[np.ndarray] = []
        self.fit_cdf_by_bucket: list[np.ndarray] = []
        for bi in range(len(self.buckets)):
            sel = np.flatnonzero(b_idx == bi)
            self.fit_by_bucket.append(sel)
            if len(sel) > 0:
                w = corpus.fit_weights[sel]
                cdf = np.cumsum(w / w.sum())
                cdf[-1] = 1.0
            else:
                cdf = np.zeros(0, dtype=np.float64)
            self.fit_cdf_by_bucket.append(cdf)

        self.synth_by_bucket: list[np.ndarray] = []
        if corpus.distill is not None:
            s_clean = np.flatnonzero(corpus.distill.clean_mask)
            sb = bucket_of(corpus.distill.tok_len[s_clean], self.buckets)
            for bi in range(len(self.buckets)):
                self.synth_by_bucket.append(s_clean[sb == bi])
        else:
            self.synth_by_bucket = [np.zeros(0, dtype=np.int64) for _ in self.buckets]

        self.np_prior_by_bucket: list[np.ndarray] = []
        if corpus.np_prior is not None:
            np_clean = np.flatnonzero(corpus.np_prior.clean_mask)
            nb = bucket_of(corpus.np_prior.tok_len[np_clean], self.buckets)
            for bi in range(len(self.buckets)):
                self.np_prior_by_bucket.append(np_clean[nb == bi])
        else:
            self.np_prior_by_bucket = [np.zeros(0, dtype=np.int64) for _ in self.buckets]

        shares = np.array(
            [len(self.fit_by_bucket[bi]) / max(b.queries, 1) for bi, b in enumerate(self.buckets)],
            dtype=np.float64,
        )
        if shares.sum() <= 0:
            raise RuntimeError("no usable training molecules in any bucket")
        self.bucket_p = shares / shares.sum()
        if len(self.bucket_p) >= 2 and len(self.fit_by_bucket[-1]) > 0 and self.bucket_p[-1] < 0.08:
            p_last = 0.08
            rem = self.bucket_p[:-1]
            if rem.sum() > 0:
                self.bucket_p = np.concatenate([rem / rem.sum() * (1.0 - p_last), [p_last]])
        self._ready = True

    def _encode_target_tokens(self, mol_id: int, max_len: int, rng: np.random.Generator) -> np.ndarray:
        c = self.corpus
        if self.random_smiles_p > 0.0 and rng.random() < self.random_smiles_p:
            mol = Chem.MolFromSmiles(c.mol_smiles[mol_id])
            if mol is not None:
                rs = random_smiles(mol, rng)
                ids = c.vocab.encode(rs)
                if ids is not None and len(ids) <= max_len:
                    return ids.astype(np.uint8)
        a, b = int(c.mol_tok_off[mol_id]), int(c.mol_tok_off[mol_id + 1])
        return np.asarray(c.mol_tok[a:b], dtype=np.uint8)

    def _encode_np_prior_tokens(self, row_id: int, max_len: int, rng: np.random.Generator) -> np.ndarray:
        c = self.corpus
        assert c.np_prior is not None
        a, b = int(c.np_prior.tok_off[row_id]), int(c.np_prior.tok_off[row_id + 1])
        canon_tok = np.asarray(c.np_prior.tok[a:b], dtype=np.uint8)
        if self.np_random_smiles_p > 0.0 and rng.random() < self.np_random_smiles_p:
            smi = c.vocab.decode(canon_tok)
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is not None:
                rs = random_smiles(mol, rng)
                ids = c.vocab.encode(rs)
                if ids is not None and len(ids) <= max_len:
                    return ids.astype(np.uint8)
        return canon_tok

    def build_batch(self, bucket_id: int, rng: np.random.Generator) -> tuple[int, torch.Tensor]:
        c = self.corpus
        b = self.buckets[bucket_id]
        sh = BatchShape(b, self.config)
        buf, v = sh.empty(c.vocab.pad)
        use_fp = bool(self.config.fp_cond and "fp_bits" in v)
        pool = self.fit_by_bucket[bucket_id]
        cdf = self.fit_cdf_by_bucket[bucket_id]
        picks = pool[np.searchsorted(cdf, rng.random(b.queries))]
        for i, bag_idx in enumerate(picks.tolist()):
            mol_id = int(c.fit_mols[bag_idx])
            tok = self._encode_target_tokens(mol_id, b.length, rng)
            v["tokens"][i, : len(tok)] = tok
            v["formula"][i] = c.mol_formula[mol_id]
            if use_fp and c.mol_fp is not None:
                v["fp_bits"][i] = c.mol_fp[mol_id]
            if "q_oof_fp" in v and c.fit_oof_fp is not None:
                v["q_oof_fp"][i] = c.fit_oof_fp[bag_idx]
            scans = c.fit_scans[bag_idx]
            if len(scans) > 1 and rng.random() < 0.25:
                k_take = int(rng.integers(1, min(len(scans), self.config.spectra) + 1))
                scans = scans[np.sort(rng.choice(len(scans), size=k_take, replace=False))]
            elif len(scans) > self.config.spectra:
                scans = scans[np.sort(rng.choice(len(scans), size=self.config.spectra, replace=False))]
            _fill_measured_row(
                v,
                i,
                scans,
                c.mol_formula[mol_id],
                c.pk,
                c.deltas,
                self.config,
                rng,
                aug_rate=self.aug_rate,
                ce_drop_p=self.ce_drop_p,
            )
            if self.use_struct_nbrs and c.struct_nbrs is not None and self.config.context > 0:
                cmode = rng.random()
                if cmode < 0.25:
                    pass
                elif cmode < 0.50:
                    _fill_analog_context_row(
                        v,
                        i,
                        mol_id,
                        c,
                        self.config,
                        rng,
                        ctx_drop_p=0.0,
                        hard_analog_curriculum=self.hard_analog_curriculum,
                        skip_drop=True,
                    )
                elif cmode < 0.75:
                    _fill_struct_nbr_slots(
                        v["c_tok"],
                        v["c_formula"],
                        v["c_feat"],
                        v.get("c_fp256"),
                        i,
                        c.mol_formula[mol_id],
                        c.struct_nbrs.corpus_nbr_ref[mol_id],
                        c,
                        self.config,
                        rng,
                    )
                else:
                    half_k = max(1, self.config.context // 2)
                    n_lib = _fill_analog_context_row(
                        v,
                        i,
                        mol_id,
                        c,
                        self.config,
                        rng,
                        ctx_drop_p=0.0,
                        hard_analog_curriculum=self.hard_analog_curriculum,
                        max_slots=half_k,
                        slot_start=0,
                        skip_drop=True,
                    )
                    _fill_struct_nbr_slots(
                        v["c_tok"],
                        v["c_formula"],
                        v["c_feat"],
                        v.get("c_fp256"),
                        i,
                        c.mol_formula[mol_id],
                        c.struct_nbrs.corpus_nbr_ref[mol_id],
                        c,
                        self.config,
                        rng,
                        slot_start=n_lib,
                        max_slots=self.config.context - n_lib,
                        mode="mix",
                    )
            else:
                _fill_analog_context_row(
                    v,
                    i,
                    mol_id,
                    c,
                    self.config,
                    rng,
                    ctx_drop_p=self.ctx_drop_p,
                    hard_analog_curriculum=self.hard_analog_curriculum,
                )

        if b.synth > 0 and c.distill is not None and len(self.synth_by_bucket[bucket_id]) > 0:
            spool = self.synth_by_bucket[bucket_id]
            spicks = spool[rng.integers(0, len(spool), size=b.synth)]
            for j, row_id in enumerate(spicks.tolist()):
                ev_i = b.queries + j
                a0, b0 = int(c.distill.tok_off[row_id]), int(c.distill.tok_off[row_id + 1])
                v["tokens"][ev_i, : b0 - a0] = c.distill.tok[a0:b0]
                v["formula"][ev_i] = c.distill.formulas[row_id]
                if use_fp and c.distill.fp is not None:
                    v["fp_bits"][ev_i] = c.distill.fp[row_id]
                _fill_synth_row(v, ev_i, row_id, c.distill, c.deltas, self.config, rng, ce_drop_p=self.ce_drop_p)
                _fill_synth_isomer_context_row(v, ev_i, row_id, c, self.config, rng, ctx_drop_p=self.ctx_drop_p)

        if b.alone > 0:
            use_np_alone = c.np_prior is not None and len(self.np_prior_by_bucket[bucket_id]) > 0
            use_synth_alone = c.distill is not None and len(self.synth_by_bucket[bucket_id]) > 0
            has_alone_ctx = bool(
                self.use_struct_nbrs and c.struct_nbrs is not None and "alone_c_tok" in v and self.config.context > 0
            )
            for j in range(b.alone):
                row_i = b.evidence + j
                if use_np_alone and rng.random() < self.np_prior_alone_frac:
                    nppool = self.np_prior_by_bucket[bucket_id]
                    rid = int(nppool[int(rng.integers(0, len(nppool)))])
                    tok = self._encode_np_prior_tokens(rid, b.length, rng)
                    v["tokens"][row_i, : len(tok)] = tok
                    v["formula"][row_i] = c.np_prior.formulas[rid]
                    if use_fp and c.np_prior.fp is not None:
                        v["fp_bits"][row_i] = c.np_prior.fp[rid]
                    if has_alone_ctx and c.struct_nbrs is not None and rng.random() < self.alone_ctx_p:
                        _fill_struct_nbr_slots(
                            v["alone_c_tok"],
                            v["alone_c_formula"],
                            v["alone_c_feat"],
                            v.get("alone_c_fp256"),
                            j,
                            c.np_prior.formulas[rid],
                            c.struct_nbrs.np_nbr_ref[rid],
                            c,
                            self.config,
                            rng,
                        )
                elif use_synth_alone and (use_np_alone or rng.random() < 0.5):
                    spool = self.synth_by_bucket[bucket_id]
                    rid = int(spool[int(rng.integers(0, len(spool)))])
                    a0, b0 = int(c.distill.tok_off[rid]), int(c.distill.tok_off[rid + 1])
                    v["tokens"][row_i, : b0 - a0] = c.distill.tok[a0:b0]
                    v["formula"][row_i] = c.distill.formulas[rid]
                    if use_fp and c.distill.fp is not None:
                        v["fp_bits"][row_i] = c.distill.fp[rid]
                else:
                    bag_idx = int(pool[int(rng.integers(0, len(pool)))])
                    mol_id = int(c.fit_mols[bag_idx])
                    tok = self._encode_target_tokens(mol_id, b.length, rng)
                    v["tokens"][row_i, : len(tok)] = tok
                    v["formula"][row_i] = c.mol_formula[mol_id]
                    if use_fp and c.mol_fp is not None:
                        v["fp_bits"][row_i] = c.mol_fp[mol_id]
                    if has_alone_ctx and c.struct_nbrs is not None and rng.random() < self.alone_ctx_p:
                        _fill_struct_nbr_slots(
                            v["alone_c_tok"],
                            v["alone_c_formula"],
                            v["alone_c_feat"],
                            v.get("alone_c_fp256"),
                            j,
                            c.mol_formula[mol_id],
                            c.struct_nbrs.corpus_nbr_ref[mol_id],
                            c,
                            self.config,
                            rng,
                        )
        return bucket_id, torch.from_numpy(buf)

    def __iter__(self):
        if not self._ready:
            self._prepare()
        info = torch.utils.data.get_worker_info()
        wid = 0 if info is None else info.id
        rng = np.random.default_rng(self.seed + 10007 * wid)
        n_emitted = 0
        while True:
            b_id = int(rng.choice(len(self.buckets), p=self.bucket_p))
            yield self.build_batch(b_id, rng)
            n_emitted += 1
            if n_emitted % 128 == 0:
                self.corpus.release_cache()


def build_eval_batches(
    corpus: CrossfitWriterCorpus,
    config: WriterConfig,
    *,
    max_queries: int = 512,
    batch_size: int = 32,
    seed: int = 20261214,
    with_analog: bool = False,
    with_struct_nbrs: bool = False,
) -> list[tuple[Bucket, torch.Tensor]]:
    rng = np.random.default_rng(seed)
    n_held = len(corpus.held_mols)
    if n_held == 0:
        return []
    pick = rng.choice(n_held, size=min(max_queries, n_held), replace=False)
    pick.sort()
    b_len = config.max_len
    out: list[tuple[Bucket, torch.Tensor]] = []
    for start in range(0, len(pick), batch_size):
        chunk = pick[start : start + batch_size]
        b = Bucket(b_len, len(chunk), 0, 0, alone_ctx=bool(with_struct_nbrs))
        sh = BatchShape(b, config)
        buf, v = sh.empty(corpus.vocab.pad)
        for i, hi in enumerate(chunk.tolist()):
            mol_id = int(corpus.held_mols[hi])
            a0, b0 = int(corpus.mol_tok_off[mol_id]), int(corpus.mol_tok_off[mol_id + 1])
            v["tokens"][i, : b0 - a0] = corpus.mol_tok[a0:b0]
            v["formula"][i] = corpus.mol_formula[mol_id]
            if config.fp_cond and "fp_bits" in v and corpus.mol_fp is not None:
                v["fp_bits"][i] = corpus.mol_fp[mol_id]
            _fill_measured_row(
                v,
                i,
                corpus.held_scans[hi][: config.spectra],
                corpus.mol_formula[mol_id],
                corpus.pk,
                corpus.deltas,
                config,
                None,
                aug_rate=0.0,
                ce_drop_p=0.0,
            )
            if with_analog:
                _fill_analog_context_row(v, i, mol_id, corpus, config, None, ctx_drop_p=0.0)
            elif with_struct_nbrs and corpus.struct_nbrs is not None and config.context > 0:
                _fill_struct_nbr_slots(
                    v["c_tok"],
                    v["c_formula"],
                    v["c_feat"],
                    v.get("c_fp256"),
                    i,
                    corpus.mol_formula[mol_id],
                    corpus.struct_nbrs.corpus_nbr_ref[mol_id],
                    corpus,
                    config,
                    None,
                    mode="mix",
                )
        out.append((b, torch.from_numpy(buf)))
    return out
