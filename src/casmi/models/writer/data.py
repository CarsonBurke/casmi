from __future__ import annotations

import contextlib
import json
import mmap
import multiprocessing as mp
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger

from casmi.core.cache import CACHE, locked, random_access, release_random
from casmi.core.chem import formula_vector, parse_formula
from casmi.core.spectra import AdductVocab
from casmi.models.inverse.annotate import ion_deltas
from casmi.models.writer.annotate import (
    ABSENT,
    adduct_carrier_table,
    align_peaks_lossless,
    annotate_row_iso,
    fill_peak_analog_slot,
)
from casmi.models.writer.model import (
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
WRITER_TOKEN_CACHE_SCHEMA = "c3_writer_tok_v1"
WRITER_DISTILL_CACHE_SCHEMA = "c3_writer_distill_tok_v1"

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
DEFAULT_WRITER_CACHE = CACHE.parent / "c3_writer"


@dataclass(frozen=True)
class Bucket:
    length: int
    queries: int
    alone: int
    synth: int = 0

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
        return out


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
    f_arr = np.asarray(fold_arr, dtype=np.int8)
    b_arr = np.asarray(buf_arr, dtype=np.uint8)
    c_arr = np.asarray(cluster_arr, dtype=np.int64)
    fit = folds.fit_mask(f_arr, b_arr, held_t)
    held_m = np.isin(f_arr, held_t)
    buf_m = (~held_m) & (~fit)
    held_clusters = frozenset(int(c) for c in np.unique(c_arr[held_m]).tolist())
    fit_clusters = set(int(c) for c in np.unique(c_arr[fit]).tolist())
    overlap = fit_clusters & held_clusters
    if overlap:
        raise RuntimeError(f"crossfit fold guard cluster overlap detected: {len(overlap)} clusters")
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
        out_sim.append(float(raw_s))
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

    def release_cache(self) -> None:
        _fadvise_dontneed(self.top_mz)
        _fadvise_dontneed(self.top_prob)
        _fadvise_dontneed(self.tok)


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
        if self.analog is not None:
            self.analog.release_cache()
        if self.distill is not None:
            self.distill.release_cache()


def _fill_analog_context_row(
    v: dict[str, np.ndarray],
    ev_i: int,
    mol_id: int,
    corpus: CrossfitWriterCorpus,
    config: WriterConfig,
    rng: np.random.Generator | None,
    *,
    ctx_drop_p: float = 0.0,
) -> None:
    an = corpus.analog
    if an is None or config.context <= 0:
        return
    if rng is not None and ctx_drop_p > 0.0 and rng.random() < ctx_drop_p:
        return
    k_slots = config.context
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
    )
    if not c_idxs:
        return
    n_pick = min(len(c_idxs), k_slots)
    if rng is not None and len(c_idxs) > n_pick and rng.random() < 0.5:
        perm = rng.choice(len(c_idxs), size=n_pick, replace=False)
    else:
        perm = np.arange(n_pick)
    q_mass = float(corpus.mol_mass[mol_id])
    q_peaks = int((v["p_slot"][ev_i] != ABSENT).sum())
    is_v2 = config.context_v2
    for slot_r, p_i in enumerate(perm.tolist()):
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

    def build_batch(self, bucket_id: int, rng: np.random.Generator) -> tuple[int, torch.Tensor]:
        c = self.corpus
        b = self.buckets[bucket_id]
        sh = BatchShape(b, self.config)
        buf, v = sh.empty(c.vocab.pad)
        pool = self.fit_by_bucket[bucket_id]
        cdf = self.fit_cdf_by_bucket[bucket_id]
        picks = pool[np.searchsorted(cdf, rng.random(b.queries))]
        for i, bag_idx in enumerate(picks.tolist()):
            mol_id = int(c.fit_mols[bag_idx])
            tok = self._encode_target_tokens(mol_id, b.length, rng)
            v["tokens"][i, : len(tok)] = tok
            v["formula"][i] = c.mol_formula[mol_id]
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
            _fill_analog_context_row(v, i, mol_id, c, self.config, rng, ctx_drop_p=self.ctx_drop_p)

        if b.synth > 0 and c.distill is not None and len(self.synth_by_bucket[bucket_id]) > 0:
            spool = self.synth_by_bucket[bucket_id]
            spicks = spool[rng.integers(0, len(spool), size=b.synth)]
            for j, row_id in enumerate(spicks.tolist()):
                ev_i = b.queries + j
                a0, b0 = int(c.distill.tok_off[row_id]), int(c.distill.tok_off[row_id + 1])
                v["tokens"][ev_i, : b0 - a0] = c.distill.tok[a0:b0]
                v["formula"][ev_i] = c.distill.formulas[row_id]
                _fill_synth_row(v, ev_i, row_id, c.distill, c.deltas, self.config, rng, ce_drop_p=self.ce_drop_p)
                _fill_synth_isomer_context_row(v, ev_i, row_id, c, self.config, rng, ctx_drop_p=self.ctx_drop_p)

        if b.alone > 0:
            use_synth_alone = c.distill is not None and len(self.synth_by_bucket[bucket_id]) > 0
            for j in range(b.alone):
                row_i = b.evidence + j
                if use_synth_alone and rng.random() < 0.5:
                    spool = self.synth_by_bucket[bucket_id]
                    rid = int(spool[int(rng.integers(0, len(spool)))])
                    a0, b0 = int(c.distill.tok_off[rid]), int(c.distill.tok_off[rid + 1])
                    v["tokens"][row_i, : b0 - a0] = c.distill.tok[a0:b0]
                    v["formula"][row_i] = c.distill.formulas[rid]
                else:
                    bag_idx = int(pool[int(rng.integers(0, len(pool)))])
                    mol_id = int(c.fit_mols[bag_idx])
                    tok = self._encode_target_tokens(mol_id, b.length, rng)
                    v["tokens"][row_i, : len(tok)] = tok
                    v["formula"][row_i] = c.mol_formula[mol_id]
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
        b = Bucket(b_len, len(chunk), 0, 0)
        sh = BatchShape(b, config)
        buf, v = sh.empty(corpus.vocab.pad)
        for i, hi in enumerate(chunk.tolist()):
            mol_id = int(corpus.held_mols[hi])
            a0, b0 = int(corpus.mol_tok_off[mol_id]), int(corpus.mol_tok_off[mol_id + 1])
            v["tokens"][i, : b0 - a0] = corpus.mol_tok[a0:b0]
            v["formula"][i] = corpus.mol_formula[mol_id]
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
        out.append((b, torch.from_numpy(buf)))
    return out
