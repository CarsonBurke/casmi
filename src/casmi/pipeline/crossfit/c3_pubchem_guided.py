from __future__ import annotations

import contextlib
import mmap
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit
from rdkit import Chem

from casmi.core.cache import random_access
from casmi.core.chem import formula_vector, metric_key
from casmi.models.e2s.isomers import formula_keys
from casmi.pipeline.crossfit import ROOT, analog_bridge, analog_edits

DEFAULT_ISOMERS_DIR = ROOT / "data/e2s/isomers"
DEFAULT_ONLINE_LARGE_GROUP_LIMIT = 3_000
DEFAULT_FADVISE_EVERY = 512
NONZERO_EDITS: tuple[analog_edits.Edit, ...] = analog_bridge.NONZERO_EDITS
EDIT_DELTA_VECS: np.ndarray = np.vstack(
    [np.asarray(formula_vector(analog_edits.edit_delta_counts(e)), dtype=np.int16)[None, :] for e in NONZERO_EDITS]
)
BIO_TWO_STEP_DELTAS: tuple[tuple[str, str, dict[str, int]], ...] = tuple(analog_edits.bio_two_step_delta_counts())
BIO_TWO_STEP_VECS: np.ndarray = np.vstack(
    [np.asarray(formula_vector(c), dtype=np.int16)[None, :] for _n1, _n2, c in BIO_TWO_STEP_DELTAS]
)
BIO_TWO_STEP_MASSES: np.ndarray = np.array(
    [
        float(analog_edits._EDIT_BY_NAME[n1].mass + analog_edits._EDIT_BY_NAME[n2].mass)
        for n1, n2, _c in BIO_TWO_STEP_DELTAS
    ],
    dtype=np.float64,
)

_POP_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_BIT_MASK = np.array([[(v >> k) & 1 for k in range(8)] for v in range(256)], dtype=np.float32)


def build_byte_lut(q_m2: np.ndarray) -> np.ndarray:
    q = np.asarray(q_m2, dtype=np.float32).reshape(2048)
    norm = float(np.linalg.norm(q))
    if norm > 1e-12:
        q = q / norm
    q_bytes = q.reshape(256, 8)
    return np.ascontiguousarray(q_bytes @ _BIT_MASK.T, dtype=np.float32)


def popcount_u64_rows(fp_u64: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(fp_u64, dtype=np.uint64)
    if a.size == 0:
        return np.zeros(0, dtype=np.int32)
    return _POP_LUT[a.view(np.uint8)].sum(axis=1, dtype=np.int32)


@njit(cache=True, nogil=True)
def _popcount64(x: np.uint64) -> np.int32:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int32((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True, nogil=True)
def _score_slice_topk(
    fp_u64: np.ndarray,
    fp_u8: np.ndarray,
    flags: np.ndarray,
    lo: int,
    hi: int,
    lut: np.ndarray,
    has_lut: bool,
    g_u64: np.ndarray,
    g_cnt: np.ndarray,
    g_w: np.ndarray,
    a_u64: np.ndarray,
    a_cnt: np.ndarray,
    a_w: np.ndarray,
    w_bit: float,
    w_guided: float,
    w_analog: float,
    w_bio: float,
    tversky_alpha: float,
    k_keep: int,
    prioritize_flags: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_g = g_u64.shape[0]
    n_a = a_u64.shape[0]
    top_idx = np.full(k_keep, -1, dtype=np.int64)
    top_tot = np.full(k_keep, -1e30, dtype=np.float32)
    top_bit = np.zeros(k_keep, dtype=np.float32)
    top_gui = np.zeros(k_keep, dtype=np.float32)
    top_ana = np.zeros(k_keep, dtype=np.float32)
    min_pos = 0
    min_val = np.float32(-1e30)
    filled = 0
    tv_a = np.float32(tversky_alpha)
    tv_b = np.float32(1.0 - tversky_alpha)
    use_tversky = np.abs(tversky_alpha - 0.5) > 0.01
    w_bit_f = np.float32(w_bit)
    w_gui_f = np.float32(w_guided)
    w_ana_f = np.float32(w_analog)
    w_bio_f = np.float32(w_bio)
    max_gw = np.float32(0.0)
    if n_g > 0 and w_guided > 0.0:
        for j in range(n_g):
            if g_w[j] > max_gw:
                max_gw = g_w[j]
    max_aw = np.float32(0.0)
    if n_a > 0 and w_analog > 0.0:
        for j in range(n_a):
            if a_w[j] > max_aw:
                max_aw = a_w[j]
    ub_g = w_gui_f * max_gw
    ub_a = w_ana_f * max_aw

    for r in range(lo, hi):
        fl = flags[r]
        if prioritize_flags and (fl & np.uint8(30)) == 0:
            continue
        cnt = np.int32(0)
        for w in range(32):
            cnt += _popcount64(fp_u64[r, w])
        if cnt <= 0:
            continue

        s_bit = np.float32(0.0)
        if has_lut:
            dot = np.float32(0.0)
            for b in range(256):
                dot += lut[b, fp_u8[r, b]]
            s_bit = dot / np.float32(np.sqrt(np.float32(cnt)))

        bio = np.float32(0.0)
        if w_bio > 0.0:
            if (fl & np.uint8(6)) != 0:
                bio = np.float32(1.0)
            elif (fl & np.uint8(8)) != 0:
                bio = np.float32(0.5)
            elif (fl & np.uint8(16)) != 0:
                bio = np.float32(0.25)

        base_sc = w_bit_f * s_bit + w_bio_f * bio
        if filled == k_keep and base_sc + ub_g + ub_a <= min_val:
            continue

        s_gui = np.float32(0.0)
        if n_g > 0 and w_guided > 0.0:
            for j in range(n_g):
                gwj = g_w[j]
                if gwj <= s_gui:
                    continue
                gc = g_cnt[j]
                if not use_tversky:
                    mn = cnt if cnt < gc else gc
                    mx = gc if cnt < gc else cnt
                    if mx > 0 and (np.float32(mn) / np.float32(mx)) * gwj <= s_gui:
                        continue
                inter = np.int32(0)
                for w in range(32):
                    inter += _popcount64(fp_u64[r, w] & g_u64[j, w])
                if use_tversky:
                    denom_f = np.float32(inter) + tv_a * np.float32(cnt - inter) + tv_b * np.float32(gc - inter)
                    if denom_f > 0.0:
                        val = np.float32(inter) / denom_f * gwj
                        if val > s_gui:
                            s_gui = val
                else:
                    denom = cnt + gc - inter
                    if denom > 0:
                        val = np.float32(inter) / np.float32(denom) * gwj
                        if val > s_gui:
                            s_gui = val

        if filled == k_keep and base_sc + w_gui_f * s_gui + ub_a <= min_val:
            continue

        s_ana = np.float32(0.0)
        if n_a > 0 and w_analog > 0.0:
            for j in range(n_a):
                awj = a_w[j]
                if awj <= s_ana:
                    continue
                ac = a_cnt[j]
                mn = cnt if cnt < ac else ac
                mx = ac if cnt < ac else cnt
                if mx > 0 and (np.float32(mn) / np.float32(mx)) * awj <= s_ana:
                    continue
                inter = np.int32(0)
                for w in range(32):
                    inter += _popcount64(fp_u64[r, w] & a_u64[j, w])
                denom = cnt + ac - inter
                if denom > 0:
                    val = np.float32(inter) / np.float32(denom) * awj
                    if val > s_ana:
                        s_ana = val

        tot = base_sc + w_gui_f * s_gui + w_ana_f * s_ana

        if filled < k_keep:
            top_idx[filled] = r
            top_tot[filled] = tot
            top_bit[filled] = s_bit
            top_gui[filled] = s_gui
            top_ana[filled] = s_ana
            filled += 1
            if filled == k_keep:
                min_pos = 0
                min_val = top_tot[0]
                for p in range(1, k_keep):
                    if top_tot[p] < min_val:
                        min_val = top_tot[p]
                        min_pos = p
        elif tot > min_val:
            top_idx[min_pos] = r
            top_tot[min_pos] = tot
            top_bit[min_pos] = s_bit
            top_gui[min_pos] = s_gui
            top_ana[min_pos] = s_ana
            min_pos = 0
            min_val = top_tot[0]
            for p in range(1, k_keep):
                if top_tot[p] < min_val:
                    min_val = top_tot[p]
                    min_pos = p

    return top_idx[:filled], top_tot[:filled], top_bit[:filled], top_gui[:filled], top_ana[:filled]


@lru_cache(maxsize=65536)
def _smiles_to_ik14(smi: str) -> str:
    if not smi:
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    Chem.RemoveStereochemistry(mol)
    try:
        return str(Chem.MolToInchiKey(mol))[:14]
    except (ValueError, RuntimeError):
        return ""


@lru_cache(maxsize=65536)
def _smiles_to_metric_key(smi: str) -> str:
    if not smi:
        return ""
    mk = metric_key(smi)
    if isinstance(mk, bytes):
        return mk.decode("utf-8")
    return mk or ""


def derive_formula_index(group_formula: np.ndarray, *, chunk_size: int = 131_072) -> tuple[np.ndarray, np.ndarray]:
    gf = np.asarray(group_formula, dtype=np.int16).reshape(-1, 16)
    n = gf.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int32)
    g_keys = np.empty(n, dtype=np.uint64)
    step = max(int(chunk_size), 1)
    for a in range(0, n, step):
        b = min(a + step, n)
        g_keys[a:b] = formula_keys(gf[a:b])
    order = np.argsort(g_keys, kind="mergesort")
    return g_keys[order].astype(np.uint64, copy=False), order.astype(np.int32, copy=False)


def _memmap_of(array: object) -> np.memmap | None:
    mm: object = array
    while mm is not None and not isinstance(mm, np.memmap):
        mm = getattr(mm, "base", None)
    return mm if isinstance(mm, np.memmap) else None


def advise_dontneed(target: object) -> bool:
    if target is None:
        return False
    did = False
    path: Path | None = None
    if isinstance(target, (str, Path)):
        path = Path(target)
    else:
        mm = _memmap_of(target)
        if mm is not None:
            mapped = getattr(mm, "_mmap", None)
            if mapped is not None and not mapped.closed:
                with contextlib.suppress(OSError, ValueError):
                    mapped.madvise(mmap.MADV_DONTNEED)
                    did = True
            if mm.filename:
                path = Path(mm.filename)
    if path is not None and path.is_file() and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        fd = -1
        try:
            fd = os.open(path, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            did = True
        except OSError:
            pass
        finally:
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)
    return did


class PubChemFormulaIndex:
    def __init__(
        self,
        isomers_dir: Path | None = DEFAULT_ISOMERS_DIR,
        *,
        cat: object | None = None,
        store_smi: tuple[np.ndarray, np.ndarray] | None = None,
        fp_path: Path | None = None,
        prior: np.ndarray | None = None,
        prior_names: list[str] | tuple[str, ...] | None = None,
        default_large_group_limit: int = DEFAULT_ONLINE_LARGE_GROUP_LIMIT,
        fadvise_every: int = DEFAULT_FADVISE_EVERY,
    ) -> None:
        if cat is not None and isomers_dir is None:
            self.path = Path(getattr(cat, "_store", DEFAULT_ISOMERS_DIR))
        else:
            self.path = Path(DEFAULT_ISOMERS_DIR if isomers_dir is None else isomers_dir)
        self.default_large_group_limit = int(default_large_group_limit)
        self.fadvise_every = int(fadvise_every)
        self._query_count = 0
        self._fadvise_count = 0

        if cat is not None and getattr(cat, "group_formula", None) is not None:
            self.group_formula = np.asarray(cat.group_formula, dtype=np.int16)
        else:
            self.group_formula = np.asarray(np.load(self.path / "group_formula.npy", mmap_mode="r"))
        if cat is not None and getattr(cat, "group_off", None) is not None:
            self.group_off = np.asarray(cat.group_off, dtype=np.int64)
        else:
            self.group_off = np.array(np.load(self.path / "group_off.npy", mmap_mode="r"), dtype=np.int64)

        fk_p = self.path / "formula_key.npy"
        fg_p = self.path / "formula_group.npy"
        if fk_p.is_file() and fg_p.is_file():
            self.formula_key = np.array(np.load(fk_p, mmap_mode="r"), dtype=np.uint64)
            self.formula_group = np.array(np.load(fg_p, mmap_mode="r"), dtype=np.int32)
        else:
            self.formula_key, self.formula_group = derive_formula_index(self.group_formula)

        if cat is not None and fp_path is None and getattr(cat, "fp", None) is not None:
            raw_fp = cat.fp
        else:
            raw_fp = np.load(self.path / "fp.npy" if fp_path is None else Path(fp_path), mmap_mode="r")
        self.fp = raw_fp if raw_fp.dtype == np.uint64 else raw_fp.view(np.uint64)
        self.fp_u8 = self.fp.view(np.uint8).reshape(self.fp.shape[0], 256)

        if store_smi is not None:
            self.smiles_heap, self.smiles_off = store_smi
        else:
            self.smiles_heap = np.load(self.path / "smiles_heap.npy", mmap_mode="r")
            self.smiles_off = np.load(self.path / "smiles_off.npy", mmap_mode="r")

        ik_p = self.path / "ik14.npy"
        self.ik14: np.ndarray | None = np.load(ik_p, mmap_mode="r") if ik_p.is_file() else None

        kr_p = self.path / "key_rows.npy"
        k_p = self.path / "key.npy"
        if kr_p.is_file() and k_p.is_file():
            kr_arr = np.load(kr_p, mmap_mode="r")
            k_arr = np.load(k_p, mmap_mode="r")
            if kr_arr.ndim != 1 or k_arr.ndim != 1:
                raise ValueError(f"key_rows.npy {kr_arr.shape} and key.npy {k_arr.shape} must be 1D")
            if len(kr_arr) != len(k_arr):
                raise ValueError(f"key_rows.npy length {len(kr_arr)} != key.npy length {len(k_arr)}")
            n_store = int(self.fp.shape[0])
            if len(kr_arr) > n_store:
                raise ValueError(f"key_rows.npy length {len(kr_arr)} exceeds store_rows {n_store}")
            if len(kr_arr) > 0:
                kr_min = int(kr_arr.min())
                kr_max = int(kr_arr.max())
                if kr_min < 0 or kr_max >= n_store:
                    raise ValueError(f"key_rows.npy bounds [{kr_min}, {kr_max}] out of range for store_rows {n_store}")
            self.key_rows: np.ndarray | None = kr_arr
            self.key: np.ndarray | None = k_arr
        else:
            self.key_rows = None
            self.key = None

        fl_p = self.path / "flags.npy"
        self.flags: np.ndarray | None = np.load(fl_p, mmap_mode="r") if fl_p.is_file() else None

        npl_p = self.path / "np_likeness.npy"
        self.np_likeness: np.ndarray | None = np.load(npl_p, mmap_mode="r") if npl_p.is_file() else None

        self._prior_base: np.ndarray | None = None
        self._prior: np.ndarray | None = None
        if prior is not None:
            self._prior_base = prior
            self._prior = prior[: self.fp.shape[0]]
        elif cat is not None and getattr(cat, "prior", None) is not None:
            self._prior_base = cat.prior
            n_store = int(getattr(cat, "n", self.fp.shape[0]))
            self._prior = cat.prior[:n_store]

        p_names: list[str] = []
        if prior_names is not None:
            p_names = list(prior_names)
        elif cat is not None and isinstance(getattr(cat, "manifest", None), dict):
            p_names = list(cat.manifest.get("prior", ()))
        col_map = {name: i for i, name in enumerate(p_names)}
        self._col_pubchem = col_map.get("in_pubchem", -1)
        self._col_coconut = col_map.get("in_coconut", -1)
        self._col_lotus = col_map.get("in_lotus", -1)
        self._col_lit = col_map.get("log1p_pc_literature", -1)
        self._col_pat = col_map.get("log1p_pc_patents", -1)
        self._col_npl = col_map.get("np_likeness", -1)
        self._has_flags = (self.flags is not None) or (
            self._prior is not None
            and any(c >= 0 for c in (self._col_coconut, self._col_lotus, self._col_lit, self._col_pat))
        )

        for arr in (
            self.fp,
            self.smiles_heap,
            self.smiles_off,
            self.ik14,
            self.key_rows,
            self.key,
            self.flags,
            self.np_likeness,
            self._prior_base,
        ):
            if arr is not None:
                random_access(arr)

    @classmethod
    def from_catalogue(
        cls,
        cat: object,
        *,
        store_smi: tuple[np.ndarray, np.ndarray] | None = None,
        default_large_group_limit: int = DEFAULT_ONLINE_LARGE_GROUP_LIMIT,
        fadvise_every: int = DEFAULT_FADVISE_EVERY,
    ) -> PubChemFormulaIndex:
        return cls(
            isomers_dir=None,
            cat=cat,
            store_smi=store_smi,
            default_large_group_limit=default_large_group_limit,
            fadvise_every=fadvise_every,
        )

    def release_page_cache(self) -> int:
        n_ok = 0
        for arr in (self.fp, self.smiles_heap, self.smiles_off, self.ik14, self.np_likeness, self._prior_base):
            if arr is not None and advise_dontneed(arr):
                n_ok += 1
        self._fadvise_count += 1
        return n_ok

    def _tick_query(self) -> None:
        self._query_count += 1
        if self.fadvise_every > 0 and (self._query_count % self.fadvise_every) == 0:
            self.release_page_cache()

    def _flags_slice(self, lo: int, hi: int) -> np.ndarray:
        if self.flags is not None:
            return self.flags[lo:hi]
        sz = hi - lo
        if sz <= 0 or self._prior is None:
            return np.zeros(max(sz, 0), dtype=np.uint8)
        pr = self._prior[lo:hi]
        fl = np.zeros(sz, dtype=np.uint8)
        if self._col_pubchem >= 0:
            fl |= (pr[:, self._col_pubchem] > 0).astype(np.uint8)
        if self._col_coconut >= 0:
            fl |= (pr[:, self._col_coconut] > 0).astype(np.uint8) << np.uint8(1)
        if self._col_lotus >= 0:
            fl |= (pr[:, self._col_lotus] > 0).astype(np.uint8) << np.uint8(2)
        if self._col_lit >= 0:
            fl |= (pr[:, self._col_lit] > 0).astype(np.uint8) << np.uint8(3)
        if self._col_pat >= 0:
            fl |= (pr[:, self._col_pat] > 0).astype(np.uint8) << np.uint8(4)
        return fl

    def flags_at(self, row: int) -> int:
        if self.flags is not None:
            return int(self.flags[row])
        if self._prior is not None:
            return int(self._flags_slice(row, row + 1)[0])
        return 0

    def np_likeness_at(self, row: int) -> float:
        if self.np_likeness is not None:
            val = float(self.np_likeness[row])
            return val if np.isfinite(val) else 0.0
        if self._prior is not None and self._col_npl >= 0:
            val = float(self._prior[row, self._col_npl])
            return val if np.isfinite(val) else 0.0
        return 0.0

    def lookup_groups(self, vectors: np.ndarray) -> np.ndarray:
        vecs = np.asarray(vectors, dtype=np.int16).reshape(-1, 16)
        if vecs.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        if len(self.formula_key) == 0:
            return np.full(vecs.shape[0], -1, dtype=np.int64)
        keys = formula_keys(vecs)
        at = np.minimum(np.searchsorted(self.formula_key, keys), len(self.formula_key) - 1)
        grp = self.formula_group[at].astype(np.int64)
        ok = (self.formula_key[at] == keys) & (self.group_formula[grp] == vecs).all(axis=1)
        return np.where(ok, grp, -1)

    def smiles_at(self, row: int) -> str:
        a = int(self.smiles_off[row])
        b = int(self.smiles_off[row + 1])
        return bytes(self.smiles_heap[a:b]).decode("ascii", errors="ignore")

    def ik14_at(self, row: int, *, smiles: str | None = None) -> str:
        if self.ik14 is not None:
            raw = self.ik14[row]
            if isinstance(raw, (bytes, np.bytes_)):
                return raw.decode("ascii", errors="ignore")
            return str(raw)
        return _smiles_to_ik14(self.smiles_at(row) if smiles is None else smiles)

    def _store_key_at(self, row: int) -> str | None:
        kr = self.key_rows
        k = self.key
        if kr is None or k is None or len(kr) == 0:
            return None
        pos = int(np.searchsorted(kr, row))
        if pos < len(kr) and int(kr[pos]) == row:
            raw = k[pos]
            got = raw.decode("ascii", errors="ignore") if isinstance(raw, (bytes, np.bytes_)) else str(raw)
            return got or None
        return None

    def _row_ik_and_smiles(self, row_i: int, excl: set[str]) -> tuple[str, str] | None:
        if self.ik14 is not None:
            ik = self.ik14_at(row_i)
            if not ik or ik in excl:
                return None
            if excl:
                mk = self._store_key_at(row_i)
                if mk is not None:
                    if mk in excl:
                        return None
                    smi = self.smiles_at(row_i)
                    return (ik, smi) if smi else None
            smi = self.smiles_at(row_i)
            if not smi:
                return None
            if excl and _smiles_to_metric_key(smi) in excl:
                return None
            return ik, smi
        smi = self.smiles_at(row_i)
        if not smi:
            return None
        ik = self.ik14_at(row_i, smiles=smi)
        if not ik or ik in excl:
            return None
        if excl:
            mk = self._store_key_at(row_i)
            if mk is not None:
                if mk in excl:
                    return None
                return ik, smi
            if _smiles_to_metric_key(smi) in excl:
                return None
        return ik, smi

    def _score_group(
        self,
        lo: int,
        hi: int,
        lut: np.ndarray,
        has_lut: bool,
        g_u64: np.ndarray,
        g_cnt: np.ndarray,
        g_w: np.ndarray,
        a_u64: np.ndarray,
        a_cnt: np.ndarray,
        a_w: np.ndarray,
        w_bit: float,
        w_guided: float,
        w_analog: float,
        w_bio: float,
        tv_alpha: float,
        k_keep: int,
        large_group_limit: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sz = hi - lo
        if sz <= 0:
            return (
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=np.float32),
            )
        lim = max(int(large_group_limit), 1)
        if sz <= lim:
            fp_sub = self.fp[lo:hi]
            fp_u8_sub = self.fp_u8[lo:hi]
            fl_sub = self._flags_slice(lo, hi)
            r_idx, r_tot, r_bit, r_gui, r_ana = _score_slice_topk(
                fp_sub,
                fp_u8_sub,
                fl_sub,
                0,
                sz,
                lut,
                has_lut,
                g_u64,
                g_cnt,
                g_w,
                a_u64,
                a_cnt,
                a_w,
                w_bit,
                w_guided,
                w_analog,
                w_bio,
                tv_alpha,
                k_keep,
                False,
            )
            return r_idx + lo, r_tot, r_bit, r_gui, r_ana

        if not self._has_flags:
            hi_eff = min(hi, lo + lim)
            fp_sub = self.fp[lo:hi_eff]
            fp_u8_sub = self.fp_u8[lo:hi_eff]
            fl_sub = self._flags_slice(lo, hi_eff)
            r_idx, r_tot, r_bit, r_gui, r_ana = _score_slice_topk(
                fp_sub,
                fp_u8_sub,
                fl_sub,
                0,
                hi_eff - lo,
                lut,
                has_lut,
                g_u64,
                g_cnt,
                g_w,
                a_u64,
                a_cnt,
                a_w,
                w_bit,
                w_guided,
                w_analog,
                w_bio,
                tv_alpha,
                k_keep,
                False,
            )
            return r_idx + lo, r_tot, r_bit, r_gui, r_ana

        fl_sub = self._flags_slice(lo, hi)
        t1 = np.flatnonzero((fl_sub & np.uint8(6)) != 0)
        if len(t1) >= lim:
            sel_rel = t1[:lim]
        else:
            rem1 = lim - len(t1)
            t2 = np.flatnonzero(((fl_sub & np.uint8(6)) == 0) & ((fl_sub & np.uint8(8)) != 0))
            if len(t2) >= rem1:
                sel_rel = np.concatenate([t1, t2[:rem1]])
            else:
                rem2 = rem1 - len(t2)
                t3 = np.flatnonzero(((fl_sub & np.uint8(14)) == 0) & ((fl_sub & np.uint8(16)) != 0))
                if len(t3) >= rem2:
                    sel_rel = np.concatenate([t1, t2, t3[:rem2]])
                else:
                    rem3 = rem2 - len(t3)
                    t4 = np.flatnonzero((fl_sub & np.uint8(30)) == 0)
                    sel_rel = np.concatenate([t1, t2, t3, t4[:rem3]])

        if len(sel_rel) == 0:
            cap = min(sz, lim)
            fp_sub = self.fp[lo : lo + cap]
            fp_u8_sub = self.fp_u8[lo : lo + cap]
            r_idx, r_tot, r_bit, r_gui, r_ana = _score_slice_topk(
                fp_sub,
                fp_u8_sub,
                fl_sub[:cap],
                0,
                cap,
                lut,
                has_lut,
                g_u64,
                g_cnt,
                g_w,
                a_u64,
                a_cnt,
                a_w,
                w_bit,
                w_guided,
                w_analog,
                w_bio,
                tv_alpha,
                k_keep,
                False,
            )
            return r_idx + lo, r_tot, r_bit, r_gui, r_ana

        abs_rows = lo + sel_rel
        fp_sel = np.ascontiguousarray(self.fp[abs_rows])
        fp_u8_sel = fp_sel.view(np.uint8).reshape(len(sel_rel), 256)
        fl_sel = np.ascontiguousarray(fl_sub[sel_rel], dtype=np.uint8)
        r_idx, r_tot, r_bit, r_gui, r_ana = _score_slice_topk(
            fp_sel,
            fp_u8_sel,
            fl_sel,
            0,
            len(sel_rel),
            lut,
            has_lut,
            g_u64,
            g_cnt,
            g_w,
            a_u64,
            a_cnt,
            a_w,
            w_bit,
            w_guided,
            w_analog,
            w_bio,
            tv_alpha,
            k_keep,
            False,
        )
        return abs_rows[r_idx], r_tot, r_bit, r_gui, r_ana

    def select_parents(
        self,
        target_formulas: np.ndarray,
        formula_lls: np.ndarray | None = None,
        *,
        q_m2: np.ndarray | None = None,
        guided_m2_u64: np.ndarray | None = None,
        guided_w: np.ndarray | None = None,
        analog_m2_u64: np.ndarray | None = None,
        analog_w: np.ndarray | None = None,
        exclude_ik14s: set[str] | None = None,
        top_k: int = 48,
        k_per_group: int = 8,
        max_edits_per_parent: int = 2,
        w_bit: float = 12.0,
        w_guided: float = 10.0,
        w_analog: float = 12.0,
        w_formula: float = 0.5,
        w_bio: float = 0.4,
        large_group_limit: int | None = None,
    ) -> list[dict]:
        eff_limit = self.default_large_group_limit if large_group_limit is None else int(large_group_limit)
        try:
            t_vecs = np.asarray(target_formulas, dtype=np.int16).reshape(-1, 16)
            n_f = t_vecs.shape[0]
            if n_f == 0:
                return []
            f_lls = (
                np.zeros(n_f, dtype=np.float32)
                if formula_lls is None
                else np.asarray(formula_lls, dtype=np.float32).reshape(n_f)
            )

            has_lut = q_m2 is not None and len(q_m2) == 2048 and w_bit > 0.0
            lut = build_byte_lut(q_m2) if has_lut else np.zeros((256, 256), dtype=np.float32)

            if guided_m2_u64 is not None and len(guided_m2_u64) > 0:
                g_u64 = np.ascontiguousarray(guided_m2_u64, dtype=np.uint64)
                g_cnt = popcount_u64_rows(g_u64)
                g_w = (
                    np.linspace(1.0, 0.5, len(g_u64), dtype=np.float32)
                    if guided_w is None
                    else np.asarray(guided_w, dtype=np.float32)
                )
            else:
                g_u64 = np.zeros((0, 32), dtype=np.uint64)
                g_cnt = np.zeros(0, dtype=np.int32)
                g_w = np.zeros(0, dtype=np.float32)

            if analog_m2_u64 is not None and len(analog_m2_u64) > 0:
                a_u64 = np.ascontiguousarray(analog_m2_u64, dtype=np.uint64)
                a_cnt = popcount_u64_rows(a_u64)
                a_w = (
                    np.ones(len(a_u64), dtype=np.float32)
                    if analog_w is None
                    else np.asarray(analog_w, dtype=np.float32)
                )
            else:
                a_u64 = np.zeros((0, 32), dtype=np.uint64)
                a_cnt = np.zeros(0, dtype=np.int32)
                a_w = np.zeros(0, dtype=np.float32)

            n_e = len(NONZERO_EDITS)
            p_vecs = (t_vecs[:, None, :] - EDIT_DELTA_VECS[None, :, :]).reshape(n_f * n_e, 16)
            valid_p = (p_vecs.min(axis=1) >= 0) & (p_vecs.sum(axis=1) > p_vecs[:, 1]) & (p_vecs[:, 0] > 0)
            v_pos = np.flatnonzero(valid_p)
            if len(v_pos) == 0:
                return []

            gids = self.lookup_groups(p_vecs[v_pos])
            hit_mask = gids >= 0
            if not hit_mask.any():
                return []
            v_pos = v_pos[hit_mask]
            gids = gids[hit_mask]

            group_best_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            raw_small: list[tuple[float, int, int, float, float, float, float]] = []
            raw_med: list[tuple[float, int, int, float, float, float, float]] = []
            raw_glyco: list[tuple[float, int, int, float, float, float, float]] = []
            for pos, gid in zip(v_pos.tolist(), gids.tolist(), strict=True):
                fi = pos // n_e
                ei = pos % n_e
                emass = float(NONZERO_EDITS[ei].mass)
                if emass >= 45.0:
                    tv_mode = 1
                    tv_alpha = 0.85
                elif emass <= -45.0:
                    tv_mode = 2
                    tv_alpha = 0.15
                else:
                    tv_mode = 0
                    tv_alpha = 0.50
                cache_k = (gid, tv_mode)
                cached = group_best_cache.get(cache_k)
                if cached is None:
                    lo = int(self.group_off[gid])
                    hi = int(self.group_off[gid + 1])
                    cached = self._score_group(
                        lo,
                        hi,
                        lut,
                        has_lut,
                        g_u64,
                        g_cnt,
                        g_w,
                        a_u64,
                        a_cnt,
                        a_w,
                        w_bit,
                        w_guided,
                        w_analog,
                        w_bio,
                        tv_alpha,
                        k_per_group,
                        eff_limit,
                    )
                    group_best_cache[cache_k] = cached
                r_idx, r_tot, r_bit, r_gui, r_ana = cached
                f_bonus = float(w_formula * f_lls[fi])
                if abs(emass) >= 120.0:
                    bucket = raw_glyco
                elif abs(emass) >= 45.0:
                    bucket = raw_med
                else:
                    bucket = raw_small
                for j in range(len(r_idx)):
                    bucket.append(
                        (
                            float(r_tot[j]) + f_bonus,
                            int(r_idx[j]),
                            ei,
                            float(r_bit[j]),
                            float(r_gui[j]),
                            float(r_ana[j]),
                            float(f_lls[fi]),
                        )
                    )

            raw_small.sort(key=lambda x: -x[0])
            raw_med.sort(key=lambda x: -x[0])
            raw_glyco.sort(key=lambda x: -x[0])
            excl = exclude_ik14s or set()
            per_parent: Counter[str] = Counter()
            seen_pair: set[tuple[str, int]] = set()
            out: list[dict] = []

            def _take(cands: list[tuple[float, int, int, float, float, float, float]], quota: int) -> None:
                taken = 0
                for tot, row_i, ei, sb, sg, sa, fll in cands:
                    if taken >= quota or len(out) >= top_k:
                        break
                    pair = self._row_ik_and_smiles(row_i, excl)
                    if pair is None:
                        continue
                    ik, smi = pair
                    if per_parent[ik] >= max_edits_per_parent:
                        continue
                    if (ik, ei) in seen_pair:
                        continue
                    seen_pair.add((ik, ei))
                    per_parent[ik] += 1
                    taken += 1
                    out.append(
                        {
                            "row": row_i,
                            "ik14": ik,
                            "smiles": smi,
                            "edit_name": NONZERO_EDITS[ei].name,
                            "score": tot,
                            "s_bit": sb,
                            "s_guided": sg,
                            "s_analog": sa,
                            "formula_ll": fll,
                            "flags": self.flags_at(row_i),
                            "np_likeness": self.np_likeness_at(row_i),
                        }
                    )

            glyco_quota = max(top_k // 5, 14)
            med_quota = max(top_k // 4, 16)
            small_quota = max(top_k - glyco_quota - med_quota, 16)
            _take(raw_small, small_quota)
            _take(raw_med, med_quota)
            _take(raw_glyco, glyco_quota)
            for rem_bucket in (raw_small, raw_med, raw_glyco):
                if len(out) < top_k:
                    _take(rem_bucket, top_k - len(out))
            return out
        finally:
            self._tick_query()

    def select_parents_2edit(
        self,
        target_formulas: np.ndarray,
        formula_lls: np.ndarray | None = None,
        *,
        q_m2: np.ndarray | None = None,
        guided_m2_u64: np.ndarray | None = None,
        guided_w: np.ndarray | None = None,
        analog_m2_u64: np.ndarray | None = None,
        analog_w: np.ndarray | None = None,
        exclude_ik14s: set[str] | None = None,
        top_k: int = 24,
        k_per_group: int = 4,
        max_pairs_per_parent: int = 2,
        w_bit: float = 12.0,
        w_guided: float = 10.0,
        w_analog: float = 12.0,
        w_formula: float = 0.5,
        w_bio: float = 0.8,
        large_group_limit: int | None = None,
    ) -> list[dict]:
        eff_limit = min(self.default_large_group_limit, 2_000) if large_group_limit is None else int(large_group_limit)
        try:
            t_vecs = np.asarray(target_formulas, dtype=np.int16).reshape(-1, 16)[:4]
            n_f = t_vecs.shape[0]
            if n_f == 0:
                return []
            f_lls = (
                np.zeros(n_f, dtype=np.float32)
                if formula_lls is None
                else np.asarray(formula_lls, dtype=np.float32).reshape(-1)[:n_f]
            )
            has_lut = q_m2 is not None and len(q_m2) == 2048 and w_bit > 0.0
            lut = build_byte_lut(q_m2) if has_lut else np.zeros((256, 256), dtype=np.float32)

            if guided_m2_u64 is not None and len(guided_m2_u64) > 0:
                g_u64 = np.ascontiguousarray(guided_m2_u64, dtype=np.uint64)
                g_cnt = popcount_u64_rows(g_u64)
                g_w = (
                    np.linspace(1.0, 0.5, len(g_u64), dtype=np.float32)
                    if guided_w is None
                    else np.asarray(guided_w, dtype=np.float32)
                )
            else:
                g_u64 = np.zeros((0, 32), dtype=np.uint64)
                g_cnt = np.zeros(0, dtype=np.int32)
                g_w = np.zeros(0, dtype=np.float32)

            if analog_m2_u64 is not None and len(analog_m2_u64) > 0:
                a_u64 = np.ascontiguousarray(analog_m2_u64, dtype=np.uint64)
                a_cnt = popcount_u64_rows(a_u64)
                a_w = (
                    np.ones(len(a_u64), dtype=np.float32)
                    if analog_w is None
                    else np.asarray(analog_w, dtype=np.float32)
                )
            else:
                a_u64 = np.zeros((0, 32), dtype=np.uint64)
                a_cnt = np.zeros(0, dtype=np.int32)
                a_w = np.zeros(0, dtype=np.float32)

            n_p = len(BIO_TWO_STEP_DELTAS)
            p_vecs = (t_vecs[:, None, :] - BIO_TWO_STEP_VECS[None, :, :]).reshape(n_f * n_p, 16)
            valid_p = (p_vecs.min(axis=1) >= 0) & (p_vecs.sum(axis=1) > p_vecs[:, 1]) & (p_vecs[:, 0] > 0)
            v_pos = np.flatnonzero(valid_p)
            if len(v_pos) == 0:
                return []
            gids = self.lookup_groups(p_vecs[v_pos])
            hit_mask = gids >= 0
            if not hit_mask.any():
                return []
            v_pos = v_pos[hit_mask]
            gids = gids[hit_mask]

            group_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            raw_small: list[tuple[float, int, int, float, float, float, float]] = []
            raw_large: list[tuple[float, int, int, float, float, float, float]] = []
            for pos, gid in zip(v_pos.tolist(), gids.tolist(), strict=True):
                fi = pos // n_p
                pi = pos % n_p
                emass = float(BIO_TWO_STEP_MASSES[pi])
                if emass >= 60.0:
                    tv_mode = 1
                    tv_alpha = 0.85
                elif emass <= -60.0:
                    tv_mode = 2
                    tv_alpha = 0.15
                else:
                    tv_mode = 0
                    tv_alpha = 0.50
                ck = (gid, tv_mode)
                cached = group_cache.get(ck)
                if cached is None:
                    lo = int(self.group_off[gid])
                    hi = int(self.group_off[gid + 1])
                    cached = self._score_group(
                        lo,
                        hi,
                        lut,
                        has_lut,
                        g_u64,
                        g_cnt,
                        g_w,
                        a_u64,
                        a_cnt,
                        a_w,
                        w_bit,
                        w_guided,
                        w_analog,
                        w_bio,
                        tv_alpha,
                        k_per_group,
                        eff_limit,
                    )
                    group_cache[ck] = cached
                r_idx, r_tot, r_bit, r_gui, r_ana = cached
                f_bonus = float(w_formula * f_lls[fi])
                bkt = raw_large if abs(emass) >= 60.0 else raw_small
                for j in range(len(r_idx)):
                    bkt.append(
                        (
                            float(r_tot[j]) + f_bonus,
                            int(r_idx[j]),
                            pi,
                            float(r_bit[j]),
                            float(r_gui[j]),
                            float(r_ana[j]),
                            float(f_lls[fi]),
                        )
                    )

            raw_small.sort(key=lambda x: -x[0])
            raw_large.sort(key=lambda x: -x[0])
            excl = exclude_ik14s or set()
            per_parent: Counter[str] = Counter()
            seen_pair: set[tuple[str, int]] = set()
            out: list[dict] = []

            def _take2(cands: list[tuple[float, int, int, float, float, float, float]], quota: int) -> None:
                taken = 0
                for tot, row_i, pi, sb, sg, sa, fll in cands:
                    if taken >= quota or len(out) >= top_k:
                        break
                    pair = self._row_ik_and_smiles(row_i, excl)
                    if pair is None:
                        continue
                    ik, smi = pair
                    if per_parent[ik] >= max_pairs_per_parent or (ik, pi) in seen_pair:
                        continue
                    seen_pair.add((ik, pi))
                    per_parent[ik] += 1
                    taken += 1
                    n1, n2, _ = BIO_TWO_STEP_DELTAS[pi]
                    out.append(
                        {
                            "row": row_i,
                            "ik14": ik,
                            "smiles": smi,
                            "edit1": n1,
                            "edit2": n2,
                            "score": tot,
                            "s_bit": sb,
                            "s_guided": sg,
                            "s_analog": sa,
                            "formula_ll": fll,
                            "flags": self.flags_at(row_i),
                            "np_likeness": self.np_likeness_at(row_i),
                        }
                    )

            q_large = max(top_k // 2, 10)
            _take2(raw_small, top_k - q_large)
            _take2(raw_large, q_large)
            for bkt in (raw_small, raw_large):
                if len(out) < top_k:
                    _take2(bkt, top_k - len(out))
            return out
        finally:
            self._tick_query()

    def select_same_formula_scaffolds(
        self,
        target_formulas: np.ndarray,
        formula_lls: np.ndarray | None = None,
        *,
        q_m2: np.ndarray | None = None,
        guided_m2_u64: np.ndarray | None = None,
        guided_w: np.ndarray | None = None,
        analog_m2_u64: np.ndarray | None = None,
        analog_w: np.ndarray | None = None,
        exclude_ik14s: set[str] | None = None,
        top_k: int = 24,
        k_per_group: int = 16,
        w_bit: float = 12.0,
        w_guided: float = 10.0,
        w_analog: float = 12.0,
        w_formula: float = 0.5,
        w_bio: float = 0.3,
        large_group_limit: int | None = None,
    ) -> list[dict]:
        eff_limit = self.default_large_group_limit if large_group_limit is None else int(large_group_limit)
        try:
            t_vecs = np.asarray(target_formulas, dtype=np.int16).reshape(-1, 16)
            n_f = t_vecs.shape[0]
            if n_f == 0:
                return []
            f_lls = (
                np.zeros(n_f, dtype=np.float32)
                if formula_lls is None
                else np.asarray(formula_lls, dtype=np.float32).reshape(n_f)
            )
            has_lut = q_m2 is not None and len(q_m2) == 2048 and w_bit > 0.0
            lut = build_byte_lut(q_m2) if has_lut else np.zeros((256, 256), dtype=np.float32)
            if guided_m2_u64 is not None and len(guided_m2_u64) > 0:
                g_u64 = np.ascontiguousarray(guided_m2_u64, dtype=np.uint64)
                g_cnt = popcount_u64_rows(g_u64)
                g_w = (
                    np.linspace(1.0, 0.5, len(g_u64), dtype=np.float32)
                    if guided_w is None
                    else np.asarray(guided_w, dtype=np.float32)
                )
            else:
                g_u64 = np.zeros((0, 32), dtype=np.uint64)
                g_cnt = np.zeros(0, dtype=np.int32)
                g_w = np.zeros(0, dtype=np.float32)
            if analog_m2_u64 is not None and len(analog_m2_u64) > 0:
                a_u64 = np.ascontiguousarray(analog_m2_u64, dtype=np.uint64)
                a_cnt = popcount_u64_rows(a_u64)
                a_w = (
                    np.ones(len(a_u64), dtype=np.float32)
                    if analog_w is None
                    else np.asarray(analog_w, dtype=np.float32)
                )
            else:
                a_u64 = np.zeros((0, 32), dtype=np.uint64)
                a_cnt = np.zeros(0, dtype=np.int32)
                a_w = np.zeros(0, dtype=np.float32)
            gids = self.lookup_groups(t_vecs)
            raw: list[tuple[float, int, float, float, float, float]] = []
            for fi, gid in enumerate(gids.tolist()):
                if gid < 0:
                    continue
                lo = int(self.group_off[gid])
                hi = int(self.group_off[gid + 1])
                r_idx, r_tot, r_bit, r_gui, r_ana = self._score_group(
                    lo,
                    hi,
                    lut,
                    has_lut,
                    g_u64,
                    g_cnt,
                    g_w,
                    a_u64,
                    a_cnt,
                    a_w,
                    w_bit,
                    w_guided,
                    w_analog,
                    w_bio,
                    0.50,
                    k_per_group,
                    eff_limit,
                )
                f_bonus = float(w_formula * f_lls[fi])
                for j in range(len(r_idx)):
                    raw.append((float(r_tot[j]) + f_bonus, int(r_idx[j]), float(r_bit[j]), float(r_gui[j]), float(r_ana[j]), float(f_lls[fi])))
            raw.sort(key=lambda x: -x[0])
            excl = exclude_ik14s or set()
            seen_ik: set[str] = set()
            out: list[dict] = []
            for tot, row_i, sb, sg, sa, fll in raw:
                pair = self._row_ik_and_smiles(row_i, excl)
                if pair is None:
                    continue
                ik, smi = pair
                if ik in seen_ik:
                    continue
                seen_ik.add(ik)
                out.append(
                    {
                        "row": row_i,
                        "ik14": ik,
                        "smiles": smi,
                        "edit_name": "same_formula",
                        "score": tot,
                        "s_bit": sb,
                        "s_guided": sg,
                        "s_analog": sa,
                        "formula_ll": fll,
                        "flags": self.flags_at(row_i),
                        "np_likeness": self.np_likeness_at(row_i),
                    }
                )
                if len(out) >= top_k:
                    break
            return out
        finally:
            self._tick_query()

    def select_retrosynthetic_cores(
        self,
        target_formulas: np.ndarray,
        formula_lls: np.ndarray | None,
        partner_specs: list[tuple[str, str, np.ndarray]],
        *,
        q_m2: np.ndarray | None = None,
        guided_m2_u64: np.ndarray | None = None,
        guided_w: np.ndarray | None = None,
        analog_m2_u64: np.ndarray | None = None,
        analog_w: np.ndarray | None = None,
        pms3_q_m2: dict[tuple[str, str], np.ndarray] | None = None,
        nl_inten: dict[tuple[str, str], float] | None = None,
        exclude_ik14s: set[str] | None = None,
        top_k: int = 48,
        k_per_group: int = 12,
        w_bit: float = 12.0,
        w_guided: float = 10.0,
        w_analog: float = 12.0,
        w_formula: float = 0.5,
        w_bio: float = 1.2,
        tversky_alpha: float = 0.88,
        large_group_limit: int | None = None,
    ) -> list[dict]:
        eff_limit = self.default_large_group_limit if large_group_limit is None else int(large_group_limit)
        try:
            t_vecs = np.asarray(target_formulas, dtype=np.int16).reshape(-1, 16)
            n_f = t_vecs.shape[0]
            n_p = len(partner_specs)
            if n_f == 0 or n_p == 0:
                return []
            f_lls = (
                np.zeros(n_f, dtype=np.float32)
                if formula_lls is None
                else np.asarray(formula_lls, dtype=np.float32).reshape(n_f)
            )
            has_lut = q_m2 is not None and len(q_m2) == 2048 and w_bit > 0.0
            lut = build_byte_lut(q_m2) if has_lut else np.zeros((256, 256), dtype=np.float32)
            if guided_m2_u64 is not None and len(guided_m2_u64) > 0:
                g_u64 = np.ascontiguousarray(guided_m2_u64, dtype=np.uint64)
                g_cnt = popcount_u64_rows(g_u64)
                g_w = (
                    np.linspace(1.0, 0.5, len(g_u64), dtype=np.float32)
                    if guided_w is None
                    else np.asarray(guided_w, dtype=np.float32)
                )
            else:
                g_u64 = np.zeros((0, 32), dtype=np.uint64)
                g_cnt = np.zeros(0, dtype=np.int32)
                g_w = np.zeros(0, dtype=np.float32)
            if analog_m2_u64 is not None and len(analog_m2_u64) > 0:
                a_u64 = np.ascontiguousarray(analog_m2_u64, dtype=np.uint64)
                a_cnt = popcount_u64_rows(a_u64)
                a_w = (
                    np.ones(len(a_u64), dtype=np.float32)
                    if analog_w is None
                    else np.asarray(analog_w, dtype=np.float32)
                )
            else:
                a_u64 = np.zeros((0, 32), dtype=np.uint64)
                a_cnt = np.zeros(0, dtype=np.int32)
                a_w = np.zeros(0, dtype=np.float32)

            h2o = np.zeros(16, dtype=np.int16)
            h2o[1] = 2
            h2o[3] = 1
            p_mat = np.vstack([np.asarray(spec[2], dtype=np.int16).reshape(1, 16) for spec in partner_specs])
            c_vecs = (t_vecs[:, None, :] + h2o[None, None, :] - p_mat[None, :, :]).reshape(n_f * n_p, 16)
            heavy_c = c_vecs.sum(axis=1) - c_vecs[:, 1]
            valid_c = (c_vecs.min(axis=1) >= 0) & (c_vecs[:, 0] >= 4) & (heavy_c >= 6)
            v_pos = np.flatnonzero(valid_c)
            if len(v_pos) == 0:
                return []
            gids = self.lookup_groups(c_vecs[v_pos])
            hit_mask = gids >= 0
            if not hit_mask.any():
                return []
            v_pos = v_pos[hit_mask]
            gids = gids[hit_mask]

            pms3_luts: dict[tuple[str, str], np.ndarray] = {}
            if pms3_q_m2:
                for pk_t, qv in pms3_q_m2.items():
                    if qv is not None and len(qv) == 2048:
                        pms3_luts[pk_t] = build_byte_lut(qv)
            nl_map = nl_inten or {}

            group_cache: dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            buckets: dict[str, list[tuple[float, int, str, str, float, float, float, float]]] = {
                "pms3": [],
                "glycosyl": [],
                "acid": [],
                "alcohol": [],
                "amine": [],
            }
            empty_u64 = np.zeros((0, 32), dtype=np.uint64)
            empty_i32 = np.zeros(0, dtype=np.int32)
            empty_f32 = np.zeros(0, dtype=np.float32)
            for pos, gid in zip(v_pos.tolist(), gids.tolist(), strict=True):
                fi = pos // n_p
                pi = pos % n_p
                p_role, p_form, _ = partner_specs[pi]
                p_lut = pms3_luts.get((p_role, p_form))
                nli = float(nl_map.get((p_role, p_form), 0.0))
                cache_key = (gid, p_role, p_form) if p_lut is not None else (gid, "", "")
                cached = group_cache.get(cache_key)
                if cached is None:
                    lo = int(self.group_off[gid])
                    hi = int(self.group_off[gid + 1])
                    if p_lut is not None:
                        cached = self._score_group(
                            lo,
                            hi,
                            p_lut,
                            True,
                            empty_u64,
                            empty_i32,
                            empty_f32,
                            a_u64,
                            a_cnt,
                            a_w,
                            18.0,
                            0.0,
                            w_analog * 0.5,
                            2.0,
                            0.50,
                            max(k_per_group, 16),
                            eff_limit,
                        )
                    else:
                        cached = self._score_group(
                            lo,
                            hi,
                            lut,
                            has_lut,
                            g_u64,
                            g_cnt,
                            g_w,
                            a_u64,
                            a_cnt,
                            a_w,
                            w_bit,
                            w_guided,
                            w_analog,
                            w_bio,
                            tversky_alpha,
                            k_per_group,
                            eff_limit,
                        )
                    group_cache[cache_key] = cached
                r_idx, r_tot, r_bit, r_gui, r_ana = cached
                f_bonus = float(w_formula * f_lls[fi]) + (float(3.0 * np.log1p(15.0 * nli)) if nli > 0.0 else 0.0)
                bkt = buckets["pms3"] if p_lut is not None else buckets.setdefault(p_role, [])
                for j in range(len(r_idx)):
                    bkt.append(
                        (
                            float(r_tot[j]) + f_bonus,
                            int(r_idx[j]),
                            p_role,
                            p_form,
                            float(r_bit[j]),
                            float(r_gui[j]),
                            float(r_ana[j]),
                            float(f_lls[fi]),
                        )
                    )

            for bkt in buckets.values():
                bkt.sort(key=lambda x: -x[0])

            excl = exclude_ik14s or set()
            seen_pair: set[tuple[str, str, str]] = set()
            out: list[dict] = []

            def _take_core(cands: list[tuple[float, int, str, str, float, float, float, float]], quota: int) -> None:
                taken = 0
                for tot, row_i, p_role, p_form, sb, sg, sa, fll in cands:
                    if taken >= quota or len(out) >= top_k:
                        break
                    pair = self._row_ik_and_smiles(row_i, excl)
                    if pair is None:
                        continue
                    ik, smi = pair
                    if (ik, p_role, p_form) in seen_pair:
                        continue
                    seen_pair.add((ik, p_role, p_form))
                    taken += 1
                    out.append(
                        {
                            "row": row_i,
                            "ik14": ik,
                            "smiles": smi,
                            "partner_role": p_role,
                            "partner_formula": p_form,
                            "score": tot,
                            "s_bit": sb,
                            "s_guided": sg,
                            "s_analog": sa,
                            "formula_ll": fll,
                            "flags": self.flags_at(row_i),
                            "np_likeness": self.np_likeness_at(row_i),
                        }
                    )

            q_pms3 = min(len(buckets["pms3"]), max(top_k // 2, 24))
            rem = max(top_k - q_pms3, 0)
            q_gly = max(rem // 2, 10)
            q_acid = max(rem // 4, 6)
            q_alc = max(rem // 8, 4)
            q_am = max(rem - q_gly - q_acid - q_alc, 4)
            if q_pms3 > 0:
                _take_core(buckets["pms3"], q_pms3)
            _take_core(buckets["glycosyl"], q_gly)
            _take_core(buckets["acid"], q_acid)
            _take_core(buckets["alcohol"], q_alc)
            _take_core(buckets["amine"], q_am)
            for role_k in ("pms3", "glycosyl", "acid", "alcohol", "amine"):
                if len(out) < top_k:
                    _take_core(buckets[role_k], top_k - len(out))
            return out
        finally:
            self._tick_query()
