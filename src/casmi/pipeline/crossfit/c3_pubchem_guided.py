from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from numba import njit

from casmi.core.chem import formula_vector
from casmi.models.e2s.isomers import formula_keys
from casmi.pipeline.crossfit import ROOT, analog_bridge, analog_edits

DEFAULT_ISOMERS_DIR = ROOT / "data/e2s/isomers"
NONZERO_EDITS: tuple[analog_edits.Edit, ...] = analog_bridge.NONZERO_EDITS
EDIT_DELTA_VECS: np.ndarray = np.vstack(
    [np.asarray(formula_vector(analog_edits.edit_delta_counts(e)), dtype=np.int16)[None, :] for e in NONZERO_EDITS]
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

        s_gui = np.float32(0.0)
        if n_g > 0 and w_guided > 0.0:
            for j in range(n_g):
                inter = np.int32(0)
                for w in range(32):
                    inter += _popcount64(fp_u64[r, w] & g_u64[j, w])
                if use_tversky:
                    denom_f = np.float32(inter) + tv_a * np.float32(cnt - inter) + tv_b * np.float32(g_cnt[j] - inter)
                    if denom_f > 0.0:
                        val = np.float32(inter) / denom_f * g_w[j]
                        if val > s_gui:
                            s_gui = val
                else:
                    denom = cnt + g_cnt[j] - inter
                    if denom > 0:
                        val = np.float32(inter) / np.float32(denom) * g_w[j]
                        if val > s_gui:
                            s_gui = val

        s_ana = np.float32(0.0)
        if n_a > 0 and w_analog > 0.0:
            for j in range(n_a):
                inter = np.int32(0)
                for w in range(32):
                    inter += _popcount64(fp_u64[r, w] & a_u64[j, w])
                denom = cnt + a_cnt[j] - inter
                if denom > 0:
                    val = np.float32(inter) / np.float32(denom) * a_w[j]
                    if val > s_ana:
                        s_ana = val

        bio = np.float32(0.0)
        if w_bio > 0.0:
            if (fl & np.uint8(6)) != 0:
                bio = np.float32(1.0)
            elif (fl & np.uint8(8)) != 0:
                bio = np.float32(0.5)
            elif (fl & np.uint8(16)) != 0:
                bio = np.float32(0.25)

        tot = np.float32(w_bit) * s_bit + np.float32(w_guided) * s_gui + np.float32(w_analog) * s_ana + np.float32(w_bio) * bio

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


class PubChemFormulaIndex:
    def __init__(self, isomers_dir: Path = DEFAULT_ISOMERS_DIR) -> None:
        self.path = Path(isomers_dir)
        self.group_formula = np.asarray(np.load(self.path / "group_formula.npy", mmap_mode="r"))
        self.group_off = np.array(np.load(self.path / "group_off.npy", mmap_mode="r"), dtype=np.int64)
        self.formula_key = np.array(np.load(self.path / "formula_key.npy", mmap_mode="r"), dtype=np.uint64)
        self.formula_group = np.array(np.load(self.path / "formula_group.npy", mmap_mode="r"), dtype=np.int32)
        self.fp = np.asarray(np.load(self.path / "fp.npy", mmap_mode="r"))
        self.fp_u8 = self.fp.view(np.uint8).reshape(self.fp.shape[0], 256)
        self.smiles_heap = np.asarray(np.load(self.path / "smiles_heap.npy", mmap_mode="r"))
        self.smiles_off = np.asarray(np.load(self.path / "smiles_off.npy", mmap_mode="r"))
        self.ik14 = np.asarray(np.load(self.path / "ik14.npy", mmap_mode="r"))
        self.flags = np.asarray(np.load(self.path / "flags.npy", mmap_mode="r"))
        self.np_likeness = np.asarray(np.load(self.path / "np_likeness.npy", mmap_mode="r"))

    def lookup_groups(self, vectors: np.ndarray) -> np.ndarray:
        vecs = np.asarray(vectors, dtype=np.int16).reshape(-1, 16)
        if vecs.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        keys = formula_keys(vecs)
        at = np.minimum(np.searchsorted(self.formula_key, keys), len(self.formula_key) - 1)
        grp = self.formula_group[at].astype(np.int64)
        ok = (self.formula_key[at] == keys) & (self.group_formula[grp] == vecs).all(axis=1)
        return np.where(ok, grp, -1)

    def smiles_at(self, row: int) -> str:
        a = int(self.smiles_off[row])
        b = int(self.smiles_off[row + 1])
        return bytes(self.smiles_heap[a:b]).decode("ascii", errors="ignore")

    def ik14_at(self, row: int) -> str:
        raw = self.ik14[row]
        if isinstance(raw, (bytes, np.bytes_)):
            return raw.decode("ascii", errors="ignore")
        return str(raw)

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
        large_group_limit: int = 120_000,
    ) -> list[dict]:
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
                sz = hi - lo
                if sz <= 0:
                    cached = (
                        np.zeros(0, dtype=np.int64),
                        np.zeros(0, dtype=np.float32),
                        np.zeros(0, dtype=np.float32),
                        np.zeros(0, dtype=np.float32),
                        np.zeros(0, dtype=np.float32),
                    )
                else:
                    prio = sz > large_group_limit
                    cached = _score_slice_topk(
                        self.fp,
                        self.fp_u8,
                        self.flags,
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
                        prio,
                    )
                    if prio and len(cached[0]) == 0:
                        cached = _score_slice_topk(
                            self.fp,
                            self.fp_u8,
                            self.flags,
                            lo,
                            min(hi, lo + large_group_limit),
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
                            False,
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
                ik = self.ik14_at(row_i)
                if not ik or ik in excl:
                    continue
                if per_parent[ik] >= max_edits_per_parent:
                    continue
                if (ik, ei) in seen_pair:
                    continue
                smi = self.smiles_at(row_i)
                if not smi:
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
                        "flags": int(self.flags[row_i]),
                        "np_likeness": float(self.np_likeness[row_i]),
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
        large_group_limit: int = 120_000,
    ) -> list[dict]:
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
            sz = hi - lo
            if sz <= 0:
                continue
            prio = sz > large_group_limit
            r_idx, r_tot, r_bit, r_gui, r_ana = _score_slice_topk(
                self.fp,
                self.fp_u8,
                self.flags,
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
                prio,
            )
            if prio and len(r_idx) == 0:
                r_idx, r_tot, r_bit, r_gui, r_ana = _score_slice_topk(
                    self.fp,
                    self.fp_u8,
                    self.flags,
                    lo,
                    min(hi, lo + large_group_limit),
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
                    False,
                )
            f_bonus = float(w_formula * f_lls[fi])
            for j in range(len(r_idx)):
                raw.append((float(r_tot[j]) + f_bonus, int(r_idx[j]), float(r_bit[j]), float(r_gui[j]), float(r_ana[j]), float(f_lls[fi])))
        raw.sort(key=lambda x: -x[0])
        excl = exclude_ik14s or set()
        seen_ik: set[str] = set()
        out: list[dict] = []
        for tot, row_i, sb, sg, sa, fll in raw:
            ik = self.ik14_at(row_i)
            if not ik or ik in excl or ik in seen_ik:
                continue
            smi = self.smiles_at(row_i)
            if not smi:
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
                    "flags": int(self.flags[row_i]),
                    "np_likeness": float(self.np_likeness[row_i]),
                }
            )
            if len(out) >= top_k:
                break
        return out
