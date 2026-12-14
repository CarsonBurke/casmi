from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig

SCHEMA = "casmi.fusion_calibration.v1"
DEFAULT_N_FOLDS = 5
DEFAULT_ALPHA_PRIOR_MAX = 0.50
DEFAULT_C2_SPLIT_THRESHOLD = 0.50
PANEL_STRATA: tuple[str, ...] = ("n_hi", "n_md", "n_lo", "n_npc", "o_hi", "o_lo")
VALID_BENCHES: tuple[str, ...] = ("panel", "c2", "ext")
STRATUM_ALIASES: dict[str, str] = {
    "c2_np_highlit": "n_hi",
    "c2_np_highlit_pool": "n_hi",
    "n_hi": "n_hi",
    "c2_np_modlit": "n_md",
    "c2_np_modlit_pool": "n_md",
    "n_md": "n_md",
    "c2_np_lowlit": "n_lo",
    "c2_np_lowlit_pool": "n_lo",
    "n_lo": "n_lo",
    "c2_np_not_pc": "n_npc",
    "n_npc": "n_npc",
    "c2_other_highlit": "o_hi",
    "o_hi": "o_hi",
    "c2_other_lowlit": "o_lo",
    "o_lo": "o_lo",
    "c1_np": "c1_np",
    "c1_other": "c1_other",
    "c1": "c1",
    "c2": "c2",
    "c3_np": "c3_np",
    "c3_other": "c3_other",
    "c3_ot": "c3_other",
}
DEFAULT_OBJECTIVE_WEIGHTS: dict[str, float] = {
    "bench:c2": 0.25,
    "bench:ext": 0.20,
    "panel:n_lo": 0.14,
    "panel:n_npc": 0.14,
    "panel:n_md": 0.10,
    "panel:n_hi": 0.06,
    "panel:o_hi": 0.05,
    "panel:o_lo": 0.06,
}


def canonical_stratum(raw: object) -> str:
    s = str(raw or "").strip().lower()
    if not s:
        return "c2"
    return STRATUM_ALIASES.get(s, s)


def _safe_float(val: object, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _to_float_list(val: object, n: int) -> list[float]:
    if val is None or n <= 0:
        return [0.0] * n
    if isinstance(val, np.ndarray):
        seq = val.tolist()
    elif isinstance(val, pl.Series):
        seq = val.to_list()
    elif isinstance(val, (list, tuple)):
        seq = list(val)
    else:
        return [0.0] * n
    if len(seq) != n:
        return [0.0] * n
    return [_safe_float(v, 0.0) for v in seq]


def _to_str_list(val: object) -> list[str]:
    if val is None:
        return []
    if isinstance(val, np.ndarray):
        seq = val.tolist()
    elif isinstance(val, pl.Series):
        seq = val.to_list()
    elif isinstance(val, (list, tuple)):
        seq = list(val)
    else:
        return []
    return [str(v) if v is not None else "" for v in seq]


@dataclass(frozen=True)
class FusionWeights:
    w_bag: float = 0.25
    w_cross: float = 1.0
    w_cross_post: float | None = 1.0
    w_iso: float = 1.0
    w_iso_ll_gen: float | None = 1.0
    w_iso_bilat: float | None = 1.0
    w_iso_slate: float | None = 1.0
    w_an: float = 6.0
    alpha_prior: float = 0.15
    prior_margin_scale: float = 0.0

    def effective_w_cross_post(self) -> float:
        return float(self.w_cross if self.w_cross_post is None else self.w_cross_post)

    def has_iso_component_weights(self) -> bool:
        return (
            self.w_iso_ll_gen is not None
            or self.w_iso_bilat is not None
            or self.w_iso_slate is not None
        )

    def effective_iso_weights(self) -> tuple[float, float, float]:
        return (
            float(self.w_iso if self.w_iso_ll_gen is None else self.w_iso_ll_gen),
            float(self.w_iso if self.w_iso_bilat is None else self.w_iso_bilat),
            float(self.w_iso if self.w_iso_slate is None else self.w_iso_slate),
        )

    @classmethod
    def from_pipeline_config(cls, cfg: PipelineConfig) -> FusionWeights:
        return cls(
            w_bag=float(cfg.w_bag),
            w_cross=float(cfg.w_cross),
            w_cross_post=None if cfg.w_cross_post is None else float(cfg.w_cross_post),
            w_iso=float(cfg.w_iso),
            w_iso_ll_gen=None if cfg.w_iso_ll_gen is None else float(cfg.w_iso_ll_gen),
            w_iso_bilat=None if cfg.w_iso_bilat is None else float(cfg.w_iso_bilat),
            w_iso_slate=None if cfg.w_iso_slate is None else float(cfg.w_iso_slate),
            w_an=float(cfg.w_an),
            alpha_prior=float(cfg.alpha_prior),
            prior_margin_scale=float(cfg.prior_margin_scale),
        )

    def to_pipeline_config(self, base: PipelineConfig | None = None) -> PipelineConfig:
        cfg = PipelineConfig(stage1_kind="bag", use_isophys=True, use_analog=True) if base is None else base
        return replace(
            cfg,
            w_bag=float(self.w_bag),
            w_cross=float(self.w_cross),
            w_cross_post=None if self.w_cross_post is None else float(self.w_cross_post),
            w_iso=float(self.w_iso),
            w_iso_ll_gen=None if self.w_iso_ll_gen is None else float(self.w_iso_ll_gen),
            w_iso_bilat=None if self.w_iso_bilat is None else float(self.w_iso_bilat),
            w_iso_slate=None if self.w_iso_slate is None else float(self.w_iso_slate),
            w_an=float(self.w_an),
            alpha_prior=float(self.alpha_prior),
            prior_margin_scale=float(self.prior_margin_scale),
        )

    def to_dict(self) -> dict[str, float | None]:
        return {
            "w_bag": float(self.w_bag),
            "w_cross": float(self.w_cross),
            "w_cross_post": None if self.w_cross_post is None else float(self.w_cross_post),
            "w_iso": float(self.w_iso),
            "w_iso_ll_gen": None if self.w_iso_ll_gen is None else float(self.w_iso_ll_gen),
            "w_iso_bilat": None if self.w_iso_bilat is None else float(self.w_iso_bilat),
            "w_iso_slate": None if self.w_iso_slate is None else float(self.w_iso_slate),
            "w_an": float(self.w_an),
            "alpha_prior": float(self.alpha_prior),
            "prior_margin_scale": float(self.prior_margin_scale),
        }

    def to_stage_release_overrides(self) -> dict[str, float]:
        w_ll, w_bil, w_sl = self.effective_iso_weights()
        return {
            "w_bag": round(float(self.w_bag), 6),
            "w_cross_post": round(self.effective_w_cross_post(), 6),
            "w_iso_ll_gen": round(w_ll, 6),
            "w_iso_bilat": round(w_bil, 6),
            "w_iso_slate": round(w_sl, 6),
            "w_an": round(float(self.w_an), 6),
            "alpha_prior": round(float(self.alpha_prior), 6),
            "prior_margin_scale": round(float(self.prior_margin_scale), 6),
        }

    def to_stage_release_flags(self) -> list[str]:
        ov = self.to_stage_release_overrides()
        flag_map = (
            ("--w-bag", ov["w_bag"]),
            ("--w-cross-post", ov["w_cross_post"]),
            ("--w-iso-ll-gen", ov["w_iso_ll_gen"]),
            ("--w-iso-bilat", ov["w_iso_bilat"]),
            ("--w-iso-slate", ov["w_iso_slate"]),
            ("--w-an", ov["w_an"]),
            ("--alpha-prior", ov["alpha_prior"]),
            ("--prior-margin-scale", ov["prior_margin_scale"]),
        )
        out: list[str] = []
        for flag, val in flag_map:
            out.append(flag)
            out.append(f"{val:.6g}")
        return out


@dataclass(frozen=True)
class PackedFusionDataset:
    n_rows: int
    max_k: int
    s1: np.ndarray
    cross: np.ndarray
    iso: np.ndarray
    iso_ll_gen: np.ndarray
    iso_bilat: np.ndarray
    iso_slate: np.ndarray
    an: np.ndarray
    prior: np.ndarray
    valid_mask: np.ndarray
    row_len: np.ndarray
    has_iso: np.ndarray
    has_iso_comp: np.ndarray
    has_an: np.ndarray
    truth_idx: np.ndarray
    c1_prob: np.ndarray
    molecule_ids: tuple[str, ...]
    truth_keys: tuple[str, ...]
    clusters: tuple[str, ...]
    benches: tuple[str, ...]
    strata: tuple[str, ...]
    cat_keys: tuple[tuple[str, ...], ...]
    dup_key_rows: tuple[int, ...]
    any_has_iso: bool
    all_has_iso: bool
    any_has_iso_comp: bool
    all_has_iso_comp: bool
    any_has_an: bool
    all_has_an: bool

    def any_iso_components(self) -> bool:
        return self.any_has_iso_comp


def slice_dataset(ds: PackedFusionDataset, row_idx: np.ndarray) -> PackedFusionDataset:
    idx = np.asarray(row_idx, dtype=np.int64)
    idx_list = idx.tolist()
    n_sub = len(idx_list)
    has_iso = np.ascontiguousarray(ds.has_iso[idx])
    has_iso_comp = np.ascontiguousarray(ds.has_iso_comp[idx])
    has_an = np.ascontiguousarray(ds.has_an[idx])
    dup_set = set(ds.dup_key_rows)
    sub_dup = tuple(li for li, gi in enumerate(idx_list) if gi in dup_set) if dup_set else ()
    return PackedFusionDataset(
        n_rows=n_sub,
        max_k=ds.max_k,
        s1=np.ascontiguousarray(ds.s1[idx]),
        cross=np.ascontiguousarray(ds.cross[idx]),
        iso=np.ascontiguousarray(ds.iso[idx]),
        iso_ll_gen=np.ascontiguousarray(ds.iso_ll_gen[idx]),
        iso_bilat=np.ascontiguousarray(ds.iso_bilat[idx]),
        iso_slate=np.ascontiguousarray(ds.iso_slate[idx]),
        an=np.ascontiguousarray(ds.an[idx]),
        prior=np.ascontiguousarray(ds.prior[idx]),
        valid_mask=np.ascontiguousarray(ds.valid_mask[idx]),
        row_len=np.ascontiguousarray(ds.row_len[idx]),
        has_iso=has_iso,
        has_iso_comp=has_iso_comp,
        has_an=has_an,
        truth_idx=np.ascontiguousarray(ds.truth_idx[idx]),
        c1_prob=np.ascontiguousarray(ds.c1_prob[idx]),
        molecule_ids=tuple(ds.molecule_ids[i] for i in idx_list),
        truth_keys=tuple(ds.truth_keys[i] for i in idx_list),
        clusters=tuple(ds.clusters[i] for i in idx_list),
        benches=tuple(ds.benches[i] for i in idx_list),
        strata=tuple(ds.strata[i] for i in idx_list),
        cat_keys=tuple(ds.cat_keys[i] for i in idx_list),
        dup_key_rows=sub_dup,
        any_has_iso=bool(np.any(has_iso)) if n_sub > 0 else False,
        all_has_iso=bool(np.all(has_iso)) if n_sub > 0 else False,
        any_has_iso_comp=bool(np.any(has_iso_comp)) if n_sub > 0 else False,
        all_has_iso_comp=bool(np.all(has_iso_comp)) if n_sub > 0 else False,
        any_has_an=bool(np.any(has_an)) if n_sub > 0 else False,
        all_has_an=bool(np.all(has_an)) if n_sub > 0 else False,
    )


def _dedup_spec_margin(
    spec_sc: np.ndarray,
    cat_keys: Sequence[str] | None,
) -> tuple[float, bool]:
    n_c = len(spec_sc)
    if n_c < 2:
        return 0.0, False
    vals = spec_sc
    if cat_keys is not None and len(cat_keys) == n_c:
        best_by_k: dict[str, float] = {}
        for k_c, s_c in zip(cat_keys, spec_sc.tolist(), strict=True):
            if not k_c or not math.isfinite(s_c):
                continue
            prev = best_by_k.get(k_c)
            if prev is None or s_c > prev:
                best_by_k[k_c] = s_c
        if best_by_k:
            vals = np.fromiter(best_by_k.values(), dtype=np.float64, count=len(best_by_k))
    vals = vals[np.isfinite(vals)]
    if len(vals) < 2:
        return 0.0, False
    top2 = np.partition(vals, -2)[-2:]
    spec_margin = float(max(top2[0], top2[1]) - min(top2[0], top2[1]))
    if not math.isfinite(spec_margin) or spec_margin < 0.0:
        spec_margin = 0.0
    return spec_margin, True


def score_single_row(
    weights: FusionWeights,
    s1: np.ndarray,
    cross: np.ndarray,
    prior: np.ndarray,
    iso: np.ndarray,
    an: np.ndarray,
    *,
    has_iso: bool,
    has_an: bool = True,
    iso_ll_gen: np.ndarray | None = None,
    iso_bilat: np.ndarray | None = None,
    iso_slate: np.ndarray | None = None,
    cat_keys: Sequence[str] | None = None,
) -> np.ndarray:
    s1_a = np.asarray(s1, dtype=np.float64)
    n_c = len(s1_a)
    if n_c == 0:
        return np.zeros(0, dtype=np.float64)
    cross_a = np.asarray(cross, dtype=np.float64)
    prior_a = np.asarray(prior, dtype=np.float64)
    iso_a = np.asarray(iso, dtype=np.float64)
    an_a = np.asarray(an, dtype=np.float64)
    eff_wx = weights.effective_w_cross_post() if has_iso else float(weights.w_cross)
    base = s1_a + eff_wx * cross_a
    if not weights.has_iso_component_weights() and weights.prior_margin_scale == 0.0:
        sc = float(weights.w_bag) * base + float(weights.alpha_prior) * prior_a
        if has_iso:
            sc = sc + float(weights.w_iso) * iso_a
        if has_an:
            sc = sc + float(weights.w_an) * an_a
        return sc
    spec_sc = float(weights.w_bag) * base
    if has_iso:
        has_ll = iso_ll_gen is not None and len(iso_ll_gen) == n_c
        has_bil = iso_bilat is not None and len(iso_bilat) == n_c
        has_sl = iso_slate is not None and len(iso_slate) == n_c
        ll_a = np.asarray(iso_ll_gen, dtype=np.float64) if has_ll else None
        bil_a = np.asarray(iso_bilat, dtype=np.float64) if has_bil else None
        sl_a = np.asarray(iso_slate, dtype=np.float64) if has_sl else None
        has_nonzero_comp = (
            (ll_a is not None and bool(np.any(ll_a != 0.0)))
            or (bil_a is not None and bool(np.any(bil_a != 0.0)))
            or (sl_a is not None and bool(np.any(sl_a != 0.0)))
        )
        if weights.has_iso_component_weights() and (has_ll or has_bil or has_sl) and (
            has_nonzero_comp or not bool(np.any(iso_a != 0.0))
        ):
            w_ll, w_bil, w_sl = weights.effective_iso_weights()
            if w_ll == 0.0 and w_bil == 0.0 and w_sl == 0.0:
                iso_term = np.zeros(n_c, dtype=np.float64)
            else:
                z = np.zeros(n_c, dtype=np.float64)
                iso_term = (
                    w_ll * (ll_a if ll_a is not None else z)
                    + w_bil * (bil_a if bil_a is not None else z)
                    + w_sl * (sl_a if sl_a is not None else z)
                )
        else:
            iso_term = float(weights.w_iso) * iso_a
        spec_sc = spec_sc + iso_term
    if has_an:
        spec_sc = spec_sc + float(weights.w_an) * an_a
    eff_alpha = float(weights.alpha_prior)
    if weights.prior_margin_scale > 0.0 and eff_alpha != 0.0 and n_c >= 2:
        spec_margin, ok = _dedup_spec_margin(spec_sc, cat_keys)
        if ok:
            eff_alpha = eff_alpha / (1.0 + spec_margin / float(weights.prior_margin_scale))
    return spec_sc + eff_alpha * prior_a


def pack_oof_frames(
    bench_frames: Sequence[tuple[str, pl.DataFrame]],
) -> PackedFusionDataset:
    rows_s1: list[list[float]] = []
    rows_cross: list[list[float]] = []
    rows_iso: list[list[float]] = []
    rows_ll: list[list[float]] = []
    rows_bil: list[list[float]] = []
    rows_sl: list[list[float]] = []
    rows_an: list[list[float]] = []
    rows_prior: list[list[float]] = []
    row_lens: list[int] = []
    has_iso_l: list[bool] = []
    has_iso_comp_l: list[bool] = []
    has_an_l: list[bool] = []
    truth_idx_l: list[int] = []
    c1_prob_l: list[float] = []
    mids_l: list[str] = []
    tkeys_l: list[str] = []
    clusters_l: list[str] = []
    benches_l: list[str] = []
    strata_l: list[str] = []
    cat_keys_l: list[tuple[str, ...]] = []
    dup_key_rows_l: list[int] = []

    for bench, df in bench_frames:
        if df.is_empty():
            continue
        cols = set(df.columns)
        n = df.height
        mid_col = df["molecule_id"].cast(pl.String).fill_null("").to_list() if "molecule_id" in cols else [str(i) for i in range(n)]
        tkey_col = df["truth_key"].cast(pl.String).fill_null("").to_list() if "truth_key" in cols else [""] * n
        clu_col = df["cluster"].cast(pl.String).fill_null("").to_list() if "cluster" in cols else [""] * n
        strat_col = df["stratum"].cast(pl.String).fill_null("").to_list() if "stratum" in cols else ["c2"] * n
        c1_col = df["c1_prob"].to_list() if "c1_prob" in cols else [0.0] * n
        iso_flag_col = df["has_iso"].to_list() if "has_iso" in cols else [False] * n

        keys_col = df["cat_keys"].to_list() if "cat_keys" in cols else [[] for _ in range(n)]
        s1_col = df["cat_s1"].to_list() if "cat_s1" in cols else [None] * n
        cross_col = df["cat_cross"].to_list() if "cat_cross" in cols else [None] * n
        iso_col = df["cat_iso"].to_list() if "cat_iso" in cols else [None] * n
        ll_col = df["cat_iso_ll_gen"].to_list() if "cat_iso_ll_gen" in cols else [None] * n
        bil_col = df["cat_iso_bilat"].to_list() if "cat_iso_bilat" in cols else [None] * n
        sl_col = df["cat_iso_slate"].to_list() if "cat_iso_slate" in cols else [None] * n
        an_col = df["cat_an"].to_list() if "cat_an" in cols else [None] * n
        prior_col = df["cat_prior"].to_list() if "cat_prior" in cols else [None] * n

        for i in range(n):
            row_idx = len(mids_l)
            mid = str(mid_col[i] or f"row_{row_idx}")
            tk = str(tkey_col[i] or "")
            clu = str(clu_col[i] or "") or mid
            st = canonical_stratum(strat_col[i])
            keys_i = _to_str_list(keys_col[i])
            k_len = len(keys_i)
            s1_i = _to_float_list(s1_col[i], k_len)
            cr_i = _to_float_list(cross_col[i], k_len)
            iso_i = _to_float_list(iso_col[i], k_len)
            ll_i = _to_float_list(ll_col[i], k_len)
            bil_i = _to_float_list(bil_col[i], k_len)
            sl_i = _to_float_list(sl_col[i], k_len)
            an_i = _to_float_list(an_col[i], k_len)
            pr_i = _to_float_list(prior_col[i], k_len)

            has_iso_v = bool(iso_flag_col[i]) if iso_flag_col[i] is not None else False
            has_comp_nonzero = (
                any(v != 0.0 for v in ll_i)
                or any(v != 0.0 for v in bil_i)
                or any(v != 0.0 for v in sl_i)
            )
            has_iso_nonzero = any(v != 0.0 for v in iso_i)
            has_comp_v = bool(
                has_iso_v
                and k_len > 0
                and (
                    has_comp_nonzero
                    or (
                        not has_iso_nonzero
                        and ("cat_iso_ll_gen" in cols or "cat_iso_bilat" in cols or "cat_iso_slate" in cols)
                    )
                )
            )
            has_an_v = any(v != 0.0 for v in an_i)

            t_idx = -1
            if tk and k_len > 0:
                for pos, ck in enumerate(keys_i):
                    if ck == tk:
                        t_idx = pos
                        break

            seen_k: set[str] = set()
            has_dup_or_empty = False
            for ck in keys_i:
                if not ck or ck in seen_k:
                    has_dup_or_empty = True
                    break
                seen_k.add(ck)
            if has_dup_or_empty:
                dup_key_rows_l.append(row_idx)

            rows_s1.append(s1_i)
            rows_cross.append(cr_i)
            rows_iso.append(iso_i)
            rows_ll.append(ll_i)
            rows_bil.append(bil_i)
            rows_sl.append(sl_i)
            rows_an.append(an_i)
            rows_prior.append(pr_i)
            row_lens.append(k_len)
            has_iso_l.append(has_iso_v)
            has_iso_comp_l.append(has_comp_v)
            has_an_l.append(has_an_v)
            truth_idx_l.append(t_idx)
            c1_prob_l.append(_safe_float(c1_col[i], 0.0))
            mids_l.append(mid)
            tkeys_l.append(tk)
            clusters_l.append(clu)
            benches_l.append(bench)
            strata_l.append(st)
            cat_keys_l.append(tuple(keys_i))

    n_rows = len(mids_l)
    max_k = max(row_lens, default=0)
    s1_mat = np.zeros((n_rows, max_k), dtype=np.float64)
    cross_mat = np.zeros((n_rows, max_k), dtype=np.float64)
    iso_mat = np.zeros((n_rows, max_k), dtype=np.float64)
    ll_mat = np.zeros((n_rows, max_k), dtype=np.float64)
    bil_mat = np.zeros((n_rows, max_k), dtype=np.float64)
    sl_mat = np.zeros((n_rows, max_k), dtype=np.float64)
    an_mat = np.zeros((n_rows, max_k), dtype=np.float64)
    prior_mat = np.zeros((n_rows, max_k), dtype=np.float64)
    valid_mat = np.zeros((n_rows, max_k), dtype=np.bool_)

    for i in range(n_rows):
        k_i = row_lens[i]
        if k_i <= 0:
            continue
        s1_mat[i, :k_i] = rows_s1[i]
        cross_mat[i, :k_i] = rows_cross[i]
        iso_mat[i, :k_i] = rows_iso[i]
        ll_mat[i, :k_i] = rows_ll[i]
        bil_mat[i, :k_i] = rows_bil[i]
        sl_mat[i, :k_i] = rows_sl[i]
        an_mat[i, :k_i] = rows_an[i]
        prior_mat[i, :k_i] = rows_prior[i]
        valid_mat[i, :k_i] = True

    has_iso_arr = np.asarray(has_iso_l, dtype=np.bool_)
    has_iso_comp_arr = np.asarray(has_iso_comp_l, dtype=np.bool_)
    has_an_arr = np.asarray(has_an_l, dtype=np.bool_)
    return PackedFusionDataset(
        n_rows=n_rows,
        max_k=max_k,
        s1=s1_mat,
        cross=cross_mat,
        iso=iso_mat,
        iso_ll_gen=ll_mat,
        iso_bilat=bil_mat,
        iso_slate=sl_mat,
        an=an_mat,
        prior=prior_mat,
        valid_mask=valid_mat,
        row_len=np.asarray(row_lens, dtype=np.int32),
        has_iso=has_iso_arr,
        has_iso_comp=has_iso_comp_arr,
        has_an=has_an_arr,
        truth_idx=np.asarray(truth_idx_l, dtype=np.int32),
        c1_prob=np.asarray(c1_prob_l, dtype=np.float64),
        molecule_ids=tuple(mids_l),
        truth_keys=tuple(tkeys_l),
        clusters=tuple(clusters_l),
        benches=tuple(benches_l),
        strata=tuple(strata_l),
        cat_keys=tuple(cat_keys_l),
        dup_key_rows=tuple(dup_key_rows_l),
        any_has_iso=bool(np.any(has_iso_arr)) if n_rows > 0 else False,
        all_has_iso=bool(np.all(has_iso_arr)) if n_rows > 0 else False,
        any_has_iso_comp=bool(np.any(has_iso_comp_arr)) if n_rows > 0 else False,
        all_has_iso_comp=bool(np.all(has_iso_comp_arr)) if n_rows > 0 else False,
        any_has_an=bool(np.any(has_an_arr)) if n_rows > 0 else False,
        all_has_an=bool(np.all(has_an_arr)) if n_rows > 0 else False,
    )


def load_oof_dataset(
    *,
    panel_paths: Sequence[Path] = (),
    c2_paths: Sequence[Path] = (),
    ext_paths: Sequence[Path] = (),
) -> PackedFusionDataset:
    frames: list[tuple[str, pl.DataFrame]] = []
    for bench, paths in (("panel", panel_paths), ("c2", c2_paths), ("ext", ext_paths)):
        for p in paths:
            path = Path(p)
            if not path.is_file():
                raise FileNotFoundError(f"missing c3_oof parquet for {bench}: {path}")
            frames.append((bench, pl.read_parquet(path)))
    if not frames:
        raise ValueError("at least one of --panel, --c2, or --ext must be provided")
    return pack_oof_frames(frames)


def _score_contiguous(
    ds: PackedFusionDataset,
    weights: FusionWeights,
    buf_a: np.ndarray | None = None,
    buf_b: np.ndarray | None = None,
    buf_c: np.ndarray | None = None,
) -> np.ndarray:
    n_rows = ds.n_rows
    max_k = ds.max_k
    if n_rows == 0 or max_k == 0:
        return np.zeros((n_rows, max_k), dtype=np.float64)

    spec_sc = np.empty((n_rows, max_k), dtype=np.float64) if buf_a is None else buf_a
    tmp = np.empty((n_rows, max_k), dtype=np.float64) if buf_b is None else buf_b
    tmp2 = np.empty((n_rows, max_k), dtype=np.float64) if buf_c is None else buf_c

    eff_wx_post = weights.effective_w_cross_post()
    if ds.all_has_iso:
        np.multiply(ds.cross, eff_wx_post, out=spec_sc)
    elif not ds.any_has_iso:
        np.multiply(ds.cross, float(weights.w_cross), out=spec_sc)
    else:
        eff_wx = np.where(ds.has_iso, eff_wx_post, float(weights.w_cross))
        np.multiply(ds.cross, eff_wx[:, None], out=spec_sc)
    np.add(ds.s1, spec_sc, out=spec_sc)

    use_comp_weights = weights.has_iso_component_weights()
    pms = float(weights.prior_margin_scale)
    alpha = float(weights.alpha_prior)
    w_bag = float(weights.w_bag)
    w_iso = float(weights.w_iso)
    w_an = float(weights.w_an)

    np.multiply(spec_sc, w_bag, out=spec_sc)

    if not use_comp_weights and pms == 0.0:
        np.multiply(ds.prior, alpha, out=tmp)
        np.add(spec_sc, tmp, out=spec_sc)
        if ds.any_has_iso:
            np.multiply(ds.iso, w_iso, out=tmp)
            if ds.all_has_iso:
                np.add(spec_sc, tmp, out=spec_sc)
            else:
                np.add(spec_sc, tmp, out=spec_sc, where=ds.has_iso[:, None])
        if ds.any_has_an:
            np.multiply(ds.an, w_an, out=tmp)
            if ds.all_has_an:
                np.add(spec_sc, tmp, out=spec_sc)
            else:
                np.add(spec_sc, tmp, out=spec_sc, where=ds.has_an[:, None])
        return spec_sc

    if ds.any_has_iso:
        if use_comp_weights:
            w_ll, w_bil, w_sl = weights.effective_iso_weights()
            if w_ll == 0.0 and w_bil == 0.0 and w_sl == 0.0:
                tmp.fill(0.0)
            else:
                np.multiply(ds.iso_ll_gen, w_ll, out=tmp)
                np.multiply(ds.iso_bilat, w_bil, out=tmp2)
                np.add(tmp, tmp2, out=tmp)
                np.multiply(ds.iso_slate, w_sl, out=tmp2)
                np.add(tmp, tmp2, out=tmp)
            if not ds.all_has_iso_comp:
                np.multiply(ds.iso, w_iso, out=tmp2)
                np.copyto(tmp, tmp2, where=~ds.has_iso_comp[:, None])
        else:
            np.multiply(ds.iso, w_iso, out=tmp)
        if ds.all_has_iso:
            np.add(spec_sc, tmp, out=spec_sc)
        else:
            np.add(spec_sc, tmp, out=spec_sc, where=ds.has_iso[:, None])

    if ds.any_has_an:
        np.multiply(ds.an, w_an, out=tmp)
        if ds.all_has_an:
            np.add(spec_sc, tmp, out=spec_sc)
        else:
            np.add(spec_sc, tmp, out=spec_sc, where=ds.has_an[:, None])

    if pms > 0.0 and alpha != 0.0 and max_k >= 2:
        fin_valid = ds.valid_mask & np.isfinite(spec_sc)
        n_fin = np.sum(fin_valid, axis=1)
        ok = (n_fin >= 2) & (ds.row_len >= 2)
        np.copyto(tmp, spec_sc)
        tmp[~fin_valid] = -np.inf
        row_arange = np.arange(n_rows, dtype=np.int64)
        top1_idx = np.argmax(tmp, axis=1)
        top1 = tmp[row_arange, top1_idx]
        tmp[row_arange, top1_idx] = -np.inf
        top2 = np.max(tmp, axis=1)
        hi = np.where(ok, top1, 0.0)
        lo = np.where(ok, top2, 0.0)
        margin = hi - lo
        clean_margin = np.where(ok & np.isfinite(margin) & (margin >= 0.0), margin, 0.0)
        eff_alpha = np.where(ok, alpha / (1.0 + clean_margin / pms), alpha)
        if ds.dup_key_rows:
            for gi in ds.dup_key_rows:
                k_i = int(ds.row_len[gi])
                if k_i >= 2:
                    m_v, m_ok = _dedup_spec_margin(spec_sc[gi, :k_i], ds.cat_keys[gi])
                    eff_alpha[gi] = alpha / (1.0 + m_v / pms) if m_ok else alpha
        np.multiply(ds.prior, eff_alpha[:, None], out=tmp)
        np.add(spec_sc, tmp, out=spec_sc)
        return spec_sc

    np.multiply(ds.prior, alpha, out=tmp)
    np.add(spec_sc, tmp, out=spec_sc)
    return spec_sc


def score_dataset(
    ds: PackedFusionDataset,
    weights: FusionWeights,
    row_idx: np.ndarray | None = None,
) -> np.ndarray:
    sub_ds = ds if row_idx is None else slice_dataset(ds, row_idx)
    return _score_contiguous(sub_ds, weights)


def compute_rank_metrics(
    ds: PackedFusionDataset,
    scores: np.ndarray,
    row_idx: np.ndarray | None = None,
    *,
    max_rank: int = MAX_RANK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sub_ds = ds if row_idx is None else slice_dataset(ds, row_idx)
    n_sel = scores.shape[0]
    if n_sel == 0:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )

    ranks = np.full(n_sel, -1, dtype=np.int32)
    rr = np.zeros(n_sel, dtype=np.float64)
    top1 = np.zeros(n_sel, dtype=np.float64)
    hit_k = np.zeros(n_sel, dtype=np.float64)

    if sub_ds.max_k == 0:
        return ranks, rr, top1, hit_k

    has_truth = sub_ds.truth_idx >= 0
    if np.any(has_truth):
        sel_rows = np.flatnonzero(has_truth)
        t_cols = sub_ds.truth_idx[sel_rows]
        t_scores = scores[sel_rows, t_cols]
        sub_scores = scores[sel_rows]
        sub_valid = sub_ds.valid_mask[sel_rows]
        col_grid = np.arange(sub_ds.max_k, dtype=np.int32)[None, :]
        t_is_nan = np.isnan(t_scores)
        s_is_nan = np.isnan(sub_scores)
        better_fin = (sub_scores > t_scores[:, None]) | (
            (sub_scores == t_scores[:, None]) & (col_grid < t_cols[:, None])
        )
        better_nan = (~s_is_nan) | (s_is_nan & (col_grid < t_cols[:, None]))
        better = sub_valid & np.where(t_is_nan[:, None], better_nan, better_fin)
        r_vals = np.sum(better, axis=1, dtype=np.int32)
        ranks[sel_rows] = r_vals
        in_top = r_vals < int(max_rank)
        rr[sel_rows] = np.where(in_top, 1.0 / (r_vals.astype(np.float64) + 1.0), 0.0)
        top1[sel_rows] = (r_vals == 0).astype(np.float64)
        hit_k[sel_rows] = in_top.astype(np.float64)

    if sub_ds.dup_key_rows:
        for gi in sub_ds.dup_key_rows:
            tk = sub_ds.truth_keys[gi]
            k_i = int(sub_ds.row_len[gi])
            if not tk or k_i <= 0:
                ranks[gi] = -1
                rr[gi] = 0.0
                top1[gi] = 0.0
                hit_k[gi] = 0.0
                continue
            sc_i = scores[gi, :k_i]
            ord_i = np.argsort(-sc_i, kind="stable")
            keys_i = sub_ds.cat_keys[gi]
            seen: set[str] = set()
            r_found = -1
            cur_rank = 0
            for pos in ord_i.tolist():
                ck = keys_i[pos]
                if not ck or ck in seen:
                    continue
                seen.add(ck)
                if ck == tk:
                    r_found = cur_rank
                    break
                cur_rank += 1
            ranks[gi] = r_found
            if 0 <= r_found < int(max_rank):
                rr[gi] = 1.0 / (r_found + 1.0)
                top1[gi] = 1.0 if r_found == 0 else 0.0
                hit_k[gi] = 1.0
            else:
                rr[gi] = 0.0
                top1[gi] = 0.0
                hit_k[gi] = 0.0

    return ranks, rr, top1, hit_k


def cluster_fold_id(cluster: str, n_folds: int = DEFAULT_N_FOLDS) -> int:
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    digest = hashlib.blake2b(str(cluster).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % int(n_folds)


def assign_cluster_folds(clusters: Sequence[str], n_folds: int = DEFAULT_N_FOLDS) -> np.ndarray:
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    return np.fromiter(
        (cluster_fold_id(c, n_folds) for c in clusters),
        dtype=np.int64,
        count=len(clusters),
    )


def verify_zero_cluster_overlap(clusters: Sequence[str], fold_ids: np.ndarray) -> None:
    if len(clusters) != len(fold_ids):
        raise ValueError(f"clusters length {len(clusters)} != fold_ids length {len(fold_ids)}")
    seen: dict[str, int] = {}
    for clu, fid in zip(clusters, fold_ids.tolist(), strict=True):
        prev = seen.get(clu)
        if prev is not None and prev != fid:
            raise ValueError(f"cluster {clu!r} split across folds {prev} and {fid}")
        seen[clu] = fid


@dataclass(frozen=True)
class ObjectiveSpec:
    term_names: tuple[str, ...]
    term_weights: np.ndarray
    term_local_indices: tuple[np.ndarray, ...]
    row_weights: np.ndarray


def build_objective_spec(
    ds: PackedFusionDataset,
    row_idx: np.ndarray,
    objective_weights: Mapping[str, float] | None = None,
) -> ObjectiveSpec:
    raw_w = dict(DEFAULT_OBJECTIVE_WEIGHTS if objective_weights is None else objective_weights)
    benches_sub = [ds.benches[i] for i in row_idx.tolist()]
    strata_sub = [ds.strata[i] for i in row_idx.tolist()]

    term_names: list[str] = []
    term_w_list: list[float] = []
    term_idx_list: list[np.ndarray] = []

    has_panel_fine = False
    for name, w in raw_w.items():
        if float(w) <= 0.0:
            continue
        if name.startswith("bench:"):
            target_b = name.split(":", 1)[1]
            locs = np.fromiter(
                (k for k, b in enumerate(benches_sub) if b == target_b),
                dtype=np.int64,
            )
        elif name.startswith("panel:"):
            target_s = canonical_stratum(name.split(":", 1)[1])
            locs = np.fromiter(
                (k for k, (b, s) in enumerate(zip(benches_sub, strata_sub, strict=True)) if b == "panel" and s == target_s),
                dtype=np.int64,
            )
            if len(locs) > 0:
                has_panel_fine = True
        else:
            target_s = canonical_stratum(name)
            locs = np.fromiter(
                (k for k, s in enumerate(strata_sub) if s == target_s),
                dtype=np.int64,
            )
        if len(locs) > 0:
            term_names.append(name)
            term_w_list.append(float(w))
            term_idx_list.append(locs)

    if not has_panel_fine:
        panel_c2_locs = np.fromiter(
            (
                k
                for k, (b, s) in enumerate(zip(benches_sub, strata_sub, strict=True))
                if b == "panel" and not s.startswith("c3")
            ),
            dtype=np.int64,
        )
        if len(panel_c2_locs) > 0:
            panel_w = sum(float(v) for k, v in raw_w.items() if k.startswith("panel:") and float(v) > 0.0)
            term_names.append("bench:panel")
            term_w_list.append(panel_w if panel_w > 0.0 else 0.55)
            term_idx_list.append(panel_c2_locs)

    if not term_names and len(row_idx) > 0:
        term_names.append("all")
        term_w_list.append(1.0)
        term_idx_list.append(np.arange(len(row_idx), dtype=np.int64))

    w_arr = np.asarray(term_w_list, dtype=np.float64)
    w_sum = float(np.sum(w_arr))
    if w_sum > 0.0:
        w_arr = w_arr / w_sum

    row_weights = np.zeros(len(row_idx), dtype=np.float64)
    for w, locs in zip(w_arr.tolist(), term_idx_list, strict=True):
        if len(locs) > 0:
            row_weights[locs] += w / float(len(locs))

    return ObjectiveSpec(
        term_names=tuple(term_names),
        term_weights=w_arr,
        term_local_indices=tuple(term_idx_list),
        row_weights=row_weights,
    )


def eval_objective_spec(spec: ObjectiveSpec, per_row_vals: np.ndarray) -> float:
    if len(spec.row_weights) == 0:
        return 0.0
    return float(np.dot(spec.row_weights, per_row_vals))


def _group_stats(
    indices: Sequence[int],
    clusters: Sequence[str],
    rr: np.ndarray,
    top1: np.ndarray,
    hit25: np.ndarray,
) -> dict[str, int | float]:
    n = len(indices)
    if n == 0:
        return {"n": 0, "clusters": 0, "rr": 0.0, "top1": 0.0, "hit25": 0.0}
    idx_arr = np.asarray(indices, dtype=np.int64)
    n_clu = len({clusters[i] for i in indices})
    return {
        "n": int(n),
        "clusters": int(n_clu),
        "rr": float(np.mean(rr[idx_arr])),
        "top1": float(np.mean(top1[idx_arr])),
        "hit25": float(np.mean(hit25[idx_arr])),
    }


def _summarize_slice(
    ds: PackedFusionDataset,
    slice_idx: np.ndarray,
    rr: np.ndarray,
    top1: np.ndarray,
    hit25: np.ndarray,
    objective_weights: Mapping[str, float] | None,
) -> dict[str, object]:
    idx_list = slice_idx.tolist()
    spec = build_objective_spec(ds, slice_idx, objective_weights=objective_weights)
    comp_obj = eval_objective_spec(spec, rr[slice_idx]) if len(slice_idx) > 0 else 0.0

    benches_out: dict[str, dict[str, int | float]] = {}
    for b in VALID_BENCHES:
        b_idx = [i for i in idx_list if ds.benches[i] == b]
        if b_idx:
            benches_out[b] = _group_stats(b_idx, ds.clusters, rr, top1, hit25)

    panel_strata_out: dict[str, dict[str, int | float]] = {}
    panel_idx = [i for i in idx_list if ds.benches[i] == "panel"]
    if panel_idx:
        present_strata = {ds.strata[i] for i in panel_idx}
        ordered_strata = list(PANEL_STRATA) + sorted(present_strata - set(PANEL_STRATA))
        for st in ordered_strata:
            st_idx = [i for i in panel_idx if ds.strata[i] == st]
            if st_idx or st in PANEL_STRATA:
                panel_strata_out[st] = _group_stats(st_idx, ds.clusters, rr, top1, hit25)

    return {
        "overall": _group_stats(idx_list, ds.clusters, rr, top1, hit25),
        "composite_obj": float(comp_obj),
        "objective_terms": {
            name: round(float(w), 6)
            for name, w in zip(spec.term_names, spec.term_weights.tolist(), strict=True)
        },
        "benches": benches_out,
        "panel_strata": panel_strata_out,
    }


def summarize_metrics(
    ds: PackedFusionDataset,
    rr: np.ndarray,
    top1: np.ndarray,
    hit25: np.ndarray,
    *,
    objective_weights: Mapping[str, float] | None = None,
    c1_split_threshold: float = DEFAULT_C2_SPLIT_THRESHOLD,
) -> dict[str, object]:
    all_idx = np.arange(ds.n_rows, dtype=np.int64)
    c2_only_idx = np.flatnonzero(ds.c1_prob < float(c1_split_threshold))
    return {
        "all": _summarize_slice(ds, all_idx, rr, top1, hit25, objective_weights),
        "c2_only": _summarize_slice(ds, c2_only_idx, rr, top1, hit25, objective_weights),
    }


def evaluate_weights(
    ds: PackedFusionDataset,
    weights: FusionWeights,
    *,
    objective_weights: Mapping[str, float] | None = None,
    c1_split_threshold: float = DEFAULT_C2_SPLIT_THRESHOLD,
) -> tuple[dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    scores = score_dataset(ds, weights)
    _, rr, top1, hit25 = compute_rank_metrics(ds, scores)
    summary = summarize_metrics(
        ds,
        rr,
        top1,
        hit25,
        objective_weights=objective_weights,
        c1_split_threshold=c1_split_threshold,
    )
    return summary, rr, top1, hit25


def _pms_to_gamma(pms: float) -> float:
    return 0.0 if pms <= 0.0 else (1.0 / float(pms))


def _gamma_to_pms(gamma: float) -> float:
    if gamma <= 1e-4:
        return 0.0
    return 1.0 / float(gamma)


def _active_param_layout(
    train_ds: PackedFusionDataset,
    base: FusionWeights,
    *,
    fix_w_bag: bool,
    alpha_prior_max: float,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, bool]:
    if train_ds.n_rows == 0:
        return [], np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), False

    has_iso_any = train_ds.any_has_iso
    has_iso_comp_any = train_ds.any_has_iso_comp
    has_cross_any = bool(np.any(train_ds.cross != 0.0))
    has_an_any = train_ds.any_has_an
    has_prior_any = bool(np.any(train_ds.prior != 0.0))

    scale = max(float(base.w_bag), 0.25) / 0.25
    names: list[str] = []
    x0_l: list[float] = []
    lo_l: list[float] = []
    hi_l: list[float] = []

    if not fix_w_bag:
        names.append("w_bag")
        x0_l.append(max(0.0, float(base.w_bag)))
        lo_l.append(0.0)
        hi_l.append(max(4.0, 2.5 * float(base.w_bag)))

    if has_cross_any:
        if has_iso_any:
            wx0 = max(0.0, base.effective_w_cross_post())
            names.append("w_cross_post")
            x0_l.append(wx0)
            lo_l.append(0.0)
            hi_l.append(max(4.0, 2.5 * wx0))
        else:
            wx0 = max(0.0, float(base.w_cross))
            names.append("w_cross")
            x0_l.append(wx0)
            lo_l.append(0.0)
            hi_l.append(max(4.0, 2.5 * wx0))

    if has_iso_any:
        if has_iso_comp_any:
            w_ll0, w_bil0, w_sl0 = base.effective_iso_weights()
            comp_hi = max(6.0, 4.0 * scale)
            if bool(np.any(train_ds.iso_ll_gen != 0.0)):
                v0 = max(0.0, w_ll0)
                names.append("w_iso_ll_gen")
                x0_l.append(v0)
                lo_l.append(0.0)
                hi_l.append(max(comp_hi, 2.5 * v0))
            if bool(np.any(train_ds.iso_bilat != 0.0)):
                v0 = max(0.0, w_bil0)
                names.append("w_iso_bilat")
                x0_l.append(v0)
                lo_l.append(0.0)
                hi_l.append(max(comp_hi, 2.5 * v0))
            if bool(np.any(train_ds.iso_slate != 0.0)):
                v0 = max(0.0, w_sl0)
                names.append("w_iso_slate")
                x0_l.append(v0)
                lo_l.append(0.0)
                hi_l.append(max(comp_hi, 2.5 * v0))
        elif bool(np.any(train_ds.iso != 0.0)):
            v0 = max(0.0, float(base.w_iso))
            names.append("w_iso")
            x0_l.append(v0)
            lo_l.append(0.0)
            hi_l.append(max(6.0, 4.0 * scale, 2.5 * v0))

    if has_an_any:
        v0 = max(0.0, float(base.w_an))
        names.append("w_an")
        x0_l.append(v0)
        lo_l.append(0.0)
        hi_l.append(max(20.0 * scale, 2.5 * v0, 12.0))

    if has_prior_any:
        ap_hi = max(0.0, float(alpha_prior_max))
        v0 = min(max(0.0, float(base.alpha_prior)), ap_hi)
        names.append("alpha_prior")
        x0_l.append(v0)
        lo_l.append(0.0)
        hi_l.append(ap_hi)
        if ap_hi > 0.0:
            g0 = _pms_to_gamma(float(base.prior_margin_scale))
            g_hi = max(5.0, 2.0 * g0)
            names.append("inv_prior_margin_scale")
            x0_l.append(min(max(0.0, g0), g_hi))
            lo_l.append(0.0)
            hi_l.append(g_hi)

    return (
        names,
        np.asarray(x0_l, dtype=np.float64),
        np.asarray(lo_l, dtype=np.float64),
        np.asarray(hi_l, dtype=np.float64),
        has_iso_comp_any,
    )


def _vec_to_weights(
    vec: np.ndarray,
    names: Sequence[str],
    base: FusionWeights,
    *,
    use_iso_components: bool,
) -> FusionWeights:
    updates: dict[str, float | None] = {}
    if use_iso_components and not base.has_iso_component_weights():
        w_ll, w_bil, w_sl = base.effective_iso_weights()
        updates["w_iso_ll_gen"] = w_ll
        updates["w_iso_bilat"] = w_bil
        updates["w_iso_slate"] = w_sl
    for name, val in zip(names, vec.tolist(), strict=True):
        fv = max(0.0, float(val))
        if name == "inv_prior_margin_scale":
            updates["prior_margin_scale"] = _gamma_to_pms(fv)
        elif name == "w_iso":
            updates["w_iso"] = fv
            if not use_iso_components:
                updates["w_iso_ll_gen"] = None
                updates["w_iso_bilat"] = None
                updates["w_iso_slate"] = None
        else:
            updates[name] = fv
    return replace(base, **updates)


def _build_seed_bank(
    names: Sequence[str],
    x0: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> list[np.ndarray]:
    idx = {n: i for i, n in enumerate(names)}
    seeds: list[np.ndarray] = [x0.copy()]

    def _add(mod: Mapping[str, float]) -> None:
        v = x0.copy()
        for k, val in mod.items():
            if k in idx:
                j = idx[k]
                v[j] = min(max(float(val), float(lo[j])), float(hi[j]))
        seeds.append(v)

    _add({"alpha_prior": 0.0, "inv_prior_margin_scale": 0.0})
    _add({"alpha_prior": min(0.15, float(hi[idx["alpha_prior"]])) if "alpha_prior" in idx else 0.0, "inv_prior_margin_scale": 0.5})
    _add({"alpha_prior": min(0.30, float(hi[idx["alpha_prior"]])) if "alpha_prior" in idx else 0.0, "inv_prior_margin_scale": 1.0})
    _add({"w_iso_ll_gen": 2.0, "w_iso_bilat": 0.5, "w_iso_slate": 0.5})
    _add({"w_iso_ll_gen": 0.5, "w_iso_bilat": 2.0, "w_iso_slate": 0.5})
    _add({"w_iso_ll_gen": 0.5, "w_iso_bilat": 0.5, "w_iso_slate": 2.0})
    _add({"w_iso_ll_gen": 1.5, "w_iso_bilat": 1.5, "w_iso_slate": 0.0})
    _add({"w_cross_post": 0.0})
    _add({"w_cross_post": 2.0})
    if "w_an" in idx:
        _add({"w_an": 0.0})
        _add({"w_an": 0.5 * float(x0[idx["w_an"]]) + 1.0})
        _add({"w_an": min(float(hi[idx["w_an"]]), 2.0 * max(float(x0[idx["w_an"]]), 2.0))})

    unique_seeds: list[np.ndarray] = []
    for s in seeds:
        if not any(np.allclose(s, prev, rtol=0.0, atol=1e-9) for prev in unique_seeds):
            unique_seeds.append(s)
    return unique_seeds


def fit_fusion_weights(
    ds: PackedFusionDataset,
    train_idx: np.ndarray,
    base_weights: FusionWeights,
    *,
    fix_w_bag: bool = True,
    alpha_prior_max: float = DEFAULT_ALPHA_PRIOR_MAX,
    objective_weights: Mapping[str, float] | None = None,
) -> tuple[FusionWeights, dict[str, object]]:
    if len(train_idx) == 0:
        return base_weights, {"n_train": 0, "n_evals": 0, "train_obj_base": 0.0, "train_obj_best": 0.0}

    spec = build_objective_spec(ds, train_idx, objective_weights=objective_weights)
    active_local = np.flatnonzero((spec.row_weights > 0.0) & (ds.truth_idx[train_idx] >= 0))
    if len(active_local) == 0:
        return base_weights, {"n_train": int(len(train_idx)), "n_evals": 0, "train_obj_base": 0.0, "train_obj_best": 0.0}

    active_global = train_idx[active_local]
    row_w = np.ascontiguousarray(spec.row_weights[active_local], dtype=np.float64)
    train_ds = slice_dataset(ds, active_global)

    names, x0, lo, hi, use_iso_comp = _active_param_layout(
        train_ds,
        base_weights,
        fix_w_bag=fix_w_bag,
        alpha_prior_max=alpha_prior_max,
    )
    n_act = train_ds.n_rows
    max_k = train_ds.max_k
    buf_a = np.empty((n_act, max_k), dtype=np.float64)
    buf_b = np.empty((n_act, max_k), dtype=np.float64)
    buf_c = np.empty((n_act, max_k), dtype=np.float64)
    row_arange = np.arange(n_act, dtype=np.int64)
    t_cols = train_ds.truth_idx
    col_grid = np.arange(max_k, dtype=np.int32)[None, :]
    valid_mask = train_ds.valid_mask
    tie_mask = valid_mask & (col_grid < t_cols[:, None])
    other_valid_mask = valid_mask & (col_grid != t_cols[:, None])
    rr_lut = np.zeros(max_k + 1, dtype=np.float64)
    limit_k = min(MAX_RANK, max_k + 1)
    for r_i in range(limit_k):
        rr_lut[r_i] = 1.0 / float(r_i + 1)
    has_dup = bool(train_ds.dup_key_rows)

    def _fast_exact_obj(w: FusionWeights) -> float:
        sc = _score_contiguous(train_ds, w, buf_a=buf_a, buf_b=buf_b, buf_c=buf_c)
        if not has_dup:
            t_sc = sc[row_arange, t_cols][:, None]
            better = ((sc > t_sc) & valid_mask) | ((sc == t_sc) & tie_mask)
            r_vals = np.sum(better, axis=1)
            return float(np.dot(row_w, rr_lut[r_vals]))
        _, rr, _, _ = compute_rank_metrics(train_ds, sc)
        return float(np.dot(row_w, rr))

    def _fast_smooth_obj(w: FusionWeights, tau: float = 0.35) -> float:
        sc = _score_contiguous(train_ds, w, buf_a=buf_a, buf_b=buf_b, buf_c=buf_c)
        t_sc = sc[row_arange, t_cols][:, None]
        np.subtract(sc, t_sc, out=buf_b)
        np.multiply(buf_b, 1.0 / tau, out=buf_b)
        np.clip(buf_b, -30.0, 30.0, out=buf_b)
        np.negative(buf_b, out=buf_b)
        np.exp(buf_b, out=buf_b)
        np.add(buf_b, 1.0, out=buf_b)
        np.reciprocal(buf_b, out=buf_b)
        buf_b[~other_valid_mask] = 0.0
        soft_rank = np.sum(buf_b, axis=1)
        soft_rr = 1.0 / (1.0 + soft_rank)
        return float(np.dot(row_w, soft_rr))

    if not names:
        obj0 = _fast_exact_obj(base_weights)
        return base_weights, {"n_train": int(len(train_idx)), "n_evals": 1, "train_obj_base": obj0, "train_obj_best": obj0}

    spans = np.maximum(hi - lo, 1e-6)
    n_evals = 0

    def _clamp(v: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(v, dtype=np.float64), lo, hi)

    def _eval_exact(v: np.ndarray) -> tuple[float, float, np.ndarray]:
        nonlocal n_evals
        xc = _clamp(v)
        w = _vec_to_weights(xc, names, base_weights, use_iso_components=use_iso_comp)
        obj = _fast_exact_obj(w)
        reg = 1e-7 * float(np.sum(((xc - x0) / spans) ** 2))
        n_evals += 1
        return obj, obj - reg, xc

    def _eval_smooth(v: np.ndarray) -> float:
        xc = _clamp(v)
        w = _vec_to_weights(xc, names, base_weights, use_iso_components=use_iso_comp)
        obj = _fast_smooth_obj(w)
        reg = 1e-5 * float(np.sum(((xc - x0) / spans) ** 2))
        return -(obj - reg)

    base_exact_obj, base_pen_obj, x_best = _eval_exact(x0)
    best_exact_obj = base_exact_obj
    best_pen_obj = base_pen_obj

    def _consider(v: np.ndarray) -> tuple[float, float, np.ndarray]:
        nonlocal best_exact_obj, best_pen_obj, x_best
        obj, pen_obj, xc = _eval_exact(v)
        if (obj > best_exact_obj + 1e-12) or (abs(obj - best_exact_obj) <= 1e-12 and pen_obj > best_pen_obj):
            best_exact_obj = obj
            best_pen_obj = pen_obj
            x_best = xc.copy()
        return obj, pen_obj, xc

    seeds = _build_seed_bank(names, x0, lo, hi)
    scored_seeds: list[tuple[float, np.ndarray]] = []
    for sv in seeds:
        _, pen_s, xc = _consider(sv)
        scored_seeds.append((pen_s, xc))
    scored_seeds.sort(key=lambda t: -t[0])

    bounds_list = list(zip(lo.tolist(), hi.tolist(), strict=True))
    res_sm = minimize(
        _eval_smooth,
        scored_seeds[0][1].copy(),
        method="Powell",
        bounds=bounds_list,
        options={"maxfev": 120, "xtol": 2e-2, "ftol": 1e-4},
    )
    _, pen_sm, xc_sm = _consider(res_sm.x)

    candidates_for_coord = sorted([scored_seeds[0], (pen_sm, xc_sm)], key=lambda t: -t[0])
    coord_starts: list[np.ndarray] = [candidates_for_coord[0][1].copy()]
    if (
        len(candidates_for_coord) > 1
        and not np.allclose(candidates_for_coord[1][1], coord_starts[0], rtol=0.0, atol=1e-2)
        and candidates_for_coord[1][0] >= candidates_for_coord[0][0] - 0.02
    ):
        coord_starts.append(candidates_for_coord[1][1].copy())

    for start_v in coord_starts:
        cur_x = start_v.copy()
        _, cur_pen, cur_x = _consider(cur_x)
        for pass_idx, frac in enumerate((0.5, 0.18, 0.05)):
            improved_pass = False
            for j in range(len(names)):
                lo_j = float(lo[j])
                hi_j = float(hi[j])
                span_j = hi_j - lo_j
                if span_j <= 1e-9:
                    continue
                if pass_idx == 0:
                    grid = np.linspace(lo_j, hi_j, 9, dtype=np.float64).tolist()
                    grid.extend([cur_x[j] - 0.12 * span_j, cur_x[j] + 0.12 * span_j])
                else:
                    delta = frac * span_j
                    grid = np.linspace(
                        max(lo_j, cur_x[j] - delta),
                        min(hi_j, cur_x[j] + delta),
                        7,
                        dtype=np.float64,
                    ).tolist()
                best_j_val = float(cur_x[j])
                best_j_pen = cur_pen
                for gval in grid:
                    gv = min(max(float(gval), lo_j), hi_j)
                    if abs(gv - cur_x[j]) <= 1e-9:
                        continue
                    trial = cur_x.copy()
                    trial[j] = gv
                    _, pen_t, xc_t = _consider(trial)
                    if pen_t > best_j_pen + 1e-12:
                        best_j_pen = pen_t
                        best_j_val = float(xc_t[j])
                        improved_pass = True
                cur_x[j] = best_j_val
                cur_pen = best_j_pen
            if pass_idx > 0 and not improved_pass:
                break

    def _neg_exact(v: np.ndarray) -> float:
        _, pen_v, _ = _consider(v)
        return -pen_v

    minimize(
        _neg_exact,
        x_best.copy(),
        method="Powell",
        bounds=bounds_list,
        options={"maxfev": 120, "xtol": 1e-2, "ftol": 1e-5},
    )

    init_simplex = np.zeros((len(names) + 1, len(names)), dtype=np.float64)
    init_simplex[0] = x_best
    for j in range(len(names)):
        row = x_best.copy()
        step = 0.08 * spans[j]
        if row[j] + step <= hi[j]:
            row[j] += step
        else:
            row[j] = max(lo[j], row[j] - step)
        init_simplex[j + 1] = row

    minimize(
        _neg_exact,
        x_best.copy(),
        method="Nelder-Mead",
        options={"initial_simplex": init_simplex, "maxfev": 120, "xatol": 1e-3, "fatol": 1e-5},
    )

    best_w = _vec_to_weights(x_best, names, base_weights, use_iso_components=use_iso_comp)
    info = {
        "n_train": int(len(train_idx)),
        "n_active": int(n_act),
        "n_evals": int(n_evals),
        "active_params": list(names),
        "train_obj_base": float(base_exact_obj),
        "train_obj_best": float(best_exact_obj),
    }
    return best_w, info


def _median_weights(weights_list: Sequence[FusionWeights], base: FusionWeights) -> FusionWeights:
    if not weights_list:
        return base
    use_comp = any(w.has_iso_component_weights() for w in weights_list)
    pms_vals = [float(w.prior_margin_scale) for w in weights_list]
    gamma_med = float(np.median([_pms_to_gamma(v) for v in pms_vals]))
    w_ll_med = float(np.median([w.effective_iso_weights()[0] for w in weights_list]))
    w_bil_med = float(np.median([w.effective_iso_weights()[1] for w in weights_list]))
    w_sl_med = float(np.median([w.effective_iso_weights()[2] for w in weights_list]))
    return FusionWeights(
        w_bag=float(np.median([float(w.w_bag) for w in weights_list])),
        w_cross=float(np.median([float(w.w_cross) for w in weights_list])),
        w_cross_post=float(np.median([w.effective_w_cross_post() for w in weights_list])),
        w_iso=float(np.median([float(w.w_iso) for w in weights_list])),
        w_iso_ll_gen=w_ll_med if use_comp else None,
        w_iso_bilat=w_bil_med if use_comp else None,
        w_iso_slate=w_sl_med if use_comp else None,
        w_an=float(np.median([float(w.w_an) for w in weights_list])),
        alpha_prior=float(np.median([float(w.alpha_prior) for w in weights_list])),
        prior_margin_scale=_gamma_to_pms(gamma_med),
    )


def _compute_metrics_delta(base_m: dict[str, object], new_m: dict[str, object]) -> dict[str, object]:
    out: dict[str, object] = {}
    for split_k in ("all", "c2_only"):
        bs = base_m[split_k]
        ns = new_m[split_k]
        assert isinstance(bs, dict) and isinstance(ns, dict)
        b_ov = bs["overall"]
        n_ov = ns["overall"]
        assert isinstance(b_ov, dict) and isinstance(n_ov, dict)
        b_benches = bs["benches"]
        n_benches = ns["benches"]
        assert isinstance(b_benches, dict) and isinstance(n_benches, dict)
        b_strata = bs["panel_strata"]
        n_strata = ns["panel_strata"]
        assert isinstance(b_strata, dict) and isinstance(n_strata, dict)
        out[split_k] = {
            "composite_obj": float(ns["composite_obj"]) - float(bs["composite_obj"]),
            "overall_rr": float(n_ov["rr"]) - float(b_ov["rr"]),
            "overall_top1": float(n_ov["top1"]) - float(b_ov["top1"]),
            "overall_hit25": float(n_ov["hit25"]) - float(b_ov["hit25"]),
            "benches_rr": {
                k: float(n_benches[k]["rr"]) - float(b_benches[k]["rr"])
                for k in n_benches
                if k in b_benches
            },
            "panel_strata_rr": {
                k: float(n_strata[k]["rr"]) - float(b_strata[k]["rr"])
                for k in n_strata
                if k in b_strata
            },
        }
    return out


def run_cluster_cv(
    ds: PackedFusionDataset,
    base_weights: FusionWeights,
    *,
    n_folds: int = DEFAULT_N_FOLDS,
    c1_max: float | None = None,
    fix_w_bag: bool = True,
    alpha_prior_max: float = DEFAULT_ALPHA_PRIOR_MAX,
    objective_weights: Mapping[str, float] | None = None,
    optimize: bool = True,
    recommend: str = "full",
) -> dict[str, object]:
    t0 = time.perf_counter()
    c1_split = DEFAULT_C2_SPLIT_THRESHOLD if c1_max is None else float(c1_max)
    base_metrics, base_rr, base_top1, base_hit25 = evaluate_weights(
        ds,
        base_weights,
        objective_weights=objective_weights,
        c1_split_threshold=c1_split,
    )

    fold_ids = assign_cluster_folds(ds.clusters, n_folds=n_folds)
    verify_zero_cluster_overlap(ds.clusters, fold_ids)
    n_unique_clusters = len(set(ds.clusters))

    if not optimize:
        return {
            "schema": SCHEMA,
            "n_rows": int(ds.n_rows),
            "n_clusters": int(n_unique_clusters),
            "n_folds": int(n_folds),
            "c1_max": c1_max,
            "has_iso_components": bool(ds.any_iso_components()),
            "baseline_weights": base_weights.to_dict(),
            "recommended_weights": base_weights.to_dict(),
            "stage_release_flags": base_weights.to_stage_release_flags(),
            "stage_release_cli": " ".join(base_weights.to_stage_release_flags()),
            "pipeline_config_overrides": base_weights.to_stage_release_overrides(),
            "metrics": {
                "baseline": base_metrics,
            },
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    eligible_train = (
        np.ones(ds.n_rows, dtype=np.bool_)
        if c1_max is None
        else (ds.c1_prob < float(c1_max))
    )

    oof_rr = base_rr.copy()
    oof_top1 = base_top1.copy()
    oof_hit25 = base_hit25.copy()
    fold_weights: list[FusionWeights] = []
    fold_reports: list[dict[str, object]] = []

    for f in range(int(n_folds)):
        val_idx = np.flatnonzero(fold_ids == f)
        train_idx = np.flatnonzero((fold_ids != f) & eligible_train)
        if len(val_idx) == 0:
            fold_reports.append({"fold": int(f), "n_train": int(len(train_idx)), "n_val": 0, "skipped": True})
            continue
        if len(train_idx) == 0:
            fw = base_weights
            finfo: dict[str, object] = {"n_train": 0, "n_evals": 0, "train_obj_base": 0.0, "train_obj_best": 0.0}
        else:
            fw, finfo = fit_fusion_weights(
                ds,
                train_idx,
                base_weights,
                fix_w_bag=fix_w_bag,
                alpha_prior_max=alpha_prior_max,
                objective_weights=objective_weights,
            )
        val_ds = slice_dataset(ds, val_idx)
        val_scores = _score_contiguous(val_ds, fw)
        _, v_rr, v_top1, v_hit25 = compute_rank_metrics(val_ds, val_scores)
        oof_rr[val_idx] = v_rr
        oof_top1[val_idx] = v_top1
        oof_hit25[val_idx] = v_hit25
        fold_weights.append(fw)
        fold_reports.append(
            {
                "fold": int(f),
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                "n_val_clusters": int(len({ds.clusters[i] for i in val_idx.tolist()})),
                "val_rr_base": float(np.mean(base_rr[val_idx])),
                "val_rr_oof": float(np.mean(v_rr)),
                "weights": fw.to_dict(),
                "fit": finfo,
            }
        )

    oof_metrics = summarize_metrics(
        ds,
        oof_rr,
        oof_top1,
        oof_hit25,
        objective_weights=objective_weights,
        c1_split_threshold=c1_split,
    )

    full_train_idx = np.flatnonzero(eligible_train)
    full_weights, full_fit_info = fit_fusion_weights(
        ds,
        full_train_idx,
        base_weights,
        fix_w_bag=fix_w_bag,
        alpha_prior_max=alpha_prior_max,
        objective_weights=objective_weights,
    )
    in_sample_metrics, _, _, _ = evaluate_weights(
        ds,
        full_weights,
        objective_weights=objective_weights,
        c1_split_threshold=c1_split,
    )
    med_weights = _median_weights(fold_weights, base_weights)
    rec_weights = med_weights if recommend == "median" else full_weights

    return {
        "schema": SCHEMA,
        "n_rows": int(ds.n_rows),
        "n_clusters": int(n_unique_clusters),
        "n_folds": int(n_folds),
        "c1_max": c1_max,
        "fix_w_bag": bool(fix_w_bag),
        "alpha_prior_max": float(alpha_prior_max),
        "recommend": str(recommend),
        "has_iso_components": bool(ds.any_iso_components()),
        "baseline_weights": base_weights.to_dict(),
        "recommended_weights": rec_weights.to_dict(),
        "full_fit_weights": full_weights.to_dict(),
        "fold_median_weights": med_weights.to_dict(),
        "fold_reports": fold_reports,
        "full_fit_info": full_fit_info,
        "stage_release_flags": rec_weights.to_stage_release_flags(),
        "stage_release_cli": " ".join(rec_weights.to_stage_release_flags()),
        "pipeline_config_overrides": rec_weights.to_stage_release_overrides(),
        "metrics": {
            "baseline": base_metrics,
            "oof_cv": oof_metrics,
            "in_sample_full": in_sample_metrics,
            "delta_oof_vs_baseline": _compute_metrics_delta(base_metrics, oof_metrics),
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _format_summary_table(report: dict[str, object]) -> str:
    metrics = report["metrics"]
    assert isinstance(metrics, dict)
    base_m = metrics["baseline"]
    oof_m = metrics.get("oof_cv")
    assert isinstance(base_m, dict)

    lines: list[str] = []
    lines.append(
        f"rows={report['n_rows']} clusters={report['n_clusters']} folds={report['n_folds']} "
        f"iso_comp={report['has_iso_components']} elapsed={report['elapsed_s']}s"
    )
    for split_k in ("all", "c2_only"):
        bs = base_m[split_k]
        assert isinstance(bs, dict)
        os_ = oof_m[split_k] if isinstance(oof_m, dict) else None
        b_ov = bs["overall"]
        assert isinstance(b_ov, dict)
        lines.append(f"[{split_k}] n={b_ov['n']} clusters={b_ov['clusters']}")
        hdr = f"  {'slice':<12s} {'n':>5s} {'base_rr':>8s} {'base_t1':>8s} {'base_h25':>8s}"
        if isinstance(os_, dict):
            hdr += f" | {'oof_rr':>8s} {'oof_t1':>8s} {'oof_h25':>8s} {'delta_rr':>9s}"
        lines.append(hdr)

        def _row_line(label: str, b_st: Mapping[str, object], o_st: Mapping[str, object] | None) -> str:
            s = (
                f"  {label:<12s} {int(b_st['n']):>5d} "
                f"{float(b_st['rr']):>8.4f} {float(b_st['top1']):>8.4f} {float(b_st['hit25']):>8.4f}"
            )
            if o_st is not None:
                d_rr = float(o_st["rr"]) - float(b_st["rr"])
                s += (
                    f" | {float(o_st['rr']):>8.4f} {float(o_st['top1']):>8.4f} "
                    f"{float(o_st['hit25']):>8.4f} {d_rr:>+9.4f}"
                )
            return s

        lines.append(_row_line("overall", b_ov, os_["overall"] if isinstance(os_, dict) else None))
        comp_line = f"  {'composite':<12s} {'-':>5s} {float(bs['composite_obj']):>8.4f} {'-':>8s} {'-':>8s}"
        if isinstance(os_, dict):
            d_c = float(os_["composite_obj"]) - float(bs["composite_obj"])
            comp_line += f" | {float(os_['composite_obj']):>8.4f} {'-':>8s} {'-':>8s} {d_c:>+9.4f}"
        lines.append(comp_line)

        b_benches = bs["benches"]
        o_benches = os_["benches"] if isinstance(os_, dict) else {}
        assert isinstance(b_benches, dict) and isinstance(o_benches, dict)
        for bk in VALID_BENCHES:
            if bk in b_benches:
                lines.append(_row_line(f"bench:{bk}", b_benches[bk], o_benches.get(bk)))

        b_strata = bs["panel_strata"]
        o_strata = os_["panel_strata"] if isinstance(os_, dict) else {}
        assert isinstance(b_strata, dict) and isinstance(o_strata, dict)
        for sk, sv in b_strata.items():
            if int(sv["n"]) > 0:
                lines.append(_row_line(f"panel:{sk}", sv, o_strata.get(sk)))

    lines.append(f"stage_release_cli: {report['stage_release_cli']}")
    return "\n".join(lines)


def _resolve_initial_weights(args: argparse.Namespace) -> FusionWeights:
    w = (
        FusionWeights.from_pipeline_config(PipelineConfig.load(args.pipeline_config))
        if args.pipeline_config is not None
        else FusionWeights()
    )
    overrides: dict[str, float] = {}
    for field in (
        "w_bag",
        "w_cross",
        "w_cross_post",
        "w_iso",
        "w_iso_ll_gen",
        "w_iso_bilat",
        "w_iso_slate",
        "w_an",
        "alpha_prior",
        "prior_margin_scale",
    ):
        val = getattr(args, field)
        if val is not None:
            overrides[field] = float(val)
    return replace(w, **overrides) if overrides else w


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, action="append", default=[])
    ap.add_argument("--c2", type=Path, action="append", default=[])
    ap.add_argument("--ext", type=Path, action="append", default=[])
    ap.add_argument("--pipeline-config", type=Path, default=None)
    ap.add_argument("--w-bag", type=float, default=None)
    ap.add_argument("--w-cross", type=float, default=None)
    ap.add_argument("--w-cross-post", type=float, default=None)
    ap.add_argument("--w-iso", type=float, default=None)
    ap.add_argument("--w-iso-ll-gen", type=float, default=None)
    ap.add_argument("--w-iso-bilat", type=float, default=None)
    ap.add_argument("--w-iso-slate", type=float, default=None)
    ap.add_argument("--w-an", type=float, default=None)
    ap.add_argument("--alpha-prior", type=float, default=None)
    ap.add_argument("--prior-margin-scale", type=float, default=None)
    ap.add_argument("--c1-max", type=float, default=None)
    ap.add_argument("--n-folds", type=int, default=DEFAULT_N_FOLDS)
    ap.add_argument("--alpha-prior-max", type=float, default=DEFAULT_ALPHA_PRIOR_MAX)
    ap.add_argument("--no-fix-w-bag", action="store_true")
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--recommend", choices=("full", "median"), default="full")
    ap.add_argument("--obj-weights-json", type=str, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    ds = load_oof_dataset(
        panel_paths=args.panel,
        c2_paths=args.c2,
        ext_paths=args.ext,
    )
    base_weights = _resolve_initial_weights(args)
    obj_weights: dict[str, float] | None = None
    if args.obj_weights_json:
        raw_ow = json.loads(args.obj_weights_json)
        if not isinstance(raw_ow, dict):
            raise ValueError("--obj-weights-json must decode to a JSON object")
        obj_weights = {str(k): float(v) for k, v in raw_ow.items()}

    report = run_cluster_cv(
        ds,
        base_weights,
        n_folds=int(args.n_folds),
        c1_max=args.c1_max,
        fix_w_bag=not bool(args.no_fix_w_bag),
        alpha_prior_max=float(args.alpha_prior_max),
        objective_weights=obj_weights,
        optimize=bool(args.optimize),
        recommend=str(args.recommend),
    )
    report["inputs"] = {
        "panel": [str(p) for p in args.panel],
        "c2": [str(p) for p in args.c2],
        "ext": [str(p) for p in args.ext],
        "pipeline_config": None if args.pipeline_config is None else str(args.pipeline_config),
    }

    print(_format_summary_table(report), flush=True)
    if args.out_json is not None:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
