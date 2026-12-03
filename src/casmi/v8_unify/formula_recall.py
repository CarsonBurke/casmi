"""Stage-1 formula-guided window rescue, formula menu fusion, and wide-to-shelf selection.

Strictly zero-leak, zero-``pc_sids``, Kaggle-servable primitives:
  1. ``score_formula_head_blind``: runs ``analog_v5_24k`` autoregressive ``FormulaHead``
     strictly from measured ``precursor_mz`` + ``adduct_line`` over ``±tol_ppm``
     (default ``±20 ppm``, min ``±0.005 Da``) and returns normalized formula posteriors.
  2. ``select_window_rescue_formulas``: selects only the ``FormulaHead`` top-K formulas
     that fall outside the ``±10 ppm`` Stage-1 pool (avoiding a 2x global DB blowup).
  3. ``fetch_formula_candidates``: retrieves exact DB structures for rescued ``(qid, formula)``
     targets from ``library_structures()``.
  4. ``fuse_formula_menu``: combines Stage-1 formula rankings with ``FormulaHead``
     (``slot3``, ``rrf``, or posterior fusion).
  5. ``select_shelf_with_quotas``: Stage-1 wide-to-shelf selection with optional
     zero-``pc_sids`` pure-spectral quota and ``FormulaHead`` formula-slot guarantee.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from casmi.aligned.pack import FormulaIndex
from casmi.aligned.wdata import hypothesis_rows
from casmi.aligned.writer import FORMULA_COUNT_CAP, N_ELEMENTS, c_feat_dim, context_len, evidence_fields
from casmi.chem import ELEMENT_MASSES, ELEMENTS, hill
from casmi.device import cuda_autocast, inference_autocast_dtype


@dataclass(frozen=True)
class MassFormulaIndex:
    """Lightweight sorted `(mass, formula)` index compatible with both `package-v7/formula/index`
    (`2.93M` formulas across `90–1600 Da`) and `WriterPack` (`FormulaIndex`, `493k` formulas)."""

    mass: np.ndarray
    formula: np.ndarray


def load_formula_index(path: str | Path) -> MassFormulaIndex:
    """Load a memory-mapped sorted `(mass, formula)` index from either `package-v7/formula/index`
    (`group_mass.npy`/`group_formula.npy`) or a `WriterPack` (`f_mass.npy`/`f_formula.npy`)."""
    p = Path(path)
    if (p / "group_mass.npy").is_file() and (p / "group_formula.npy").is_file():
        f_mass = np.load(p / "group_mass.npy", mmap_mode="r")
        f_formula = np.load(p / "group_formula.npy", mmap_mode="r")
    elif (p / "f_mass.npy").is_file() and (p / "f_formula.npy").is_file():
        f_mass = np.load(p / "f_mass.npy", mmap_mode="r")
        f_formula = np.load(p / "f_formula.npy", mmap_mode="r")
    else:
        raise FileNotFoundError(
            f"Formula index not found in {p} (expected group_mass.npy/group_formula.npy or f_mass.npy/f_formula.npy)"
        )
    if len(f_mass) > 1 and not bool(np.all(np.diff(f_mass) >= 0)):
        order = np.argsort(f_mass, kind="mergesort")
        return MassFormulaIndex(
            mass=np.asarray(f_mass[order], dtype=np.float64),
            formula=np.asarray(f_formula[order], dtype=np.int16),
        )
    return MassFormulaIndex(mass=f_mass, formula=f_formula)


def attach_formula_head_scores(
    slate: pl.DataFrame,
    fh_df: pl.DataFrame,
) -> pl.DataFrame:
    """Attach blind `FormulaHead` `(fh_logp, fh_prob, fh_rank)` onto a `v10/v11` slate by `(qid, formula)`."""
    drop_existing = [c for c in ("fh_logp", "fh_prob", "fh_rank") if c in slate.columns]
    base = slate.drop(drop_existing) if drop_existing else slate
    if fh_df.is_empty():
        return base.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("fh_logp"),
            pl.lit(None, dtype=pl.Float64).alias("fh_prob"),
            pl.lit(None, dtype=pl.Int32).alias("fh_rank"),
        )
    qid_dt = base.schema["qid"]
    fh_sub = (
        fh_df.select(
            pl.col("qid").cast(qid_dt),
            pl.col("formula").cast(pl.String),
            pl.when(pl.col("fh_logp").cast(pl.Float64).is_finite())
            .then(pl.col("fh_logp").cast(pl.Float64))
            .otherwise(None)
            .alias("fh_logp"),
            pl.col("fh_prob").cast(pl.Float64),
            pl.col("fh_rank").cast(pl.Int32),
        )
        .sort(["qid", "formula", "fh_logp"], descending=[False, False, True], nulls_last=True)
        .unique(["qid", "formula"], keep="first", maintain_order=True)
    )
    return base.join(fh_sub, on=["qid", "formula"], how="left", maintain_order="left")


@dataclass(frozen=True)
class FormulaRescueConfig:
    tol_ppm: float = 20.0
    tol_min_da: float = 0.005
    max_cands: int = 512
    window_rescue_top_k: int = 3
    window_rescue_min_prob: float = 0.01
    slot_guarantee_top_k: int = 1
    slot_guarantee_cands: int = 32


def _hill_of(row: np.ndarray) -> str:
    return hill(dict(zip(ELEMENTS, map(int, row.tolist()), strict=True)))


def _softmax_logp(lp: np.ndarray) -> np.ndarray:
    if len(lp) == 0:
        return np.zeros((0,), dtype=np.float64)
    x = np.asarray(lp, dtype=np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        return np.zeros_like(x, dtype=np.float64)
    out = np.zeros_like(x, dtype=np.float64)
    xf = x[fin]
    xf = xf - float(np.max(xf))
    e = np.exp(xf)
    s = float(np.sum(e))
    out[fin] = (e / s) if (np.isfinite(s) and s > 0.0) else np.full_like(e, 1.0 / len(e))
    return out


def score_formula_head_blind(
    model,
    source_pack,
    fidx: FormulaIndex | MassFormulaIndex,
    qids: Sequence[int] | np.ndarray,
    spectra: Sequence[np.ndarray],
    *,
    tol_ppm: float = 20.0,
    tol_min_da: float = 0.005,
    max_cands: int = 512,
    top_k: int = 10,
    batch_size: int = 32,
    cand_chunk: int = 256,
    device: torch.device,
) -> pl.DataFrame:
    """Score exact-mass feasible formulas strictly blind using ``analog_v5_24k`` ``FormulaHead``.

    Zero truth peeking: neutral mass ``M_0`` is inferred solely from measured ``s_pmz`` and
    ``model.adduct_line``. Batches ``encode_blind_for_formula`` across ``batch_size`` queries
    for ~5-10x faster GPU throughput while keeping peak VRAM < 2 GiB. Returns one row per
    ``(qid, formula)`` up to ``top_k`` per query.
    """
    dtype = inference_autocast_dtype(device, fp32=False)
    cfg = model.config
    fields = evidence_fields(cfg)
    K = cfg.context
    la = context_len(cfg.max_len)
    f_mass = np.asarray(fidx.mass, dtype=np.float64)
    f_formula = np.asarray(fidx.formula, dtype=np.int16)
    el_mass = np.asarray(ELEMENT_MASSES, dtype=np.float64)
    bs = max(1, int(batch_size))
    c_chunk = max(1, int(cand_chunk))

    out_qid: list[int] = []
    out_formula: list[str] = []
    out_logp: list[float] = []
    out_prob: list[float] = []
    out_rank: list[int] = []
    out_m0: list[float] = []
    out_abs_ppm: list[float] = []
    out_ncands: list[int] = []

    qids_arr = np.asarray(qids, dtype=np.int64)
    n_q = len(qids_arr)
    for start in range(0, n_q, bs):
        stop = min(start + bs, n_q)
        b_len = stop - start
        dummy_f_np = np.zeros((b_len, N_ELEMENTS), dtype=np.int16)
        rows = hypothesis_rows(source_pack, cfg, list(spectra[start:stop]), dummy_f_np)
        valid_local = [j for j in range(b_len) if int((rows["s_adduct"][j] >= 0).sum()) > 0]
        if not valid_local:
            continue

        ev_t = {k: torch.as_tensor(rows[k][valid_local], device=device) for k in fields}
        m0_t = model.neutral_mass_from_pmz(ev_t["s_adduct"], ev_t["s_pmz"])
        m0_np = m0_t.detach().cpu().numpy()

        # Filter to finite positive M_0 with >= 1 exact-mass candidate in ±tol_ppm
        active_idx: list[int] = []
        active_qids: list[int] = []
        active_m0: list[float] = []
        active_cands: list[np.ndarray] = []
        for sub_i, loc_j in enumerate(valid_local):
            m0 = float(m0_np[sub_i])
            if not np.isfinite(m0) or m0 <= 0.0:
                continue
            tol = max(m0 * tol_ppm * 1e-6, tol_min_da)
            lo = int(np.searchsorted(f_mass, m0 - tol, side="left"))
            hi = int(np.searchsorted(f_mass, m0 + tol, side="right"))
            if hi <= lo:
                continue
            cands = f_formula[lo:hi]
            cmass = f_mass[lo:hi]
            if len(cands) > max_cands:
                order = np.argsort(np.abs(cmass - m0))[:max_cands]
                cands = cands[order]
            active_idx.append(sub_i)
            active_qids.append(int(qids_arr[start + loc_j]))
            active_m0.append(m0)
            active_cands.append(cands)
        if not active_idx:
            continue

        a_len = len(active_idx)
        idx_t = torch.as_tensor(active_idx, dtype=torch.long, device=device)
        ev_blind = {k: v.index_select(0, idx_t) for k, v in ev_t.items()}
        m0_act = m0_t.index_select(0, idx_t)
        if K > 0:
            ev_blind |= {
                "c_tok": torch.full((a_len, K, la), cfg.pad, dtype=torch.uint8, device=device),
                "c_formula": torch.zeros((a_len, K, N_ELEMENTS), dtype=torch.int16, device=device),
                "c_feat": torch.zeros((a_len, K, c_feat_dim(cfg)), dtype=torch.float32, device=device),
                "p_analog": torch.zeros((a_len, cfg.peaks, K, 4), dtype=torch.float32, device=device),
            }
        dummy_f_t = torch.zeros((a_len, N_ELEMENTS), dtype=torch.long, device=device)

        with torch.inference_mode(), cuda_autocast(device, dtype):
            mem_b, mask_b = model.encode_blind_for_formula(
                dummy_f_t, ev_blind, blind_mass=m0_act, drop_sim_slots=True
            )
            for a_i in range(a_len):
                cands = active_cands[a_i]
                nc = int(len(cands))
                mem_one = mem_b[a_i : a_i + 1]
                mask_one = mask_b[a_i : a_i + 1]
                if nc <= c_chunk:
                    cands_t = torch.as_tensor(cands, device=device)
                    logits = model.formula_head(cands_t, mem_one.expand(nc, -1, -1), mask_one.expand(nc, -1))
                    targets = cands_t.long().clamp(0, FORMULA_COUNT_CAP - 1)
                    lp_t = -F.cross_entropy(
                        logits.float().reshape(-1, FORMULA_COUNT_CAP), targets.reshape(-1), reduction="none"
                    ).view(nc, N_ELEMENTS).sum(-1)
                    lp = lp_t.cpu().numpy()
                else:
                    lp_parts: list[np.ndarray] = []
                    for c0 in range(0, nc, c_chunk):
                        c1 = min(c0 + c_chunk, nc)
                        cands_t = torch.as_tensor(cands[c0:c1], device=device)
                        ck = c1 - c0
                        logits = model.formula_head(cands_t, mem_one.expand(ck, -1, -1), mask_one.expand(ck, -1))
                        targets = cands_t.long().clamp(0, FORMULA_COUNT_CAP - 1)
                        lp_t = -F.cross_entropy(
                            logits.float().reshape(-1, FORMULA_COUNT_CAP), targets.reshape(-1), reduction="none"
                        ).view(ck, N_ELEMENTS).sum(-1)
                        lp_parts.append(lp_t.cpu().numpy())
                    lp = np.concatenate(lp_parts, axis=0)

                lp_fin = np.isfinite(lp)
                if not lp_fin.any():
                    continue
                probs = _softmax_logp(lp)
                safe_lp = np.where(lp_fin, lp, -np.inf)
                ord_idx = [int(j) for j in np.argsort(-safe_lp)[:top_k] if bool(lp_fin[j])]
                qid = active_qids[a_i]
                m0 = active_m0[a_i]
                for rk, j in enumerate(ord_idx, start=1):
                    fm = _hill_of(cands[j])
                    fm_mass = float(cands[j].astype(np.float64) @ el_mass)
                    abs_ppm = abs(m0 - fm_mass) / max(fm_mass, 1e-6) * 1e6
                    out_qid.append(qid)
                    out_formula.append(fm)
                    out_logp.append(float(lp[j]))
                    out_prob.append(float(probs[j]))
                    out_rank.append(rk)
                    out_m0.append(m0)
                    out_abs_ppm.append(float(abs_ppm))
                    out_ncands.append(nc)

    return pl.DataFrame(
        {
            "qid": pl.Series("qid", out_qid, dtype=pl.Int64),
            "formula": pl.Series("formula", out_formula, dtype=pl.String),
            "fh_logp": pl.Series("fh_logp", out_logp, dtype=pl.Float64),
            "fh_prob": pl.Series("fh_prob", out_prob, dtype=pl.Float64),
            "fh_rank": pl.Series("fh_rank", out_rank, dtype=pl.Int32),
            "m0": pl.Series("m0", out_m0, dtype=pl.Float64),
            "abs_ppm": pl.Series("abs_ppm", out_abs_ppm, dtype=pl.Float64),
            "n_window_formulas": pl.Series("n_window_formulas", out_ncands, dtype=pl.Int32),
        }
    )


def select_window_rescue_formulas(
    fh_df: pl.DataFrame,
    existing_formulas: pl.DataFrame,
    *,
    top_k: int = 3,
    min_prob: float = 0.0,
) -> pl.DataFrame:
    """Return ``(qid, formula)`` from ``fh_df`` (``fh_rank <= top_k``, ``fh_prob >= min_prob``)
    that are NOT already present in ``existing_formulas`` (``qid, formula``).
    """
    existing = existing_formulas.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("formula").cast(pl.String),
    ).unique()
    cand = fh_df.filter((pl.col("fh_rank") <= top_k) & (pl.col("fh_prob") >= min_prob)).with_columns(
        pl.col("qid").cast(pl.Int64),
        pl.col("formula").cast(pl.String),
    )
    return cand.join(existing, on=["qid", "formula"], how="anti").sort(["qid", "fh_rank"])


def fuse_formula_menu(
    s1_formulas: Sequence[str],
    fh_formulas: Sequence[str],
    *,
    mode: str = "slot3",
    k: int = 5,
) -> list[str]:
    """Combine Stage-1 formula order and ``FormulaHead`` formula order into a top-``k`` menu.

    Supported modes:
      - ``slot3``: ``[s1[0], s1[1], first fh not in top-2, remaining s1 then fh]``
      - ``slot2``: ``[s1[0], first fh not in top-1, remaining s1 then fh]``
      - ``rrf``: Reciprocal Rank Fusion ``1/(2 + r_s1) + 1/(2 + r_fh)``
      - ``s1_only`` / ``fh_only``: single-source baselines
    """
    s1 = list(dict.fromkeys(s1_formulas))
    fh = list(dict.fromkeys(fh_formulas))
    if mode == "s1_only":
        return s1[:k]
    if mode == "fh_only":
        return fh[:k]
    if mode in ("slot2", "slot3"):
        keep = 1 if mode == "slot2" else 2
        out = list(s1[:keep])
        for f in fh:
            if f not in out:
                out.append(f)
                break
        for f in s1[keep:] + fh:
            if len(out) >= k:
                break
            if f not in out:
                out.append(f)
        return out[:k]
    if mode == "rrf":
        r1 = {f: i + 1 for i, f in enumerate(s1)}
        rf = {f: i + 1 for i, f in enumerate(fh)}
        all_f = list(dict.fromkeys(s1 + fh))
        ranked = sorted(
            all_f,
            key=lambda f: (
                (1.0 / (2.0 + r1[f]) if f in r1 else 0.0) + (1.0 / (2.0 + rf[f]) if f in rf else 0.0),
                -(r1.get(f, 999) + rf.get(f, 999)),
            ),
            reverse=True,
        )
        return ranked[:k]
    raise ValueError(f"Unknown formula fusion mode: {mode}")


def select_shelf_with_quotas(
    wide_df: pl.DataFrame,
    *,
    top_k: int = 500,
    score_col: str = "score",
    spectral_col: str | None = None,
    spectral_quota: int = 0,
    fh_df: pl.DataFrame | None = None,
    fh_top_k: int = 1,
    fh_quota_per_formula: int = 0,
) -> pl.DataFrame:
    """Select up to ``top_k`` rows per ``qid`` from ``wide_df`` with optional rescue quotas.

    Quotas are strictly zero-leak and deterministic:
      1. Primary slots: top ``top_k - spectral_quota - reserved_fh`` rows by ``score_col``.
      2. Pure-spectral quota (if ``spectral_col`` and ``spectral_quota > 0``): fills up to
         ``spectral_quota`` additional unique ``(qid, ik14)`` rows by ``spectral_col`` descending,
         rescuing low-popularity structures penalized by Stage-1 priors.
      3. FormulaHead quota (if ``fh_df`` and ``fh_quota_per_formula > 0``): for each query's
         top-``fh_top_k`` ``FormulaHead`` formulas that received 0 rows in the primary selection,
         reserves up to ``fh_quota_per_formula`` highest-scoring rows of that formula.
      4. Any unused quota is backfilled by ``score_col`` so total rows/query stays ``<= top_k``.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if spectral_quota < 0 or fh_quota_per_formula < 0:
        raise ValueError("quotas must be non-negative")

    df = wide_df.with_row_index("_row_id")
    cols = df.columns
    n_fh_reserve = fh_top_k * fh_quota_per_formula if (fh_df is not None and fh_quota_per_formula > 0) else 0
    base_k = max(0, top_k - spectral_quota - n_fh_reserve)

    def _safe_sort_expr(col_name: str) -> pl.Expr:
        return pl.when(pl.col(col_name).cast(pl.Float64).is_finite()).then(pl.col(col_name).cast(pl.Float64)).otherwise(None)

    # 1. Primary top base_k by score_col (NaN/inf sorted strictly last via _safe_sort_expr)
    if base_k > 0:
        base = (
            df.with_columns(_safe_sort_expr(score_col).alias("__s_ord"))
            .sort(["qid", "__s_ord", "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(base_k)
            .select(cols)
        )
    else:
        base = df.head(0).select(cols)
    selected_ids = base.select("_row_id")
    parts = [base]

    # 2. Pure-spectral quota (excluding already selected)
    if spectral_col is not None and spectral_quota > 0:
        rem = df.join(selected_ids, on="_row_id", how="anti")
        spec_picks = (
            rem.with_columns(_safe_sort_expr(spectral_col).alias("__sp_ord"))
            .sort(["qid", "__sp_ord", "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(min(spectral_quota, top_k))
            .select(cols)
        )
        parts.append(spec_picks)
        selected_ids = pl.concat([selected_ids, spec_picks.select("_row_id")])

    # 3. FormulaHead guaranteed formula quota (only for FH formulas with 0 rows so far; capped to fh_top_k per qid)
    if fh_df is not None and fh_quota_per_formula > 0:
        cur = pl.concat(parts)
        present_f = cur.select(pl.col("qid").cast(pl.Int64), pl.col("formula").cast(pl.String)).unique()
        fh_targets = (
            fh_df.filter(pl.col("fh_rank") <= fh_top_k)
            .select(pl.col("qid").cast(pl.Int64), pl.col("formula").cast(pl.String), pl.col("fh_rank"))
            .sort(["qid", "fh_rank", "formula"])
            .unique(["qid", "formula"], keep="first", maintain_order=True)
            .group_by("qid", maintain_order=True)
            .head(fh_top_k)
            .select("qid", "formula")
            .join(present_f, on=["qid", "formula"], how="anti")
        )
        if fh_targets.height > 0:
            rem = df.join(selected_ids, on="_row_id", how="anti")
            rank_col = spectral_col if spectral_col is not None else score_col
            fh_picks = (
                rem.with_columns(pl.col("qid").cast(pl.Int64).alias("_q64"), _safe_sort_expr(rank_col).alias("__r_ord"))
                .join(fh_targets.rename({"qid": "_q64"}), on=["_q64", "formula"], how="semi")
                .drop("_q64")
                .sort(["qid", "formula", "__r_ord", "ik14"], descending=[False, False, True, False], nulls_last=True)
                .group_by(["qid", "formula"], maintain_order=True)
                .head(fh_quota_per_formula)
                .select(cols)
            )
            parts.append(fh_picks)
            selected_ids = pl.concat([selected_ids, fh_picks.select("_row_id")])

    # 4. Backfill any remaining slots up to top_k by score_col
    chosen = pl.concat(parts)
    counts = chosen.group_by("qid").agg(pl.len().alias("_n_chosen"))
    rem = (
        df.join(selected_ids, on="_row_id", how="anti")
        .join(counts, on="qid", how="left")
        .with_columns(pl.col("_n_chosen").fill_null(0))
        .with_columns((pl.lit(top_k) - pl.col("_n_chosen")).alias("_need"))
        .filter(pl.col("_need") > 0)
    )
    if rem.height > 0:
        backfill = (
            rem.with_columns(_safe_sort_expr(score_col).alias("__bf_ord"))
            .sort(["qid", "__bf_ord", "ik14"], descending=[False, True, False], nulls_last=True)
            .with_columns(pl.arange(1, pl.len() + 1).over("qid").alias("_bf_rk"))
            .filter(pl.col("_bf_rk") <= pl.col("_need"))
            .select(cols)
        )
        chosen = pl.concat([chosen, backfill])

    return (
        chosen.with_columns(_safe_sort_expr(score_col).alias("__fin_ord"))
        .sort(["qid", "__fin_ord", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(top_k)
        .drop("_row_id", "__fin_ord")
    )


def rescue_candidates_with_formula_head(
    cands: pl.DataFrame,
    queries: pl.DataFrame,
    qstore,
    masses: pl.DataFrame,
    library: pl.DataFrame,
    *,
    writer_ckpt,
    formula_index_dir,
    tol_ppm: float = 20.0,
    tol_min_da: float = 0.005,
    top_k: int = 3,
    min_prob: float = 0.05,
    max_cands: int = 512,
    threads: int = 4,
    exclusions=None,
    variants=None,
    database=None,
    device: torch.device | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Append ``±tol_ppm`` DB candidates ONLY for ``FormulaHead`` top-K formulas missing from ``cands``.

    Strictly zero-leak, zero-``pc_sids``, Kaggle-servable Stage-1 window rescue:
      1. Runs blind ``FormulaHead`` (`score_formula_head_blind`) from measured ``precursor_mz`` +
         ``adduct`` over ``±tol_ppm`` (`±20 ppm` default).
      2. Selects only ``(qid, formula)`` with ``fh_rank <= top_k`` and ``fh_prob >= min_prob``
         absent from ``cands``'s existing ``±10 ppm`` formula set.
      3. Calls ``build_candidates`` ONLY on the rescued queries at ``tol_ppm``, semi-joins to
         the rescued ``(qid, formula)`` targets, anti-joins existing ``(qid, ik14)`` rows, and
         concatenates with exact schema parity.
    """
    import gc
    import time
    from pathlib import Path

    from casmi.aligned.pack import PEAKS, PEAKS_LOSSLESS, Acquired
    from casmi.aligned.serve import query_rows
    from casmi.aligned.writer import Writer, config_of
    from casmi.denovo.tokens import Vocab
    from casmi.eval.candidates import build_candidates

    t0 = time.monotonic()
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = Path(writer_ckpt)
    fidx_p = Path(formula_index_dir)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"FormulaHead writer checkpoint not found: {ckpt_p}")
    state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = config_of(state["config"])
    vocab = Vocab(tuple(state["vocab"]))
    model = Writer(cfg, vocab).to(dev)
    model.load_state_dict(state["model"])
    model.eval()
    del state

    fidx = load_formula_index(fidx_p)

    q_ord = queries.select(pl.col("qid").cast(pl.Int64), "spectra").sort("qid")
    q_rows, own_map = query_rows(q_ord, qstore)
    cap = PEAKS_LOSSLESS if cfg.lossless else PEAKS
    acquired = Acquired.of(qstore, q_rows, vocab, peaks=cap)
    qids_list = [int(q) for q in q_ord["qid"].to_list() if len(own_map.get(int(q), ())) > 0]
    qids_arr = np.asarray(qids_list, dtype=np.int64)
    own = [own_map[q] for q in qids_list]
    fh_df = score_formula_head_blind(
        model,
        acquired,
        fidx,
        qids_arr,
        own,
        tol_ppm=tol_ppm,
        tol_min_da=tol_min_da,
        max_cands=max_cands,
        top_k=max(top_k, 10),
        device=dev,
    )
    del model, acquired, own
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    existing_qf = cands.select(pl.col("qid").cast(pl.Int64), pl.col("formula").cast(pl.String)).unique()
    resc_qf = select_window_rescue_formulas(fh_df, existing_qf, top_k=top_k, min_prob=min_prob)
    if resc_qf.is_empty():
        return cands, {
            "queries_scored": int(len(qids_arr)),
            "rescued_formulas": 0,
            "rescued_queries": 0,
            "rescued_rows": 0,
            "wall_s": round(time.monotonic() - t0, 2),
        }

    qid_dtype = cands.schema["qid"]
    resc_qids = resc_qf["qid"].unique().cast(masses.schema["qid"])
    resc_masses = masses.filter(pl.col("qid").is_in(resc_qids))
    wide_resc = build_candidates(
        resc_masses,
        library,
        tol_ppm,
        threads=threads,
        exclusions=exclusions,
        database=database,
        variants=variants,
    )
    resc_targets = resc_qf.select(pl.col("qid").cast(qid_dtype), "formula").unique()
    added = (
        wide_resc.with_columns(pl.col("qid").cast(qid_dtype))
        .join(resc_targets, on=["qid", "formula"], how="semi")
        .join(cands.select("qid", "ik14"), on=["qid", "ik14"], how="anti")
    )
    if added.is_empty():
        merged = cands
    else:
        merged = pl.concat([cands, added.select(cands.columns)], how="vertical_relaxed")

    return merged, {
        "queries_scored": int(len(qids_arr)),
        "rescued_formulas": int(resc_qf.height),
        "rescued_queries": int(added["qid"].n_unique()) if added.height else 0,
        "rescued_rows": int(added.height),
        "tol_ppm": float(tol_ppm),
        "top_k": int(top_k),
        "min_prob": float(min_prob),
        "wall_s": round(time.monotonic() - t0, 2),
    }
