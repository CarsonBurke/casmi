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

import numpy as np
import polars as pl
import torch

from casmi.aligned.pack import FormulaIndex
from casmi.aligned.wdata import hypothesis_rows
from casmi.aligned.writer import N_ELEMENTS, c_feat_dim, context_len, evidence_fields
from casmi.chem import ELEMENT_MASSES, ELEMENTS, hill
from casmi.device import cuda_autocast, inference_autocast_dtype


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
    x = lp.astype(np.float64)
    x = x - float(np.max(x))
    e = np.exp(x)
    s = float(np.sum(e))
    return e / s if s > 0.0 else np.full_like(e, 1.0 / len(e))


def score_formula_head_blind(
    model,
    source_pack,
    fidx: FormulaIndex,
    qids: Sequence[int] | np.ndarray,
    spectra: Sequence[np.ndarray],
    *,
    tol_ppm: float = 20.0,
    tol_min_da: float = 0.005,
    max_cands: int = 512,
    top_k: int = 10,
    device: torch.device,
) -> pl.DataFrame:
    """Score exact-mass feasible formulas strictly blind using ``analog_v5_24k`` ``FormulaHead``.

    Zero truth peeking: neutral mass ``M_0`` is inferred solely from measured ``s_pmz`` and
    ``model.adduct_line``. Returns one row per ``(qid, formula)`` up to ``top_k`` per query.
    """
    dtype = inference_autocast_dtype(device, fp32=False)
    cfg = model.config
    fields = evidence_fields(cfg)
    dummy_f = np.zeros((1, N_ELEMENTS), dtype=np.int16)
    K = cfg.context
    la = context_len(cfg.max_len)
    f_mass = np.asarray(fidx.mass, dtype=np.float64)
    f_formula = np.asarray(fidx.formula, dtype=np.int16)
    el_mass = np.asarray(ELEMENT_MASSES, dtype=np.float64)

    empty_ctx = None
    if K > 0:
        empty_ctx = {
            "c_tok": torch.full((1, K, la), cfg.pad, dtype=torch.uint8, device=device),
            "c_formula": torch.zeros((1, K, N_ELEMENTS), dtype=torch.int16, device=device),
            "c_feat": torch.zeros((1, K, c_feat_dim(cfg)), dtype=torch.float32, device=device),
            "p_analog": torch.zeros((1, cfg.peaks, K, 4), dtype=torch.float32, device=device),
        }

    out_qid: list[int] = []
    out_formula: list[str] = []
    out_logp: list[float] = []
    out_prob: list[float] = []
    out_rank: list[int] = []
    out_m0: list[float] = []
    out_abs_ppm: list[float] = []
    out_ncands: list[int] = []

    qids_arr = np.asarray(qids, dtype=np.int64)
    for i in range(len(qids_arr)):
        qid = int(qids_arr[i])
        rows = hypothesis_rows(source_pack, cfg, [spectra[i]], dummy_f)
        s_ad = rows["s_adduct"][0]
        if int((s_ad >= 0).sum()) == 0:
            continue
        ev_t = {k: torch.as_tensor(rows[k], device=device) for k in fields}
        m0_t = model.neutral_mass_from_pmz(ev_t["s_adduct"], ev_t["s_pmz"])
        m0 = float(m0_t.item())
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
            cmass = cmass[order]

        cands_t = torch.as_tensor(cands, device=device)
        ev_blind = dict(ev_t)
        if empty_ctx is not None:
            ev_blind |= empty_ctx
        with torch.inference_mode(), cuda_autocast(device, dtype):
            lp = model.score_formulas(cands_t, ev_blind, blind_mass=m0_t).float().cpu().numpy()

        probs = _softmax_logp(lp)
        ord_idx = np.argsort(-lp)[:top_k]
        nc = int(len(cands))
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
    base_k = max(1, top_k - spectral_quota - n_fh_reserve)

    # 1. Primary top base_k by score_col
    base = (
        df.sort(["qid", score_col, "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(base_k)
        .select(cols)
    )
    selected_ids = base.select("_row_id")
    parts = [base]

    # 2. Pure-spectral quota (excluding already selected)
    if spectral_col is not None and spectral_quota > 0:
        rem = df.join(selected_ids, on="_row_id", how="anti")
        spec_picks = (
            rem.sort(["qid", spectral_col, "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(spectral_quota)
            .select(cols)
        )
        parts.append(spec_picks)
        selected_ids = pl.concat([selected_ids, spec_picks.select("_row_id")])

    # 3. FormulaHead guaranteed formula quota (only for FH formulas with 0 rows so far)
    if fh_df is not None and fh_quota_per_formula > 0:
        cur = pl.concat(parts)
        present_f = cur.select(pl.col("qid").cast(pl.Int64), pl.col("formula").cast(pl.String)).unique()
        fh_targets = (
            fh_df.filter(pl.col("fh_rank") <= fh_top_k)
            .select(pl.col("qid").cast(pl.Int64), pl.col("formula").cast(pl.String))
            .join(present_f, on=["qid", "formula"], how="anti")
        )
        if fh_targets.height > 0:
            rem = df.join(selected_ids, on="_row_id", how="anti")
            rank_col = spectral_col if spectral_col is not None else score_col
            fh_picks = (
                rem.with_columns(pl.col("qid").cast(pl.Int64).alias("_q64"))
                .join(fh_targets.rename({"qid": "_q64"}), on=["_q64", "formula"], how="semi")
                .drop("_q64")
                .sort(["qid", "formula", rank_col, "ik14"], descending=[False, False, True, False], nulls_last=True)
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
            rem.sort(["qid", score_col, "ik14"], descending=[False, True, False], nulls_last=True)
            .with_columns(pl.arange(1, pl.len() + 1).over("qid").alias("_bf_rk"))
            .filter(pl.col("_bf_rk") <= pl.col("_need"))
            .select(cols)
        )
        chosen = pl.concat([chosen, backfill])

    return (
        chosen.drop("_row_id")
        .sort(["qid", score_col, "ik14"], descending=[False, True, False], nulls_last=True)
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

    from casmi.aligned.analog import acquired_bags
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
    model = Writer(cfg, len(vocab.tokens)).to(dev)
    model.load_state_dict(state["model"])
    model.eval()
    del state

    f_mass = np.load(fidx_p / "group_mass.npy", mmap_mode="r")
    f_formula = np.load(fidx_p / "group_formula.npy", mmap_mode="r")
    fidx = FormulaIndex(f_mass, f_formula)

    q_ord = queries.select(pl.col("qid").cast(pl.Int64), "spectra").sort("qid")
    acquired, own = acquired_bags(qstore, q_ord["spectra"].to_list(), vocab)
    qids_arr = q_ord["qid"].to_numpy()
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
