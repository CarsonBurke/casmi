"""Zero-parameter Stage-2-native C3 absent-truth router using per-Dalton writer surprisal + E2E `p_absent`.

Replaces the legacy `casmi.isoformer.c3_router` subprocess in `active-v7` at ZERO extra GPU compute:
Stage-2 (`v7_stage2_infer.py`) already scores every DB candidate with `E2E-v10.2` (`e2e_p_absent`),
`analog_v5_24k` (`writer_v5`), and `analog_v4_24k` (`writer`). Autoregressive writer log-likelihood
sums over token length, so dividing each query's best DB negative log-likelihood by neutral precursor
mass (`max(mass, 50.0)`) yields a length-normalized per-Dalton surprisal:

    s2_router_score(q) = (
        pct_rank(e2e_p_absent(q))
        + pct_rank(-writer_v5_top1(q) / mass(q))
        + pct_rank(-writer_v4_top1(q) / mass(q))
    ) / 3.0

Using tie-averaged within-batch percentile ranks in `[0, 1]` makes the score strictly order-invariant,
outlier-proof, scale-invariant across labs/test batches, and completely free of fitted weights.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.isoformer.c3_router import DEFAULT_BUDGET_PCT, acquisition_guard, request_table

FORMAT = "casmi.c3.s2-native-router.v1"
ROUTER_NAME = "s2-native-per-dalton-v1"
MASS_FLOOR = 50.0


def pct_rank(values: np.ndarray) -> np.ndarray:
    """Tie-averaged, permutation-invariant percentile rank in `[0, 1]`.

    Non-finite entries are imputed at the finite median (or `0.5` when all entries are non-finite)
    so a single missing writer channel falls back neutrally without distorting the remaining channels.
    """
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1:
        return np.array([0.5], dtype=np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        return np.full(n, 0.5, dtype=np.float64)
    v = np.where(fin, x, float(np.median(x[fin])))
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    out = np.empty(n, dtype=np.float64)
    scale = float(n - 1)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sv[j] == sv[i]:
            j += 1
        out[order[i:j]] = 0.5 * (i + j - 1) / scale
        i = j
    return out


def query_neutral_mass(
    queries: pl.DataFrame,
    stage2_df: pl.DataFrame,
    spectra_dir: Path | None = None,
) -> np.ndarray:
    """Return neutral precursor mass (Da, clamped `>= 50.0`) aligned to `queries['qid']`.

    Uses `query_mass` (or `physical_neutral_mass` / `mass`) from `stage2_df` when finite, falling back
    to adduct-corrected median neutral mass from `SpectrumStore(spectra_dir)` and finally `300.0 Da`.
    """
    qids = queries["qid"].cast(pl.Int64).to_list()
    mass_map: dict[int, float] = {}
    for col in ("query_mass", "physical_neutral_mass", "mass"):
        if col in stage2_df.columns:
            agg = (
                stage2_df.select(pl.col("qid").cast(pl.Int64), pl.col(col).cast(pl.Float64).alias("_m"))
                .filter(pl.col("_m").is_finite() & (pl.col("_m") > 0))
                .group_by("qid")
                .agg(pl.col("_m").median().alias("_m"))
            )
            for q, m in agg.iter_rows():
                mass_map.setdefault(int(q), float(m))
            break

    missing = [q for q in qids if q not in mass_map]
    if missing and spectra_dir is not None and "spectra" in queries.columns:
        meta = spectra_dir / "meta.parquet"
        if meta.is_file() and {"adduct", "precursor_mz"} <= set(pl.read_parquet_schema(meta)):
            from casmi.chem import parse_adduct

            requested = (queries.filter(pl.col("qid").is_in(missing))
                         .select("qid", pl.col("spectra").cast(pl.List(pl.Int64)))
                         .explode("spectra", empty_as_null=False).rename({"spectra": "row"}))
            scans = (
                pl.scan_parquet(meta).with_row_index("row")
                .select(pl.col("row").cast(pl.Int64), "adduct", "precursor_mz")
                .join(requested.lazy(), on="row", how="inner")
                .filter(pl.col("precursor_mz").is_finite() & (pl.col("precursor_mz") > 0))
                .collect()
            )
            parsed = {name: parse_adduct(name) for name in scans["adduct"].drop_nulls().unique()}
            estimates: dict[int, list[float]] = {}
            for q, name, mz in scans.select("qid", "adduct", "precursor_mz").iter_rows():
                adduct = parsed.get(name)
                neutral = adduct.neutral_mass(mz) if adduct is not None else mz
                estimates.setdefault(int(q), []).append(neutral if np.isfinite(neutral) and neutral > 10.0 else mz)
            mass_map.update((q, float(np.median(values))) for q, values in estimates.items())

    return np.array([max(MASS_FLOOR, float(mass_map.get(q, 300.0))) for q in qids], dtype=np.float64)


def s2_router_scores(
    stage2_df: pl.DataFrame,
    queries: pl.DataFrame,
    spectra_dir: Path | None = None,
    *,
    e2e_col: str = "e2e_p_absent",
    v5_col: str = "writer_v5",
    v4_col: str = "writer",
) -> pl.DataFrame:
    """Compute per-query Stage-2-native C3 router scores (`p_absent` in `[0, 1]`, `NaN` if unreadable).

    Queries with zero finite rows in `stage2_df` receive `p_absent = NaN` so they are excluded by
    `request_table` rather than falsely routed into C3.
    """
    qid_dtype = queries.schema["qid"]
    q_base = queries.select("qid").unique("qid", maintain_order=False).sort("qid")
    if q_base.height != queries.height:
        raise ValueError("s2_router_scores requires unique query ids")

    req_cols = [c for c in (e2e_col, v5_col, v4_col) if c in stage2_df.columns]
    if not req_cols:
        raise ValueError(f"stage2_df missing all Stage-2 router columns: {(e2e_col, v5_col, v4_col)}")

    agg_exprs = [pl.len().alias("_n_rows")]
    if e2e_col in stage2_df.columns:
        agg_exprs.append(
            pl.col(e2e_col).cast(pl.Float64).filter(pl.col(e2e_col).cast(pl.Float64).is_finite()).first().alias("e2e_p_abs")
        )
    else:
        agg_exprs.append(pl.lit(float("nan"), dtype=pl.Float64).alias("e2e_p_abs"))
    if v5_col in stage2_df.columns:
        agg_exprs.append(
            pl.col(v5_col).cast(pl.Float64).filter(pl.col(v5_col).cast(pl.Float64).is_finite()).max().alias("v5_top1")
        )
    else:
        agg_exprs.append(pl.lit(float("nan"), dtype=pl.Float64).alias("v5_top1"))
    if v4_col in stage2_df.columns:
        agg_exprs.append(
            pl.col(v4_col).cast(pl.Float64).filter(pl.col(v4_col).cast(pl.Float64).is_finite()).max().alias("v4_top1")
        )
    else:
        agg_exprs.append(pl.lit(float("nan"), dtype=pl.Float64).alias("v4_top1"))

    per_q = stage2_df.with_columns(pl.col("qid").cast(qid_dtype)).group_by("qid").agg(*agg_exprs)
    joined = q_base.join(per_q, on="qid", how="left", validate="1:1", maintain_order="left")
    q_aligned = joined.join(
        queries.select("qid", "spectra") if "spectra" in queries.columns else queries.select("qid"),
        on="qid",
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    mass = query_neutral_mass(q_aligned, stage2_df, spectra_dir)

    e2e_arr = joined["e2e_p_abs"].fill_null(float("nan")).to_numpy()
    v5_arr = joined["v5_top1"].fill_null(float("nan")).to_numpy()
    v4_arr = joined["v4_top1"].fill_null(float("nan")).to_numpy()
    readable = np.isfinite(e2e_arr) | np.isfinite(v5_arr) | np.isfinite(v4_arr)

    scores = np.full(joined.height, np.nan, dtype=np.float64)
    if readable.any():
        m_r = mass[readable]
        p_e2e = pct_rank(e2e_arr[readable])
        p_v5 = pct_rank(-v5_arr[readable] / m_r)
        p_v4 = pct_rank(-v4_arr[readable] / m_r)
        scores[readable] = np.clip((p_e2e + p_v5 + p_v4) / 3.0, 0.0, 1.0)

    return joined.select("qid").with_columns(
        pl.Series("p_absent", scores, dtype=pl.Float64),
        pl.Series("e2e_p_abs", e2e_arr, dtype=pl.Float64),
        pl.Series("v5_top1", v5_arr, dtype=pl.Float64),
        pl.Series("v4_top1", v4_arr, dtype=pl.Float64),
        pl.Series("mass", mass, dtype=pl.Float64),
    )


def route_stage2_c3(
    stage2_df: pl.DataFrame,
    queries: pl.DataFrame,
    spectra_dir: Path,
    out_parquet: Path,
    *,
    budget_pct: int = DEFAULT_BUDGET_PCT,
    stage2_proof: Path | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Select the top `budget_pct` C3 queries from Stage-2 scores, apply acquisition guard, and write receipt."""
    scored = s2_router_scores(stage2_df, queries, spectra_dir)
    guard = acquisition_guard(queries, spectra_dir)
    requests = request_table(scored.select("qid", "p_absent"), queries, guard, budget_pct=budget_pct)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    requests.write_parquet(out_parquet)

    n_readable = int(scored["p_absent"].is_finite().sum())
    n_budget = len(queries) * budget_pct // 100
    inputs: dict[str, Path] = {"code": Path(__file__)}
    if stage2_proof is not None and stage2_proof.is_file():
        inputs["stage2"] = stage2_proof
    cfg = {
        "format": FORMAT,
        "router": ROUTER_NAME,
        "budget_pct": int(budget_pct),
        "queries": int(queries.height),
        "readable_queries": n_readable,
        "budget_slots": int(n_budget),
        "admitted": int(requests.height),
    }
    proof = {
        **receipt.receipt(inputs, cfg),
        "format": FORMAT,
        "router": ROUTER_NAME,
        "budget_slots": int(n_budget),
        "admitted": int(requests.height),
        "output": receipt.file_digest(out_parquet),
    }
    receipt.write(out_parquet.with_suffix(".json"), proof)
    return requests, proof
