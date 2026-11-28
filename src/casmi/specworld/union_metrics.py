"""Exact-key evaluation of complete serving slates on a single signed cohort."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import polars as pl

from casmi.data.splits import CLASS_MIX
from casmi.metric import MAX_RANK, grouped_rr

KEY = ("qid", "metric_key")
PERM_CAP = .090
RHO_CAP = .12


def _identity(frame: pl.DataFrame, columns: tuple[str, ...], name: str) -> None:
    identity = frame.select(columns)
    if identity.null_count().row(0) != (0,) * len(columns) or identity.n_unique() != identity.height:
        raise ValueError(f"{name} needs unique, non-null {columns}")


def _check_roster(queries: pl.DataFrame) -> None:
    _identity(queries, ("qid",), "signed roster")
    if queries.is_empty() or not queries.select(pl.col("truth_key").str.len_bytes().gt(0).fill_null(False).all()).item():
        raise ValueError("signed roster needs at least one query and a metric truth key for every query")


def _check_rows(queries: pl.DataFrame, rows: pl.DataFrame, rank_column: str | None) -> None:
    _identity(rows, KEY, "candidate slate")
    if not rows.select(pl.col("metric_key").str.len_bytes().gt(0).all()).item():
        raise ValueError("candidate metric keys must be nonempty")
    if not rows.join(queries.select("qid"), on="qid", how="anti").is_empty():
        raise ValueError("candidate slate includes queries outside the signed roster")
    if rank_column is None:
        if not rows.select(pl.col("score").is_finite().fill_null(False).all()).item():
            raise ValueError("every candidate needs a finite score")
    else:
        _identity(rows, ("qid", rank_column), "issued ranks")
        if not rows.schema[rank_column].is_integer() or not rows.select(pl.col(rank_column).gt(0).all()).item():
            raise ValueError("issued ranks must be positive integers")


def query_outcomes(
    queries: pl.DataFrame,
    rows: pl.DataFrame,
    *,
    rank_column: str | None = None,
) -> pl.DataFrame:
    """Compute recall and MRR@25 terms on the full roster, retaining empty slates.

    Rows cover the complete proposed slate and must be deduplicated by metric key.
    By default a score uses the competition's expected tie convention. When a
    rank column is supplied, use the issued order, including any recorded gaps.
    """
    _check_roster(queries)
    _check_rows(queries, rows, rank_column)
    rows = rows.join(queries.select("qid", "truth_key"), on="qid", validate="m:1").with_columns(
        found=pl.col("metric_key") == pl.col("truth_key"),
    )
    if rank_column is not None:
        result = rows.filter("found").select(
            "qid", "found",
            pl.when(pl.col(rank_column) <= MAX_RANK).then(1.0 / pl.col(rank_column)).otherwise(0.0).alias("rr"),
        )
    elif rows.is_empty():
        result = rows.select("qid", "found", rr=pl.lit(0.0))
    else:
        rows = rows.sort("qid")
        qid = rows["qid"].to_numpy()
        starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
        rr = grouped_rr(starts, rows["found"].to_numpy(), rows["score"].to_numpy())
        result = rows[starts].select("qid").with_columns(
            pl.Series("found", np.isfinite(rr)),
            pl.Series("rr", np.nan_to_num(rr)),
        )
    return queries.select("qid").join(result, on="qid", how="left", maintain_order="left").with_columns(
        pl.col("found").fill_null(False), pl.col("rr").fill_null(0.0),
    )


def fixed_score_blend(left: pl.DataFrame, right: pl.DataFrame) -> pl.DataFrame:
    """Add equal-weight query z-scores on the exact same metric-key slate."""
    left, right = (tape.select(*KEY, pl.col("score").cast(pl.Float64)) for tape in (left, right))
    for tape in (left, right):
        _identity(tape, KEY, "fixed blend slate")
        if not tape.select(pl.col("score").is_finite().fill_null(False).all()).item():
            raise ValueError("fixed blend needs finite scores on the complete slate")
    joined = left.join(right.rename({"score": "other"}), on=KEY, validate="1:1")
    if len(joined) != len(left) or len(joined) != len(right):
        raise ValueError("fixed blend arms must contain the same metric keys")

    def z(name):
        values = pl.col(name)
        spread = values.std(ddof=0).over("qid")
        return pl.when(spread > 0).then((values - values.mean().over("qid")) / spread).otherwise(0.0)

    return joined.select(*KEY, score=z("score") + z("other"))


def _class_weights(queries: pl.DataFrame) -> list[tuple[np.ndarray, np.ndarray, float]]:
    if "cls" not in queries.columns:
        raise ValueError("board class weighting requires signed C1, C2 and C3 labels")
    labels = queries["cls"].to_numpy()
    missing = set(CLASS_MIX).difference(labels)
    extra = set(labels).difference(CLASS_MIX)
    if missing or extra:
        mass = sum(CLASS_MIX[label] for label in missing)
        raise ValueError(f"unsupported board class mixture: missing mass {mass:.2f}, unknown labels {extra}")
    parts = []
    for label, mass in CLASS_MIX.items():
        select = np.flatnonzero(labels == label)
        parts.append((select, np.ones(len(select)), mass))
    return parts


def _chemistry_weights(
    queries: pl.DataFrame, chemistry_weights: pl.DataFrame, cohort: str | None,
) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], list[dict]]:
    """Use the complete W1 probe's cell masses on a signed W1 subset."""
    if cohort not in {"w1", "w1-disj"}:
        raise ValueError("W1 probe weights require cohort='w1' or 'w1-disj'")
    cells = ("pool", "absent")
    if "pool" not in queries.columns:
        raise ValueError("chemistry weighting requires a signed source pool for every query")
    chemistry_weights = chemistry_weights.with_columns(pl.col("qid").cast(queries.schema["qid"]))
    _identity(chemistry_weights, ("qid",), "chemistry weight table")
    if not chemistry_weights.select(
        (pl.col("weight").is_finite() & pl.col("weight").gt(0)).fill_null(False).all()
    ).item() or chemistry_weights.select(cells).null_count().row(0) != (0, 0):
        raise ValueError("chemistry probe must contain finite positive weights and defined cells")
    total = chemistry_weights["weight"].sum()
    if not np.isclose(total, 1.0):
        raise ValueError("chemistry probe weights must sum to one across the complete W1 reference")
    declared = tuple(col for col in cells if col in queries.columns)
    weighted = queries.select("qid", *declared).join(
        chemistry_weights.select("qid", "weight", *cells),
        on="qid", how="left", validate="1:1", maintain_order="left", suffix="_probe",
    )
    if weighted["weight"].null_count():
        raise ValueError("chemistry reference must cover every signed query")
    if cohort == "w1" and weighted.height != chemistry_weights.height:
        raise ValueError("full W1 weighting requires the complete reference query roster")
    for col in declared:
        if not weighted.select((pl.col(col) == pl.col(col + "_probe")).fill_null(False).all()).item():
            raise ValueError(f"chemistry weight {col} disagrees with the signed roster")

    pool = weighted["pool_probe"].to_numpy()
    absent = weighted["absent_probe" if "absent" in declared else "absent"].to_numpy()
    weight = weighted["weight"].to_numpy()
    parts = []
    support = []
    targets = chemistry_weights.group_by(*cells).agg(pl.col("weight").sum(), pl.len()).sort(*cells)
    for name, is_absent, mass, count in targets.iter_rows():
        select = np.flatnonzero((pool == name) & (absent == is_absent))
        parts.append((select, weight[select], mass / total))
        support.append({
            "pool": name,
            "absent": is_absent,
            "target_mass": mass / total,
            "retained_reference_mass": float(weight[select].sum()) / total,
            "reference_queries": count,
            "queries": len(select),
        })
    missing = sum(cell["target_mass"] for cell in support if cell["queries"] == 0)
    if missing:
        raise ValueError(f"unsupported W1 chemistry mixture: missing target mass {missing:.4f}")
    return parts, support


def _family_grid(
    measures: np.ndarray,
    family: np.ndarray,
    groups: list[tuple[np.ndarray, np.ndarray, float]],
    n_families: int,
    draws: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Ratio estimates under one paired resample of complete families."""
    shape = (n_families, len(groups))
    numerator = np.zeros((*shape, measures.shape[1]))
    denominator = np.zeros(shape)
    for j, (indices, weight, _) in enumerate(groups):
        np.add.at(numerator[:, j], family[indices], measures[indices] * weight[:, None])
        np.add.at(denominator[:, j], family[indices], weight)
    mass = np.array([group[2] for group in groups])

    def weighted(draw):
        scores = (draw @ numerator.reshape(n_families, -1)).reshape(len(draw), *numerator.shape[1:])
        counts = draw @ denominator
        supported = (counts > 0).all(axis=1)
        return np.einsum("bgm,g->bm", scores[supported] / counts[supported, :, None], mass)

    point = weighted(np.ones((1, n_families)))[0]
    rng = np.random.default_rng(0)
    probabilities = np.full(n_families, 1 / n_families)
    samples = [
        weighted(rng.multinomial(n_families, probabilities, size=min(128, draws - start)))
        for start in range(0, draws, 128)
    ]
    return point, np.concatenate(samples)


def paired_report(
    queries: pl.DataFrame,
    candidate: pl.DataFrame,
    controls: Mapping[str, pl.DataFrame],
    *,
    chemistry_weights: pl.DataFrame | None = None,
    board_class_mix: bool = False,
    cohort: str | None = None,
    rank_columns: Mapping[str, str] | None = None,
    draws: int = 2000,
) -> dict:
    """Report each paired arm on one roster.

    Proposal is RR on newly supported truths minus control RR on lost truths.
    Ranking is RR change where both slates contain the truth. Claiming
    proposal effects requires complete pre-truncation slates for all arms.
    The signed class mix and the W1 chemistry probe are separate estimands.
    Each requires support for its positive-mass cells. Family resamples keep
    arms and cell contributions paired, including for cross-cell families.
    """
    _check_roster(queries)
    if not controls or "candidate" in controls or draws < 1:
        raise ValueError("expected at least one distinct control and one bootstrap draw")
    if queries["family"].null_count():
        raise ValueError("every signed query needs a family")
    queries = queries.sort("qid")
    rank_columns = rank_columns or {}
    arms = {"candidate": candidate, **controls}
    if set(rank_columns).difference(arms):
        raise ValueError("rank column references an unknown arm")
    family = queries["family"].rank("dense").to_numpy().astype(np.int64) - 1
    n_families = int(family.max()) + 1
    ends = {
        name: query_outcomes(queries, rows, rank_column=rank_columns.get(name))
        for name, rows in arms.items()
    }
    groups = {"plain": [(np.arange(queries.height), np.ones(queries.height), 1.0)]}
    if board_class_mix:
        groups["board_class_mix"] = _class_weights(queries)
    chemistry_support = None
    if chemistry_weights is not None:
        groups["board_chemistry"], chemistry_support = _chemistry_weights(queries, chemistry_weights, cohort)

    c = ends.pop("candidate")
    cr, cf = c["rr"].to_numpy(), c["found"].to_numpy()
    values = {"candidate_mrr25": cr, "candidate_recall": cf}
    for name, rows in ends.items():
        rr, found = rows["rr"].to_numpy(), rows["found"].to_numpy()
        gain, loss = cf & ~found, found & ~cf
        values.update({
            f"{name}_mrr25": rr,
            f"{name}_recall": found,
            f"{name}_delta_mrr25": cr - rr,
            f"{name}_delta_recall": gain.astype(np.int8) - loss,
            f"{name}_gained_truth": gain,
            f"{name}_lost_truth": loss,
            f"{name}_shared_truth": cf & found,
            f"{name}_proposal_delta_mrr25": cr * gain - rr * loss,
            f"{name}_ranking_delta_mrr25": (cr - rr) * (cf & found),
        })
    measures = np.column_stack(tuple(values.values()))
    report = {
        "queries": queries.height,
        "families": n_families,
        "bootstrap_draws": draws,
        "class_counts": (
            dict(queries.group_by("cls").len().iter_rows()) if "cls" in queries.columns else None
        ),
    }
    for name, strata in groups.items():
        point, samples = _family_grid(measures, family, strata, n_families, draws)
        limits = np.quantile(samples, [.025, .975], axis=0).T.tolist() if samples.size else [None] * len(values)
        report[name] = {
            "usable_bootstrap_draws": len(samples),
            "metrics": {
                key: {"estimate": float(estimate), "ci95": ci}
                for key, estimate, ci in zip(values, point, limits, strict=True)
            },
        }
    if chemistry_support is not None:
        report["board_chemistry"]["reference_cells"] = chemistry_support
    return report


def swapguard_report(
    queries: pl.DataFrame,
    right: pl.DataFrame,
    perm: pl.DataFrame,
    matched_wrong: pl.DataFrame,
) -> dict:
    """Use the archived perm slate for MRR and the fixed right slate for rho.

    All views use the same signed query roster. Matched wrong scores must cover
    the exact right-spectrum candidate keys. Report the number of queries
    that contribute a defined Spearman coefficient.
    """
    right_end = query_outcomes(queries, right)
    perm_end = query_outcomes(queries, perm)
    if right["qid"].n_unique() != queries.height or perm["qid"].n_unique() != queries.height:
        raise ValueError("both SwapGuard archives must cover the entire signed query roster")
    matched_end = query_outcomes(queries, matched_wrong)
    paired = right.select(*KEY, "score").join(
        matched_wrong.select(*KEY, "score"), on=KEY, validate="1:1", suffix="_wrong",
    )
    if paired.height != right.height or paired.height != matched_wrong.height:
        raise ValueError("matched wrong spectra must score the same metric keys as right spectra")
    rho = paired.group_by("qid").agg(pl.corr("score", "score_wrong", method="spearman").alias("rho"))
    defined = rho.filter(pl.col("rho").is_finite())["rho"]
    skipped = rho.height - len(defined)
    rho_median = defined.median()
    perm_mrr = perm_end["rr"].mean()
    return {
        "queries": queries.height,
        "right_mrr25": right_end["rr"].mean(),
        "right_recall": right_end["found"].mean(),
        "perm_mrr25": perm_mrr,
        "perm_recall": perm_end["found"].mean(),
        "matched_wrong_mrr25": matched_end["rr"].mean(),
        "median_rho": rho_median,
        "rho_usable": len(defined),
        "rho_undefined": skipped,
        "perm_cap": PERM_CAP,
        "rho_cap": RHO_CAP,
        "passed": perm_mrr <= PERM_CAP and rho_median is not None and rho_median <= RHO_CAP,
    }
