"""Read fixed localization scores on frozen slates with whole-family calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from casmi.metric import TIE_RTOL, grouped_rr
from scripts.iso_unified.evaluate import paired

IDENTITY = ["qid", "ik14"]
WEIGHTS = (0., .125, .25, .5, 1., 2., 4.)
TANI_TIE = .02
NP_STACK = ("e2e", "kin2", "s1p_xe")
FUSION_BASES = {
    "np500-table": ("neighbor_analog", "e2e_kin2_s1p_xe"),
    "np500-table_perm": (),
    "w1-disjoint": ("neighbor_analog", "full", "noprov", "full_2q", "noprov_2q"),
    "h1-k128": ("neighbor_analog", "stage2_score", "h1_release_stage2_2q", "e2e"),
}
BASELINE_COLS = (*NP_STACK, "full", "noprov", "full_2q", "noprov_2q",
                 "stage2_score", "h1_release_stage2_2q")
POSITION_FIELDS = ("strict_pairs", "strict_wins", "strict_ties", "mapped_pairs", "mapped_wins", "mapped_ties")


@dataclass
class RankLayout:
    """One issued key-deduplicated RR view for all arms of a fixed slate."""

    starts: np.ndarray
    truth: np.ndarray
    keys: list[str | None]
    positions: np.ndarray
    size: int

    @classmethod
    def of(cls, rows: pl.DataFrame, queries: pl.DataFrame) -> RankLayout:
        qid = rows["qid"].to_numpy()
        starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]]) if len(qid) else np.zeros(0, dtype=int)
        ordered = queries["qid"].to_numpy()
        positions = np.searchsorted(ordered, qid[starts])
        if (positions >= len(ordered)).any() or not np.array_equal(ordered[positions], qid[starts]):
            raise ValueError("ranking rows contain an unknown physical query")
        return cls(starts, rows["is_true"].to_numpy(), rows["key"].to_list(), positions, len(ordered))

    def rr(self, score: np.ndarray) -> np.ndarray:
        result = np.zeros(self.size)
        if len(self.starts):
            values = grouped_rr(self.starts, self.truth, score, keys=self.keys)
            result[self.positions] = np.nan_to_num(values, nan=0.)
        return result


def finite_values(rows: pl.DataFrame, name: str) -> np.ndarray:
    score = rows[name].cast(pl.Float64).to_numpy().copy()
    score[~np.isfinite(score)] = np.nan
    return score


def family_folds(queries: pl.DataFrame) -> tuple[np.ndarray, str]:
    """Use a closed archived split when present, otherwise balance whole families."""
    if queries["family"].null_count():
        raise ValueError("all queries need a known family")
    if "fold_family" in queries.columns:
        archived = queries.group_by("family").agg(pl.col("fold_family").n_unique().alias("folds"))
        if (queries["fold_family"].null_count() or archived["folds"].max() != 1
                or sorted(queries["fold_family"].unique().to_list()) != list(range(5))):
            raise ValueError("archived family folds are incomplete or assign a family to multiple folds")
        return queries["fold_family"].to_numpy(), "archived"
    counts = queries.group_by("family").len().sort(["len", "family"], descending=[True, False])
    if len(counts) < 5:
        raise ValueError("five-fold fusion requires at least five disjoint families")
    sizes = np.zeros(5, dtype=int)
    mapping = {}
    for family, count in counts.iter_rows():
        i = int(np.argmin(sizes))
        sizes[i] += count
        mapping[family] = i
    return np.array([mapping[key] for key in queries["family"]], dtype=np.int8), "balanced_whole_family"


def zscore(name: str) -> pl.Expr:
    values = pl.when(pl.col(name).is_finite()).then(pl.col(name).cast(pl.Float64))
    scale = values.std(ddof=0).over("qid")
    return pl.when(values.is_not_null()).then(
        pl.when(scale > 0).then((values - values.mean().over("qid")) / scale).otherwise(0.)
    )


def _best_arm(reads: np.ndarray, train: np.ndarray) -> int:
    train_mrr = reads[:, train].mean(axis=1)
    return int(np.flatnonzero(train_mrr >= train_mrr.max() - 1.e-12)[0])


def family_oof(
    rows: pl.DataFrame, queries: pl.DataFrame, base_rr: dict[str, np.ndarray], bases: tuple[str, ...], site: str
) -> tuple[dict[str, np.ndarray], dict]:
    """Select one nonnegative site-evidence coefficient using only the other four families' folds."""
    if not bases:
        return {}, {}
    fold, source = family_folds(queries)
    if tuple(sorted(set(fold))) != tuple(range(5)):
        raise ValueError("family OOF requires all five folds")
    active = rows.filter(pl.col(site).is_finite()).get_column("qid").unique()
    scoped_queries = queries.filter(pl.col("qid").is_in(active.implode()))
    scoped = rows.join(scoped_queries.select("qid"), on="qid", how="semi", maintain_order="left")
    local_rank = RankLayout.of(scoped, scoped_queries)
    at = np.searchsorted(queries["qid"].to_numpy(), scoped_queries["qid"].to_numpy())
    site_delta = np.nan_to_num(finite_values(scoped, site), nan=0.)
    info = {
        "fold_source": source, "fold_sizes": np.bincount(fold, minlength=5).tolist(),
        "site": site, "weight_grid": WEIGHTS, "fit_objective": "maximum mean training MRR@25; ties choose lowest weight",
        "models": {},
    }
    outputs = {}
    scoped = scoped.with_columns(*(zscore(base).alias(f"z_{base}") for base in bases))
    for base in bases:
        raw = base_rr[base]
        reads = np.broadcast_to(raw, (len(WEIGHTS), len(raw))).copy()
        standardized = finite_values(scoped, f"z_{base}")
        for i, weight in enumerate(WEIGHTS[1:], 1):
            reads[i, at] = local_rank.rr(standardized + weight * site_delta)
        pred = raw.copy()
        weights = []
        for i in range(5):
            held = fold == i
            best = _best_arm(reads, ~held)
            pred[held] = reads[best, held]
            weights.append(WEIGHTS[best])
        outputs[f"{base}_plus_{site}_oof"] = pred
        info["models"][base] = weights
    return outputs, info


def _position(group: pl.DataFrame) -> tuple[int, ...]:
    # A single deterministic drawing per competition identity keeps aliases out
    # of pair counts. Both sides must map to the same measured analog.
    columns = ["ref_ordinal", "ref_tani", "formula", "edit_descriptor", "edit_signature", "localization", "is_true"]
    values = group.unique(subset=["key"], maintain_order=True).select(columns).rows()
    positives = [row[:-1] for row in values if row[-1]]
    rivals = [row[:-1] for row in values if not row[-1]]
    out = [0] * len(POSITION_FIELDS)
    for ref, tani, formula, edit, site, ll in positives:
        for other_ref, other_tani, other_formula, other_edit, other_site, other_ll in rivals:
            if ref != other_ref or formula != other_formula or abs(tani - other_tani) > TANI_TIE + 1.e-12:
                continue
            if site == other_site:
                continue
            tol = TIE_RTOL * max(1., abs(ll))
            cmp = int(ll > other_ll + tol), int(abs(ll - other_ll) <= tol)
            out[3] += 1
            out[4] += cmp[0]
            out[5] += cmp[1]
            if edit is not None and edit == other_edit:
                out[0] += 1
                out[1] += cmp[0]
                out[2] += cmp[1]
    return tuple(out)


def position_per_query(rows: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    """Count distinct exact edit/site pairs and the broader mapped near-tie diagnostic."""
    valid = rows.filter(
        pl.col("mapped"), pl.col("key").is_not_null(), pl.col("formula").is_not_null(),
        pl.col("ref_ordinal").is_not_null(), pl.col("ref_tani").is_finite(),
        pl.col("edit_signature").is_not_null(), pl.col("localization").is_finite(),
    )
    counts = [(group["qid"][0], *_position(group)) for group in valid.partition_by("qid", maintain_order=True)]
    schema = {"qid": queries.schema["qid"], **{name: pl.UInt32 for name in POSITION_FIELDS}}
    count = pl.DataFrame(counts, schema=schema, orient="row")
    return queries.select("qid").join(count, on="qid", how="left", validate="1:1", maintain_order="left").with_columns(
        pl.col(POSITION_FIELDS).fill_null(0)
    )


def position_summary(queries: pl.DataFrame, stem: str) -> dict:
    n, wins, ties = queries.select(pl.col([f"{stem}_pairs", f"{stem}_wins", f"{stem}_ties"]).sum()).row(0)
    used = queries.filter(pl.col(f"{stem}_pairs") > 0)
    paired_gain = None
    if len(used):
        share = ((used[f"{stem}_wins"] + .5 * used[f"{stem}_ties"]) / used[f"{stem}_pairs"]).to_numpy()
        paired_gain = paired(share - .5, used["family"].to_numpy())
    return dict(pairs=n, queries=len(used), wins=wins, ties=ties, losses=n-wins-ties,
                win_rate=wins/n if n else None, tie_adjusted_win_rate=(wins+.5*ties)/n if n else None,
                mean_query_tie_adjusted_win_rate_minus_half=paired_gain)


def _scopes(queries: pl.DataFrame) -> dict[str, pl.Expr]:
    result = {"all": pl.lit(True)}
    if "cell" in queries.columns:
        result.update({str(cell): pl.col("cell") == cell for cell in queries["cell"].drop_nulls().unique().sort()})
    if "mass" in queries.columns:
        result["mass_ge_550"] = pl.col("mass") >= 550
    if "low_tani" in queries.columns:
        result["tani_lt_0p3"] = pl.col("low_tani").fill_null(False)
    return result


def _coverage(queries: pl.DataFrame, rows: pl.DataFrame, coverage: pl.DataFrame) -> pl.DataFrame:
    if coverage["qid"].n_unique() != len(coverage) or coverage.join(queries.select("qid"), on="qid", how="anti").height:
        raise ValueError("coverage must map to at most one physical row per declared query")
    all_support = rows.group_by("qid").agg(
        truth_reachable=pl.col("is_true").any(),
        scored=pl.col("localization").is_finite().any(),
        scored_truth=(pl.col("is_true") & pl.col("localization").is_finite()).any(),
        mapped_count=pl.col("mapped").sum(),
    )
    if {"mass_delta", "shifted_peaks", "unshifted_peaks"} <= set(coverage.columns):
        physical = ((pl.col("mass_delta").abs() > .5) & (pl.col("shifted_peaks") >= 2)
                    & (pl.col("unshifted_peaks") >= 2)).fill_null(False)
        if coverage.filter(pl.col("covered").fill_null(False) != physical).height:
            raise ValueError("coverage labels disagree with the registered physical peak/delta criterion")
    if all_support.filter(pl.col("scored")).join(
        coverage.filter(pl.col("covered")).select("qid"), on="qid", how="anti"
    ).height:
        raise ValueError("scoring used a query that fell outside the registered coverage rule")
    return (queries.join(coverage, on="qid", how="left", validate="1:1", maintain_order="left")
            .join(all_support, on="qid", how="left", validate="1:1", maintain_order="left")
            .with_columns(pl.col("covered", "truth_reachable", "scored", "scored_truth").fill_null(False),
                          pl.col("mapped_count").fill_null(0)))


def _summary(queries: pl.DataFrame, arms: list[str], fusion: dict[str, str]) -> dict:
    mean = queries.select(pl.col(arms).mean()).row(0, named=True)
    count = len(queries)
    covered = int(queries["covered"].sum())
    return {
        "queries": count, "eligible": covered, "coverage": covered/count,
        "scored": int(queries["scored"].sum()), "scored_truth": int(queries["scored_truth"].sum()),
        "truth_reachable": int(queries["truth_reachable"].sum()),
        "mrr_at_25": mean,
        "fusion_delta": {arm: paired((queries[arm] - queries[base]).to_numpy(), queries["family"].to_numpy())
                         for arm, base in fusion.items()},
        "positional": {"strict_edit": position_summary(queries, "strict"),
                       "any_mapped_near_tie": position_summary(queries, "mapped")},
    }


def _full_w1(panel, native: pl.DataFrame, per: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    """Apply the K128 residual to the complete frozen W1 parent shelf."""
    shelf = panel.shelf
    bases = ("full", "noprov", "full_2q", "noprov_2q")
    sites = tuple(name for name in ("localization", "site_shuffle") if name in native.columns)
    rows = shelf.join(native.select(*IDENTITY, *sites), on=IDENTITY, how="left", validate="1:1").sort(IDENTITY)
    if len(rows) != len(shelf) or set(bases) - set(rows.columns):
        raise ValueError("incomplete W1 full parent comparator")
    check = native.select(*IDENTITY, "key", "is_true").join(
        shelf.select(*IDENTITY, pl.col("key").alias("parent_key"), pl.col("is_true").alias("parent_true")),
        on=IDENTITY, validate="1:1",
    )
    if len(check) != len(native) or check.filter(
        ~pl.col("key").eq_missing(pl.col("parent_key")) | (pl.col("is_true") != pl.col("parent_true"))
    ).height:
        raise ValueError("the native candidate geometry differs from the W1 full parent")
    rank = RankLayout.of(rows, per)
    scores = {name: rank.rr(finite_values(rows, name)) for name in bases}
    fits = {}
    fusion = {}
    for site in sites:
        predictions, fits[site] = family_oof(rows, per, scores, bases, site)
        scores.update(predictions)
        fusion.update({arm: arm.removesuffix(f"_plus_{site}_oof") for arm in predictions})
    view = per.with_columns(*(pl.Series(name, score) for name, score in scores.items()))
    out = {}
    for label, condition in _scopes(view).items():
        part = view.filter(condition)
        if part.height:
            out[label] = {
                "queries": len(part), "mrr_at_25": part.select(pl.col(list(scores)).mean()).row(0, named=True),
                "fusion_delta": {
                    arm: paired((part[arm] - part[base]).to_numpy(), part["family"].to_numpy())
                    for arm, base in fusion.items()
                },
            }
    out_gate = {base: out["all"]["fusion_delta"][f"{base}_plus_localization_oof"]["delta"] > 0. for base in bases}
    per = per.with_columns(*(pl.Series(f"full_shelf_{name}", score) for name, score in scores.items()))
    return {"issued_rows": len(rows), "scopes": out, "fusion": fits, "oof_positive_lift": out_gate}, per


def read_panel(panel, evidence: pl.DataFrame, coverage: pl.DataFrame) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    """Read an untouched score tape and fit only an optional scalar in family OOF."""
    queries = panel.queries.sort("qid")
    if queries["qid"].n_unique() != len(queries):
        raise ValueError("query registry must be unique")
    rows = panel.rows
    if evidence.join(rows.select(IDENTITY), how="anti", on=IDENTITY).height:
        raise ValueError("evidence contains drawings outside the frozen slate")
    float_cols = ["localization", "ref_tani", "neighbor_analog"]
    if "site_shuffle" in evidence.columns:
        float_cols.append("site_shuffle")
    rows = rows.join(evidence, how="left", on=IDENTITY, validate="1:1").sort(IDENTITY).with_columns(
        pl.col(float_cols).cast(pl.Float64),
        pl.col("mapped").fill_null(False),
    )
    check = rows[["qid", "key", "is_true"]].join(queries.select("qid", "truth_key"), on="qid", validate="m:1")
    if check.filter(((pl.col("key") == pl.col("truth_key")).fill_null(False)) != pl.col("is_true")).height:
        raise ValueError("candidate truth flags disagree with the registered metric keys")
    rank = RankLayout.of(rows, queries)
    fields = ["neighbor_analog", *[name for name in BASELINE_COLS if name in rows.columns]]
    if all(name in rows.columns for name in NP_STACK):
        means = [zscore(name) for name in NP_STACK]
        rows = rows.with_columns((sum(means) / len(means)).alias("e2e_kin2_s1p_xe"))
        fields.append("e2e_kin2_s1p_xe")
    bases = FUSION_BASES[panel.name]
    if set(bases) - set(fields):
        raise ValueError(f"frozen score tape for {panel.name} lacks {sorted(set(bases) - set(fields))}")
    cols = {name: rank.rr(finite_values(rows, name)) for name in fields}
    primary = finite_values(rows, "localization")
    cols["localization"] = rank.rr(primary)
    cols["localization_neutral"] = rank.rr(np.nan_to_num(primary, nan=0.))
    cols["uniform"] = rank.rr(np.zeros(len(rows)))
    cols["mapped_uniform"] = rank.rr(np.where(np.isfinite(primary), 0., np.nan))
    rows = rows.with_columns(pl.Series("localization_neutral", np.nan_to_num(primary, nan=0.)))
    controls = {}
    if "site_shuffle" in rows.columns:
        shuffled = finite_values(rows, "site_shuffle")
        if not np.array_equal(np.isfinite(primary), np.isfinite(shuffled)):
            raise ValueError("shuffled-site control uses different candidate support")
        cols["site_shuffle"] = rank.rr(shuffled)
        controls["localization"] = "site_shuffle"
    fusion = {}
    learned = {}
    sites = ("localization", "site_shuffle") if "site_shuffle" in rows.columns else ("localization",)
    for site in sites:
        predictions, fit = family_oof(rows, queries, cols, bases, site)
        cols.update(predictions)
        learned[site] = fit
        fusion.update({arm: arm.removesuffix(f"_plus_{site}_oof") for arm in predictions})
    positions = position_per_query(rows, queries)
    per = (_coverage(queries, rows, coverage).with_columns(*(pl.Series(name, scores) for name, scores in cols.items()))
           .join(positions, on="qid", validate="1:1", maintain_order="left"))
    summary = {}
    for label, condition in _scopes(per).items():
        subset = per.filter(condition)
        if subset.height:
            summary[label] = _summary(subset, list(cols), fusion | controls)
    gates = {base: summary["all"]["fusion_delta"][f"{base}_plus_localization_oof"]["delta"] > 0.
             for base in bases}
    shelf_read = {}
    if panel.name == "w1-disjoint" and getattr(panel, "shelf", None) is not None:
        shelf, per = _full_w1(panel, rows, per)
        shelf_read["full_shelf"] = shelf
    return {
        "scopes": summary, "fusion": learned, "oof_positive_lift": gates,
        "positional_tanimoto_gap_max": TANI_TIE,
        "standalone_policy": "primary gives an unscored truth zero RR; neutral control fills abstentions with zero score",
        **shelf_read,
    }, per, rows


def _spearman(common: pl.DataFrame, score: str) -> dict:
    other = f"perm_{score}"
    finite = common.filter(pl.col(score).is_finite(), pl.col(other).is_finite())
    grouped = finite.group_by("qid").agg(
        left_values=pl.col(score).n_unique(), right_values=pl.col(other).n_unique(),
        rho=pl.corr(score, other, method="spearman"),
    )
    usable = grouped.filter(pl.col("left_values") > 1, pl.col("right_values") > 1, pl.col("rho").is_finite())
    return {
        "finite_rows": len(finite), "queries_with_finite_rows": len(grouped), "usable_queries": len(usable),
        "median_rho": usable["rho"].median(),
    }


def _frozen_permutation(queries: pl.DataFrame, rows: pl.DataFrame, fit: dict, rank: RankLayout) -> dict:
    """Replay the right spectrum's fold coefficients on the corresponding swap families."""
    fold, _ = family_folds(queries)
    physical = np.nan_to_num(finite_values(rows, "localization"), nan=0.)
    ids = rows["qid"].to_numpy()
    out = {}
    for base, weights in fit["models"].items():
        raw = finite_values(rows, base)
        coef = np.asarray(weights)[fold]
        base_rr = rank.rr(raw)
        if np.any(coef):
            weights_by_row = coef[np.searchsorted(queries["qid"].to_numpy(), ids)]
            z = rows.select(zscore(base).alias(base))[base].to_numpy()
            active = rows.filter(pl.col("localization").is_finite())["qid"].unique().to_numpy()
            used = (weights_by_row != 0.) & np.isin(ids, active)
            fused = rank.rr(np.where(used, z + weights_by_row * physical, raw))
        else:
            fused = base_rr
        out[base] = {"baseline_mrr": float(base_rr.mean()), "fused_mrr": float(fused.mean()),
                     "delta": paired(fused - base_rr, queries["family"].to_numpy()), "weights": weights}
    return out


def permutation(right_panel, right_rows: pl.DataFrame, perm_panel, perm_rows: pl.DataFrame,
                right_fit: dict | None = None) -> dict:
    """Compare the two independently issued K64 slates on common drawn candidates."""
    identity = ["qid", "truth_key"]
    right_queries = right_panel.queries.sort("qid")
    queries = perm_panel.queries.sort("qid")
    if not right_queries.select(identity).equals(queries.select(identity)):
        raise ValueError("right and permuted lanes belong to different truth rosters")
    if not right_queries["family"].equals(queries["family"]):
        raise ValueError("right and permuted lanes assign different query families")
    cols = ["localization", "localization_neutral"]
    common = right_rows.select(*IDENTITY, *cols).join(
        perm_rows.select(*IDENTITY, *[pl.col(c).alias(f"perm_{c}") for c in cols]),
        on=IDENTITY, validate="1:1",
    )
    raw, neutral = (_spearman(common, name) for name in cols)
    # A constant raw vector carries no rank information, so an undefined rho
    # stays missing even when the neutral-fill diagnostic happens to be finite.
    rho = raw["median_rho"]
    rank = RankLayout.of(perm_rows, queries)
    mrr = float(rank.rr(finite_values(perm_rows, "localization")).mean())
    neutral_mrr = float(rank.rr(finite_values(perm_rows, "localization_neutral")).mean())
    uniform_mrr = float(rank.rr(np.zeros(len(perm_rows))).mean())
    return {
        "common_drawing_rows": len(common), "common_drawing_queries": common["qid"].n_unique(),
        "raw_spearman": raw, "neutral_fill_spearman": neutral, "table_perm_mrr_at_25": mrr,
        "neutral_fill_table_perm_mrr_at_25": neutral_mrr, "uniform_table_perm_mrr_at_25": uniform_mrr,
        "gates": {"table_perm_mrr_le_0p100": mrr <= .100, "median_raw_spearman_le_0p25": rho is not None and rho <= .25},
        "right_fitted_fusion_replay": _frozen_permutation(queries, perm_rows, right_fit, rank) if right_fit else {},
    }
