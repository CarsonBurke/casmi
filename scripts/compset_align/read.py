"""Read fixed CompSet arms on the registered query and candidate slates."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl

from scripts.frontier_autopsy.ranking import ENGINES, IDENTITY, SCALES, Layout, _indices, blend, standard_matrix, values
from scripts.iso_unified.evaluate import paired
from scripts.modifinder_align.read import family_folds, zscore

PERM_MRR_MAX = .100
PERM_RHO_MAX = .25
FOUR = "four_engine_oof"
_FUSION = {"w1-disjoint": ("full_2q",), "h1-k128": ("stage2_score",)}


def _bind(panel, scores: pl.DataFrame, signals: tuple[str, ...]) -> pl.DataFrame:
    selected = scores.select(*IDENTITY, *signals)
    identity = panel.rows.select(IDENTITY)
    if selected.join(identity, on=IDENTITY, how="anti").height:
        raise ValueError(f"{panel.name}: score rows outside the archived drawing slate")
    return panel.rows.join(selected, on=IDENTITY, how="left", validate="1:1").sort(IDENTITY)


def _canonical(rows: pl.DataFrame, arms: tuple[str, ...], suffix: str = "") -> pl.DataFrame:
    return (
        rows.select(
            "qid", pl.coalesce("key", pl.concat_str(pl.lit("!"), "ik14")).alias("_key"), *arms
        )
        .group_by("qid", "_key")
        .agg(*(
            pl.when(pl.col(name).is_finite()).then(pl.col(name)).max().alias(name + suffix) for name in arms
        ))
    )


def _rhos(
    right: pl.DataFrame, swap: pl.DataFrame, arms: tuple[str, ...], queries: pl.DataFrame
) -> tuple[dict, dict[str, np.ndarray]]:
    canonical = _canonical(right, arms).join(
        _canonical(swap, arms, "__swap"), on=("qid", "_key"), validate="1:1"
    )
    stats, by_query = {}, {}
    for name in arms:
        other = name + "__swap"
        finite = canonical.filter(pl.col(name).is_finite(), pl.col(other).is_finite())
        groups = finite.group_by("qid").agg(
            left_values=pl.col(name).n_unique(), right_values=pl.col(other).n_unique(),
            rho=pl.corr(name, other, method="spearman"),
        )
        good = groups.filter(pl.col("left_values") > 1, pl.col("right_values") > 1, pl.col("rho").is_finite())
        rho = queries.select("qid").join(good.select("qid", "rho"), on="qid", how="left", validate="1:1",
                                         maintain_order="left")["rho"].to_numpy()
        by_query[name] = rho
        stats[name] = {
            "common_keys": canonical.height,
            "common_finite_keys": finite.height,
            "queries_with_finite_keys": groups.height,
            "usable_queries": good.height,
            "median_rho": good["rho"].median(),
        }
    return stats, by_query



def _truth_formula_rr(
    rows: pl.DataFrame, queries: pl.DataFrame, arms: tuple[str, ...],
) -> tuple[dict, dict[str, np.ndarray]]:
    """Label-conditioned rank within the truth's formula, keeping all queries."""
    if "formula" not in rows.columns:
        return {}, {}
    observed = rows.filter("is_true", pl.col("formula").is_not_null()).group_by("qid").agg(
        _draw_formula=pl.col("formula").first(), _draw_formulas=pl.col("formula").n_unique(),
    )
    if observed.filter(pl.col("_draw_formulas") != 1).height:
        raise ValueError("multiple formulas on the normalized truth key")
    assigned = queries.select("qid", *(["truth_formula"] if "truth_formula" in queries.columns else []))
    assigned = assigned.join(observed, on="qid", how="left", validate="1:1")
    if "truth_formula" in assigned.columns:
        assigned = assigned.with_columns(_formula=pl.coalesce("truth_formula", "_draw_formula"))
    else:
        assigned = assigned.rename({"_draw_formula": "_formula"})
    matched = rows.join(assigned.select("qid", "_formula"), on="qid", validate="m:1").filter(
        pl.col("formula") == pl.col("_formula")
    )
    layout = Layout.from_rows(matched, queries)
    reads = {name: layout.read(values(matched, name)) for name in arms}
    family = queries["family"].to_numpy()
    rr = {name: value[0] for name, value in reads.items()}
    report = {
        "queries": queries.height, "formula_known_queries": assigned["_formula"].is_not_null().sum(),
        "query_truth_reached": matched.filter("is_true")["qid"].n_unique(),
        "drawings": matched.height, "label_conditioned": True,
        "arms": {name: {"mrr": float(value[0].mean()), "truth_scored": int(value[3].sum()),
                       "delta_vs_forward": paired(value[0] - rr["forward"], family)}
                 for name, value in reads.items()},
    }
    return report, rr


def _gate(perm_mrr: float, rho: float | None) -> dict:
    return {
        "perm_mrr_le_0p100": perm_mrr <= PERM_MRR_MAX,
        "median_rho_le_0p25": rho is not None and rho <= PERM_RHO_MAX,
    }


def _median(rho: np.ndarray) -> float | None:
    rake = rho[np.isfinite(rho)]
    return float(np.median(rake)) if len(rake) else None


def _mixtures(
    rows: pl.DataFrame, parent: pl.DataFrame, index: np.ndarray, base: str, signal: str
) -> list[np.ndarray]:
    native_z = rows.select(zscore(signal).alias(signal))[signal].to_numpy()
    delta = np.zeros(parent.height)
    delta[index] = np.nan_to_num(native_z, nan=0.)
    active = np.isin(parent["qid"].to_numpy(), rows["qid"].to_numpy()[np.isfinite(native_z) & (native_z != 0.)])
    raw = values(parent, base)
    normal = parent.select(zscore(base).alias(base))[base].to_numpy()
    return [raw, *(np.where(active, normal + weight * delta, raw) for weight in SCALES[1:])]


def _pick(
    grid: np.ndarray, fold: np.ndarray, perm_grid: np.ndarray | None = None, rho_grid: np.ndarray | None = None
) -> tuple[np.ndarray, list[dict]]:
    """Select on four whole-family folds and use the same weights on the fifth."""
    selected = []
    fits = []
    for held in range(5):
        train = fold != held
        means = grid[:, train].mean(axis=1)
        if perm_grid is None:
            passing = np.ones(len(SCALES), dtype=bool)
        else:
            values_ = perm_grid[:, train].mean(axis=1)
            rho = [_median(arm[train]) for arm in rho_grid]
            passing = np.array([
                all(_gate(float(mrr), spearman).values()) for mrr, spearman in zip(values_, rho, strict=True)
            ])
        # The existing pointwise baseline is the explicit fallback. A fallback
        # is a diagnostic and never counts as a successful guarded fit.
        option = np.flatnonzero(passing)
        best = int(option[np.argmax(means[option])]) if len(option) else 0
        selected.append(best)
        detail = {"fold": held, "weight": SCALES[best], "eligible_weights": int(passing.sum())}
        if perm_grid is not None:
            detail |= {"training_perm_mrr": float(values_[best]), "training_rho": rho[best]}
        fits.append(detail)
    return np.asarray(selected), fits


def frozen_four_scores(
    panel, archive: dict, *, archived_rr: pl.DataFrame | None = None
) -> np.ndarray:
    """Replay sealed four-engine fold weights on verified, embargo-masked rows."""
    queries = panel.queries.sort("qid")
    rows = panel.rows.sort(IDENTITY)
    fold, source = family_folds(queries)
    if source != archive["fold_source"]:
        raise ValueError("four-engine fold source differs from the archived result")
    weights = np.empty((5, len(ENGINES)), np.float64)
    seen = set()
    for item in archive["fits"]:
        idx = item["fold"]
        if idx not in range(5) or idx in seen or item["n"] != np.count_nonzero(fold == idx):
            raise ValueError("four-engine fold definition differs from the archive")
        weights[idx] = [item["weights"][c] for c in ENGINES]
        seen.add(idx)
    if seen != set(range(5)):
        raise ValueError("four-engine archive does not cover every family fold")
    z, support = standard_matrix(rows)
    row_fold = fold[np.searchsorted(queries["qid"].to_numpy(), rows["qid"].to_numpy())]
    score = np.full(rows.height, np.nan)
    for i in range(5):
        take = row_fold == i
        score[take] = blend(z[take], support[take], weights[i])
    rr = Layout.from_rows(rows, queries).rr(score)
    if abs(rr.mean() - archive["mrr"][FOUR]) > 1.e-12:
        raise ValueError("could not replay the frozen four-engine MRR on the supplied rows")
    if archived_rr is not None:
        expected = archived_rr.select("qid", FOUR).sort("qid")
        if not expected["qid"].equals(queries["qid"]) or not np.allclose(
            rr, expected[FOUR].to_numpy(), atol=1.e-12, rtol=0.
        ):
            raise ValueError("could not replay the four-engine query ranks on the supplied rows")
    return score


def _gated_forward(
    rows: pl.DataFrame, swap: pl.DataFrame, queries: pl.DataFrame, fold: np.ndarray,
    names: tuple[str, ...],
) -> tuple[dict, dict[str, np.ndarray], dict]:
    layout = Layout.from_rows(rows, queries)
    swap_layout = Layout.from_rows(swap, queries)
    family = queries["family"].to_numpy()
    query_index = np.arange(queries.height)
    row_index, swap_index = np.arange(rows.height), np.arange(swap.height)
    result, outputs, choices = {}, {}, {}
    for signal in names:
        right_arms = _mixtures(rows, rows, row_index, "forward", signal)
        swap_arms = _mixtures(swap, swap, swap_index, "forward", signal)
        cols = tuple(f"scale_{i}" for i in range(len(SCALES)))
        key_columns = [*IDENTITY, "key"]
        right_scores = rows.select(key_columns).with_columns(
            *(pl.Series(c, s) for c, s in zip(cols, right_arms, strict=True))
        )
        swap_scores = swap.select(key_columns).with_columns(
            *(pl.Series(c, s) for c, s in zip(cols, swap_arms, strict=True))
        )
        _, rho_values = _rhos(right_scores, swap_scores, cols, queries)
        rhos = np.stack([rho_values[name] for name in cols])
        rg = np.stack([layout.rr(s) for s in right_arms])
        pg = np.stack([swap_layout.rr(s) for s in swap_arms])
        pick, fits = _pick(rg, fold, pg, rhos)
        choices[signal] = (pick, rg, pg, rhos)
        assignment = pick[fold]
        right_rr = rg[assignment, query_index]
        perm_rr = pg[assignment, query_index]
        rho = _median(rhos[assignment, query_index])
        gates = _gate(float(perm_rr.mean()), rho)
        for i, fit in enumerate(fits):
            held = fold == i
            held_mrr = float(perm_rr[held].mean())
            held_rho = _median(rhos[pick[i], held])
            fit |= {"held_perm_mrr": held_mrr, "held_rho": held_rho, "held_gate": _gate(held_mrr, held_rho)}
        result[signal] = {
            "mrr": float(right_rr.mean()), "perm_mrr": float(perm_rr.mean()), "median_rho": rho,
            "forward_mrr": float(rg[0].mean()), "delta_vs_forward": paired(right_rr - rg[0], family),
            "gate": gates | {"all_folds_feasible": all(fit["eligible_weights"] for fit in fits)}, "fits": fits,
            "scale_grid": [
                {"scale": weight, "mrr": float(rg[i].mean()), "perm_mrr": float(pg[i].mean()),
                 "median_rho": _median(rhos[i])} for i, weight in enumerate(SCALES)
            ],
        }
        outputs[f"forward_plus_{signal}_oof"] = right_rr
        outputs[f"perm_forward_plus_{signal}_oof"] = perm_rr
    return result, outputs, choices


def _other_fusions(
    rows: pl.DataFrame, parent: pl.DataFrame, index: np.ndarray, queries: pl.DataFrame,
    fold: np.ndarray, base_signals: dict[str, tuple[str, ...]],
) -> tuple[dict, dict[str, np.ndarray], dict]:
    layout = Layout.from_rows(parent, queries)
    family = queries["family"].to_numpy()
    query_index = np.arange(queries.height)
    result, outputs, choices = {}, {}, {}
    for base, names in base_signals.items():
        result[base], choices[base] = {}, {}
        for signal in names:
            grid = np.stack([layout.rr(x) for x in _mixtures(rows, parent, index, base, signal)])
            pick, fits = _pick(grid, fold)
            rr = grid[pick[fold], query_index]
            choices[base][signal] = (pick, grid, None, None)
            result[base][signal] = {
                "baseline_mrr": float(grid[0].mean()), "mrr": float(rr.mean()),
                "delta": paired(rr - grid[0], family), "fits": fits,
                "scale_grid": [{"scale": weight, "mrr": float(grid[i].mean())} for i, weight in enumerate(SCALES)],
            }
            outputs[f"{base}_plus_{signal}_oof"] = rr
    return result, outputs, choices


def _matched_fusions(
    scores: dict, comparisons: Sequence[tuple[str, str]], queries: pl.DataFrame, fold: np.ndarray
) -> dict:
    """Replay each contrast at the matched control's fitted weight, without refitting."""
    report = {}
    index = np.arange(queries.height)
    family = queries["family"].to_numpy()
    for base, arms in scores.items():
        base_report = {}
        for lower, upper in comparisons:
            if lower not in arms or upper not in arms:
                continue
            pick, right_lower, _, _ = arms[lower]
            _, right_upper, perm_upper, rho_upper = arms[upper]
            weights = pick[fold]
            control, treatment = right_lower[weights, index], right_upper[weights, index]
            result = {"delta": paired(treatment - control, family),
                      "control_mrr": float(control.mean()), "treatment_mrr": float(treatment.mean()),
                      "weights": [SCALES[i] for i in pick]}
            if perm_upper is not None:
                perm_mrr = float(perm_upper[weights, index].mean())
                rho = _median(rho_upper[weights, index])
                result |= {"treatment_perm_mrr": perm_mrr, "treatment_median_rho": rho,
                           "treatment_gate": _gate(perm_mrr, rho)}
            base_report[f"{upper}_vs_{lower}"] = result
        report[base] = base_report
    return report


def evaluate(
    panel, scored: pl.DataFrame, signal_names: Sequence[str], *,
    swap: tuple | None = None, four_archive: dict | None = None, four_rr: pl.DataFrame | None = None,
    fusion_signals: Sequence[str] | None = None, comparisons: Sequence[tuple[str, str]] = (),
) -> tuple[dict, pl.DataFrame]:
    """Exact standalone and family-OOF reads for one signed CompSet panel."""
    names = tuple(signal_names)
    selected = names if fusion_signals is None else tuple(fusion_signals)
    if set(selected) - set(names):
        raise ValueError("fusion requests a score outside the standalone arms")
    queries = panel.queries.sort("qid")
    rows = _bind(panel, scored, names)
    fold, fold_source = family_folds(queries)
    layout = Layout.from_rows(rows, queries)
    family = queries["family"].to_numpy()
    standalone = ("forward", *names)
    result = {"queries": queries.height, "native_rows": rows.height,
              "fold_source": fold_source, "fold_sizes": np.bincount(fold, minlength=5).tolist()}
    reads = {c: layout.read(values(rows, c)) for c in standalone}
    rr = {c: layout_[0] for c, layout_ in reads.items()}
    result["standalone"] = {
        c: {"mrr": float(v[0].mean()), "truth_scored": int(v[3].sum()),
            "finite_drawings": int(rows[c].is_finite().sum()),
            "delta_vs_forward": paired(v[0] - rr["forward"], family)} for c, v in reads.items()
    }
    result["standalone_matched"] = {
        f"{after}_vs_{before}": paired(rr[after] - rr[before], family) for before, after in comparisons
    }
    formula, formula_rr = _truth_formula_rr(rows, queries, standalone)
    result["truth_formula_standalone"] = formula
    rr.update({f"truth_formula_{c}": rank for c, rank in formula_rr.items()})
    if four_archive is not None:
        scores = frozen_four_scores(panel, four_archive, archived_rr=four_rr)
        rows = rows.with_columns(pl.Series(FOUR, scores))
        rr[FOUR] = layout.rr(scores)
        result["frozen_four_engine_mrr"] = float(rr[FOUR].mean())
    fusion_options = {}
    if swap is not None:
        perm_panel, perm_scored = swap
        perm_queries = perm_panel.queries.sort("qid")
        identity = ["qid", "truth_key", "family"]
        if not queries.select(identity).equals(perm_queries.select(identity)) or not np.array_equal(
            fold, family_folds(perm_queries)[0]
        ):
            raise ValueError("NP500 right and swap truth families differ")
        perm_rows = _bind(perm_panel, perm_scored, names)
        perm_layout = Layout.from_rows(perm_rows, perm_queries)
        stats, _ = _rhos(rows, perm_rows, standalone, queries)
        result["perm"] = {}
        for name in standalone:
            raw, _, _, present = perm_layout.read(values(perm_rows, name))
            rr[f"perm_{name}"] = raw
            mrr = float(raw.mean())
            measures = stats[name]
            result["perm"][name] = measures | {"mrr": mrr, "truth_scored": int(present.sum()),
                                              "gate": _gate(mrr, measures["median_rho"])}
        perm_formula, perm_formula_rr = _truth_formula_rr(perm_rows, perm_queries, standalone)
        result["perm_truth_formula_standalone"] = perm_formula
        rr.update({f"perm_truth_formula_{c}": rank for c, rank in perm_formula_rr.items()})
        fit, outputs, options = _gated_forward(rows, perm_rows, queries, fold, selected)
        rr.update(outputs)
        result["forward_plus_oof"] = fit
        fusion_options["forward"] = options
    if panel.name in _FUSION:
        base_names = _FUSION[panel.name]
        # The deployed full shelf stays full. Only native candidates receive a CompSet increment.
        parent = panel.shelf.sort(IDENTITY) if panel.shelf is not None else rows
        index = _indices(parent, rows) if panel.shelf is not None else np.arange(rows.height)
        result["deployed_rows"] = parent.height
        fit, deployed, options = _other_fusions(rows, parent, index, queries, fold,
                                               {c: selected for c in base_names})
        parent_layout = Layout.from_rows(parent, queries)
        rr.update({c: parent_layout.rr(values(parent, c)) for c in base_names})
        rr.update(deployed)
        native_bases = ("forward", FOUR) if four_archive is not None else ("forward",)
        nn, native, local = _other_fusions(rows, rows, np.arange(rows.height), queries, fold,
                                         {c: selected for c in native_bases})
        rr.update(native)
        result["fusion_oof"] = fit | nn
        fusion_options |= options | local
    result["matched_fusion_oof"] = _matched_fusions(fusion_options, comparisons, queries, fold)
    return result, queries.select("qid", "family").with_columns(*(pl.Series(c, s) for c, s in rr.items()))
