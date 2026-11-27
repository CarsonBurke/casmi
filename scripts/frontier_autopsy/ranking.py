"""Exact metric-key ranking for the signed four-engine score tapes."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
import polars as pl
from scipy.stats import rankdata

from casmi.metric import TIE_RTOL, expected_rr, key_counts, place
from scripts.iso_unified.evaluate import paired
from scripts.modifinder_align.read import family_folds, zscore

ENGINES = ("e2e", "treecross", "forward", "writer")
BASES = {
    "np500-table": (),
    "np500-table_perm": (),
    "w1-disjoint": ("full", "noprov", "full_2q"),
    "h1-k128": ("stage2_score", "h1_release_stage2_2q"),
}
WEIGHTS = np.asarray([w for w in product(range(1, 6), repeat=4) if sum(w) == 8], np.float64) / 8.
SCALES = (0., .125, .25, .5, 1., 2., 4.)
IDENTITY = ["qid", "ik14"]


@dataclass
class Layout:
    """Factorize canonical identities once and take the best drawing per score arm."""

    codes: np.ndarray
    which: np.ndarray
    starts: np.ndarray
    truth: np.ndarray
    n: int

    @classmethod
    def from_rows(cls, rows: pl.DataFrame, queries: pl.DataFrame) -> Layout:
        labels = queries["qid"].to_numpy()
        ids = rows["qid"].to_numpy()
        slots = np.searchsorted(labels, ids)
        if (slots >= len(labels)).any() or not np.array_equal(labels[slots], ids):
            raise ValueError("candidate outside the registered query slate")
        if not len(rows):
            empty = np.zeros(0, dtype=np.int32)
            return cls(empty, empty, empty, np.zeros(0, dtype=bool), len(labels))
        k = rows.select(pl.coalesce("key", pl.concat_str(pl.lit("!"), "ik14"))).to_series().to_numpy()
        order = np.lexsort((k, slots))
        s, k = slots[order], k[order]
        start = np.r_[True, (s[1:] != s[:-1]) | (k[1:] != k[:-1])]
        compact = np.cumsum(start, dtype=np.int32) - 1
        codes = np.empty_like(compact)
        codes[order] = compact
        truth = np.zeros(int(start.sum()), dtype=bool)
        np.logical_or.at(truth, codes, rows["is_true"].to_numpy())
        which = s[start]
        starts = np.flatnonzero(np.r_[True, which[1:] != which[:-1]])
        return cls(codes, which[starts], starts, truth, len(labels))

    def read(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        scores = np.full(len(self.truth), -np.inf)
        np.maximum.at(scores, self.codes, np.where(np.isfinite(values), values, -np.inf))
        if not len(scores):
            missing = np.full(self.n, -1, dtype=np.int64)
            return np.zeros(self.n), missing, missing.copy(), np.zeros(self.n, dtype=bool)
        ts, better, tied, _ = key_counts(self.starts, self.truth, scores, counted=np.isfinite(scores))
        ok = np.isfinite(ts)
        rank = np.full(self.n, -1, dtype=np.int64)
        last = rank.copy()
        rr = np.zeros(self.n)
        present = np.zeros(self.n, dtype=bool)
        rank[self.which[ok]] = better[ok] + 1
        last[self.which[ok]] = better[ok] + tied[ok] + 1
        present[self.which] = ok
        rr[self.which[ok]] = expected_rr(better[ok], tied[ok])
        return rr, rank, last, present

    def rr(self, values: np.ndarray) -> np.ndarray:
        return self.read(values)[0]


def values(rows: pl.DataFrame, col: str) -> np.ndarray:
    field = rows[col].cast(pl.Float64).to_numpy().copy()
    field[~np.isfinite(field)] = np.nan
    return field


def standard_matrix(rows: pl.DataFrame, engines: tuple[str, ...] = ENGINES) -> tuple[np.ndarray, np.ndarray]:
    z = rows.select(*(zscore(c).alias(c) for c in engines)).to_numpy()
    support = np.isfinite(z).any(axis=1)
    return np.nan_to_num(z), support


def blend(z: np.ndarray, support: np.ndarray, weights: np.ndarray) -> np.ndarray:
    out = np.sum(z * weights, axis=1)
    out[~support] = np.nan
    return out


def score_grid(rows, queries) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    layout = Layout.from_rows(rows, queries)
    z, support = standard_matrix(rows)
    rr = np.stack([layout.rr(blend(z, support, w)) for w in WEIGHTS])
    return rr, z, support


def choose(grid: np.ndarray, train: np.ndarray, perm: np.ndarray | None = None) -> tuple[int, int, float | None]:
    if perm is None:
        allowed = np.arange(len(grid))
        perm_score = None
    else:
        means = perm[:, train].mean(axis=1)
        allowed = np.flatnonzero(means <= .100)
        if not len(allowed):
            allowed = np.flatnonzero(means == means.min())
        perm_score = means
    means = grid[allowed][:, train].mean(axis=1)
    selected = allowed[np.argmax(means)]
    feasible = len(allowed) if perm_score is None else int((perm_score <= .100).sum())
    return int(selected), feasible, None if perm_score is None else float(perm_score[selected])


def _rank_correlations(rows: pl.DataFrame, columns: tuple[str, ...]) -> dict:
    keyed = (rows.select("qid", pl.coalesce("key", pl.concat_str(pl.lit("!"), "ik14")).alias("_canonical"), *columns)
             .group_by("qid", "_canonical").agg(*(pl.when(pl.col(c).is_finite()).then(pl.col(c)).max().alias(c)
                                                    for c in columns)))
    result = {}
    for left, right in combinations(columns, 2):
        selected = keyed.filter(pl.col(left).is_finite(), pl.col(right).is_finite())
        groups = selected.group_by("qid").agg(n=pl.len(), l=pl.col(left).n_unique(), r=pl.col(right).n_unique(),
                                                 rho=pl.corr(left, right, method="spearman"))
        use = groups.filter((pl.col("l") > 1) & (pl.col("r") > 1) & pl.col("rho").is_finite())
        result[f"{left}/{right}"] = {
            "common_rows": len(selected), "defined_queries": len(use), "defined_rows": int(use["n"].sum()),
            "median": use["rho"].median(), "mean": use["rho"].mean(),
            "iqr": None if not len(use) else [use["rho"].quantile(q, interpolation="linear") for q in (.25, .75)],
        }
    return result


def _indices(parent: pl.DataFrame, native: pl.DataFrame) -> np.ndarray:
    index = (native.select(*IDENTITY, pl.col("key").alias("native_key"), pl.col("is_true").alias("native_true"))
             .join(parent.select(*IDENTITY, "key", "is_true").with_row_index("_row"),
                   on=IDENTITY, validate="1:1", maintain_order="left"))
    if len(index) != len(native) or index.filter(
        ~pl.col("native_key").eq_missing(pl.col("key")) | (pl.col("native_true") != pl.col("is_true"))
    ).height:
        raise ValueError("full-slate lift addresses different candidate identities")
    return index["_row"].to_numpy()


def cross_fit(panel, swap=None) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    queries = panel.queries.sort("qid")
    native = panel.rows.sort(IDENTITY)
    fold, fold_source = family_folds(queries)
    layout = Layout.from_rows(native, queries)
    rr_grid, z, support = score_grid(native, queries)
    grid_swap = None
    if swap is not None:
        other = swap.queries.sort("qid")
        if not queries.select("qid", "truth_key", "family").equals(other.select("qid", "truth_key", "family")):
            raise ValueError("right and historical swapped families differ")
        if not np.array_equal(fold, family_folds(other)[0]):
            raise ValueError("right and swapped fold assignments differ")
        grid_swap, _, _ = score_grid(swap.rows.sort(IDENTITY), other)
    parent = panel.shelf.sort(IDENTITY) if panel.shelf is not None else native
    parent_layout = Layout.from_rows(parent, queries)
    parent_index = _indices(parent, native) if panel.shelf is not None else np.arange(len(native))
    stock = {}
    for base in BASES[panel.name]:
        baseline = values(parent, base)
        normalized = parent.select(zscore(base).alias(base))[base].to_numpy()
        stock[base] = (parent_layout.rr(baseline), normalized)
    outputs = {name: val[0] for name, val in stock.items()}
    outputs["four_engine_oof"] = np.zeros(len(queries))
    outputs |= {f"{name}_plus_four": np.zeros(len(queries)) for name in stock}
    swap_rr = np.zeros(len(queries))
    fits = []
    score_on_rows = np.full(len(native), np.nan)
    row_fold = fold[np.searchsorted(queries["qid"].to_numpy(), native["qid"].to_numpy())]
    for i in range(5):
        held = fold == i
        arm, feasible, train_perm = choose(rr_grid, ~held, grid_swap)
        outputs["four_engine_oof"][held] = rr_grid[arm, held]
        if grid_swap is not None:
            swap_rr[held] = grid_swap[arm, held]
        neural = blend(z, support, WEIGHTS[arm])
        score_on_rows[row_fold == i] = neural[row_fold == i]
        incremental = {}
        full_signal = np.zeros(len(parent))
        full_signal[parent_index] = np.where(support, neural, 0.)
        active = queries["qid"].to_numpy()[np.unique(
            np.searchsorted(queries["qid"].to_numpy(), native["qid"].to_numpy()[support]))]
        live = np.isin(parent["qid"].to_numpy(), active)
        for name, (base, norm) in stock.items():
            raw = values(parent, name)
            options = [base, *(parent_layout.rr(np.where(live, norm + w * full_signal, raw)) for w in SCALES[1:])]
            best = int(np.argmax([v[~held].mean() for v in options]))
            outputs[f"{name}_plus_four"][held] = options[best][held]
            incremental[name] = SCALES[best]
        fits.append({"fold": i, "n": int(held.sum()), "weights": dict(zip(ENGINES, WEIGHTS[arm].tolist(), strict=True)),
                     "feasible_grid": feasible, "train_perm": train_perm, "incremental": incremental})
    standalone = {c: layout.read(values(native, c)) for c in ENGINES}
    rrs = np.stack([standalone[c][0] for c in ENGINES])
    ok = np.stack([standalone[c][3] for c in ENGINES])
    best = np.stack([standalone[c][1] for c in ENGINES])
    worst = np.stack([standalone[c][2] for c in ENGINES])
    comparable = ok.all(axis=0)
    issued = native.filter(pl.col("is_true"))["qid"].unique().to_numpy()
    per = queries.select("qid", "family").with_columns(
        *(pl.Series(name, scores) for name, scores in outputs.items()),
        *(pl.Series(c, standalone[c][0]) for c in ENGINES),
        *(pl.Series(f"{c}_rank", standalone[c][1]) for c in ENGINES),
        issued_truth=pl.Series(np.isin(queries["qid"].to_numpy(), issued)),
        four_scored_truth=pl.Series(comparable),
        n_scored_truth=pl.Series(ok.sum(axis=0)),
        shared_miss_1=pl.Series(comparable & (best > 1).all(axis=0)),
        shared_miss_5=pl.Series(comparable & (best > 5).all(axis=0)),
        shared_possible_miss_1=pl.Series(comparable & (worst > 1).all(axis=0)),
        shared_possible_miss_5=pl.Series(comparable & (worst > 5).all(axis=0)),
        oracle_rr=pl.Series(rrs.max(axis=0)),
        some_best_top1=pl.Series(((best == 1) & ok).any(axis=0)),
        some_best_top5=pl.Series(((best >= 1) & (best <= 5) & ok).any(axis=0)),
    )
    extras = [c for c in ("writer_analog", "writer_pmi", "treecross_v3", "kin2", "e2e_norag", "treecross_bi") if c in native.columns]
    references = ("kin2",) if panel.name.startswith("np500-") and "kin2" in native.columns else ()
    report = {
        "queries": len(queries), "native_rows": len(native), "parent_rows": len(parent), "fold_source": fold_source,
        "fits": fits, "mrr": {name: float(np.mean(score)) for name, score in outputs.items()} |
                           {c: float(standalone[c][0].mean()) for c in ENGINES} |
                           {c: float(layout.rr(values(native, c)).mean()) for c in extras},
        "support": {c: int(standalone[c][3].sum()) for c in ENGINES},
        "fusion_lift": {name: paired(outputs[f"{name}_plus_four"] - outputs[name], queries["family"].to_numpy())
                        for name in stock},
        "oracle": {"mrr": float(rrs.max(axis=0).mean()), "possible_top1": int(per["some_best_top1"].sum()),
                   "possible_top5": int(per["some_best_top5"].sum())},
        "shared": {c: int(per[c].sum()) for c in ("issued_truth", "four_scored_truth", "shared_miss_1", "shared_miss_5",
                                                  "shared_possible_miss_1", "shared_possible_miss_5")},
        "spearman": _rank_correlations(native, (*ENGINES, *BASES[panel.name], *references)),
    }
    if grid_swap is not None:
        report["swap_mrr"] = float(swap_rr.mean())
        report["swap_pass"] = bool(swap_rr.mean() <= .100)
        swap_rows = swap.rows.sort(IDENTITY)
        swap_layout = Layout.from_rows(swap_rows, swap.queries.sort("qid"))
        report["swap_standalone"] = {c: float(swap_layout.rr(values(swap_rows, c)).mean())
                                     for c in (*ENGINES, *references)}
        report["swap_spearman"] = _rank_correlations(swap_rows, (*ENGINES, *references))
        per = per.with_columns(pl.Series("swap_four_oof", swap_rr))
    return report, per, native.with_columns(pl.Series("four_engine_oof", score_on_rows))


def blockers(panel, rows: pl.DataFrame, per: pl.DataFrame) -> pl.DataFrame:
    """Choose a label-audited consensus and native incumbent witness for each scored truth."""
    rows = rows.with_columns(*(pl.when(pl.col(c).is_finite()).then(pl.col(c)).alias(c) for c in ENGINES))
    groups = rows.join(per.filter("four_scored_truth").select("qid"), on="qid", how="semi").partition_by("qid")
    base = BASES[panel.name][0] if BASES[panel.name] else ("kin2" if "kin2" in rows.columns else "four_engine_oof")
    records = []
    for group in groups:
        qid = group["qid"][0]
        score = group.select(ENGINES).to_numpy()
        truth = group["is_true"].to_numpy()
        eligible = ~truth & np.isfinite(score).any(axis=1)
        if not eligible.any():
            continue
        reference = np.nanmax(score[truth], axis=0)
        votes = np.zeros(len(group), dtype=np.int8)
        quality = np.zeros(len(group))
        tops = []
        for j in range(len(ENGINES)):
            x = score[:, j]
            finite = np.isfinite(x)
            above, _ = place(x[finite], np.full(int(finite.sum()), reference[j]))
            votes[finite] += above
            quality[finite] += rankdata(x[finite], method="average") / int(finite.sum())
            rivals = eligible & finite
            if rivals.any():
                i = np.argmax(np.where(rivals, x, -np.inf))
                tops.append(group["key"][int(i)] or group["ik14"][int(i)])
        idx = np.flatnonzero(eligible)
        consensus = idx[np.lexsort((idx, -quality[idx], -votes[idx]))[0]]
        records.append((qid, group["ik14"][int(consensus)], group["key"][int(consensus)], "consensus",
                        int(votes[consensus]), len(set(tops)), bool(len(tops) == len(ENGINES) and len(set(tops)) == 1)))
        score_base = values(group, base)
        available = eligible & np.isfinite(score_base)
        if available.any():
            i = int(np.argmax(np.where(available, score_base, -np.inf)))
            records.append((qid, group["ik14"][i], group["key"][i], "incumbent_native",
                            int(votes[i]), len(set(tops)), bool(len(tops) == len(ENGINES) and len(set(tops)) == 1)))
    schema = {"qid": per.schema["qid"], "winner_ik14": pl.String, "winner_key": pl.String, "engine": pl.String,
              "engines_above": pl.UInt8, "distinct_top_blockers": pl.UInt8, "same_top_blocker": pl.Boolean}
    return pl.DataFrame(records, schema=schema, orient="row")
