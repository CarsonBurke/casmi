"""Training-only shortcut controls on balanced acquisitions with multiway alternatives."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v34 import nomination
from scripts.v34 import nomination_bias_features as features


@dataclass(frozen=True)
class Grid:
    """The candidate array contains indices into the same roster as the queries."""

    start: np.ndarray
    candidate: np.ndarray
    cell: np.ndarray

    @property
    def width(self):
        return np.diff(self.start)

    @property
    def query(self):
        return np.repeat(np.arange(len(self.cell)), self.width)

    def check(self):
        q, c = self.query, self.candidate
        n = len(self.cell)
        _, codes, sizes = np.unique(self.cell, return_inverse=True, return_counts=True)
        require(
            self.start.shape == (n + 1,)
            and self.start[0] == 0
            and self.start[-1] == len(c)
            and np.array_equal(self.width, sizes[codes])
            and ((c >= 0) & (c < n)).all()
            and np.array_equal(self.cell[q], self.cell[c])
            and np.unique(q * n + c).size == len(c),
            "missing, repeated or wrong-cell candidate",
        )


def credits(start, score):
    """Expected top-1 and reciprocal rank per candidate under uniform tie breaking."""
    k = np.diff(start)
    require(
        len(start) > 1
        and start[0] == 0
        and start[-1] == len(score)
        and (k > 0).all()
        and score.shape == (start[-1],)
        and np.isfinite(score).all(),
        "invalid score rows",
    )
    q = np.repeat(np.arange(len(k)), k)
    rank = np.lexsort((-np.asarray(score, float), q))
    boundary = (q[1:] != q[:-1]) | (score[rank][1:] != score[rank][:-1])
    b = np.r_[0, np.flatnonzero(boundary) + 1]
    size = np.diff(np.r_[b, len(score)])
    lower = b - start[q[b]]
    h = np.r_[0, (1.0 / np.arange(1, k.max() + 1)).cumsum()]
    group = np.column_stack(((lower == 0) / size, (h[lower + size] - h[lower]) / size))
    result = np.empty((len(q), 2))
    result[rank] = np.repeat(group, size, axis=0)
    return result


def conditional(grid, credit, mask):
    """Observed and null scores after any query selection with all rival columns intact.

    Shuffle the retained correct identities among retained scans within the same
    cell. Since each candidate is the truth of exactly one scan in the cell,
    the marginal assignment is uniform over the selected candidate indices.
    """
    require(mask.dtype == bool and mask.shape == grid.cell.shape and mask.any(), "bad query mask")
    q, c = grid.query, grid.candidate
    eligible = mask[c]
    n = np.add.reduceat(eligible.astype(np.int64), grid.start[:-1])[mask]
    null = np.add.reduceat(credit * eligible[:, None], grid.start[:-1], axis=0)[mask] / n[:, None]
    observed = credit[q == c][mask]
    return observed, null


def check_shuffle(grid, score, credit):
    """Reindex queries and each candidate list independently of score or answer."""
    generator = np.random.default_rng(271828)
    query_order = generator.permutation(len(grid.cell))
    inverse = np.argsort(query_order)
    permutation = np.lexsort((generator.random(len(score)), inverse[grid.query]))
    start = np.r_[0, grid.width[query_order].cumsum()]
    other = Grid(start, inverse[grid.candidate[permutation]], grid.cell[query_order])
    shuffled = credits(other.start, score[permutation])
    require(
        np.array_equal(credit[permutation], shuffled)
        and np.array_equal(
            shuffled[other.query == other.candidate], credit[grid.query == grid.candidate][query_order]
        ),
        "tie, order or query identity dependence",
    )


def bounds(delta, component):
    """Resample connected components, preserving every query and competition."""
    _, group = np.unique(component, return_inverse=True)
    n = group.max() + 1
    table = np.column_stack((np.bincount(group, weights=delta), np.bincount(group)))
    generator = np.random.default_rng(412)
    draws = []
    for _ in range(32):
        count = np.bincount(
            (generator.integers(n, size=(64, n)) + np.arange(64)[:, None] * n).ravel(), minlength=64 * n
        ).reshape(64, n)
        total = count @ table
        draws.append(total[:, 0] / total[:, 1])
    return np.r_[delta.mean(), np.quantile(np.concatenate(draws), [0.025, 0.975])]


def fit_scores(x, start, label, fold):
    """Equal total weight per acquisition, half for its positive and half for rivals."""
    k = np.diff(start)
    require(
        set(fold) == {1, 2, 3, 4}
        and len(fold) == len(k)
        and (k > 1).all()
        and x.shape[0] == label.size == start[-1]
        and label.dtype == bool
        and np.isfinite(x).all()
        and np.all(np.add.reduceat(label.astype(np.int64), start[:-1]) == 1),
        "training requires folds 1–4 and one positive per acquisition",
    )
    weight = np.where(label, 0.5, np.repeat(0.5 / (k - 1), k))
    out = np.empty(len(label))
    groups = np.repeat(fold, k)
    for f in range(1, 5):
        test = groups == f
        model = HistGradientBoostingClassifier(
            max_iter=32,
            max_leaf_nodes=9,
            learning_rate=0.12,
            max_bins=64,
            min_samples_leaf=40,
            l2_regularization=3.0,
            early_stopping=False,
            random_state=0,
        ).fit(x[~test], label[~test], sample_weight=weight[~test])
        out[test] = model.decision_function(x[test])
    return out


def selections(grid, paired_similarity):
    near = paired_similarity >= 0.5
    complete = np.logical_or.reduceat(near[grid.candidate], grid.start[:-1])
    return dict(all=np.ones(len(near), bool), near=near, near_cells=complete)


def show(name, grid, score, masks, component, blind=False):
    credit = credits(grid.start, score)
    check_shuffle(grid, score, credit)
    all_top = None
    for key, mask in masks.items():
        obs, null = conditional(grid, credit, mask)
        if key == "all":
            all_top = obs[:, 0]
        delta = obs - null
        if blind:
            require(np.allclose(delta.mean(0), 0, atol=1e-11), "candidate-only excess")
        interval = bounds(delta[:, 0], component[mask]) if not blind else np.zeros(3)
        print(
            name,
            key,
            "real",
            obs.mean(0).round(6).tolist(),
            "null",
            null.mean(0).round(6).tolist(),
            "top gain",
            interval.round(6).tolist(),
        )
    return all_top


def numerical_checks(grid, fold, component, bits, clamp, actual, scores):
    q, c = grid.query, grid.candidate
    truth, pair = (q == c), (q // 2 == c // 2)
    paired_start = np.arange(0, 2 * len(fold) + 1, 2)

    def report(name, score):
        full = credits(grid.start, score)[truth][:, 0]
        paired = credits(paired_start, score[pair])[truth[pair]][:, 0]
        print("probe", name, round(float(full.mean()), 6), round(float(paired.mean()), 6))

    for name, score in scores.items():
        report(name, score)
    report("global_bits", fit_scores(bits[:, :8], grid.start, truth, fold))
    for i, j in enumerate(features.PROBE_CHANNELS):
        report(f"bits_{j}", fit_scores(bits[:, 8 + i * 2 : 10 + i * 2], grid.start, truth, fold))
    report("clip_counts", fit_scores(clamp, grid.start, truth, fold))

    rival = ~truth
    start = np.r_[0, (grid.width - 1).cumsum()]
    y = pair[rival]
    accuracies = {}
    for name, x in [("bits", bits), ("physics", actual), ("combined", np.column_stack((actual, bits)))]:
        a = fit_scores(x[rival], start, y, fold)
        acc = credits(start, a)[y][:, 0]
        accuracies[name] = acc
        print(
            "rival reuse",
            name,
            acc.mean(),
            "chance",
            (1 / (grid.width - 1)).mean(),
            "gain",
            bounds(acc - 1 / (grid.width - 1), component).round(6).tolist(),
        )
    print(
        "rival added bits",
        bounds(accuracies["combined"] - accuracies["physics"], component).round(6).tolist(),
    )


def run(grid_sha, reconstruct=False):
    p, scans, rows = nomination.roster()
    start, candidate = nomination.nomination_grid(p)
    full = Grid(start, candidate, np.repeat(p["cell"].to_numpy(), 2))
    full.check()
    multi = full.width >= 4
    keep = np.repeat(multi, full.width)
    grid = Grid(np.r_[0, full.width[multi].cumsum()], (multi.cumsum() - 1)[candidate[keep]], full.cell[multi])
    grid.check()
    require(
        multi.sum() == 13730 and keep.sum() == 112684 and np.array_equal(multi[::2], multi[1::2]),
        "roster change",
    )
    p = p.filter(multi[::2])
    for key in ("component", "cell", "formula"):
        require(p[key].n_unique() == p.select(key, "fold").unique().height, "fold contamination")
    fold, component, domain, sim = (
        np.repeat(p[k].to_numpy(), 2) for k in ("fold", "component", "domain", "similarity")
    )
    masks = selections(grid, sim)
    q, c = grid.query, grid.candidate
    matched_pair = c // 2 == q // 2
    print(
        "roster",
        [
            (
                k,
                int(m.sum()),
                len(np.unique(grid.cell[m])),
                len(np.unique(component[m])),
                float((1 / grid.width[m]).mean()),
            )
            for k, m in masks.items()
        ],
    )
    measurements = {}
    if reconstruct:
        x, rates = features.reconstruction(grid_sha, full, keep)
        for j, name in enumerate(("stored", "single", "double", "unclipped")):
            score = fit_scores(x[:, j], grid.start, c == q, fold)
            acc = credits(grid.start, score)[q == c, 0]
            measurements[name] = acc
            pair_start = np.arange(0, 2 * len(fold) + 1, 2)
            paired = credits(pair_start, score[matched_pair])[(q == c)[matched_pair], 0]
            print(
                name,
                "full and paired",
                acc.mean(),
                paired.mean(),
                "delta stored",
                bounds(acc - measurements["stored"], component).round(6).tolist(),
                "zero-low3",
                (rates[j, :, 1] / rates[j, :, 0]).round(5).tolist(),
            )
        return
    if grid_sha is None:
        chemistry, lexical, fragments, nearest = features.chemistry(p, rows[multi], grid)
        context, summary = features.acquisition(scans[multi])
        require(np.array_equal(context[q], context[c]), "nonconstant instrument or conditions")
        static = np.column_stack((chemistry[c], context[q], grid.width[q]))
        print("features", static.shape, summary.shape, process())
        blind = {
            "uniform": np.zeros(len(q)),
            "first": -c,
            "lexical": -lexical[c],
            "paths": fragments[c],
            "pair_similarity": sim[c],
            "nearest": nearest[c],
            "chemistry": fit_scores(static, grid.start, c == q, fold),
        }
        for name, value in blind.items():
            show(name, grid, value, masks, component, blind=True)
        # Deliberately forbidden controls quantify how strong an accidental channel would be.
        within = np.arange(len(q)) - grid.start[q]
        source_rank = within[q == c]
        pair_top = show("unsafe_reuse", grid, matched_pair.astype(float), masks, component)
        index_top = show("unsafe_source", grid, (source_rank[q] == within).astype(float), masks, component)
        require((pair_top == 0.5).all() and (index_top == 1).all(), "unexpected source order")
        x = np.column_stack((static, summary[q]))
        measurements["summary"] = fit_scores(x, grid.start, c == q, fold)
        x = np.column_stack((x, features.products(grid, chemistry, summary)))
        measurements["products"] = fit_scores(x, grid.start, c == q, fold)
    else:
        count, raw, bits, clamp, actual = features.physical(grid_sha, full, keep)
        measurements["matched"] = count
        measurements["raw"] = raw
        measurements["lowbits"] = fit_scores(bits, grid.start, c == q, fold)
        numerical_checks(grid, fold, component, bits, clamp, actual, measurements)

    strata = {
        **{str(d): domain == d for d in np.unique(domain)},
        **{f"fold-{f}": fold == f for f in range(1, 5)},
        "K4": grid.width == 4,
        "K6-8": (grid.width > 4) & (grid.width <= 8),
        "K10+": grid.width > 8,
    }
    for name, value in measurements.items():
        acc = show(name, grid, value, masks, component)
        for key, mask in strata.items():
            print(
                name,
                key,
                int(mask.sum()),
                round(float((1 / grid.width[mask]).mean()), 6),
                round(float(acc[mask].mean()), 6),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-sha", help="Authenticated incremental receipt. Omit for the metadata study.")
    parser.add_argument(
        "--reconstruct", action="store_true", help="Compare log arithmetic on the signed grid."
    )
    args = parser.parse_args()
    with Scope() as scope, threadpool_limits(limits=1):
        run(args.grid_sha, args.reconstruct)
    print(process(), scope.report())
