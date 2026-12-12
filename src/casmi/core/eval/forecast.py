"""Predict release scores by conditioning on matched rank errors.

Retrospective diagnostics only. Every map from public scores to predictions
is built with the target lineages absent. Neither the covariance model nor
the archive is a substitute for a blind public or acquisition replay.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval import deltas, transfer
from casmi.eval.replay import require
from casmi.usage import process

ROOT = Path("tmp/paired_forecast_20261211")
W1 = "tmp/redteam_20261208/panel/w1_frame.parquet"
MENU = ("primary", "trend", "sampling", "projection", "legacy", "exact", "c2")
SLOPE = 0.66
PUBLIC_SIZE = 133


def mechanisms(data: Path, panel: pl.DataFrame) -> np.ndarray:
    """The popularity probes identify owners, without their public scores."""
    frame = pl.read_parquet(
        transfer.checked(data / W1, deltas.SOURCES[W1]),
        columns=["qid", "prior", "np_prior", "n_rows", "query_mass"],
    )
    queries = pl.read_parquet(
        transfer.checked(data / "splits/queries.parquet", deltas.SOURCES["splits/queries.parquet"]),
        columns=["mol_id"],
    ).with_row_index("qid")
    joined = (
        panel.with_columns(pl.col("uid").str.split(":").list.get(1).cast(pl.Int64).alias("mol_id"))
        .join(queries, on="mol_id", how="left", validate="1:1", maintain_order="left")
        .join(frame, on="qid", how="left", validate="1:1", maintain_order="left")
    )
    require(
        joined["uid"].equals(panel["uid"]) and joined["query_mass"].null_count() == 0,
        "incomplete or reordered prior tape",
    )
    return joined.select(
        pl.col("prior", "np_prior", "max_tan_to_lib").fill_null(0),
        pl.col("truth_in_np_db", "truth_has_lit").fill_null(False).cast(pl.Float64),
        pl.col("n_rows").fill_null(1).clip(lower_bound=1).log(),
        pl.col("query_mass").log(),
    ).to_numpy()


def covariance_components(rr, member, c2, attributes):
    """Sampling covariance and a public-blind subspace of mechanism shifts.

    For the latter, Q spans the centered covariates on C2. A random unit
    vector u in that subspace shifts C2 means by u' Q' RR / sqrt(n).
    Its covariance is invariant to units or duplicated features. No score
    from another release is needed to construct an individual embedding.
    """
    require(rr.ndim == 2 and np.all((rr >= 0) & (rr <= 1)), "invalid reciprocal ranks")
    require(
        member.shape == c2.shape == (len(rr),)
        and member.dtype == c2.dtype == bool
        and np.all(member[c2])
        and c2.any()
        and (~member).any(),
        "invalid panel masks",
    )
    require(
        attributes.ndim == 2 and len(attributes) == len(rr) and np.isfinite(attributes).all(),
        "invalid owner descriptors",
    )
    mix = np.zeros(rr.shape[1])
    sampling = np.zeros((rr.shape[1], rr.shape[1]))
    for use, share in ((member, 0.85), (~member, 0.15)):
        r = rr[use]
        mean = r.mean(0)
        mix += share * mean
        residual = r - mean
        sampling += (share / (len(r) * PUBLIC_SIZE)) * (residual.T @ residual)
    c2_share = 0.85 * c2.sum() / member.sum()
    x = attributes[c2]
    x = x - x.mean(axis=0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    rank = int((s > s.max(initial=0) * max(x.shape) * np.finfo(float).eps).sum())
    require(rank > 0, "no measured mechanism variation")
    coords = (u[:, :rank].T @ rr[c2]) * (SLOPE * c2_share / np.sqrt(rank * len(x)))
    return mix, sampling, coords.T @ coords, rank


@dataclass(frozen=True)
class Forecast:
    """A conditional forecast on all releases for one fixed training block."""

    train: np.ndarray
    offset: np.ndarray
    weights: np.ndarray
    covariance: np.ndarray | None = None

    def predict(self, y):
        """Accept a vector of outcomes or columns of permutations."""
        return self.offset.reshape((-1,) + (1,) * (y.ndim - 1)) + self.weights @ y[self.train]


def condition(train, mean, cov):
    """Universal kriging with an unknown common offset and known covariance."""
    require(train.dtype == bool and train.shape == mean.shape and train.any(), "empty or invalid fit")
    block = cov[np.ix_(train, train)]
    # Condition on training labels, then integrate out the common intercept.
    ones = np.ones(train.sum())
    solution = np.linalg.solve(block, np.column_stack((cov[train], ones)))
    shared = solution[:, :-1].T
    precision = solution[:, -1]
    remainder = 1 - shared.sum(axis=1)
    weights = shared + np.outer(remainder, precision / precision.sum())
    residual = cov - shared @ cov[train] + np.outer(remainder, remainder) / precision.sum()
    return Forecast(train, mean - weights @ mean[train], weights, (residual + residual.T) / 2)


def affine(train, x):
    design = np.column_stack((np.ones(len(x)), x))
    return Forecast(train, np.zeros(len(x)), design @ np.linalg.pinv(design[train]))


@dataclass(frozen=True)
class Design:
    family: np.ndarray
    mix: np.ndarray
    legacy: np.ndarray
    c2: np.ndarray
    sampling: np.ndarray
    projection: np.ndarray
    adjustment: np.ndarray
    reference: int

    def models(self, train):
        mean = SLOPE * self.mix
        trend = (
            0.25**2 * np.outer(self.mix, self.mix)
            + 0.025**2 * (self.family[:, None] == self.family)
            + 0.020**2 * np.eye(len(mean))
        )
        full = trend + self.sampling + self.projection
        primary = condition(train, mean, full)
        # This sensitivity requires the DB-only reference to be in calibration.
        adjusted = condition(train, mean - self.adjustment, full) if train[self.reference] else primary
        return {
            "primary": primary,
            "trend": condition(train, mean, trend),
            "sampling": condition(train, mean, trend + self.sampling),
            "projection": condition(train, mean, trend + self.projection),
            "legacy": affine(train, self.legacy),
            "exact": affine(train, self.mix),
            "c2": affine(train, self.c2),
            "knockout": adjusted,
        }


def load(data: Path):
    h, panel, masks, rr, knockout = deltas.archive(data)
    return build_design(data, h, masks, rr, knockout, mechanisms(data, panel))


def build_design(data, h, masks, rr, knockout, attributes):
    member, c2 = masks["v13_C1C2"], masks["v13_C2"]
    require((~member == masks["c3"]).all(), "changed class roster")
    mix, sampling, projection, rank = covariance_components(rr, member, c2, attributes)
    archive = transfer.history(data, ("BoardClassMix_v13cond", "BoardClassMix_exact"))
    require(h.names == archive.names, "changed release order")
    np.testing.assert_allclose(mix, archive.x[:, 1], rtol=0, atol=1.01e-6)
    a = h.names.index("v13_shipped")
    meta = json.loads(transfer.checked(data / transfer.TABLE, transfer.TABLE_HASH).read_text())
    ref = meta["system_metrics"]["v13_pure_phys_db"]["v13_C2"]
    full = rr[c2].mean(0)
    observed = np.isfinite(knockout)
    require(np.array_equal(observed, h.family == "modern"), "changed intervention roster")
    adjustment = np.zeros(len(h.names))
    price = SLOPE * 0.85 * c2.sum() / member.sum()
    adjustment[observed] = price * ((full[observed] - knockout[observed]) - (full[a] - ref))
    return h, Design(h.family, mix, archive.x[:, 0], full, sampling, projection, adjustment, a), rank


def choice_loss(pred, actual):
    """Prespecified loss for choosing among transfer recipes, one family at a time."""
    i, j = np.triu_indices(len(actual), 1)
    d = pred[i] - pred[j]
    y = actual[i] - actual[j]
    return float(abs(pred - actual).mean() + abs(y - d).mean() + deltas.utility(y, d)["regret"])


def select(design, train, y):
    """Inner holdouts see only still-available families. No outer labels enter."""
    losses = {k: [] for k in MENU}
    for group in np.unique(design.family[train]):
        validation = train & (design.family == group)
        require(validation.sum() > 1, "inner validation needs release pairs")
        fits = design.models(train & ~validation)
        for k in MENU:
            losses[k].append(choice_loss(fits[k].predict(y)[validation], y[validation]))
    avg = {k: float(np.mean(losses[k])) for k in MENU}
    return min(avg, key=avg.get), avg


def paired_sd(covariance, i, j):
    variance = covariance[i, i] + covariance[j, j] - 2 * covariance[i, j]
    require((variance >= -1e-12).all(), "negative conditional variance")
    return np.sqrt(np.maximum(variance, 0))


@dataclass
class Held:
    levels: dict[str, np.ndarray]
    differences: dict[str, np.ndarray]
    level_sd: np.ndarray
    difference_sd: np.ndarray
    selections: dict


def crossfit(design, public, *, drop=None) -> Held:
    """Withhold both endpoint lineages before forecasting a contrast."""
    family = design.family
    groups = sorted(set(family))
    i, j = np.triu_indices(len(family), 1)
    methods = (*MENU, "nested", "knockout") if drop is None else ("primary", "legacy")
    levels = {k: np.full(len(family), np.nan) for k in methods}
    paired = {k: np.full(len(i), np.nan) for k in methods}
    sd, paired_sd_out, choices = np.empty(len(family)), np.empty(len(i)), {}
    for width in (1, 2):
        for held in combinations(groups, width):
            target = np.isin(family, held)
            use = target[i] & target[j] & ((family[i] == family[j]) == (width == 1))
            train = ~target & (family != drop)
            fits = design.models(train)
            if drop is None:
                k, loss = select(design, train, public)
                choices["/".join(held)] = dict(recipe=k, inner_loss=loss)
                fits["nested"] = fits[k]
            for name in methods:
                p = fits[name].predict(public)
                if width == 1:
                    levels[name][target] = p[target]
                paired[name][use] = p[i[use]] - p[j[use]]
            covariance = fits["primary"].covariance
            if width == 1:
                sd[target] = np.sqrt(covariance.diagonal()[target])
            paired_sd_out[use] = paired_sd(covariance, i[use], j[use])
    require(all(np.isfinite(x).all() for x in [*levels.values(), *paired.values()]), "missing fold")
    paired.update(zero=np.zeros(len(i)))
    for name in ("legacy", "exact", "c2"):
        x = {"legacy": design.legacy, "exact": design.mix, "c2": design.c2}[name]
        paired[f"quarter_{name}"] = 0.25 * (x[i] - x[j])
    return Held(levels, paired, sd, paired_sd_out, choices)


def _intervals(y, p, sd):
    return dict(
        covered95=int((abs(y - p) <= 1.96 * sd).sum()), n=len(y), mean_width95=float(3.92 * sd.mean())
    )


def _matched(x, n):
    order = np.argsort(-np.abs(x), kind="stable")
    result = np.zeros_like(x)
    result[order[:n]] = x[order[:n]]
    return result


def summary(held: Held, use, actual):
    """Use a common query and release denominator for all paired comparisons."""
    y = actual[use]
    if not len(y):
        return {"n": 0}
    pred = {k: v[use] for k, v in held.differences.items()}
    sd = held.difference_sd[use]
    call = np.where(abs(pred["primary"]) > sd, pred["primary"], 0)
    n = np.count_nonzero(call)
    return {
        "n": len(y),
        "full": {k: transfer.errors(v, y) | deltas.utility(y, v) for k, v in pred.items()},
        "selective": {
            "one_sd": deltas.utility(y, call),
            **{k: deltas.utility(y, _matched(pred[f"quarter_{k}"], n)) for k in ("legacy", "exact")},
        },
        "uncertainty": _intervals(y, pred["primary"], sd),
    }


def cohorts(design, y):
    f = design.family
    i, j = np.triu_indices(len(f), 1)
    actual = y[i] - y[j]
    local = f[i] == f[j]
    recent = np.isin(f, ["writer", "modern"])
    return actual, {
        "within": local,
        "frontier": recent[i] & recent[j],
        "all": np.ones(len(i), bool),
        "local_public_small": local & (abs(actual) <= 0.01 + 1e-10),
        "local_exact_small": local & (abs(design.mix[i] - design.mix[j]) <= 0.01 + 1e-10),
        "local_material": local & (abs(actual) >= 0.01 - 1e-10),
        **{k: local & (f[i] == k) for k in np.unique(f)},
    }


def _selection_loss(held, family, public):
    """The apparent winner and choice made on independent inner folds."""
    loss = {}
    for key in (*MENU, "nested"):
        loss[key] = float(
            np.mean(
                [choice_loss(held.levels[key][family == k], public[family == k]) for k in np.unique(family)]
            )
        )
    winner = min(MENU, key=loss.get)
    return dict(
        outer_loss=loss,
        posthoc_choice=winner,
        nested_minus_posthoc=loss["nested"] - loss[winner],
        inner_validation=held.selections,
    )


def deletion_stress(design, public, held, actual, masks):
    deleted = {}
    signs = {"primary": [], "legacy": []}
    for group in np.unique(design.family):
        result = crossfit(design, public, drop=group)
        deleted[group] = {}
        for key in signs:
            changes = np.sign(result.differences[key]) != np.sign(held.differences[key])
            signs[key].append(changes)
            deleted[group][key] = dict(
                levels=transfer.errors(result.levels[key], public),
                **{
                    label: deltas.utility(actual[use], result.differences[key][use])
                    | transfer.errors(result.differences[key][use], actual[use])
                    | {"changed_signs": int(changes[use].sum())}
                    for label, use in masks.items()
                    if use.any()
                },
            )
    any_change = {
        key: {k: int(np.any(values, axis=0)[use].sum()) for k, use in masks.items()}
        for key, values in signs.items()
    }
    return dict(drop=deleted, any_changed_signs=any_change)


def permutation_stress(design, public, draws=4096):
    """Shuffle only within each lineage and recondition each forecast.

    The primary kernel never reads public scores, so one matrix multiply
    per held lineage refits all draws. Comparisons remain paired.
    """
    rng = np.random.default_rng(20261211)
    f = design.family
    permuted = np.broadcast_to(public[:, None], (len(public), draws + 1)).copy()
    for g in np.unique(f):
        rows = np.flatnonzero(f == g)
        order = rng.random((len(rows), draws)).argsort(axis=0)
        permuted[rows, 1:] = public[rows][order]
    levels = {key: np.empty_like(permuted) for key in ("primary", "legacy", "exact", "c2")}
    for g in np.unique(f):
        fit = design.models(f != g)
        for key in levels:
            levels[key][f == g] = fit[key].predict(permuted)[f == g]
    i, j = np.triu_indices(len(f), 1)
    use = f[i] == f[j]
    i, j = i[use], j[use]
    actual = permuted[i] - permuted[j]
    regret = {}
    for k, pred in levels.items():
        difference = pred[i] - pred[j]
        regret[k] = (abs(actual) * (0.5 - 0.5 * np.sign(actual * difference))).mean(axis=0)
    for k in ("legacy", "exact", "c2"):
        regret[f"primary_minus_{k}"] = regret["primary"] - regret[k]
    return {
        k: dict(
            actual=float(v[0]),
            null_quantiles=np.quantile(v[1:], [0.025, 0.5, 0.975]).tolist(),
            fraction_at_most_observed=float(np.mean(v[1:] <= v[0] + 1e-12)),
        )
        for k, v in regret.items()
    }


def _against_reference(h, design, held, actual):
    i, j = np.triu_indices(len(h.names), 1)
    ref = design.reference
    out = {}
    for k in np.flatnonzero((i == ref) | (j == ref)):
        sign = -1 if i[k] == ref else 1
        name = h.names[j[k] if sign == -1 else i[k]]
        out[name] = {
            "public": float(sign * actual[k]),
            "predicted": {m: float(sign * p[k]) for m, p in held.differences.items()},
            "primary_sd": float(held.difference_sd[k]),
        }
    return out


def evaluate(h, design):
    y = h.public
    actual, masks = cohorts(design, y)
    held = crossfit(design, y)
    table = {label: summary(held, m, actual) for label, m in masks.items()}
    frontier = np.isin(design.family, ("writer", "modern"))
    models = design.models(~frontier)
    chosen, _ = select(design, ~frontier, y)
    models["nested"] = models[chosen]
    releases = {}
    for cohort, use in {
        "all": np.ones(len(y), bool),
        **{k: h.family == k for k in np.unique(h.family)},
    }.items():
        releases[cohort] = {
            **{k: transfer.errors(p[use], y[use]) for k, p in held.levels.items()},
            "uncertainty": _intervals(y[use], held.levels["primary"][use], held.level_sd[use]),
        }
    future = {}
    a, b = np.triu_indices(frontier.sum(), 1)
    for key, model in models.items():
        forecast = model.predict(y)[frontier]
        obs = y[frontier]
        future[key] = dict(
            levels=transfer.errors(forecast, obs),
            pairs=deltas.utility(obs[a] - obs[b], forecast[a] - forecast[b]),
            predicted=forecast.tolist(),
        )
    i, j = np.triu_indices(len(h.names), 1)
    return dict(
        levels=releases,
        paired=table,
        all_frontier_held=dict(
            names=list(np.asarray(h.names)[frontier]), results=future, nested_recipe=chosen
        ),
        selection=_selection_loss(held, h.family, y),
        versus_v13=_against_reference(h, design, held, actual),
        deletion=deletion_stress(design, y, held, actual, masks),
        permutations=permutation_stress(design, y),
        predictions={
            "names": list(h.names),
            "family": h.family.tolist(),
            "conditions": list(h.conditions),
            "public": y.tolist(),
            "held": {k: p.tolist() for k, p in held.levels.items()},
            "held_sd": held.level_sd.tolist(),
            "paired_i_minus_j": np.column_stack((i, j)).tolist(),
            "public_delta": actual.tolist(),
            "predicted_delta": {k: p.tolist() for k, p in held.differences.items()},
            "paired_sd": held.difference_sd.tolist(),
            "knockout_subtraction_when_v13_in_fit": design.adjustment.tolist(),
            "knockout_supported_pairs": (
                (np.isin(h.family[i], ["modern"]) | np.isin(h.family[j], ["modern"]))
                & (h.family[i] != "writer")
                & (h.family[j] != "writer")
            ).tolist(),
        },
    )


def main():
    data = Path("data")
    h, design, rank = load(data)
    report = evaluate(h, design)
    # Preserve exact reproduction of the previous affine benchmark as a canary.
    baseline = transfer.backtest(transfer.history(data, ("BoardClassMix_v13cond",)))
    np.testing.assert_allclose(
        report["predictions"]["held"]["legacy"],
        [baseline["held_predictions"][k] for k in h.names],
        atol=1e-12,
        rtol=0,
    )
    report.update(
        diagnostic="Pre-inspected retrospective archive with heterogeneous ranking and serving conditions",
        allow_promotion=False,
        n_owners=845,
        projection_rank=rank,
        source_sha256=deltas.SOURCES | {str(transfer.TABLE): transfer.TABLE_HASH},
        usage=process(),
    )
    path = data / ROOT / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(json.dumps({"path": str(path), "usage": report["usage"]}))


if __name__ == "__main__":
    main()
