"""Estimate which paired gains survive a change in publicity and issued coverage.

Only the retrospective scoring stage receives public outcomes. The paired
estimator uses aligned RR tapes, never the absolute score of a known winner.
The historical transfer multiplier is a sensitivity, not a fitted release rule.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require, roster
from casmi.eval.transfer import (
    CONDITIONS,
    FAMILIES,
    TABLE,
    TABLE_HASH,
    checked,
    errors,
    history,
    intervention_backtest,
    registered_conditions,
)
from casmi.metric import grouped_rr
from casmi.usage import process

SOURCES = {
    "splits/queries.parquet": "28d45e3df1e434f293e58b2c51777d6841a1dffe3e23f1822efa5a43cf876e6f",
    "tmp/v13_baselines_20261209/w1_v13_c2off_nowrites.parquet": "86bd4434410dc93fc2daeb916be2ee837a7b7f2380ae09b89f7dc19ebc74c0b6",
    "tmp/issuer_v32_5eng_e2e_20261206/v32_5eng_coalesce_sawri/paired_vs_v8_526.parquet": "e2ffef65b45cc4d6c52141548c4c8dc5c9369a209ff51f9a8ee32776e80ec8e0",
    "tmp/serve_errors_20261128/w1_v7fix_oof_rr.parquet": "69fb812d9964fe8661a1833f21b67b92c320fa939522ca0eb83c6664dafd48c7",
    "tmp/redteam_20261208/panel/w1_frame.parquet": "0a2ae10a035399ef032a7028478f875654092c21165be8f008b8f57e7503dca2",
    "tmp/t235_board_transfer_20261211/v28_oof.parquet": "40fa032e54b2ff35d6ddc2ad8d9b40dab3367263e092e57173938628af9d5612",
    "tmp/t235_board_transfer_20261211/v30_oof.parquet": "d296c8d4b240b5a68392c1648ce736b0beba607d4f8877fa36eae658d14d6c99",
    "tmp/t235_board_transfer_20261211/v31_f010_oof.parquet": "8dffe2aa28e2c80405dc945945469d8650922b5182aabb48c48099843832f804",
    "tmp/t235_board_transfer_20261211/v31_f035_oof.parquet": "411eb97a4f9a0f76e40023a239b8b4450c30f0538e20ad225da8be910304ccc0",
}
COMPONENTS = ("v13_C1", "v13_C2", "v13_C2_np", "v13_C2_nonnp", "v13_C2_nplow", "c3")
SLICES = ("np250", "np_lowlit", "np_highlit", "heavy550_notwin", "pub", "e180")


def modern_rr(frame: pl.DataFrame, panel: pl.DataFrame) -> np.ndarray:
    """Reconstruct the t235 exact subset. Never drop rows based on their truth."""
    rows = frame.join(panel.select("uid", "truth_key"), on="uid", how="inner", validate="m:1")
    require(
        rows.height > 0 and not any(rows.null_count().row(0)) and rows["score"].is_finite().all(),
        "bad score tape",
    )
    # The archive resolved metric keys upstream. Collapse duplicate drawings at max.
    rows = (
        rows.group_by("uid", "metric_key").agg(pl.col("score").max(), pl.col("truth_key").first()).sort("uid")
    )
    sizes = rows.group_by("uid", maintain_order=True).len()
    starts = np.r_[0, sizes["len"].to_numpy().cumsum(dtype=np.int64)[:-1]]
    rr = grouped_rr(starts, (rows["metric_key"] == rows["truth_key"]).to_numpy(), rows["score"].to_numpy())
    scored = sizes.select("uid").with_columns(rr=pl.Series(np.nan_to_num(rr, nan=0)))
    return (
        panel.select("uid")
        .join(scored, on="uid", how="left", maintain_order="left")["rr"]
        .fill_null(0)
        .to_numpy()
    )


def exact_roster(panel, cells):
    keep = cells["v13_C1C2"] | cells["c3"]
    selected = panel.filter(pl.Series(keep))
    masks = {k: v[keep] for k, v in cells.items()}
    masks["v13_C2_nplow"] = masks["v13_C2_np"] & masks["np_lowlit"]
    counts = tuple(int(masks[c].sum()) for c in COMPONENTS)
    require(
        counts == (48, 559, 381, 178, 74, 238) and selected["family"].n_unique() == 611,
        "changed exact groups",
    )
    return selected, masks, keep


def archive(data: Path):
    """Cross-check every retained release against the precomputed cells before pairing."""
    panel, masks, _ = exact_roster(*roster(data))
    files = {k: checked(data / k, v) for k, v in SOURCES.items()}
    indices = pl.read_parquet(files["splits/queries.parquet"], columns=["mol_id"]).with_row_index("qid")
    qids = (
        panel.select(pl.col("uid").str.split(":").list.get(1).cast(pl.Int64).alias("mol_id"))
        .join(indices, on="mol_id", how="left", validate="1:1", maintain_order="left")
        .select("qid")
    )
    require(qids["qid"].null_count() == 0, "missing W1 query")
    tapes = {}
    source_columns = {
        "tmp/v13_baselines_20261209/w1_v13_c2off_nowrites.parquet": {"rr_v13_shipped": "v13_shipped"},
        "tmp/issuer_v32_5eng_e2e_20261206/v32_5eng_coalesce_sawri/paired_vs_v8_526.parquet": {
            "control_rr": "v8",
            "candidate_rr": "v15.9",
        },
        "tmp/serve_errors_20261128/w1_v7fix_oof_rr.parquet": {"rr_score_oof": "v7-fix"},
        "tmp/redteam_20261208/panel/w1_frame.parquet": {k: k for k in CONDITIONS["w1_frame"]},
    }
    for path, cols in source_columns.items():
        rows = pl.read_parquet(files[path], columns=["qid", *cols]).rename(cols)
        # Null RR is a miss in w1_frame. Distinguish it from a missing query.
        rows = rows.with_columns(pl.col("qid").cast(pl.UInt32), pl.exclude("qid").fill_null(0))
        ordered = qids.join(rows, on="qid", how="left", validate="1:1", maintain_order="left")
        require(not any(ordered.null_count().row(0)), f"missing W1 row in {path}")
        tapes.update({n: ordered[n].to_numpy() for n in cols.values()})
    metrics = json.loads(checked(data / TABLE, TABLE_HASH).read_text())["system_metrics"]
    knockout = {}
    for name in CONDITIONS["v13_cond_f00"]:
        tape = pl.read_parquet(files[f"tmp/t235_board_transfer_20261211/{name}_oof.parquet"])
        tapes[name] = modern_rr(tape, panel)
        knockout[name] = float(metrics[name + "__v13_cond_zp"]["v13_C2"])
    h = history(data, COMPONENTS)
    require(tapes.keys() == set(h.names), "unregistered release")
    values = np.column_stack([tapes[n] for n in h.names])
    measured = np.column_stack([values[masks[k]].mean(axis=0) for k in COMPONENTS])
    np.testing.assert_allclose(measured, h.x, rtol=0, atol=5.01e-7, err_msg="t235 replay differs")
    return h, panel, masks, values, np.array([knockout.get(n, np.nan) for n in h.names])


def nearest_zero(low, high):
    """Project zero onto a closed interval. Return no directional support if it straddles zero."""
    return np.maximum(low, 0) + np.minimum(high, 0)


def paired_signal(families, masks, values, knockout, *, draws=4096):
    """Public-blind signal for every pair i < j, expressed as i minus j.

    Values are aligned RR columns over the exact cohort. Knockouts are C2 MRR at
    all-candidate prior removal, NaN when unmeasured. Held-out public scores and
    model names are intentionally absent from this interface.
    """
    require(
        values.ndim == 2 and values.shape[1] >= 2 and np.all((values >= 0) & (values <= 1)), "invalid RR tape"
    )
    require(
        knockout.shape == (values.shape[1],)
        and np.all(np.isnan(knockout) | ((knockout >= 0) & (knockout <= 1))),
        "bad knockouts",
    )
    i, j = np.triu_indices(values.shape[1], 1)
    _, group = np.unique(families, return_inverse=True)
    require(len(group) == len(values), "unaligned families")
    n = group.max() + 1
    counts = np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=draws).astype(float)

    def means(mask, x):
        # Sparse query cells can be accumulated in family space without resampling raw rows.
        groups, ix = np.unique(group[mask], return_inverse=True)
        sums = np.zeros((len(groups), x.shape[1] + 1))
        np.add.at(sums, ix, np.c_[x, np.ones(len(x))])
        weighted = np.vstack([sums.sum(axis=0), counts[:, groups] @ sums])
        require((weighted[:, -1] > 0).all(), "empty bootstrap cell")
        return weighted[:, :-1] / weighted[:, -1:]

    def delta(cell):
        mask = masks[cell]
        z = means(mask, values[mask])
        return z[:, i] - z[:, j]

    def interval(x):
        return np.column_stack([x[0], np.quantile(x[1:], (0.025, 0.975), axis=0).T])

    summary = {k: interval(delta(k)) for k in SLICES}
    components = {k: delta(k) for k in COMPONENTS}
    summary.update({k: interval(v) for k, v in components.items()})
    db = components["v13_C2"]
    c1 = components["v13_C1"]
    stressed = (381 * components["v13_C2_nplow"] + 178 * components["v13_C2_nonnp"]) / 559

    def mix(d2):
        return 0.85 * (48 * c1 + 559 * d2) / 607

    c3_mask = masks["c3"]
    a, b = values[c3_mask][:, i], values[c3_mask][:, j]
    shared = means(c3_mask, (a - b) * ((a > 0) & (b > 0)))
    c3 = components["c3"]
    nominal = mix(db) + 0.15 * c3
    lower = mix(np.minimum(db, stressed)) + 0.15 * np.minimum(c3, shared)
    upper = mix(np.maximum(db, stressed)) + 0.15 * np.maximum(c3, shared)
    nominal_ci = interval(nominal)
    summary.update(
        exact=nominal_ci,
        low_lit=interval(mix(stressed) + 0.15 * c3),
        shared=interval(mix(db) + 0.15 * shared),
        low_lit_shared=interval(mix(stressed) + 0.15 * shared),
        c3_shared=interval(shared),
        c3_single_sided=interval(c3 - shared),
    )
    support = np.column_stack([np.quantile(lower[1:], 0.025, axis=0), np.quantile(upper[1:], 0.975, axis=0)])
    base = nearest_zero(lower[0], upper[0])
    prior_delta = knockout[i] - knockout[j]
    corners = np.column_stack(
        [0.85 * (48 * c1[0] + 559 * prior_delta) / 607 + 0.15 * v[0] for v in (c3, shared)]
    )
    # Unmeasured interventions add no information. Their absence is always disclosed.
    lo = np.fmin(lower[0], corners.min(axis=1))
    hi = np.fmax(upper[0], corners.max(axis=1))
    calls = np.sign(nearest_zero(support[:, 0], support[:, 1]))
    primary = nearest_zero(lo, hi)
    return dict(
        cells=summary,
        prior_corners=corners,
        paired_range=support,
        persistent=primary,
        full_only=base,
        call=np.where(np.sign(primary) == calls, calls, 0),
        call_full_only=calls,
        exact_call=np.sign(nearest_zero(nominal_ci[:, 1], nominal_ci[:, 2])),
        nominal_se=nominal[1:].std(axis=0, ddof=1),
    )


def slopes(deltas: np.ndarray, family: np.ndarray, public: np.ndarray) -> np.ndarray:
    """Retrospective through-origin fit. Never use a label from either evaluated lineage."""
    i, j = np.triu_indices(len(family), 1)
    truth = public[i] - public[j]
    labels = np.sort(np.column_stack([family[i], family[j]]), axis=1)
    blocks, indices, size = np.unique(labels, axis=0, return_inverse=True, return_counts=True)
    weights = 1 / size[indices]
    within = labels[:, 0] == labels[:, 1]
    require(deltas.shape == truth.shape and np.isfinite(deltas).all(), "invalid paired deltas")
    fit = np.zeros_like(deltas, dtype=float)
    for index, (a, b) in enumerate(blocks):
        use = (within == (a == b)) & ~np.isin(labels, [a, b]).any(axis=1)
        require(use.any(), "no independent block to calibrate")
        w = weights[use] * deltas[use]
        den = w @ deltas[use]
        if den > 0:
            fit[indices == index] = max(0.0, (w @ truth[use]) / den)
    return fit


def utility(actual, predicted):
    """Unordered decisions. Abstentions incur half the observed pair gap."""
    right = predicted * actual > 0
    wrong = predicted * actual < 0
    abstain = predicted == 0
    lost = np.abs(actual) * (wrong + 0.5 * abstain)
    return dict(
        n=len(actual),
        called=int((~abstain).sum()),
        right=int(right.sum()),
        wrong=int(wrong.sum()),
        abstain=int(abstain.sum()),
        regret=float(lost.mean()),
        abstention_regret=float(lost[abstain].sum() / len(actual)),
    )


def _matched(loss_rank, nominal, n):
    # Stable order for tied magnitudes is the fixed release list, independent of outcomes.
    called = np.argsort(-loss_rank, kind="stable")[:n]
    selected = np.zeros_like(nominal)
    selected[called] = nominal[called]
    return selected


def _summary(mask, actual, forecasts, calls, exact, se):
    y = actual[mask]
    decisions = {k: v[mask] for k, v in calls.items()}
    count = np.count_nonzero(decisions["persistent"])
    nominal = exact[mask]
    strength = np.divide(
        abs(nominal), se[mask], out=np.where(abs(nominal) > 0, np.inf, 0), where=se[mask] > 0
    )
    decisions["exact_magnitude_matched"] = _matched(abs(nominal), nominal, count)
    decisions["exact_standardized_matched"] = _matched(strength, nominal, count)
    point = {}
    for k, value in forecasts.items():
        diff = value[mask] - y
        point[k] = dict(
            mae=float(np.abs(diff).mean()), mse=float((diff**2).mean()), worst=float(abs(diff).max())
        )
    return dict(point=point, decision={name: utility(y, d) for name, d in decisions.items()})


def one_pair(signal, index):
    corners = signal["prior_corners"][index]
    return {
        "cells": {key: val[index].tolist() for key, val in signal["cells"].items()},
        "prior_free_c2_scenarios": corners.tolist() if np.isfinite(corners).all() else None,
        "full_prior_bootstrap_range": signal["paired_range"][index].tolist(),
        "full_only_delta": float(signal["full_only"][index]),
        "persistent_delta": float(signal["persistent"][index]),
        "active_call": int(signal["call"][index]),
    }


def backtest(data: Path) -> dict:
    h, panel, masks, values, knockout = archive(data)
    signal = paired_signal(panel["family"].to_numpy(), masks, values, knockout)
    i, j = np.triu_indices(len(h.names), 1)
    actual = h.public[i] - h.public[j]
    legacy = history(data, ("BoardClassMix_v13cond",)).x[:, 0]
    exact = signal["cells"]["exact"][:, 0]
    raw = {
        "persistent": signal["persistent"],
        "full_only": signal["full_only"],
        "exact": exact,
        "c2": signal["cells"]["v13_C2"][:, 0],
        "legacy": legacy[i] - legacy[j],
    }
    forecasts = {"no_change": np.zeros_like(actual)}
    for name, x in raw.items():
        forecasts[name] = x * 0.25
        forecasts["held_" + name] = x * slopes(x, h.family, h.public)
    calls = {
        "no_change": forecasts["no_change"],
        "persistent": signal["call"],
        "full_only": signal["call_full_only"],
        "exact_bootstrap": signal["exact_call"],
        "exact": exact,
        "c2": raw["c2"],
        "legacy": raw["legacy"],
    }
    all_groups = np.sort(np.column_stack([h.family[i], h.family[j]]), axis=1)
    masks_eval = {
        "within": h.family[i] == h.family[j],
        "all": np.ones(len(i), bool),
        "frontier": np.isin(all_groups, ["writer", "modern"]).all(axis=1),
        **{
            f"{a}/{b}": (all_groups[:, 0] == a) & (all_groups[:, 1] == b)
            for a, b in np.unique(all_groups, axis=0)
        },
    }
    summaries = {
        key: _summary(m, actual, forecasts, calls, exact, signal["nominal_se"])
        for key, m in masks_eval.items()
    }
    # Diagnostic only. The old v13-referenced cleared-C2 scale uses public information
    # about a separate historical release and is never fed into paired_signal.
    prior = intervention_backtest(data)["controls"]["cleared_c2"]["predictions"]
    measured = np.array([prior.get(name, np.nan) for name in h.names])
    complete = np.isfinite(measured[i]) & np.isfinite(measured[j])
    require(
        complete.sum() == 6 and np.array_equal(complete, masks_eval["modern/modern"]), "incomplete controls"
    )
    prior_gap = measured[i] - measured[j]
    summaries["prior_only_control"] = _summary(
        complete,
        actual,
        {"prior_only": prior_gap},
        {"prior_only": prior_gap, "persistent": signal["call"]},
        exact,
        signal["nominal_se"],
    )

    return dict(
        scope="Historical proxy contrasts only. Legacy exposure unknown. Positive means first minus second. Cells list estimate and paired 95% limits.",
        allow_promotion=False,
        sources={**SOURCES, str(TABLE): TABLE_HASH},
        conditions=registered_conditions(),
        n_by_cell={k: int(masks[k].sum()) for k in COMPONENTS + SLICES},
        n_families=panel["family"].n_unique(),
        summaries=summaries,
        pairs=[
            dict(
                pair=[h.names[a], h.names[b]],
                block=all_groups[k].tolist(),
                actual=float(actual[k]),
                **one_pair(signal, k),
                point={key: float(f[k]) for key, f in forecasts.items()},
                prior_only=float(prior_gap[k]) if complete[k] else None,
                decisions={key: int(np.sign(d[k])) for key, d in calls.items()},
            )
            for k, (a, b) in enumerate(zip(i, j, strict=True))
        ],
        usage=process(),
    )


def _q_at_tie(full: float, cleared: float) -> float | None:
    """Interior zero of (1-q) * full + q * cleared, if the direction reverses."""
    return float(full / (full - cleared)) if full * cleared < 0 else None


def interventions(data: Path) -> dict:
    """Four fully measured releases only. All public outcomes were previously visible."""
    archive_rows = json.loads(checked(data / TABLE, TABLE_HASH).read_text())["system_metrics"]
    source = intervention_backtest(data)
    names = CONDITIONS["v13_cond_f00"]
    i, j = np.triu_indices(len(names), 1)

    def difference(xs):
        vals = np.array([xs[n] for n in names])
        return vals[i] - vals[j]

    reference = archive_rows["v13_pure_phys_db"]["v13_C2"] / archive_rows["v13_shipped"]["v13_C2"]
    require(0 <= reference <= 1, "invalid physical reference")
    raw, neutral = (difference(source["controls"][k]["predictions"]) for k in ("full_c2", "cleared_c2"))
    pred = {
        "full": raw,
        "physical": neutral,
        "reference": raw + reference * (neutral - raw),
        "half": (raw + neutral) / 2,
        **{
            f"quarter_{cell}": 0.25 * difference({n: archive_rows[n + "__v13_cond_zp"][cell] for n in names})
            for cell in ("v13_C2", "BoardClassMix_exact")
        },
    }

    def persistent(a, b):
        return nearest_zero(np.minimum(a, b), np.maximum(a, b))

    actual = difference({n: score for g in FAMILIES.values() for n, score in g.items()})
    return dict(
        scope="Exploratory. Only four complete knockout releases from three versions, public outcomes already known.",
        archive_sha256=TABLE_HASH,
        allow_promotion=False,
        unsupported=source["unsupported_as_test"],
        q_reference=reference,
        metrics={k: {**errors(x, actual), **utility(actual, x)} for k, x in pred.items()},
        full_range=utility(actual, persistent(raw, neutral)),
        reference_to_physical=utility(actual, persistent(pred["reference"], neutral)),
        pairs=[
            dict(
                pair=[names[a], names[b]],
                actual=actual[k],
                delta={name: d[k] for name, d in pred.items()},
                q_at_tie=_q_at_tie(raw[k], neutral[k]),
            )
            for k, (a, b) in enumerate(zip(i, j, strict=True))
        ],
        usage=process(),
    )


def compare(data: Path, control: Path, trial: Path) -> dict:
    from casmi.eval.screen import read_pair

    panel, cells, rr, bindings = read_pair(data, control, trial)
    exact, masks, keep = exact_roster(panel, cells)
    # Signal orientation is first minus second. Preserve the screen convention trial - control.
    names = ("trial", "control")
    values = np.column_stack([rr[n][keep] for n in names])
    knockout = np.array([rr[n + "_clear"][cells["v13_C2"]].mean() for n in names])
    signal = paired_signal(exact["family"].to_numpy(), masks, values, knockout)
    full = float(signal["cells"]["v13_C2"][0, 0])
    cleared = float(knockout[0] - knockout[1])
    return dict(
        scope="Development only. Trial minus control. Positive call favors trial. Cells list estimate and paired 95% limits.",
        allow_promotion=False,
        bindings=bindings,
        c2_prior_stress=dict(full=full, cleared=cleared, q_at_tie=_q_at_tie(full, cleared)),
        **one_pair(signal, 0),
        quarter_delta_stress=float(signal["persistent"][0] * 0.25),
        usage=process(),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pair", nargs=2, type=Path, metavar=("CONTROL", "TRIAL"))
    mode.add_argument("--interventions", action="store_true")
    args = p.parse_args()
    if args.pair:
        out = compare(Path("data"), *args.pair)
    else:
        out = interventions(Path("data")) if args.interventions else backtest(Path("data"))
    print(json.dumps(out, indent=2, allow_nan=False))
