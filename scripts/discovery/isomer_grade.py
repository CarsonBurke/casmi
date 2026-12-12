"""Pair independently issued formula scores to the historical TRAIN catalogue.

Only this judge and the prior control reader open the independent answer ledger.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import isomer_grade_control as prior
from scripts.discovery import refit_model_catalogue_grade as grade
from scripts.discovery import refit_model_catalogue_near as near
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_grade as frozen
from scripts.discovery.refit_model_data import require

CONTROL = "7bfbe387fa3e9ddbecec24baf5aced6ffded44faa4043138974da9f5acd15651"
METRICS = ("rr25", "first", "recall25")
DRAWS = 4096


def bootstrap(families, values, *, draws=DRAWS):
    """Resample family clusters jointly for all columns. Each owner gets equal weight."""
    _, codes = np.unique(families, return_inverse=True)
    sizes = np.bincount(codes)
    n = len(sizes)
    require(n > 0 and draws > 0 and values.ndim == 2 and len(codes) == len(values), "empty resample")
    totals = np.column_stack([np.bincount(codes, v) for v in values.T])
    state = np.random.default_rng(38015)
    sample = np.empty((draws, values.shape[1]))
    for i in range(0, draws, 64):
        m = min(64, draws - i)
        pick = state.integers(n, size=(m, n)) + n * np.arange(m)[:, None]
        weight = np.bincount(pick.ravel(), minlength=m * n).reshape(m, n).astype(float)
        sample[i : i + m] = (weight @ totals) / (weight @ sizes)[:, None]
    return np.quantile(sample, [0.025, 0.975], axis=0).T


def summarize(family, arms, pairs, values, *, intervals):
    """One paired uncertainty calculation for a fixed stratum."""
    by_name = {name: i for i, name in enumerate(arms)}
    measures = tuple(values)
    block = np.stack(tuple(values.values()), axis=2)
    require(block.shape == (len(family), len(arms), len(measures)) and np.isfinite(block).all(), "bad cells")
    delta = block[:, [by_name[a] for a, b in pairs]] - block[:, [by_name[b] for a, b in pairs]]
    bands = None
    if intervals:
        bands = bootstrap(family, delta.reshape(len(family), -1)).reshape(len(pairs), len(measures), 2)
    comparisons = {}
    for i, (a, b) in enumerate(pairs):
        row = {}
        for j, key in enumerate(measures):
            d = delta[:, i, j]
            result = frozen.curve(d, family)
            result.update(improved=int((d > 0).sum()), harmed=int((d < 0).sum()))
            if bands is not None:
                result["bootstrap95"] = bands[i, j].tolist()
            row[key] = result
        comparisons[f"{a} - {b}"] = row
    return dict(
        owners=len(family),
        families=len(np.unique(family)),
        scores={
            arm: dict(zip(measures, row.tolist(), strict=True))
            for arm, row in zip(arms, block.mean(axis=0), strict=True)
        },
        paired=comparisons,
    )


def evaluate(control, scores, arms, *, pairs):
    """Return new-arm physical orders and joint uncertainty with both frozen controls.

    scores is [new arm, packed query-candidate slot], on the exact 38008 axis.
    The caller must authenticate the ordered score tape before entering this method.
    """
    names = ("bits", "joint", *arms)
    require(
        len(arms) > 0
        and len(set(names)) == len(names)
        and scores.shape == (len(arms), control.layout.scores[-1])
        and all(np.isfinite(row).all() for row in scores),
        "changed arm or score support",
    )
    require(
        pairs
        and len(pairs) == len(set(pairs))
        and all(a != b and a in names and b in names for a, b in pairs),
        "unexpected comparison",
    )
    counts = [control.counts]
    uniform = [control.uniform]
    orders = []
    # The reference ranker supports exactly two score rows. Duplicate an odd
    # tail by a broadcasted zero stride, and discard its redundant outputs.
    for lo in range(0, len(arms), 2):
        view = scores[lo : lo + 2]
        chunk = np.broadcast_to(view, (2, view.shape[1]))
        tally, order, null = grade.rank(control.bank, control.layout, chunk, control.answers, control.keys)
        counts.append(tally[:, : len(view)])
        uniform.append(null[: len(view)])
        orders.append(order[: len(view)])
    order = np.concatenate(orders, axis=0)
    tally = np.concatenate(counts, axis=1)
    null = np.concatenate(uniform, axis=0).transpose(1, 0, 2)
    match = tally[0].transpose(1, 0, 2)
    credit = frozen.credit(*match.reshape(-1, 2).T).reshape(len(match), len(names), len(METRICS))
    shifted = tally[1].transpose(1, 0, 2)
    placebo = frozen.credit(*shifted.reshape(-1, 2).T).reshape(credit.shape)
    pair, restricted = prior.rivals(control.layout, control.answers, scores, control.edges)
    pair = np.concatenate((control.pair, pair), axis=1)
    restricted = np.concatenate((control.restricted, restricted), axis=2)
    width = np.diff(control.layout.scores)
    group = control.bank.group
    found = control.answers >= 0
    cells = {}
    for name, mask in {
        "all": width >= 1,
        "covered": found,
        "trial_population": np.bincount(group)[group] > 1,
        "close": control.edges.best >= prior.THRESHOLDS[0],
        "very_close": control.edges.best >= prior.THRESHOLDS[1],
        "under128": width < 128,
        "128_2047": (width >= 128) & (width < 2048),
        "2048_9999": (width >= 2048) & (width < 10000),
        "10000plus": width >= 10000,
    }.items():
        if not mask.any():
            continue
        values = {col: credit[mask, :, i] for i, col in enumerate(METRICS)}
        special = name in ("close", "very_close")
        if special:
            j = int(name == "very_close")
            pieces = near.parts(pair[mask], match[mask], restricted[mask, j])
            require(np.array_equal(pieces.pop("all"), values["rr25"]), "changed full-list credit")
            values.update(pieces)
        if name == "trial_population":
            values.update(
                rotated=placebo[mask, :, 0],
                uniform=null[mask, :, 0],
                excess=credit[mask, :, 0] - null[mask, :, 0],
            )
        row = summarize(control.family[mask], names, pairs, values, intervals=(name == "all" or special))
        row["ties"] = dict(zip(names, (match[mask, :, 1] > 0).sum(axis=0).tolist(), strict=True))
        row["matches"] = int(found[mask].sum())
        cells[name] = row
    return order, dict(
        cells=cells,
        order=data.sha(order),
        counts=data.sha(tally),
        uniform=data.sha(null),
        controls=CONTROL,
        grader=data.digest(__file__),
        bootstrap_draws=DRAWS,
        allow_promotion=False,
    )


def main():
    from scripts.discovery import isomer_grade_issue as issuer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--fit", required=True)
    option = parser.parse_args()
    output = prior.ROOT / "grade"
    require(not output.exists() and not output.is_symlink(), "already issued")
    with usage.Scope() as scope:
        # Authenticate the score producer and prior controls independently.
        scores = issuer.tape(option.pin, option.fit)
        control = prior.prepare(CONTROL)
        pairs = (("contrast", "joint"), ("catalogue", "joint"), ("contrast", "catalogue"))
        order, report = evaluate(control, scores, issuer.ARMS, pairs=pairs)
        issuer.stream.open_bank(control.bank.sha256)
    report.update(issued=option.pin, fit=option.fit, usage=usage.process(), scope=scope.report())
    with TemporaryDirectory(dir=prior.ROOT, prefix=".grade-") as tmp:
        stage = Path(tmp)
        with (stage / "order.i32").open("xb") as f:
            f.write(order)
        (stage / "grade.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(output)
    print("Matched grade", data.digest(output / "grade.json"), report["cells"]["all"], report["usage"])


if __name__ == "__main__":
    main()
