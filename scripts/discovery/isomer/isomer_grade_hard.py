"""Pair new issue rows with catalogue and contrast on the 38066 population."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import isomer_grade as judge
from scripts.discovery import isomer_grade_control as prior
from scripts.discovery import isomer_grade_hard_issue as issuer
from scripts.discovery import isomer_grade_issue as original
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_grade as frozen
from scripts.discovery.refit_model_data import require

REFERENCE = "d2df5e3798642d4b6be823bfaa7a940ef6b832fddf7d7bb71ad09a372196cd14"
JUDGE = "f68ef17abcddaef616dc80b14bab6f693455b8ba26d39f903758b350d8725003"
PRIMARY = ("hard", "catalogue")
PAIRS = (PRIMARY, ("stratified", "catalogue"), ("hard", "stratified"))


@dataclass(frozen=True)
class Summary:
    counts: np.ndarray
    order: np.ndarray
    null: np.ndarray
    nearest: np.ndarray
    restricted: np.ndarray


def outcomes(c, scores):
    require(
        scores.dtype == np.float32
        and scores.shape == (2, c.layout.scores[-1])
        and all(np.isfinite(row).all() for row in scores),
        "unexpected score axis or values",
    )
    tally, order, null = prior.grade.rank(c.bank, c.layout, scores, c.answers, c.keys)
    pair, restricted = prior.rivals(c.layout, c.answers, scores, c.edges)
    return Summary(tally, order, null, pair, restricted)


def verify(c, ref, record):
    counts = np.concatenate((c.counts, ref.counts), axis=1)
    uniform = np.concatenate((c.uniform, ref.null)).transpose(1, 0, 2)
    require(
        data.sha(ref.order) == record["order"]
        and data.sha(counts) == record["counts"]
        and data.sha(uniform) == record["uniform"],
        "failed archived orders, counts or null",
    )
    for j, key in enumerate(("close", "very_close")):
        use = c.edges.best >= prior.THRESHOLDS[j]
        values = prior.near.parts(
            ref.nearest[use], ref.counts[0].transpose(1, 0, 2)[use], ref.restricted[use, j]
        )
        reference = record["cells"][key]
        require(reference["owners"] == use.sum(), "different nearest population")
        for k, v in values.items():
            metric = "rr25" if k == "all" else k
            control = [reference["scores"][name][metric] for name in original.ARMS]
            require(np.allclose(control, v.mean(axis=0), atol=1.0e-14, rtol=0), "nearest reference drift")


def baseline(c):
    record = prior.entry(prior.ROOT / "grade" / "grade.json", REFERENCE)
    require(
        record["controls"] == judge.CONTROL and record["grader"] == data.digest(judge.__file__) == JUDGE,
        "unexpected baseline",
    )
    raw = original.tape(record["issued"], record["fit"])
    ref = outcomes(c, raw)
    original.stream.release_pages(raw)
    verify(c, ref, record)
    return ref


def evaluate(c, scores, arms, pairs, *, eligible=None):
    """Caller provides two authenticated rows in 38064 packed ordinal order."""
    names = (*original.ARMS, *arms)
    require(
        len(names) == 4 == len(set(names))
        and pairs
        and len(set(pairs)) == len(pairs)
        and all(a in names and b in names and a != b for a, b in pairs),
        "incompatible arms",
    )
    ref = baseline(c)
    new = outcomes(c, scores)
    counts = np.concatenate((ref.counts, new.counts), axis=1)
    null = np.concatenate((ref.null, new.null)).transpose(1, 0, 2)
    closest = np.concatenate((ref.nearest, new.nearest), axis=1)
    near = np.concatenate((ref.restricted, new.restricted), axis=2)
    match = counts[0].transpose(1, 0, 2)
    credit = frozen.credit(*match.reshape(-1, 2).T).reshape(len(match), len(names), 3)
    rotated = counts[1].transpose(1, 0, 2)
    shift = frozen.credit(*rotated.reshape(-1, 2).T).reshape(credit.shape)
    width = np.diff(c.layout.scores)
    group = c.bank.group
    cells = {}
    groups = {
        "all": width > 0,
        "covered": c.answers >= 0,
        "trial_population": np.bincount(group)[group] > 1,
        "close": c.edges.best >= prior.THRESHOLDS[0],
        "very_close": c.edges.best >= prior.THRESHOLDS[1],
        "under128": width < 128,
        "128_2047": (width >= 128) & (width < 2048),
        "2048_9999": (width >= 2048) & (width < 10000),
        "10000plus": width >= 10000,
    }
    if eligible is not None:
        require(eligible.shape == width.shape and eligible.dtype == bool, "changed eligible owner axis")
        groups.update(
            eligible=eligible,
            complement=~eligible,
            eligible_close=eligible & groups["close"],
            eligible_very_close=eligible & groups["very_close"],
        )
    for key, use in groups.items():
        if not use.any():
            continue
        values = {k: credit[use, :, j] for j, k in enumerate(judge.METRICS)}
        subset = key.removeprefix("eligible_")
        if subset in ("close", "very_close"):
            j = int(subset == "very_close")
            details = prior.near.parts(closest[use], match[use], near[use, j])
            require(np.array_equal(details.pop("all"), values["rr25"]), "changed target ranks")
            values.update(details)
        if key == "trial_population":
            values.update(
                uniform=null[use, :, 0], rotated=shift[use, :, 0], excess=credit[use, :, 0] - null[use, :, 0]
            )
        result = judge.summarize(
            c.family[use],
            names,
            pairs,
            values,
            intervals=subset in ("all", "close", "very_close", "eligible", "complement"),
        )
        result["matches"] = int((c.answers[use] >= 0).sum())
        result["ties"] = dict(zip(names, (match[use, :, 1] > 0).sum(axis=0).tolist(), strict=True))
        cells[key] = result
    return new.order, dict(
        cells=cells,
        order=data.sha(new.order),
        counts=data.sha(counts),
        uniform=data.sha(null),
        baseline=REFERENCE,
        controls=judge.CONTROL,
        grader=data.digest(__file__),
        bootstrap_draws=judge.DRAWS,
        allow_promotion=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    output = prior.ROOT / "hard-grade"
    require(not output.exists() and not output.is_symlink(), "already issued")
    with usage.Scope() as scope:
        scores = issuer.tape(args.pin, args.fit)
        c = prior.prepare(judge.CONTROL)
        order, result = evaluate(c, scores, issuer.ARMS, PAIRS)
        original.stream.open_bank(c.bank.sha256)
    result.update(issued=args.pin, fit=args.fit, usage=usage.process(), scope=scope.report())
    with TemporaryDirectory(dir=prior.ROOT, prefix=".hard-grade-") as tmp:
        stage = Path(tmp)
        with (stage / "order.i32").open("xb") as f:
            f.write(order)
        (stage / "grade.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    print("Matched grade", data.digest(output / "grade.json"), result["usage"])


if __name__ == "__main__":
    main()
