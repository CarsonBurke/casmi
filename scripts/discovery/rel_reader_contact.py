"""Explain changes to held answers by the fitting status of their competitors.

This post-grade oracle cannot be an inference policy. Only previously signed
predictions enter and the true key must survive every counterfactual mask.
"""

from __future__ import annotations

import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import rel_reader_grade as judge
from scripts.discovery import rel_reader_issue
from scripts.discovery.refit_model_data import require

GRADE = "852822f8f8800bc8cef87c92268add38cc55119c2e11d02f298921c09e052cbc"


def positive_sets(fit):
    """Separate actual positive gradients from catalogue hits censored by retrieval."""
    bank = fit.bits.bank
    truth = judge.rel_bank.sids(bank, judge.rel_bank.answers(bank))
    drawn = fit.sid == truth[:, None]
    drawn[truth == -1] = False
    require(
        (drawn.sum(1) <= 1).all() and drawn.sum() == 64325 and len(np.unique(truth[truth >= 0])) == 69112,
        "inconsistent fitting positives",
    )
    return np.sort(truth[drawn.any(1)]), np.sort(truth[truth >= 0])


def audit(logits, target, seen, all_fit, native_first):
    """Measure exact removal credit, and separately describe deterministic first identities."""
    n, width = logits.shape
    hit = target < width
    owners = np.arange(n)
    require(
        seen.shape == all_fit.shape == logits.shape
        and seen.dtype == all_fit.dtype == bool
        and not (seen & ~all_fit).any()
        and not (all_fit & ~np.isfinite(logits)).any()
        and not all_fit[owners[hit], target[hit]].any(),
        "mask changes the target or support",
    )
    credit = judge.positions(logits, target)[0][:, 0]
    first = logits.argmax(1)
    wrong = hit & (first != target)
    displaced = native_first & wrong
    was_fit = seen[owners, first]
    counts = dict(
        wrong=int(wrong.sum()),
        wrong_fit=int((was_fit & wrong).sum()),
        lost_first=int(displaced.sum()),
        lost_first_fit=int((was_fit & displaced).sum()),
    )
    gains = np.column_stack(
        [
            judge.positions(np.where(mask, -np.inf, logits), target)[0][:, 0] - credit
            for mask in (seen, all_fit & ~seen, all_fit)
        ]
    )
    require(
        (gains >= -1e-12).all() and not gains[~hit].any() and (gains[:, 2:] + 1e-12 >= gains[:, :2]).all(),
        "impossible oracle effect",
    )
    return counts, credit, gains


def run():
    doc = judge.round_grade.prior.entry(judge.ROOT / "grade.json", GRADE)
    require(
        doc["evaluator"] == judge.data.digest(judge.__file__)
        and doc["code"][rel_reader_issue.__name__] == judge.data.digest(rel_reader_issue.__file__)
        and doc["allow_promotion"] is False,
        "changed score lineage",
    )
    tape = rel_reader_issue.load(doc["issued"], doc["fit"])
    menu = judge.rel_issue.load_receiver()
    fit = judge.rel_issue.load_fit()
    judge.verify_tape(tape, doc["issued"], menu)
    labels = judge.rel_issue_grade.attach(menu)
    require(
        doc["fitting_menu"] == fit.sha256 and doc["labels"] == labels.sha256,
        "changed grade axes",
    )
    seen, all_fit = (judge.contacts(menu.sid, positive) > 0 for positive in positive_sets(fit))
    rows = {key: tape.logits[i] for i, key in enumerate(tape.arms)}
    rows["structure"] = np.where(menu.valid, menu.scores, -np.inf)
    scores = doc["cells"]["all"]["scores"]
    results, credit, gains = {}, {}, {}
    for name, logits in rows.items():
        counts, rr, effects = audit(logits, labels.target, seen, all_fit, labels.target == 0)
        require(abs(rr.mean() - scores[name]["rr25"]) < 1e-12, "changed arm grade")
        results[name], credit[name], gains[name] = counts, rr, effects
    outcomes = {}
    for arm in rows:
        for i, key in enumerate(("seen", "pruned", "all_fit")):
            outcomes[f"{arm} remove {key}"] = gains[arm][:, i]
        if arm != "structure":
            outcomes[f"{arm} minus Structure after removing all FIT"] = (
                credit[arm] + gains[arm][:, 2] - credit["structure"] - gains["structure"][:, 2]
            )
    delta = np.column_stack(tuple(outcomes.values()))
    _, band = judge.round_grade.intervals(labels.family, delta[:, :, None])
    return dict(
        grade=GRADE,
        positions=int(all_fit.sum()),
        seen=int(seen.sum()),
        affected=int(all_fit.any(1).sum()),
        seen_menus=int(seen.any(1).sum()),
        leaders=results,
        gain_and_simultaneous95={name: [delta[:, i].mean(), *band[i, 0]] for i, name in enumerate(outcomes)},
        evaluator=judge.data.digest(__file__),
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run()
    print(json.dumps(dict(result, usage=usage.process(), scope=scope.report()), allow_nan=False))
