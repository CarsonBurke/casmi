"""Evaluate local bridge priors on every retained catalogue key including real misses."""

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_rewire as issue
from scripts.discovery import rel_completion_search as sample
from scripts.discovery import rel_issue, rel_issue_grade
from scripts.discovery import rel_reader_grade as grade
from scripts.discovery.frontier_real import require

ARMS = ("structure", "independent", "rewired")
PAIRS = ((1, 0), (2, 0), (2, 1))


def evaluate(pin):
    series = issue.receiver(pin)
    old, _, fresh, _, _ = sample.sample()
    menu = rel_issue.load_receiver()
    require(np.isfinite(series).all() and series.shape[:2] == menu.sid.shape, "bad chemical lift")
    control = np.where(menu.valid, menu.scores, -np.inf)
    scores = [control, *(control + series[:, :, j] for j in range(2))]
    # The prior is already locked over the exact ordered catalogue positions.
    labels = rel_issue_grade.attach(menu)
    rank = np.stack([grade.positions(x, labels.target)[0] for x in scores], axis=1)
    grade.verify_reference(menu, labels, rank[:, 0])
    left, right = np.array(PAIRS).T
    delta = rank[:, left] - rank[:, right]
    overall, paired = grade.round_grade.intervals(labels.family, delta, draws=4096)
    differences = {}
    for j, (a, b) in enumerate(PAIRS):
        differences[f"{ARMS[a]} minus {ARMS[b]}"] = dict(
            mean=delta[:, j].mean(0).tolist(),
            ci=overall[j].tolist(),
            simultaneous=paired[j].tolist(),
            gains=(delta[:, j] > 0).sum(0).tolist(),
            losses=(delta[:, j] < 0).sum(0).tolist(),
        )
    original = np.isin(menu.owners, old)
    novel = np.isin(menu.owners, fresh)
    require(not np.any(original & novel) and labels.indexed[~original].all(), "foreign panel")
    masks = dict(
        all=np.ones(len(original), bool),
        earlier=original,
        remaining=~original,
        earlier_indexed=original & labels.indexed,
        fresh=novel,
    )
    return dict(
        judge=grammar.digest(__file__),
        pin=pin,
        labels=labels.sha256,
        menu=menu.sha256,
        arms=ARMS,
        columns=grade.RANK,
        families=len(np.unique(labels.family)),
        draws=4096,
        differences=differences,
        summaries={k: dict(n=int(mask.sum()), mean=rank[mask].mean(0).tolist()) for k, mask in masks.items()},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pin")
    with usage.Scope() as scope:
        report = evaluate(cli.parse_args().pin)
    report.update(usage=usage.process(), scope=scope.report(), allow_promotion=False, oracle_inventory=True)
    print(report)
    grammar.stamp(issue.ROOT / "grade.json", report)
