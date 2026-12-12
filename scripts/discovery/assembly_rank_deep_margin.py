"""Describe the rank barriers on the locked distal offers, with no alternative decisions."""

import math
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from scripts.discovery import assembly_rank_deep as model
from scripts.discovery import assembly_rank_deep_judge as judge
from scripts.discovery.assembly_union import LIMIT
from scripts.discovery.far_panel_replay import inputs, load
from scripts.discovery.far_proposer_grammar import require, sha

OUT = model.source.ROOT / "margin.json"


def ranks(keys, observed, records):
    """Count strict score leads and use the immutable digest tie-breaker for placements."""
    names, amounts, physical, head = records
    correct = [i for i, name in enumerate(names) if name in keys]
    require(correct and len(head) >= LIMIT and len(names) == len(amounts) == len(physical), "wrong placement")
    rank_term = np.log(amounts)
    joint = np.array([math.log(w) for w in amounts]) + 0.5 * physical

    def placement(score):
        optimum = max(score[j] for j in correct)
        tie = min(model.tiebreak(names[j]) for j in correct if score[j] == optimum)
        return (
            1
            + int((score > optimum).sum())
            + sum(model.tiebreak(names[j]) < tie for j in np.flatnonzero(score == optimum))
        )

    winner = max(joint[j] for j in correct)
    before = int((head > winner).sum())
    require(not (head == winner).any(), "tie on cross-family margin")
    local = placement(joint)
    overall = local + before
    require((overall <= LIMIT) == observed, "inconsistent replay")
    return [
        len(names),
        placement(rank_term),
        placement(physical),
        local,
        before,
        overall,
        float(np.sort(head)[-LIMIT] - winner),
    ]


def replay(deep, controls, issued):
    _, _, _, groups, weights, _, _ = model.run.inputs()
    scans = load("query/test.parquet")
    require(scans["molecule_id"].unique(maintain_order=True).equals(deep["molecule_id"]), "wrong raw")
    chemistry = pl.concat([pl.read_parquet(p) for p in model.paths()])
    graphs = {s: (c, p) for s, c, p in chemistry.iter_rows()}
    del chemistry
    codes = {s: pair[0] for s, pair in graphs.items()}
    rows = []
    for q, (old, streams, response, spectrum) in enumerate(
        zip(
            controls.iter_rows(named=True),
            deep.select(*model.source.STREAMS).iter_rows(),
            issued.iter_rows(named=True),
            scans.partition_by("molecule_id", maintain_order=True),
            strict=True,
        )
    ):
        tail = model.suffix(old["proposals"], streams, codes)
        names = list(tail)
        base = old["proposals"]
        scores = model.expansion.reader.raw_scores(
            base + names, graphs, weights[groups[q]], model.expansion.reader.measurements(spectrum)
        )
        require(model.allocate(old, tail, scores) == response["joint"], "changed receipt")
        centre = float(np.median([scores[s] for s in base])) if base else 0.0
        head = np.array(old["rank_prior"]) + 0.5 * np.array(old["physical_score"])
        rows.append(
            (names, np.array(list(tail.values())), np.array([scores[s] - centre for s in names]), head)
        )
    return rows


def summary(x):
    return {
        "cases": len(x),
        "median": np.median(x, axis=0).tolist(),
        "prior_top25": int((x[:, 1] <= LIMIT).sum()),
        "physical_top25": int((x[:, 2] <= LIMIT).sum()),
        "joint_top25": int((x[:, 3] <= LIMIT).sum()),
        "physical_top1": int((x[:, 2] == 1).sum()),
        "blocked_by_tail": int((x[:, 3] > LIMIT).sum()),
        "blocked_only_after_head": int(((x[:, 3] <= LIMIT) & (x[:, 5] > LIMIT)).sum()),
        "would_beat_incumbent_cutoff": int((x[:, 6] < 0).sum()),
        "hits": int((x[:, 5] <= LIMIT).sum()),
    }


def main():
    scope = usage.Scope()
    deep, arms, control, release, offers = judge.lock(model.DEST)
    data = replay(deep["query"], control["query"], offers["query"])
    _, panel, _ = inputs(release["population"])
    require(offers["query"]["molecule_id"].equals(panel["opaque"]), "answer axis")
    labels = judge.extended.correct(model.queries(arms, deep), panel)
    mask = judge.supported(offers["query"]["added"].to_list(), labels)
    mask &= ~judge.supported(control["query"]["proposals"].to_list(), labels)
    hit = judge.supported(offers["query"]["joint"].to_list(), labels)
    diagnostics = np.array([ranks(labels[i], hit[i], data[i]) for i in np.flatnonzero(mask)])
    require(len(diagnostics) == 31 and hit[mask].sum() == 1, "unbound case set")
    natural = panel["naturally_absent"].to_numpy()[mask]
    deleted = (panel["regime"] == "C3").to_numpy()[mask] & ~natural
    report = {
        "issuer": judge.ISSUED,
        "judge": sha(Path(judge.__file__)),
        "diagnostic": sha(Path(__file__)),
        "fields": [
            "new",
            "prior_rank",
            "physical_rank",
            "tail_joint_rank",
            "head_above",
            "overall_rank",
            "head_cutoff_minus_true",
        ],
        "all": summary(diagnostics),
        "natural": summary(diagnostics[natural]),
        "deleted": summary(diagnostics[deleted]),
        "controls": summary(diagnostics[~(natural | deleted)]),
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(OUT, report)
    print(sha(OUT), report)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
