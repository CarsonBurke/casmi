"""Post-lock diagnostic. Change physical intensities only on each already frozen menu."""

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.discovery import assembly_rank_judge as judge
from scripts.discovery import assembly_rank_run as run
from scripts.discovery.assembly_rank import choices, features, measurements
from scripts.discovery.far_panel_replay import aggregates, inputs, load
from scripts.discovery.far_proposer_grammar import require, sha

FROZEN = run.ROOT / "cross.parquet"
OUT = FROZEN.with_suffix(".json")


def cross(responses, groups, weights, graphs):
    bank = dict(pl.read_parquet(graphs, columns=["smiles", "paths"]).iter_rows())
    arms = run.ARMS
    data = {}
    for arm in arms:
        raw = load(arm + "/test.parquet")
        require(
            raw["molecule_id"].unique(maintain_order=True).equals(responses[arm]["molecule_id"]), "wrong axis"
        )
        data[arm] = [measurements(q) for q in raw.partition_by("molecule_id", maintain_order=True)]
    outputs = {}
    for menu, other in [arms, arms[::-1]]:
        entries = []
        for i, row in enumerate(responses[menu].iter_rows(named=True)):
            names = row["proposals"]
            prior = np.asarray(row["rank_prior"])
            beta = weights[groups[i]]
            for arm in [menu, other]:
                scores = np.array(
                    [features(np.frombuffer(bank[v], np.int64), data[arm][i]) @ beta for v in names]
                )
                if len(scores):
                    scores -= np.median(scores)
                joint = choices(names, prior, scores)["joint"]
                if arm == menu:
                    require(
                        np.array_equal(scores, row["physical_score"]) and joint == row["joint"],
                        "replay mismatch",
                    )
                else:
                    entries.append(joint)
        outputs[menu] = pl.Series(menu, entries, dtype=pl.List(pl.String))
    return responses[arms[0]].select("molecule_id").hstack(pl.DataFrame(outputs))


def attribution(a, b, c, d):
    """Return two path averages. a,b share the factual menu and a,c the factual reader."""
    reader = 0.5 * ((a - b) + (c - d))
    menu = 0.5 * ((a - c) + (b - d))
    require(np.allclose(a - d, reader + menu, atol=1e-12, rtol=0), "factor mismatch")
    return {"factual_menu": a - b, "shuffled_menu": c - d, "reader": reader, "menu": menu}


def main():
    from pathlib import Path

    scope = usage.Scope()
    require(not FROZEN.exists() and not OUT.exists(), "existing crossing")
    release, lists, responses = judge.lock(run.DEST)
    _, _, _, groups, weights, _, graphs = run.inputs()
    switched = cross(responses, groups, weights, graphs)
    switched.write_parquet(FROZEN)
    digest = sha(FROZEN)
    _, panel, _ = inputs(release["population"])
    targets = load("judge/targets.parquet")
    require(
        targets["truth_key"].equals(panel["truth_key"]) and panel["opaque"].equals(switched["molecule_id"]),
        "answer axis",
    )
    family = targets["family"].to_numpy()
    correct = judge.baseline.matches(panel, lists)
    responses_rr = {}
    for k, frame in responses.items():
        for label, rows in [
            ("same", frame["joint"]),
            ("cross", switched[k]),
            ("baseline", lists[k]["union"]),
        ]:
            responses_rr[k + "_" + label] = judge.baseline.paid(rows, correct)[0]
    rr = responses_rr
    terms = attribution(rr["query_same"], rr["query_cross"], rr["placebo_cross"], rr["placebo_same"])
    terms["menu_net"] = terms["menu"] - rr["query_baseline"] + rr["placebo_baseline"]
    report = {
        "issuer": judge.ISSUED,
        "script": sha(Path(__file__)),
        "cross": digest,
        "arms": {k: aggregates(panel, family, v) for k, v in rr.items()},
        "terms": {k: aggregates(panel, family, v) for k, v in terms.items()},
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(OUT, report)
    print(sha(OUT), {k: v["all"] for k, v in report["terms"].items()}, report["process"], report["usage"])


if __name__ == "__main__":
    main()
