"""Post-lock analysis. No in-sample target or receipt can enter the rank worker."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import assembly_rank_run as run
from scripts.discovery import assembly_union_judge as baseline
from scripts.discovery.assembly_union import ROLES
from scripts.discovery.far_panel_replay import RELEASE, aggregates, inputs, load
from scripts.discovery.far_proposer_grammar import require, sha

ISSUED = "69120dfccadd10a285e09c08fb37ae03c535bbb547afdf23f5df05e3ffd8153d"
OUT = run.ROOT / "grade.json"


def lock(folder):
    doc = json.loads(checked(folder / "issue.json", ISSUED).read_bytes())
    require(
        (doc["train"], doc["bank"], doc["union"], doc["release"])
        == (run.TRAIN, run.GRAPH, baseline.ISSUED, RELEASE),
        "binding drift",
    )
    require(doc["worker"] == sha(run.ISSUER) and doc["controller"] == sha(Path(run.__file__)), "issuer drift")
    original, lists, release, groups, weights, stats, bank_path = run.inputs()
    for i, (beta, item) in enumerate(zip(weights, doc["logs"], strict=True)):
        buf = io.BytesIO()
        np.save(buf, beta)
        digest = hashlib.sha256(buf.getvalue()).hexdigest()
        require(
            item["queries"] == (groups == i).sum()
            and item["index"] == i
            and item["owners"] == stats[i]["owners"],
            "wrong group",
        )
        require(all(item[k]["weights.npy"] == digest for k in run.ARMS), "wrong model")
    graphs = {s: (c, None) for s, c in pl.read_parquet(bank_path, columns=["smiles", "code"]).iter_rows()}
    results = {}
    for k in run.ARMS:
        path = checked(folder / (k + ".parquet"), doc["arms"][k]["sha"])
        metadata = pl.read_parquet_metadata(path)
        require(
            metadata["casmi.raw"] == release["outputs"][k + "/test.parquet"]["sha256"]
            and metadata["arm"] == k
            and metadata["trained"] == run.TRAIN
            and metadata["bank"] == run.GRAPH
            and metadata["baseline"] == baseline.ISSUED,
            "incorrect arm",
        )
        frame = results[k] = pl.read_parquet(path)
        run.verify_response(original[k], frame)
        for streams, (chosen, prior) in zip(
            original[k].select(*ROLES).iter_rows(),
            frame.select("proposals", "rank_prior").iter_rows(),
            strict=True,
        ):
            names, mass = run.issuer.graph_votes(streams, graphs)
            require(
                names == chosen and np.array_equal(np.log(mass / run.issuer.DENOMINATOR), prior),
                "dropped graph",
            )
    return release, lists, results


def differences(incumbent, trial):
    both = (incumbent > 0) & (trial > 0)
    new = (incumbent == 0) & (trial > 0)
    gone = (incumbent > 0) & (trial == 0)
    delta = trial - incumbent
    parts = [float(delta[mask].sum() / len(delta)) for mask in (new, gone, both)]
    require(abs(sum(parts) - delta.mean()) < 1e-12, "incorrect decomposition")
    return {
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
        "new": int(new.sum()),
        "removed": int(gone.sum()),
        "common": int(both.sum()),
        "gain": parts[0],
        "cost": parts[1],
        "ordering": parts[2],
    }


def grade():
    scope = usage.Scope()
    release, lists, responses = lock(run.DEST)
    _, panel, _ = inputs(release["population"])
    targets = load("judge/targets.parquet")
    require(targets["truth_key"].equals(panel["truth_key"]), "answer roster")
    family = targets["family"].to_numpy()
    correct = baseline.matches(panel, lists)
    scores, compare, support, rr = {}, {}, {}, {}
    for arm in run.ARMS:
        frame = responses[arm]
        require(frame["molecule_id"].equals(panel["opaque"]), "panel drift")
        offers = {"union": lists[arm]["union"], **{k: frame[k].to_list() for k in run.issuer.METHODS}}
        metrics = {k: baseline.paid(rows, correct) for k, rows in offers.items()}
        rows = rr[arm] = {k: triple[0] for k, triple in metrics.items()}
        any_offer = np.logical_or.reduce([baseline.paid(lists[arm][k], correct)[0] > 0 for k in ROLES])
        projected = np.array(
            [
                bool(hits.intersection(names))
                for hits, names in zip(correct, frame["proposals"].to_list(), strict=True)
            ]
        )
        require(np.array_equal(projected, any_offer), "incorrect identity deduplication")
        scores[arm] = {k: aggregates(panel, family, v) for k, v in rows.items()}
        compare[arm] = {}
        for k, ref in (("graph", "union"), ("physical", "union"), ("joint", "union"), ("joint", "graph")):
            change = rows[k] - rows[ref]
            hit = (rows[k] > 0).astype(float) - (rows[ref] > 0)
            compare[arm][k + "_vs_" + ref] = {
                "rr": aggregates(panel, family, change),
                "hit": aggregates(panel, family, hit),
                "change": differences(rows[ref], rows[k]),
            }
        support[arm] = {
            "logged": int(any_offer.sum()),
            "unavailable": int((~any_offer).sum()),
            "methods": {
                k: {
                    "missing": int((a == 0).sum()),
                    "crowded": int((any_offer & (a == 0)).sum()),
                    "repeat_hits": int((n > 1).sum()),
                    "null_slots": int(empty.sum()),
                }
                for k, (a, n, empty) in metrics.items()
            },
        }
    q, p = rr["query"], rr["placebo"]
    require((q["union"] > 0).sum() == 76 and (p["union"] > 0).sum() == 56, "changed baseline")
    paired = {
        name: aggregates(panel, family, delta)
        for name, delta in {
            "joint_vs_shuffled": q["joint"] - p["joint"],
            "interaction": q["joint"] - q["union"] - p["joint"] + p["union"],
            "physical_vs_shuffled": q["physical"] - p["physical"],
        }.items()
    }
    report = {
        "issue": ISSUED,
        "judge": sha(Path(__file__)),
        "scores": scores,
        "compare": compare,
        "support": support,
        "intensity": paired,
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(OUT, report)
    print(
        sha(OUT),
        {k: v["all"] for k, v in scores["query"].items()},
        support,
        report["usage"],
        report["process"],
    )


if __name__ == "__main__":
    grade()
