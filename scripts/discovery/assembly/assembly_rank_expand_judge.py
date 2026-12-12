"""Score the fixed connector expansion without changing four-list comparisons."""

import json
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from casmi.chem import keys_sharing
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import assembly_rank_expand as expanding
from scripts.discovery.assembly_rank_judge import differences
from scripts.discovery.assembly_union import ROLES, pad
from scripts.discovery.assembly_union_judge import paid
from scripts.discovery.assembly_union_run import ARMS
from scripts.discovery.far_panel_replay import aggregates, inputs, load
from scripts.discovery.far_proposer_grammar import require, sha

ISSUED = "c534a27b1eda79d29dedb2c1069ff1610bb1bd65df4f94e30ed6cd92e9421abe"
OUT = expanding.ROOT / "grade.json"


def lock(folder):
    doc = json.loads(checked(folder / "issue.json", ISSUED).read_bytes())
    require(
        doc["prior"] == expanding.prior.ISSUED
        and doc["extension"] == expanding.EXTRA
        and doc["worker"] == sha(expanding.WORKER)
        and doc["script"] == sha(Path(expanding.__file__)),
        "replay drift",
    )
    arms, _, release, _, _, existing, original = expanding.streams()
    graphs = {}
    for path in [existing, checked(folder / "extra.parquet", doc["increment"])]:
        for s, code in pl.read_parquet(path, columns=["smiles", "code"]).iter_rows():
            require(s not in graphs and code, "invalid chemistry")
            graphs[s] = (code, None)
    primary = json.loads(checked(expanding.run.DEST / "issue.json", doc["prior"]).read_bytes())
    for step, previous in zip(doc["logs"], primary["logs"], strict=True):
        require(
            step["index"] == previous["index"]
            and all(step[k][p] == previous[k][p] for k in ARMS for p in ("weights.npy", "test.arrow")),
            "wrong role",
        )
    results = {}
    for k in ARMS:
        path = checked(folder / (k + ".parquet"), doc["results"][k])
        meta = pl.read_parquet_metadata(path)
        require(
            meta["arm"] == k
            and meta["input"] == release["outputs"][k + "/test.parquet"]["sha256"]
            and meta["prior"] == doc["prior"]
            and meta["extension"] == doc["extension"],
            "switched input",
        )
        frame = results[k] = pl.read_parquet(path)
        replayed = expanding.choose(arms[k], frame.select("molecule_id", "names", "raw"), graphs, original[k])
        require(replayed.equals(frame), "altered choices")
    return release, arms, results


def correct(rows, panel):
    """Only the judge performs a canonical key operation, restricted to these proposal logs."""
    options = [
        sorted(set().union(*streams))
        for streams in zip(*[rows[k]["names"].to_list() for k in ARMS], strict=True)
    ]
    values = list(chain.from_iterable(options))
    idx = np.repeat(np.arange(len(panel)), list(map(len, options)))
    labels = keys_sharing(
        values, panel["smiles"].to_list(), workers=grant(), groups=idx, target_groups=np.arange(len(panel))
    )
    truth = panel["truth_key"].to_numpy().astype("S14")
    hits = [set() for _ in range(len(panel))]
    for q, v, key in zip(idx, values, labels, strict=True):
        if key and key == truth[q]:
            hits[q].add(v)
    return hits


def margins(arms, winners, rr, panel):
    def logged(role):
        return paid([pad(row) for row in arms[role].to_list()], winners)[0] > 0

    old = np.logical_or.reduce([logged(k) for k in ROLES])
    new = logged("extended")
    base, enlarged = rr["replay_joint"], rr["plus_joint"]
    natural = panel["naturally_absent"].to_numpy()
    masked = (panel["regime"] == "C3").to_numpy()
    report = {}
    for name, mask in (
        ("all", np.ones(len(panel), bool)),
        ("natural", natural),
        ("deleted", masked & ~natural),
        ("controls", ~masked),
    ):
        fields = {
            "old_logs": old,
            "connector": new,
            "expanded_logs": old | new,
            "connector_only": new & ~old,
            "introduced_from_connector": new & ~old & (enlarged > 0),
            "previous_crowding_rescued": old & (base == 0) & (enlarged > 0),
            "unavailable": ~(old | new),
            "crowded": (old | new) & (enlarged == 0),
            "missing": enlarged == 0,
        }
        report[name] = {k: int((m & mask).sum()) for k, m in fields.items()}
        report[name]["attribution"] = differences(base[mask], enlarged[mask])
    return report


def main():
    scope = usage.Scope()
    release, arms, rows = lock(expanding.DEST)
    _, panel, _ = inputs(release["population"])
    targets = load("judge/targets.parquet")
    require(
        targets["truth_key"].equals(panel["truth_key"])
        and all(rows[k]["molecule_id"].equals(panel["opaque"]) for k in ARMS),
        "wrong response order",
    )
    families = targets["family"].to_numpy()
    winners = correct(rows, panel)
    scores, support, compare, rr = {}, {}, {}, {}
    for arm in ARMS:
        values = rr[arm] = {k: paid(rows[arm][k].to_list(), winners)[0] for k in expanding.OUTPUTS}
        scores[arm] = {k: aggregates(panel, families, v) for k, v in values.items()}
        support[arm] = margins(arms[arm], winners, values, panel)
        compare[arm] = {}
        for a, b in (
            ("plus_joint", "replay_joint"),
            ("plus_graph", "replay_graph"),
            ("plus_joint", "plus_graph"),
            ("split_joint", "replay_joint"),
            ("split_joint", "plus_joint"),
        ):
            compare[arm][a + "_vs_" + b] = aggregates(panel, families, values[a] - values[b])
        compare[arm]["hit"] = aggregates(
            panel, families, (values["plus_joint"] > 0).astype(float) - (values["replay_joint"] > 0)
        )
    q, p = rr["query"], rr["placebo"]
    require((q["replay_joint"] > 0).sum() == 84 and (p["replay_joint"] > 0).sum() == 60, "prior grade drift")
    intensity = {
        "difference": aggregates(panel, families, q["plus_joint"] - p["plus_joint"]),
        "interaction": aggregates(
            panel, families, q["plus_joint"] - q["replay_joint"] - p["plus_joint"] + p["replay_joint"]
        ),
    }
    doc = {
        "issue": ISSUED,
        "judge": sha(Path(__file__)),
        "scores": scores,
        "support": support,
        "compare": compare,
        "intensity": intensity,
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(OUT, doc)
    print(
        sha(OUT),
        support["query"]["all"],
        scores["query"]["plus_joint"]["all"],
        compare["query"]["plus_joint_vs_replay_joint"]["all"],
        doc["process"],
        doc["usage"],
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
