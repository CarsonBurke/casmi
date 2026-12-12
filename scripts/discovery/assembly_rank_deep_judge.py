"""Grade the signed distal supplement. All original occupants pay the same price as before."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import assembly_rank_deep as model
from scripts.discovery import assembly_rank_expand_judge as extended
from scripts.discovery.assembly_rank_judge import differences
from scripts.discovery.assembly_union import LIMIT
from scripts.discovery.assembly_union_judge import paid
from scripts.discovery.assembly_union_run import ARMS
from scripts.discovery.far_panel_replay import aggregates, inputs, load
from scripts.discovery.far_proposer_grammar import require, sha

ISSUED = "8bc3250dfe49d34453647887b3a54cf63e9863b5035ecf8c1fea8852a7bb0e81"
OUT = model.source.ROOT / "grade.json"


def lock(folder):
    doc = json.loads(checked(folder / "issue.json", ISSUED).read_bytes())
    require(
        doc["source"] == model.source.ORIGIN
        and doc["graphs"] == model.GRAPH
        and doc["baseline"] == model.prior.ISSUED
        and doc["code"] == sha(Path(model.__file__))
        and doc["reader"] == sha(model.expansion.WORKER),
        "release drift",
    )
    deep, arms, controls, release, _, _ = model.sources()
    prior = json.loads(checked(model.run.DEST / "issue.json", doc["baseline"]).read_bytes())
    for group, old in zip(doc["logs"], prior["logs"], strict=True):
        require(
            old["index"] == group["index"]
            and all(group[k][p] == old[k][p] for k in ARMS for p in ("weights.npy", "test.arrow")),
            "projection drift",
        )
    codes, _ = model.codebook(
        pl.concat([pl.read_parquet(p, columns=["smiles", "code"]) for p in model.paths()])
    )
    outputs = {}
    for arm in ARMS:
        path = checked(folder / (arm + ".parquet"), doc["proof"][arm]["file"])
        meta = pl.read_parquet_metadata(path)
        require(
            meta["deep"] == model.source.ORIGIN
            and meta["baseline"] == doc["baseline"]
            and meta["arm"] == arm
            and meta["raw"] == release["outputs"][arm + "/test.parquet"]["sha256"],
            "wrong inputs",
        )
        response = outputs[arm] = pl.read_parquet(path)
        require(response["molecule_id"].equals(arms[arm]["molecule_id"]), "changed roster")
        for old, rows, (added, issued) in zip(
            controls[arm].iter_rows(named=True),
            deep[arm].select(*model.source.STREAMS).iter_rows(),
            response.select("added", "joint").iter_rows(),
            strict=True,
        ):
            require(sorted(model.suffix(old["proposals"], rows, codes)) == added, "illegal supplement")
            allowed = set(added)
            require(
                len(issued) == LIMIT and all(s in allowed or s in old["joint"] for s in issued),
                "extra occupant",
            )
            prior_survivors = [v for v in issued if v is not None and v not in allowed]
            require(prior_survivors == old["joint"][: len(prior_survivors)], "reordered incumbent")
            require(len({v for v in issued if v}) == sum(bool(v) for v in issued), "repeated spelling")
    return deep, arms, controls, release, outputs


def supported(rows, correct):
    return np.array([not hits.isdisjoint(names) for names, hits in zip(rows, correct, strict=True)])


def analysis(panel, correct, arm, deep, control, issued):
    rr = {k: paid(f["joint"].to_list(), correct)[0] for k, f in (("prior", control), ("expanded", issued))}
    prefix = supported(control["proposals"].to_list(), correct)
    raw = supported(model.expansion.requests(deep)["names"].to_list(), correct)
    supplement = supported(issued["added"].to_list(), correct)
    new = prefix | supplement
    previous = supported(model.expansion.requests(arm)["names"].to_list(), correct)
    require(np.array_equal(prefix, previous), "lost head key")
    require(not np.any(supplement & ~raw), "invented key")
    natural = panel["naturally_absent"].to_numpy()
    masked = (panel["regime"] == "C3").to_numpy()
    a, b = rr["prior"], rr["expanded"]
    require(not np.any((a > 0) & ~prefix) and not np.any((b > 0) & ~new), "offered key outside support")
    report = {}
    for name, sel in (
        ("all", np.ones(len(panel), bool)),
        ("natural", natural),
        ("deleted", masked & ~natural),
        ("controls", ~masked),
    ):
        summary = {
            "prior": prefix,
            "raw_128": raw,
            "raw_overlap": prefix & raw,
            "logged": new,
            "introduced": new & ~prefix,
            "truncated": raw & ~new,
            "new_successes": (b > 0) & ~prefix,
            "prior_misses_now_hit": (a == 0) & (b > 0) & prefix,
            "unavailable": ~new,
            "crowded": new & (b == 0),
            "missed": b == 0,
        }
        report[name] = {k: int((v & sel).sum()) for k, v in summary.items()}
        report[name]["attribution"] = differences(a[sel], b[sel])
    return rr, report


def main():
    scope = usage.Scope()
    deep, arms, controls, release, issued = lock(model.DEST)
    _, panel, _ = inputs(release["population"])
    targets = load("judge/targets.parquet")
    require(
        targets["truth_key"].equals(panel["truth_key"])
        and all(issued[k]["molecule_id"].equals(panel["opaque"]) for k in ARMS),
        "wrong answer order",
    )
    families = targets["family"].to_numpy()
    keys = extended.correct(model.queries(arms, deep), panel)
    scores, support, values = {}, {}, {}
    for k in ARMS:
        rr, support[k] = analysis(panel, keys, arms[k], deep[k], controls[k], issued[k])
        rr["delta"] = rr["expanded"] - rr["prior"]
        rr["hit_delta"] = (rr["expanded"] > 0).astype(float) - (rr["prior"] > 0)
        scores[k] = {key: aggregates(panel, families, v) for key, v in rr.items()}
        values[k] = rr
    q, p = values["query"], values["placebo"]
    require((q["prior"] > 0).sum() == 84 and (p["prior"] > 0).sum() == 60, "changed control")
    paired = {k: aggregates(panel, families, q[k] - p[k]) for k in ("expanded", "delta")}
    report = {
        "issue": ISSUED,
        "judge": sha(Path(__file__)),
        "support": support,
        "scores": scores,
        "intensity": paired,
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(OUT, report)
    print(
        sha(OUT),
        support["query"]["all"],
        scores["query"]["expanded"]["all"],
        scores["query"]["delta"]["all"],
        report["usage"],
        report["process"],
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
