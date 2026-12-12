"""Score the locked deep-search outputs. Only this side of the boundary reads answers."""

from __future__ import annotations

import json
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import keys_sharing
from casmi.compile_cache import grant
from scripts.discovery.assembly_search import TEXT
from scripts.discovery.assembly_search_run import ARMS, DEST, LOCKS, PROFILE, ROOT, source_hashes
from scripts.discovery.assembly_union import ROLES
from scripts.discovery.assembly_union_judge import lock as previous
from scripts.discovery.assembly_union_judge import paid
from scripts.discovery.assembly_union_run import DEST as OLD
from scripts.discovery.far_panel_replay import RELEASE, aggregates, inputs, load
from scripts.discovery.far_proposer_grammar import require, sha

ISSUED = "b3e74c476a576192356bad2e04cfe23c023585a66df7b53b22f6c6660c63b1c6"


def locked(root=DEST):
    proof = root / "issue.json"
    require(sha(proof) == ISSUED, "unfrozen replay")
    doc = json.loads(proof.read_bytes())
    require(doc["components"] == LOCKS and doc["release"] == RELEASE, "cohort drift")
    require(doc["code"] == source_hashes() and doc["profile"] == PROFILE, "changed release")
    _, prior, release = previous(OLD)
    frames = {}
    for arm in ARMS:
        path = root / f"{arm}.parquet"
        require(sha(path) == doc["arms"][arm]["file"], "changed replay")
        rows = frames[arm] = pl.read_parquet(path)
        for role in ("parent", "mixed", "pure"):
            require(rows[role].to_list() == prior[arm][role], "control changed")
    return frames, prior, release


def score(frames, prior, panel):
    rows = {}
    for arm, frame in frames.items():
        require(frame["molecule_id"].equals(panel["opaque"]), "invalid cohort")
        rows[arm] = {k: frame[k].to_list() for k in TEXT}
        rows[arm].update({k: prior[arm][k] for k in ("site", "union", "no_site")})
    spells = [
        sorted({v for arm in rows.values() for packs in arm.values() for v in packs[i] if v})
        for i in range(len(panel))
    ]
    owners = np.repeat(np.arange(len(panel)), list(map(len, spells)))
    values = list(chain.from_iterable(spells))
    keys = keys_sharing(
        values, panel["smiles"].to_list(), workers=grant(), groups=owners, target_groups=np.arange(len(panel))
    )
    truth = panel["truth_key"].to_numpy().astype("S14")
    hits = [set() for _ in panel["smiles"]]
    for i, name, key in zip(owners, values, keys, strict=True):
        if key and key == truth[i]:
            hits[i].add(name)
    return {arm: {k: paid(v, hits) for k, v in packs.items()} for arm, packs in rows.items()}


def masks(panel):
    natural = panel["naturally_absent"].to_numpy()
    masked = (panel["regime"] == "C3").to_numpy()
    return {
        "all": np.ones(len(panel), bool),
        "natural": natural,
        "deleted": masked & ~natural,
        "controls": ~masked,
    }


def log_hits(rr):
    return np.logical_or.reduce([rr[k] > 0 for k in ROLES])


def detail(panel, scores, r):
    previous_hits = log_hits(r)
    now = (r["new_parent"] > 0) | (r["new_mixed"] > 0) | (r["pure"] > 0)
    old, primary = r["no_site"] > 0, r["distal"] > 0
    output = {}
    for name, active in masks(panel).items():

        def n(values, sel=active):
            return int(values[sel].sum())

        output[name] = {
            "n": n(active),
            "old_logs": n(previous_hits),
            "new_logs": n(now),
            "logged_added": n(now & ~previous_hits),
            "logged_lost": n(previous_hits & ~now),
            "kept": n(old & primary),
            "introduced": n(primary & ~old),
            "lost": n(old & ~primary),
            "from_deep": n((r["graph128"] > 0) & ~previous_hits),
            "new_previously_missing": n(primary & ~previous_hits),
            "outside_new_25": n(primary & ~now),
            "nulls": n(scores["distal"][2]),
            "empty": n(scores["distal"][2] == 25),
            "repeated": n(scores["distal"][1] > 1),
        }
    return output


def main():
    scope = usage.Scope()
    frames, prior, release = locked()
    _, panel, _ = inputs(release["population"])
    target = load("judge/targets.parquet")
    require(target["truth_key"].equals(panel["truth_key"]), "wrong owner")
    family = target["family"].to_numpy()
    metrics = score(frames, prior, panel)
    rr = {arm: {k: v[0] for k, v in packs.items()} for arm, packs in metrics.items()}
    q, p = rr["query"], rr["placebo"]
    require(log_hits(q).sum() == 100 and (q["no_site"] > 0).sum() == 76, "old policy drift")
    contrasts = {
        "primary": q["distal"] - q["no_site"],
        "primary_hit": (q["distal"] > 0).astype(float) - (q["no_site"] > 0),
        "graph": q["graph25"] - q["no_site"],
        "depth": q["graph128"] - q["graph25"],
        "boost": q["distal"] - q["graph128"],
        "bridge": q["new_bridge"] - q["bridge"],
        "mixed": q["new_mixed"] - q["mixed"],
        "parent": q["new_parent"] - q["parent"],
        "intensity": q["distal"] - p["distal"],
        "interaction": q["distal"] - q["no_site"] - p["distal"] + p["no_site"],
    }
    result = {
        "issued": ISSUED,
        "script": sha(Path(__file__)),
        "scores": {
            arm: {k: aggregates(panel, family, values) for k, values in packs.items()}
            for arm, packs in rr.items()
        },
        "details": {arm: detail(panel, metrics[arm], values) for arm, values in rr.items()},
        "contrasts": {k: aggregates(panel, family, v) for k, v in contrasts.items()},
        "usage": scope.report(),
        "process": usage.process(),
    }
    path = ROOT / "grade.json"
    receipt.write(path, result)
    print(
        sha(path),
        result["details"]["query"]["all"],
        result["scores"]["query"]["distal"]["all"],
        result["contrasts"]["primary"]["all"],
        result["process"],
        result["usage"],
    )


if __name__ == "__main__":
    main()
