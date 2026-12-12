"""Locked decision-level assessment. Only aggregate outputs leave the grading side."""

from __future__ import annotations

import hashlib
import io
import json
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import keys_sharing
from casmi.compile_cache import grant
from scripts.discovery.assembly_union_judge import closure
from scripts.discovery.complement_judge import audit_links
from scripts.discovery.complement_learn_run import (
    ARMS,
    FIT,
    FIXED,
    ISSUER,
    PRIOR,
    RESULT,
    ROOT,
    confirm,
    models,
)
from scripts.discovery.complement_margin import GRADE
from scripts.discovery.cross_source_judge import policy
from scripts.discovery.cross_source_mixed_judge import audit
from scripts.discovery.cross_source_mixed_run import expanded
from scripts.discovery.far_panel_replay import RELEASE, aggregates, bound, inputs, load
from scripts.discovery.far_proposer_grammar import require, sha
from scripts.discovery.far_proposer_source_judge import difference
from scripts.discovery.far_proposer_stress import eligible

RECEIPT = "90ab3b15d82b0ab5fcbbd97408b2ef9e6379eae2ba6333e2dcdd62ad53897b5e"
NAMES = ("fixed", "chemistry", "full")
LISTS = ("direct", *NAMES, *(k + "_union" for k in NAMES))


def frozen():
    path = RESULT / "issue.json"
    require(sha(path) == RECEIPT and sha(PRIOR / "issue.json") == FIXED, "unknown listings")
    doc = json.loads(path.read_bytes())
    require(
        doc["issuer"] == sha(ISSUER)
        and doc["runner"] == sha(ISSUER.with_name("complement_learn_run.py"))
        and doc["fit"] == FIT
        and doc["fixed"] == FIXED,
        "policy drift",
    )
    before = json.loads((PRIOR / "issue.json").read_bytes())
    offers = {}
    for name in ("matched", "strict"):
        pairs = doc["outputs"][name]
        offers[name] = {}
        for arm in ARMS:
            f = RESULT / f"{name}-{arm}.parquet"
            require(sha(f) == pairs[arm], "altered response")
            rows = pl.read_parquet(f)
            confirm(name, arm, rows, before["outputs"][name])
            offers[name][arm] = rows
    return offers, doc


def verify_mask(roles, doc):
    weights = models(roles)
    for name, role in roles.items():
        for keep, signature in zip(np.unique(role, axis=0), doc["outputs"][name]["models"], strict=True):
            stream = io.BytesIO()
            np.save(stream, weights[keep.tobytes()])
            require(hashlib.sha256(stream.getvalue()).hexdigest() == signature, "wrong source weights")


def grade(panel, offers):
    """Resolve identical spellings once, preserving every position in each independent list."""
    rows = {}
    seen = [set() for _ in panel["smiles"]]
    for arm, f in offers.items():
        require(f["molecule_id"].equals(panel["opaque"]), "roster drift")
        rows[arm] = {key: f[key].to_list() for key in LISTS}
        for policy_name, values in rows[arm].items():
            for q, items in enumerate(values):
                require(len(items) <= 25 and all(items), "invalid budget")
                if policy_name.endswith("_union"):
                    base = policy_name.removesuffix("_union")
                    allowed = set(rows[arm][base][q]) | set(rows[arm]["direct"][q])
                    require(all(x in allowed for x in items), "additional offers outside issuance")
                seen[q].update(items)
    names = list(chain.from_iterable(sorted(v) for v in seen))
    groups = np.repeat(np.arange(len(panel)), list(map(len, seen)))
    keys = keys_sharing(
        names, panel["smiles"].to_list(), workers=grant(), groups=groups, target_groups=np.arange(len(panel))
    )
    truth = panel["truth_key"].to_numpy().astype("S14")
    matches = [set() for _ in panel["smiles"]]
    for q, s, key in zip(groups, names, keys, strict=True):
        if key and key == truth[q]:
            matches[q].add(s)
    return {
        arm: {
            kind: np.array(
                [
                    next((1 / r for r, x in enumerate(row, 1) if x in ok), 0.0)
                    for row, ok in zip(values, matches, strict=True)
                ]
            )
            for kind, values in data.items()
        }
        for arm, data in rows.items()
    }


def metrics(panel, family, scores, support, old, prior):
    for options in scores.values():
        for name, value in options.items():
            legal = old if name == "direct" else (old | support if name.endswith("_union") else support)
            require(not ((value > 0) & ~legal).any(), "impossible key")
    factual, visible = scores["query"], scores["visible"]
    contrasts = {}
    for suffix in ("", "_union"):
        full = "full" + suffix
        fixed = "fixed" + suffix
        chem = "chemistry" + suffix
        for alt in (fixed, chem, "direct"):
            contrasts[full + "-vs-" + alt] = difference(panel, family, factual[full], factual[alt])
        contrasts[full + "-vs-visible"] = difference(panel, family, factual[full], visible[full])
        contrasts[full + "-interaction"] = difference(
            panel, family, factual[full] - factual[fixed], visible[full] - visible[fixed]
        )
    natural = panel["naturally_absent"].to_numpy()
    removed = (panel["regime"] == "C3").to_numpy() & ~natural
    outputs = {}
    for name, mask in {
        "all": np.ones(len(panel), bool),
        "natural": natural,
        "removed": removed,
        "controls": ~natural & ~removed,
    }.items():

        def n(x, mask=mask):
            return int((x & mask).sum())

        totals = {"n": int(mask.sum()), "available": n(support), "outside_mixed": n(support & ~old)}
        for kind in ("fixed", "chemistry", "full", "full_union"):
            ans = factual[kind]
            hits = ans > 0
            before = factual["fixed_union" if kind.endswith("_union") else "fixed"] > 0
            totals[kind] = {
                "hits": n(hits),
                "first": n(ans == 1),
                "shuffle": n(visible[kind] > 0),
                "new": n(hits & ~old),
                "rr": float(ans[mask].mean()),
                "added": n(hits & ~before),
                "lost": n(before & ~hits),
            }
            if prior is not None:
                totals[kind]["beyond_173"] = n(hits & ~prior)
        outputs[name] = totals
    return {
        "support": outputs,
        "changes": contrasts,
        "arms": {a: {k: aggregates(panel, family, v) for k, v in s.items()} for a, s in scores.items()},
    }


def main():
    scope = usage.Scope()
    offers, doc = frozen()
    require(sha(PRIOR.parent / "grade.json") == GRADE, "fixed validation drift")
    baseline = json.loads((PRIOR.parent / "grade.json").read_bytes())
    meta = bound(RELEASE)
    _, panel, _ = inputs(meta["population"])
    family = load("judge/targets.parquet")["family"].to_numpy()
    raw = load("query/test.parquet")
    masks, _ = eligible(panel["opaque"], load("fit/owners.parquet")["molecule_id"])
    verify_mask(masks, doc)
    base = np.logical_or.reduce(closure(raw, panel))
    require(base.sum() == 173, "assembly support")
    _, tables = policy()
    fit = expanded()
    groups = raw.partition_by("molecule_id", maintain_order=True)
    _, old, _, _ = audit(*fit, tables, masks, panel, groups)
    records, _ = audit_links(*fit, tables, masks, panel, groups)
    result = {}
    for name, arms in offers.items():
        support = np.array([r.full_key for r in records[name]])
        votes = grade(panel, arms)
        report = metrics(panel, family, votes, support, old[name], base if name == "matched" else None)
        for kind, prior in (("fixed", "extended"), ("fixed_union", "smiles"), ("direct", "direct")):
            for arm in ARMS:
                target = baseline["grades"][name]["arms"][arm + "_" + prior]
                for label, evaluation in report["arms"][arm][kind].items():
                    require(
                        evaluation["hit"] == target[label]["hit"]
                        and abs(evaluation["mrr25"] - target[label]["mrr25"]) < 1e-10,
                        "judge mismatch",
                    )
        result[name] = report
        print(name, report["support"], report["changes"]["full-vs-fixed"], flush=True)
    out = ROOT / "grade.json"
    require(not out.exists(), "existing grade")
    grade_record = {
        "lock": RECEIPT,
        "judge": sha(Path(__file__)),
        "reference": GRADE,
        "scores": result,
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(out, grade_record)
    print(sha(out), grade_record["process"], grade_record["usage"])


if __name__ == "__main__":
    main()
