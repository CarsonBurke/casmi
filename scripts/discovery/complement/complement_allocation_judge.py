"""Judge the compact control only after locking all policies together."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.discovery.complement_allocation import OUTPUTS
from scripts.discovery.complement_allocation_run import FIT, ISSUER, ROOT, WITNESSES, partition
from scripts.discovery.far_panel_replay import grade_rows
from scripts.discovery.far_proposer_grammar import require, sha

LOCK = "13bfa09a2699714a248c47e0d8eba70074b6cfa706889499f37c33dd7b479559"


def compare(a, b, group):
    delta = a - b
    _, gid = np.unique(group, return_inverse=True)
    total = np.bincount(gid, weights=delta)
    size = np.bincount(gid)
    n = len(size)
    weights = np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=4096)
    effect = (weights @ total) / (weights @ size)
    return {
        "clusters": n,
        "delta": float(delta.mean()),
        "interval": np.quantile(effect, [0.025, 0.975]).tolist(),
        "added": int(((a > 0) & (b == 0)).sum()),
        "lost": int(((a == 0) & (b > 0)).sum()),
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
    }


def guard(scores, contrast):
    a, b, f = (scores[k] for k in ("full_normalized", "full_native", "fixed_native"))
    return bool(
        (a > 0).sum() >= (b > 0).sum() + 5
        and (a - b).mean() >= 0.005
        and contrast["interval"][0] > 0
        and a.mean() >= f.mean()
        and (a > 0).sum() >= (f > 0).sum()
    )


def judge():
    scope = usage.Scope()
    path = ROOT / "issue.json"
    require(sha(path) == LOCK, "unsigned allocation")
    proof = json.loads(path.read_bytes())
    require(
        proof["issuer"] == sha(ISSUER)
        and proof["runner"] == sha(Path(__file__).with_name("complement_allocation_run.py"))
        and proof["models"] == FIT
        and proof["labels"] == WITNESSES
        and proof["offers"] == sha(ROOT / "offers.parquet"),
        "drifted issuer",
    )
    offers = pl.read_parquet(ROOT / "offers.parquet")
    owners, _, held, projection = partition()
    require(len(projection) == len(proof["views"]), "view count")
    for i, (_, _, w) in projection.items():
        buf = io.BytesIO()
        np.save(buf, w)
        require(
            hashlib.sha256(buf.getvalue()).hexdigest() == proof["views"][str(i)]["weights.npy"],
            "incorrect weights",
        )
    panel = owners[held].rename({"molecule_id": "opaque"})
    require(
        offers["molecule_id"].equals(panel["opaque"]) and offers["families"].sum() == proof["classes"],
        "changed controls",
    )
    scores = {
        name: grade_rows(offers.select("molecule_id", pl.col(name).alias("smiles")), panel)
        for name in OUTPUTS
    }
    summary = {
        name: {
            "hits": int((r > 0).sum()),
            "first": int((r == 1).sum()),
            "rr": float(r.mean()),
            "slots": int(offers[name].list.len().sum()),
        }
        for name, r in scores.items()
    }
    groups = panel["truth_formula"].to_numpy()
    require(not panel["truth_formula"].null_count(), "missing formula")
    changes = {}
    for name, base in [
        ("full_normalized", "full_native"),
        ("full_normalized", "fixed_native"),
        ("fixed_normalized", "fixed_native"),
        ("full_one", "full_native"),
        ("fixed_one", "fixed_native"),
        ("full_native", "fixed_native"),
    ]:
        changes[name + "-vs-" + base] = {
            k: compare(scores[name], scores[base], g)
            for k, g in (("owner", np.arange(len(groups))), ("formula", groups))
        }
    passed = guard(scores, changes["full_normalized-vs-full_native"]["formula"])
    report = {
        "lock": LOCK,
        "judge": sha(Path(__file__)),
        "n": len(panel),
        "summary": summary,
        "changes": changes,
        "meets_guard": passed,
        "process": usage.process(),
        "usage": scope.report(),
    }
    grade = ROOT / "grade.json"
    require(not grade.exists(), "existing result")
    receipt.write(grade, report)
    print(
        sha(grade),
        summary,
        changes["full_normalized-vs-full_native"],
        passed,
        report["usage"],
        report["process"],
    )


if __name__ == "__main__":
    judge()
