"""Post-lock comparison with matched primary controls and an oracle restricted to live cells."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import attachment_apply_issue as issuer
from scripts.discovery import attachment_apply_run as run
from scripts.discovery import attachment_rank_graph as graph
from scripts.discovery import parent_rank_judge as control
from scripts.discovery.far_panel_replay import aggregates, check_binding, grade_rows, inputs, load
from scripts.discovery.far_proposer import centroids, product
from scripts.discovery.far_proposer_grammar import BASE, load_index, require, sha
from scripts.discovery.far_proposer_judge import Closure, legal
from scripts.discovery.parent_rank_review import GRADE

ISSUED = "e500d0bdce24f26b3590cf572976a2a6431a74d69d85efb63484b8e7fee2c677"
OUT = run.DEST.parent / "grade.json"


def lock():
    doc = json.loads(checked(run.DEST / "issue.json", ISSUED).read_bytes())
    require(
        (doc["parent"], doc["release"], doc["site"]) == (control.ISSUED, run.RELEASE, run.FIT_SHA),
        "incorrect projected roles",
    )
    require(
        doc["controller"] == sha(Path(run.__file__))
        and doc["worker"] == sha(run.WORKER)
        and doc["reader"] == sha(Path(run.reader.__file__)),
        "changed policy",
    )
    paths, release, raw, roles = control.lock(run.parent.DEST)
    base = json.loads(checked(run.parent.DEST / "issue.json", control.ISSUED).read_bytes())
    masks, _, a, b = run.coefficients()
    for role, old, new in zip(
        np.unique(roles["matched"], axis=0), base["groups"], doc["groups"], strict=True
    ):
        idx = run.parent.model_index(masks, role)
        buf = io.BytesIO()
        np.savez(buf, prior=a[idx], full=b[idx])
        require(
            old["index"] == new["index"] == idx
            and old["fit"] == new["fit"]
            and new["site"] == hashlib.sha256(buf.getvalue()).hexdigest(),
            "weight binding error",
        )
        for arm in run.parent.ARMS:
            require(old[arm]["input"] == new[arm]["input"], "physical input mismatch")
    require(len(doc["proofs"]) == 8, "missing listings")
    for name, digest in doc["proofs"].items():
        path = checked(run.DEST / (name + ".parquet"), digest)
        arm = name.split("-")[0]
        check_binding(path, arm, release["outputs"])
        meta = pl.read_parquet_metadata(path)
        require(
            meta["slot"] == name
            and meta["site"] == run.FIT_SHA
            and meta["parent"] == control.ISSUED
            and meta["issuer"] == doc["worker"]
            and name not in paths,
            "different lineage",
        )
        paths[name] = path
    return paths, release, raw, roles


def ceiling(paths, panel, raw, roles):
    """The judge may inspect all legal matching answer routes, never the issuer."""
    table = load_index(BASE, run.parent.INDEX_SHA)
    closure = Closure(table)
    groups = raw.partition_by("molecule_id", maintain_order=True)
    _, matches, _ = closure.audit(groups, panel)
    index = {key: i for i, key in enumerate(closure.drawings)}
    sizes = np.fromiter((int.from_bytes(v[:4], "little") for v in closure.drawings), int)
    owner = table["owners"].to_list()
    bridge = pl.read_parquet(paths["query-fit_bridge"])["smiles"].to_list()
    rings = pl.read_parquet(paths["query-fit_ring"])["smiles"].list.len().to_numpy()
    support = np.zeros(len(groups), bool)
    upper = {key: np.zeros(len(groups)) for key in ("bridge", "joint")}
    for q, witnesses in matches.items():
        centers = centroids(groups[q])
        mask = roles["matched"][q]

        def visible(part, allowed=mask):
            return allowed[owner[part]].any()

        for route in witnesses:
            pair = divmod(route, len(table))
            if not all(visible(k) for k in pair):
                continue
            support[q] = True
            a, b = issuer.oriented(pair, sizes)
            if not (6 <= sizes[a] <= 63):
                continue
            group = graph.unmark(closure.drawings[a])
            if group is None:
                continue
            keys = graph.sites(*group)[0]
            options = set()
            for name in keys:
                c = index.get(name)
                if c is None or not visible(c):
                    continue
                i, j = min(c, b), max(c, b)
                if issuer.oriented((i, j), sizes) != (c, b) or not legal(
                    closure.mass[i], closure.mass[j], centers
                ):
                    continue
                options.add(product(closure.drawings[i], closure.drawings[j]))
            if len(options) < 2:
                continue
            for n, smiles in enumerate(bridge[q]):
                if smiles in options:
                    upper["bridge"][q] = max(upper["bridge"][q], 1.0 / (1 + n))
                    if n < 20:
                        rank = 1 + n + min(int(rings[q]), n // 4)
                        upper["joint"][q] = max(upper["joint"][q], 1.0 / rank)
                    break
    require(support.sum() == 89, "different donor reach")
    return support, upper


def contrast(before, after):
    return dict(
        wins=int((after > before).sum()),
        losses=int((after < before).sum()),
        new=int(((before == 0) & (after > 0)).sum()),
        removed=int(((before > 0) & (after == 0)).sum()),
    )


def grade():
    paths, release, raw, roles = lock()
    old = json.loads(checked(run.parent.ROOT / "grade.json", GRADE).read_bytes())
    _, panel, _ = inputs(release["population"])
    target = load("judge/targets.parquet")
    require(target["truth_key"].equals(panel["truth_key"]), "wrong roster")
    family = target["family"].to_numpy()
    support, upper = ceiling(paths, panel, raw, roles)
    scores, rr, tests = {}, {}, {}
    for name, path in paths.items():
        if name.split("-")[1].startswith("old_") or name.endswith("_ring"):
            continue
        v = grade_rows(pl.read_parquet(path), panel)
        if name.endswith("_bridge"):
            require((support | (v == 0)).all(), "unavailable bridge")
        rr[name] = v
        scores[name] = aggregates(panel, family, v)
        if "-fit_" in name:
            require(scores[name]["all"] == old["scores"][name]["all"], "baseline grade drift")
    for route in ("bridge", "joint"):
        key = "query-fit_" + route
        base = rr[key]
        oracle = np.maximum(base, upper[route])
        require((rr["query-site_" + route] <= oracle + 1e-12).all(), "site exceeds reachable slot")
        tests["ceiling_" + route] = {
            **contrast(base, oracle),
            "change": aggregates(panel, family, oracle - base),
        }
        for arm in ("site", "parent"):
            new = rr["query-" + arm + "_" + route]
            placebo = rr["placebo-" + arm + "_" + route]
            null = rr["placebo-fit_" + route]
            tests[arm + "_" + route] = {
                **contrast(base, new),
                "change": aggregates(panel, family, new - base),
                "hit_delta": aggregates(panel, family, (new > 0).astype(float) - (base > 0).astype(float)),
                "placebo_change": aggregates(panel, family, placebo - null),
                "interaction": aggregates(panel, family, (new - base) - (placebo - null)),
            }
    return dict(
        issue=ISSUED,
        parent_grade=GRADE,
        scores=scores,
        tests=tests,
        script=sha(Path(__file__)),
        allow_promotion=False,
    )


if __name__ == "__main__":
    require(not OUT.exists(), "already graded")
    with usage.Scope() as scope:
        result = grade()
    result.update(process=usage.process(), usage=scope.report())
    receipt.write(OUT, result)
    print(sha(OUT), result["process"], result["usage"])
    for k, row in result["tests"].items():
        print(k, [row[m] for m in ("wins", "losses", "new", "removed")], row["change"]["all"])
