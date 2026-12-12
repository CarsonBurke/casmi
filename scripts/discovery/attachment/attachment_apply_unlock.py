"""How much can same-class site generation recover with all nominated pieces fixed? Judge only."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure.certify import certificate, csr_of
from scripts.discovery import attachment_apply_judge as judge
from scripts.discovery import attachment_rank_graph as graph
from scripts.discovery.far_panel_replay import aggregates, grade_rows, inputs, load
from scripts.discovery.far_proposer import INDEX_SHA, decode, product, spelling
from scripts.discovery.far_proposer_grammar import BASE, SITE, cuts, drawings, load_index, require, sha

GRADE = "fc02c5399beca49461f25b644c13c9c86623a1cdf88b1fd3ca6f86c6f0fa0f90"
OUT = judge.OUT.parent / "unlocked.json"


def split_product(text):
    """The registered writer always closes all branches before joining two rooted parts."""
    level = 0
    for i, c in enumerate(text):
        if c == "(":
            level += 1
        elif c == ")":
            level -= 1
        elif level == 0 and c == "-" and text[i + 1 : i + 2] == "[":
            return text[:i], text[i + 1 :]
    raise ValueError("not a signed bridge spelling")


@lru_cache(maxsize=8192)
def rooted_skeleton(raw):
    root, label, ends, kind = decode(raw)
    atom = label & 15
    atom[root] |= SITE
    sk = certificate(atom, *csr_of(len(label), ends, np.ones_like(kind)))
    require(len(sk), "skeleton not resolved")
    return sk.astype(np.uint32).tobytes()


def openings(slots, panel, mask):
    table = load_index(BASE, INDEX_SHA)
    codes = table["drawing"].to_list()
    inventory = {spelling(raw): i for i, raw in enumerate(codes)}
    require(len(inventory) == len(codes), "ambiguous grammar spelling")
    sizes = np.fromiter((int.from_bytes(v[:4], "little") for v in codes), int)
    sk = table["skeleton"].to_list()
    contributors = table["owners"].to_list()
    trials = []
    total = 0
    for q, (graph_q, items) in enumerate(zip(drawings(panel["smiles"]), slots, strict=True)):
        require(graph_q is not None, "unresolved held drawing")
        targets = defaultdict(set)
        for pair in cuts(graph_q, judge=True):
            a, b = (side[1].tobytes() for side, _ in pair)
            targets[a].add(b)
            targets[b].add(a)
        for rank, text in enumerate(items):
            i, j = (inventory[name] for name in split_product(text))
            require(i <= j and product(codes[i], codes[j]) == text, "different original route")
            require(mask[q, contributors[i]].any() and mask[q, contributors[j]].any(), "forbidden parent")
            core, fixed = judge.issuer.oriented((i, j), sizes)
            if not (6 <= sizes[core] <= 63):
                continue
            group = graph.unmark(codes[core])
            if group is None:
                continue
            keys = graph.sites(*group)[0]
            total += max(0, len(keys) - 1)
            if sk[fixed] not in targets or not keys:
                continue
            require(rooted_skeleton(codes[core]) == sk[core], "different skeleton convention")
            for raw in keys:
                if raw == codes[core] or rooted_skeleton(raw) not in targets[sk[fixed]]:
                    continue
                pair = (raw, codes[j]) if core == i else (codes[i], raw)
                trials.append((q, rank, product(*pair)))
    return trials, total


def measure():
    checked(judge.OUT, GRADE)
    paths, release, _, roles = judge.lock()
    _, panel, _ = inputs(release["population"])
    families = load("judge/targets.parquet")["family"].to_numpy()
    offers = pl.read_parquet(paths["query-fit_bridge"])
    rings = pl.read_parquet(paths["query-fit_ring"])["smiles"].list.len().to_numpy()
    base = {
        "bridge": grade_rows(offers, panel),
        "joint": grade_rows(pl.read_parquet(paths["query-fit_joint"]), panel),
    }
    upper = {k: v.copy() for k, v in base.items()}
    trials, total = openings(offers["smiles"].to_list(), panel, roles["matched"])
    keys = MetricKeys().keys([s for _, _, s in trials], workers=grant()) if trials else []
    actual = panel["truth_key"].to_numpy().astype("S14")
    for (q, n, _), key in zip(trials, keys, strict=True):
        if key and key == actual[q]:
            upper["bridge"][q] = max(upper["bridge"][q], 1 / (n + 1))
            if n < 20:
                upper["joint"][q] = max(upper["joint"][q], 1 / (n + 1 + min(n // 4, int(rings[q]))))
    result = {}
    for route, raw in base.items():
        executed = grade_rows(pl.read_parquet(paths["query-site_" + route]), panel)
        require((upper[route] >= executed - 1e-12).all(), "execution beats free-root bound")
        result[route] = {
            **judge.contrast(raw, upper[route]),
            "delta": aggregates(panel, families, upper[route] - raw),
        }
    return dict(
        grade=GRADE,
        trial_sites=total,
        compatible=len(trials),
        results=result,
        program=sha(Path(__file__)),
        allow_promotion=False,
    )


if __name__ == "__main__":
    require(not OUT.exists(), "already measured")
    with usage.Scope() as scope:
        report = measure()
    report.update(process=usage.process(), scope=scope.report())
    receipt.write(OUT, report)
    print(sha(OUT), report)
