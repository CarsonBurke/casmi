"""Reverse ceiling only. Return aggregates, never target or supporting identities."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from casmi import cache, usage
from scripts.discovery import inverse_writer, ion_bridge_graph, novel_witness
from scripts.discovery import series_links as links
from scripts.discovery.rel_completion_raw_edits import inputs

corpus, io = links.corpus, links.io


def run(scope):
    e = links.read()
    order, index, subs = links.links(e)
    ca = e["f0"][order]
    print("sorted", flush=True)
    cols = ion_bridge_graph.columns()
    _, cases, targets = novel_witness.target_graphs(cols)

    print("loaded", flush=True)

    @lru_cache(maxsize=512)
    def proof(i):
        sid = e["f4"][i]
        graph = inputs(inverse_writer.graph_arrays(cols, sid))
        io.require(not np.any((graph[0] & 255) == 1), "explicit H")
        for a, b, _, _, cut in corpus.pairs(*graph):
            if cut == e["f5"][i]:
                io.require(
                    corpus.digest(a) == int(e["f0"][i]) and corpus.digest(b) == int(e["f1"][i]),
                    "source disagreement",
                )
                return a, b
        raise ValueError("missing source")

    totals = defaultdict(Counter)
    for case, t in zip(cases, targets, strict=True):
        if totals[case["role"]]["n"] % 32 == 0:
            print(case["role"], totals[case["role"]]["n"], proof.cache_info(), flush=True)
            cache.release_random()
        line = {"n"}
        if t is not None and not np.any((t[0] & 255) == 1):
            for a, b, _, _, _ in corpus.pairs(*t):
                if "multi_both" in line:
                    break
                ha, hb = np.uint64(corpus.digest(a)), np.uint64(corpus.digest(b))
                lb, ub = np.searchsorted(ca, ha), np.searchsorted(ca, ha, "right")
                if lb == ub:
                    continue
                line.add("core")
                ib = np.searchsorted(subs, hb)
                if ib == len(subs) or subs[ib] != hb:
                    continue
                line.add("both")
                for i in order[lb:ub]:
                    hc = e["f1"][i]
                    io.require(hc != hb, "intact source in absent panel")
                    if (
                        "rectangle" in line
                        and (b[0] < 2 or "multi" in line)
                        and (not e["f7"][i] or not b[0] or "no_h" in line)
                        and (e["f7"][i] < 2 or b[0] < 2)
                    ):
                        continue
                    for j, k in links.witness(e, index, subs, i, hb):
                        if j < 0 or e["f0"][j] == ha or e["f4"][i] in (e["f4"][j], e["f4"][k]):
                            continue
                        aa, c = proof(i)
                        d, cc = proof(j)
                        dd, bb = proof(k)
                        io.require(
                            all(np.array_equal(x, y) for x, y in ((a, aa), (c, cc), (d, dd), (b, bb))),
                            "collision",
                        )
                        line.add("rectangle")
                        if b[0] >= 2:
                            line.add("multi")
                        if c[0] and b[0]:
                            line.add("no_h")
                            if b[0] >= 2 and c[0] >= 2:
                                line.add("multi_both")
                        if not case["picked"]:
                            line.add("beyond39020")
                        if not case["known"]:
                            line.add("missing_formula")
                        break
        for name in (case["role"], case["source"]):
            totals[name].update(line)
    cache.release_random()
    print(dict(totals))
    io.publish(
        links.ROOT / "ceiling.json",
        scope,
        oracle=True,
        counts=dict(totals),
        program=io.digest(__file__),
        links=io.digest(links.__file__),
        corpus=links.PIN,
        controls=novel_witness.PIN,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
