"""Post-grade exact reach oracle by prefix size. Never an issuance or fitting input."""

import numpy as np
from numba import njit

from casmi import cache, usage
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as wide
from scripts.discovery import inverse_writer_absent_bits as pack
from scripts.discovery import inverse_writer_absent_issue as issue
from scripts.discovery import inverse_writer_bound as bound
from scripts.discovery import panel_targets
from scripts.discovery.frontier_real import require

ROOT = wide.ROOT
GRADE = "85807a6d4c0468e9ebe29fdc3f97ace6742ffba1be4bbbcaeaf6978da666f228"
CAPS = (1, 8, 25, 128, 512, 1024, 2048, 4096, 8192, 16384, 65536)


@njit(cache=True)
def count_prefix(options, off, order, source, freq, proxy, score, code):
    """Compare to exactly the same heap key as 38265 but retain only a count."""
    better = 0
    found = 0
    for x, y in options:
        for i in range(off[x], off[x + 1]):
            a = order[i]
            value = np.float64(proxy[a])
            for j in range(i if x == y else off[y], off[y + 1]):
                b = order[j]
                s = value + np.float64(proxy[b])
                if s < score:
                    continue
                if source[a] == source[b] and freq[a] == 1 and freq[b] == 1:
                    continue
                if s > score:
                    better += 1
                else:
                    key = min(a, b) * issue.BASE + max(a, b)
                    better += int(key < code)
                    found += int(key == code)
    if found != 1:
        raise ValueError("target pair not uniquely represented in physical grammar")
    return 1 + better


def ranks(lex, prices, rows):
    index = wide.shape_index(lex["inventory"])
    options = [np.asarray(q, np.int64).reshape(-1, 2) for q in wide.pairs(index, lex["formula"])]
    cols = grammar.model.store_columns()
    questions = []
    lookup = {}
    for r in rows:
        graph = grammar.graph_arrays(cols, r)
        candidates, _, _ = bound.target_pieces(graph)
        balanced = [(a, b) for a, b, k in candidates if k >= 3 and k * 3 >= len(graph[0])]
        for a, b in balanced:
            lookup[a] = lookup[b] = -1
        questions.append(balanced)
    cache.release_random()
    for i, n in enumerate(lex["length"]):
        code = lex["key"][i, :n].tobytes()
        if code in lookup:
            lookup[code] = i
    source, freq = lex["source"], lex["freq"]
    count = np.zeros(len(rows), np.int64)
    rank = np.zeros_like(count)
    for i, q in enumerate(questions):
        pairs = set()
        for x, y in q:
            a, b = sorted((lookup[x], lookup[y]))
            if a < 0 or (source[a] == source[b] and freq[a] == freq[b] == 1):
                continue
            pairs.add((float(prices[i, a]) + float(prices[i, b]), -(a * issue.BASE + b)))
        count[i] = len(pairs)
        if pairs:
            price, negative = max(pairs)
            rank[i] = count_prefix(
                options[lex["group"][i]], *index[1:], source, freq, prices[i], price, -negative
            )
    return rank, count


def run():
    import json

    raw = (ROOT / "competition.json").read_bytes()
    require(grammar.sha(raw) == GRADE, "unknown primary")
    path = ROOT / "competition.npz"
    require(grammar.digest(path) == json.loads(raw)["outputs"], "changed primary")
    with np.load(path, allow_pickle=False) as f:
        outcome = f["outcome"][:, 2]
        near = f["near"]
        reached = f["audit"][:, 5].astype(bool)
        owners = f["owners"]
    role, lex = wide.load(), pack.load()
    require(np.array_equal(owners, role["owners"]), "bad receiver order")
    prices = issue.verified(owners, len(lex["key"]))
    labels = panel_targets.load()
    ix = labels.indices(owners)
    rank, count = ranks(lex, prices, labels.rows[ix])
    require(np.array_equal(reached, (rank > 0) & (rank <= issue.K)), "physical release discrepancy")
    formula = role["formula"]
    chno = (formula[:, 4:] == 0).all(1)
    heavy = formula.sum(1) - formula[:, 1]
    masks = {
        "all": heavy > 0,
        "nearest_lt_50": near < 0.5,
        "nearest_ge_50": near >= 0.5,
        "CHNO": chno,
        "other": ~chno,
        "small": heavy < 20,
        "medium": (heavy >= 20) & (heavy < 30),
        "large": heavy >= 30,
    }

    def summarize(mask):
        valid = mask & (rank > 0)
        return dict(
            n=int(mask.sum()),
            available=int(valid.sum()),
            reached=int(reached[mask].sum()),
            paid=int(outcome[mask, 1].sum()),
            first=int(outcome[mask, 0].sum()),
            rr=float(outcome[mask, 6].mean()),
            depth=[int(np.count_nonzero(valid & (rank <= k))) for k in CAPS],
        )

    return dict(
        grade=GRADE,
        code=grammar.digest(__file__),
        caps=list(CAPS),
        cuts=np.bincount(count).tolist(),
        by={k: summarize(v) for k, v in masks.items() if v.any()},
        answer_side=True,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(process=usage.process(), scope=scope.report())
    grammar.stamp(ROOT / "depth.json", doc)
    print(doc)
