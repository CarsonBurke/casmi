"""Post-grade oracle for terminal reuse. No target-conditioned evidence may enter proposals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.structure.certify import BOND_LABELS, certificate, csr_of
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as wide
from scripts.discovery import inverse_writer_absent_bits as pack
from scripts.discovery import inverse_writer_absent_grade as grader
from scripts.discovery import inverse_writer_bound as bound
from scripts.discovery import join_proposals, panel_targets
from scripts.discovery import unified_grade as grade
from scripts.discovery.frontier_real import require
from scripts.discovery.frontier_repair import _component

GRADE = "bd7e499dce20b7f53c50d88c287b79340b01b137dcd0d5a54c291546a046280b"
ROOT = Path("data/tmp/discovery_join_decisions_20261212")
NEVER = 1 << 30


@njit(cache=True)
def unpack(code):
    n = code[0]
    atoms = code[1 : n + 1].astype(np.int64)
    order = code[n + 1 :].astype(np.int64)
    edge = order // BOND_LABELS
    ends = np.empty((len(order), 2), np.int64)
    ends[:, 0] = edge // n
    ends[:, 1] = edge % n
    return atoms, ends, (order % BOND_LABELS).reshape(-1, 1)


@njit(cache=True)
def arm(key):
    """Canonicalize a donor side again under exactly the generated drawing semantics."""
    labels, edges, feat = unpack(key)
    labels &= (grammar.RING - 1) | grammar.PORT
    port = np.flatnonzero(labels & grammar.PORT)
    if len(port) != 1:
        raise ValueError("bad target port")
    code = certificate(labels, *csr_of(len(labels), edges, feat[:, 0]))
    if not len(code):
        raise ValueError("unsupported target")
    atoms = labels & (grammar.RING - 1)
    return code, atoms[port[0]], np.sum((atoms + 13) * (atoms + 53) * (atoms + 91))


@njit(cache=True)
def find_terminals(products, roots, signatures, reference):
    """All balanced proper bridges. Signatures only reject candidates before exact equality."""
    seen_at = np.full(len(reference), NEVER, np.int64)
    opposite = np.zeros(len(products), np.bool_)
    charges = np.empty(len(products), np.int64)
    for i, row in enumerate(products):
        labels, ends, feat = unpack(row[: row[-1]])
        n = len(labels)
        charges[i] = np.sum(((labels >> 8) & 31) - 16)
        if not len(roots):
            continue
        mix = (labels + 13) * (labels + 53) * (labels + 91)
        off, nbr, edge = csr_of(n, ends, np.arange(len(ends)))
        queue = np.empty(n, np.int64)
        marked = np.empty(n, np.bool_)
        limit = max(3, (n + 2) // 3)
        for j in range(len(ends)):
            if feat[j, 0] != 1:
                continue
            u, v = ends[j, 0], ends[j, 1]
            marked[:] = False
            k = _component(u, off, nbr, edge, j, j, marked, queue)
            if not limit <= k <= n - limit:
                continue
            if marked[v] or _component(v, off, nbr, edge, j, j, marked, queue[k:]) != n - k:
                raise ValueError("disconnected generation")
            for side in range(2):
                root = u if side == 0 else v
                part = queue[:k] if side == 0 else queue[k:]
                signature = 0
                for vertex in part:
                    signature += mix[vertex]
                for t in range(len(roots)):
                    if roots[t] != labels[root] or signature != signatures[t]:
                        continue
                    code = bound.marked_piece(labels, ends, feat, part, root)
                    if len(code) == reference[t, -1] and np.array_equal(code, reference[t, : len(code)]):
                        seen_at[t] = min(seen_at[t], i + 1)
                        opposite[i] = True
    return seen_at, opposite, charges


def targets(sides):
    table = np.zeros((len(sides), 117), np.int64)
    roots = np.empty(len(sides), np.int64)
    signatures = np.empty_like(roots)
    for i, v in enumerate(sides):
        key, roots[i], signatures[i] = arm(np.frombuffer(v, "<i4"))
        table[i, : len(key)] = key
        table[i, -1] = len(key)
    return roots, signatures, table


def available(graph):
    cuts, _, ok = bound.target_pieces(graph)
    require(ok, "unsupported target")
    return sorted({tuple(sorted((a, b))) for a, b, k in cuts if k >= 3 and 3 * k >= len(graph[0])})


def supported(parts):
    """Check exact donor labels, source disjointness and the actual balanced lexicon."""
    lex = pack.load()
    desired = {a for owner in parts for pair in owner for a in pair}
    lookup = {}
    for j, n in enumerate(lex["length"]):
        key = lex["key"][j, :n].tobytes()
        if key in desired:
            lookup[key] = j

    def valid(a, b):
        x, y = lookup[a], lookup[b]
        return lex["source"][x] != lex["source"][y] or max(lex["freq"][x], lex["freq"][y]) > 1

    out = []
    for owner in parts:
        out.append(
            np.array(
                [[a in lookup, b in lookup, a in lookup and b in lookup and valid(a, b)] for a, b in owner],
                dtype=bool,
            ).reshape(-1, 3)
        )
    return out


def assess(owner, ok, products):
    roots, sigs, codes = targets([v for pair in owner for v in pair])
    rank, hit, charge = find_terminals(products, roots, sigs, codes)
    rank = rank.reshape(-1, 2)
    allowed = ok[:, 2]
    return dict(
        cuts=len(owner),
        possible=int(allowed.sum()),
        donor_ends=int(ok[:, :2].sum()),
        any_end=rank.min(initial=NEVER),
        legal_end=rank[allowed].min(initial=NEVER),
        both=rank[allowed].max(axis=1).min(initial=NEVER),
        first_side=bool(hit[0]),
        share=hit.mean(),
        nonneutral=np.count_nonzero(charge),
        charged_first=int(charge[0] != 0),
        size=len(products),
    )


def summarize(rows):
    def reduced(z):
        n = len(z)
        return dict(
            n=n,
            possible=sum(int(x["possible"] > 0) for x in z),
            cuts=sum(int(x["cuts"] > 0) for x in z),
            donor=sum(int(x["donor_ends"] > 0) for x in z),
            prefix={
                k: [sum(int(x[k] <= j) for x in z) for j in (1, 5, 25, 128, 1024)]
                for k in ("any_end", "legal_end", "both")
            },
            percent=round(sum(x["share"] for x in z) * 100 / max(1, n), 3),
            charged=sum(x["nonneutral"] for x in z),
            slots=sum(x["size"] for x in z),
            charged_first=sum(x["charged_first"] for x in z),
        )

    for group in ("all", "outside", "pruned", "reached", "reached_outside25", "first", "paid_later"):
        selection = [x for x in rows if group in ("all", x["group"], x["rank"])]
        print(group, reduced(selection))
    for condition in ("both", "one", "neither", "unattainable", "open", "wrong", "first"):
        choices = [x for x in rows if x["cell"] == condition]
        print(
            condition,
            len(choices),
            [
                {
                    k: x[k]
                    for k in (
                        "owner",
                        "smiles",
                        "cuts",
                        "possible",
                        "any_end",
                        "legal_end",
                        "both",
                        "size",
                        "top_gap",
                    )
                }
                for x in choices[:2]
            ],
        )


def run():
    doc = json.loads(grade.verified(ROOT / "grade.json", GRADE).read_bytes())
    case = doc["treatments"].index("live_structure")
    pos = doc["policies"].index("union")
    with np.load(grade.verified(ROOT / "decisions.npz", doc["decisions_sha"]), allow_pickle=False) as f:
        missing = f["missing"]
        owners = f["owners"]
        issued = f["audit"][missing, case, 2] > 0
        truth = grade.credit(f["counts"][missing, case, pos])
    menu, cost = join_proposals.issued("structure", doc["pins"]["structure"])
    original = wide.load()
    require(
        np.array_equal(owners, menu["owners"])
        and np.array_equal(owners[missing], original["owners"])
        and np.array_equal(menu["formula"][missing], original["formula"]),
        "changed physical role",
    )
    labels = panel_targets.load()
    ix = labels.indices(owners[missing])
    require(len(ix) == 446 and (labels.fold[ix] == 0).all() and issued.sum() == 260, "unknown population")
    columns = grammar.model.store_columns()
    rows = labels.rows[ix]
    graphs = [grammar.graph_arrays(columns, row) for row in rows]
    parts = [available(g) for g in graphs]
    fits = supported(parts)
    require(sum(int(ok[:, 2].any()) for ok in fits) == 348, "grammar differed from approved vocabulary")
    results = []
    for i, k in enumerate(np.flatnonzero(missing)):
        start, stop = menu["ptr"][k : k + 2]
        prices = cost[start:stop]
        order = np.argsort(-prices, kind="stable")
        products = menu["exact"][menu["slots"][start:stop][order]]
        found = grader.grade.locate(products, grader.key(graphs[i]))
        require(int(found.sum()) == int(issued[i]), "missed actual target")
        item = assess(parts[i], fits[i], products)
        require(
            not issued[i] or item["both"] <= np.flatnonzero(found)[0] + 1, "failed to recognize both sides"
        )
        item.update(
            owner=int(owners[k]),
            smiles=labels.smiles[ix[i]].decode(),
            top_gap=round(float(prices.max() - prices[order][found][0]), 4) if issued[i] else None,
        )
        if not item["possible"]:
            item.update(
                group="outside", rank=None, cell="open" if item["any_end"] < NEVER else "unattainable"
            )
        elif not issued[i]:
            item.update(
                group="pruned",
                rank=None,
                cell="both" if item["both"] < NEVER else "one" if item["legal_end"] < NEVER else "neither",
            )
        else:
            rank = "first" if truth[i, 1] else "paid_later" if truth[i, 2] else "reached_outside25"
            item.update(group="reached", rank=rank, cell="first" if truth[i, 1] else "wrong")
        results.append(item)
    cache.release_random()
    summarize(results)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
