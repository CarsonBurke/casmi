"""Post-issuance opportunity audit. Never used as a source of candidates or inputs."""

import json
from collections import Counter

import numpy as np
import polars as pl

from casmi import cache, usage
from casmi.eval.transfer import checked
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery import edit_transfer as archive
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_bound as bound
from scripts.discovery import inverse_writer_compete as witness
from scripts.discovery import ion_bridge_graph
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_physical_products as product
from scripts.discovery import rel_completion_raw_caps as caps
from scripts.discovery import rel_completion_raw_edits as edits
from scripts.discovery import rel_completion_raw_grade as grade
from scripts.discovery import rel_completion_raw_lex as supply
from scripts.discovery import rel_completion_raw_rank as order
from scripts.discovery.frontier_real import require

GRADE = "cf43c388df485857b83b956763ed8ddc5e29461b6c24a6b5e41e0008f9dd61f6"
ROOT = supply.ROOT / "ceiling"


def read():
    doc = json.loads(checked(supply.ROOT / "grade.json", GRADE).read_bytes())
    require(doc["code"] == grammar.digest(grade.__file__) and doc["receipt"] == grade.OUTPUT, "changed grade")
    with np.load(checked(supply.ROOT / "grade.npz", doc["sha"]), allow_pickle=False) as f:
        return dict(f)


def inherited(panel, truth):
    """Pure archive, no inference. Reproduce its representative order and no-writes setting."""
    owners, _ = archive.owners()
    pop = judge.masked_policy.population(judge.DATA)
    qid = dict(
        pop.join(owners.select("uid", "qid"), on="uid", validate="1:1").select("id", "qid").iter_rows()
    )
    order = np.array([qid[k] for k in panel.ids])
    path = checked(archive.ROOT / "v13_slates.parquet", archive.SLATES)
    cols = ["qid", "ik14", "mk", "member", "generated", "guided", "written", "score"]
    tape = pl.scan_parquet(path).filter(pl.col("variant") == "nw_raw").select(cols).collect()
    require(not tape["written"].any(), "archived writes")
    ranked = (
        tape.sort(["qid", "score", "ik14"], descending=[False, True, False])
        .group_by(["qid", "mk"], maintain_order=True)
        .agg((~pl.col("member").any()).alias("new"), pl.col("generated", "guided").any())
    )
    actual = pl.read_parquet(checked(archive.ROOT / "v13_issued.parquet", archive.ISSUED)).filter(
        pl.col("variant") == "nw_raw"
    )
    actual = dict(actual.select("qid", "issued").iter_rows())
    grouped = ranked.group_by("qid", maintain_order=True).agg(pl.col("mk", "new", "generated", "guided"))
    records = {q: v for q, *v in grouped.iter_rows()}
    rows = []
    for q, t in zip(order, truth, strict=True):
        words, new, initial, guided = records.get(q, ([], [], [], []))
        require(actual.get(q, []) == words[:25], "different historical order")
        hit = t in words
        pos = words.index(t) if hit else -1
        rows.append(
            dict(
                archived_hit=hit,
                archived_new=hit and new[pos],
                initial=hit and initial[pos],
                guided=hit and guided[pos],
                both=hit and initial[pos] and guided[pos],
                archived_first=pos == 0,
                archived_paid=0 <= pos < 25,
                archived_rr=1 / (pos + 1) if 0 <= pos < 25 else 0.0,
                archived_count=sum(new),
                guided_count=sum(guided),
                initial_count=sum(initial),
            )
        )
    return rows


def root_coverage(parts, lex):
    want = {a for cuts in parts for x, y, _ in cuts for a in (x, y)}
    found = {}
    for j, n in enumerate(lex["length"]):
        k = lex["key"][j, :n].tobytes()
        if k in want:
            found[k] = j
    for cuts in parts:
        roots = []
        sizes = []
        for x, y, k in cuts:
            sizes.append((k, x in found, y in found))
            if x in found and y in found:
                a, b = found[x], found[y]
                if lex["source"][a] != lex["source"][b] or max(lex["freq"][a], lex["freq"][b]) > 1:
                    roots.append((a, b))
        yield dict(
            half=any(a or b for k, a, b in sizes),
            viable=bool(roots),
            bridges=len(cuts),
            balanced=any(k >= 3 for k, _, _ in sizes),
            roots=len(roots),
            frequent=any(min(lex["freq"][a], lex["freq"][b]) > 1 for a, b in roots),
        )


def reach(graph, width, identities, columns, sids):
    if not len(graph[0]):
        return 0
    edited, _ = edits.candidates(*edits.inputs(graph), width)
    dig = witness.digests(edited)
    live = np.flatnonzero(sids >= 0)
    first = np.flatnonzero(np.isin(identities[sids[live]], dig))
    for j in first:
        sid = sids[live[j : j + 1]]
        exact = witness.duplicates(edited[dig == identities[sid[0]]], sid, identities, columns)
        if exact.any():
            return int(live[j]) + 1
    return 0


def run():
    result = read()
    menu, _, doc, ptr = order.prices.load(order.COSTS)
    rates = order.load(grade.emission.RANKED)
    offers, proof = product.gate.load(product.PRODUCTS)
    lex, _ = supply.load(caps.VOCAB)
    rows = []
    graphs = []
    parts = []
    common = graph_cache()
    columns = grammar.model.store_columns()
    dig = DigestStore()
    dig.check()
    for role in supply.ROLES:
        raw = supply.raw(role)
        require(
            doc["roles"][role]["owners"] == proof["roles"][role]["owners"] == grammar.sha(raw.ids),
            "changed owner roster",
        )
        owner = result[role + "_owner"]
        _, cells, names, texts, known = (judge.history if role == "history" else judge.prospective)(raw)
        previous = inherited(raw, names) if role == "history" else None
        subset = cells["c3"] if role == "history" else result["prospective_subset_unindexed"]
        selected = np.flatnonzero(subset)
        literals = pl.Series("smiles", [texts[i] for i in selected])
        addresses = ion_bridge_graph.addresses(common, literals)
        for j, row in zip(selected, addresses, strict=True):
            k = owner[j]
            group = known[j]
            graph = (
                grammar.graph_arrays(columns, row)
                if row >= 0 and columns["status"][row] == 0
                else ([], [], [])
            )
            cuts, _, ok = bound.target_pieces(graph) if len(graph[0]) else ([], set(), False)
            parts.append(cuts)
            gates = offers[role]["products"]
            seed = reach(graph, doc["width"], dig.identity, columns, gates.sid[j]) if ok else 0
            ring = sum(graph[0][:, 5] > 0) if len(graph[0]) else 0
            sl = slice(*ptr[k : k + 2])
            truth = np.isin(np.arange(sl.start, sl.stop), result["hits"])
            have = truth.any()
            best = []
            for b in (3, 7):
                score = rates["scores"][b, sl]
                ready = truth & np.isfinite(score)
                rank = 1 + int((score > score[ready].max()).sum()) if ready.any() else 0
                best.append(rank)
            g = np.flatnonzero((menu["owner"] == k) & (menu["group"] == group))
            source = (
                ("np" if not cells["e180"][j] else "e180")
                if role == "history"
                else next(
                    lab for lab in ("gnps", "massbank", "enveda-180", "enveda-np-examples") if cells[lab][j]
                )
            )
            hist = previous[j] if previous else {}
            rows.append(
                dict(
                    role=role,
                    source=source,
                    case=int(k),
                    known=group >= 0,
                    scans=int(raw.observed[j]),
                    heavy=len(graph[0]),
                    rings=int(ring),
                    graph=bool(ok),
                    attempted=bool(len(g)),
                    assigned=int(menu["budget"][g].sum()),
                    formula_prior=float(menu["prior"][g].sum()),
                    formula_score=float(rates["posterior"][g].sum()),
                    picked=bool(have),
                    direct=bool(result[role + "_direct"][j]),
                    edit=bool(result[role + "_edit"][j]),
                    edit_extra=bool(have and not result[role + "_direct"][j]),
                    paid=bool(result[role + "_results"][j, 4, 2]),
                    selection=int(best[1]),
                    direct_selection=int(best[0]),
                    seed_rank=seed,
                    **{f"seed_{b}": bool(0 < seed <= b) for b in (1, 2, 4, 8, 16, 32, 64, 128)},
                    **{f"short_{b}": bool(0 < best[1] <= b) for b in (1, 8, 25, 128)},
                    **hist,
                )
            )
            graphs.append(ok)
            if len(rows) % 32 == 0:
                cache.release_random()
    for row, recovered in zip(rows, root_coverage(parts, lex), strict=True):
        row.update(recovered)
        row["viable_missed"] = row["viable"] and not row["direct"]
        row["alias"] = not row["viable"] and row["direct"]
        row["edit_opportunity"] = row["seed_128"] and not row["picked"]
        row["remaining"] = not (row["viable"] or row["seed_128"] or row["picked"])
    table = pl.DataFrame(rows, infer_schema_length=None)
    out = {}
    for key, cell in table.partition_by("source", as_dict=True).items():
        label = key[0]
        q = cell.drop("role", "case", "source")
        count = q.select(pl.col(pl.Boolean).sum()).row(0, named=True)
        means = q.select(pl.all().mean()).row(0, named=True)
        freq = Counter((v["viable"], v["seed_128"], v["picked"]) for v in cell.to_dicts())
        out[label] = dict(n=len(cell), count=count, mean=means, observed={str(k): v for k, v in freq.items()})
        print(label, len(cell), count, "rr", means.get("archived_rr"), "heavy", means["heavy"], flush=True)
    ROOT.mkdir()
    table.write_parquet(ROOT / "postgrade.parquet")
    return dict(
        grade=GRADE,
        products=product.PRODUCTS,
        summary=out,
        sha=grammar.digest(ROOT / "postgrade.parquet"),
        code=grammar.digest(__file__),
        allow_promotion=False,
        oracle=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc["scope"], doc["usage"])
    grammar.stamp(ROOT / "audit.json", doc)
