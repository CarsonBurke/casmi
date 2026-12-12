"""Account for member rank errors with literal top answers and measured fragment support.

Run as python -m scripts.discovery.member_structures under cpujob. The signed
development issues are frozen before the graph or spectrum comparison.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import polars as pl

from casmi.chem import parse_formula
from casmi.eval.replay import require
from casmi.eval.screen import ANCHOR_SHA
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from casmi.v32.input import load_test_bags
from scripts.discovery import member_structures_chem as chem
from scripts.discovery.frontier_repair import drawing
from scripts.discovery.incumbent_transfer import ISSUED, ROOT, SLATES
from scripts.discovery.ion_transfer_policy import direct
from scripts.discovery.np_structures_chem import common_core, composition, graph_keys
from scripts.discovery.precursor_rescue import INPUTS, OWNER_SHA, OWNERS, PINS

OUTPUT = Path("data/tmp/discovery_member_structures_20261211")
ARMS = ("direct", "v13")


def issue(rows, truth, *, expected=None):
    """Preserve the highest ranked literal of a canonical key, then judge support and rank."""
    menu = {}
    for row in rows:
        if row["mk"]:
            menu.setdefault(row["mk"], row)
    order = list(menu)
    if expected is not None:
        require(order[:25] == expected, "mismatched historical v13 keys")
    rank = order.index(truth) + 1 if truth in menu else None
    top = menu[order[0]] if order else {}
    return dict(
        top_key=top.get("mk"),
        top_smiles=top.get("smiles"),
        top_formula=top.get("formula"),
        generated=top.get("generated"),
        offered_truth=menu[truth]["smiles"] if rank else None,
        rank=rank,
        rr=1 / rank if rank and rank <= 25 else 0.0,
        n=len(order),
    )


def historical(ids):
    receipt = (
        pl.read_parquet(checked(ROOT / "v13_issued.parquet", ISSUED))
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(ids))
        .select("qid", "issued")
    )
    slots = (
        pl.scan_parquet(checked(ROOT / "v13_slates.parquet", SLATES))
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(ids))
        .select(
            "qid",
            "ik14",
            "mk",
            "smiles",
            "formula",
            "score",
            (~pl.col("member") | pl.col("written")).alias("generated"),
        )
        .collect()
        .sort(["qid", "score", "ik14"], descending=[False, True, False], nulls_last=True)
    )
    require(receipt["qid"].n_unique() == len(receipt), "duplicate v13 receipt")
    return slots.partition_by("qid", as_dict=True), dict(receipt.iter_rows())


def frozen():
    panel, rows, _, _, score, _, _, _, details = direct()
    members = panel.with_columns(pl.Series("direct_rr", details["rr"])).filter(~pl.col("masked_c3"))
    archive = pl.read_parquet(
        checked(ROOT / "per_query.parquet", ANCHOR_SHA), columns=["uid", "truth_key", "rr_ship_raw"]
    )
    labels = pl.read_parquet(checked(OWNERS, OWNER_SHA), columns=["uid", "formula"])
    members = (
        members.join(archive, on=["uid", "truth_key"], validate="1:1")
        .join(labels, on="uid", validate="1:1")
        .sort("uid")
    )
    require(members.height == 607 and (members["raw_ppm"].abs() > 10).sum() == 33, "wrong cohort")
    d = (
        rows.with_columns(pl.Series("score", score))
        .filter(pl.col("uid").is_in(members["uid"].implode()))
        .sort(["uid", "score", "mk"], descending=[False, True, False])
        .partition_by("uid", as_dict=True)
    )
    v, issued = historical(members["qid"].to_list())
    records = []
    for q in members.iter_rows(named=True):
        uid, qid, truth = q["uid"], q["qid"], q["truth_key"]
        vrows = v[(qid,)].iter_rows(named=True) if (qid,) in v else ()
        issues = {
            "direct": issue(d[(uid,)].iter_rows(named=True), truth),
            "v13": issue(vrows, truth, expected=issued.get(qid, [])),
        }
        require(abs(issues["v13"]["rr"] - q["rr_ship_raw"]) < 1e-10, "wrong archived RR")
        for arm, other in (ARMS, ARMS[::-1]):
            item = issues[arm]
            ref = issues[other]
            top_hit = truth == item["top_key"]
            same_formula = (
                parse_formula(q["formula"]) == parse_formula(item["top_formula"])
                if item["top_formula"]
                else None
            )
            archived = q["direct_rr"] if arm == "direct" else q["rr_ship_raw"]
            records.append(
                dict(
                    **{
                        k: q[k]
                        for k in (
                            "uid",
                            "qid",
                            "id",
                            "v13_cls",
                            "pool",
                            "raw_ppm",
                            "truth_key",
                            "formula",
                            "smiles",
                        )
                    },
                    arm=arm,
                    **item,
                    archive_rr=archived,
                    other_rank=ref["rank"],
                    other_key=ref["top_key"],
                    same_top=bool(item["top_key"] and item["top_key"] == ref["top_key"]),
                    gross=max(0.0, ref["rr"] - item["rr"]),
                    residual=1 - item["rr"],
                    common=1 - max(ref["rr"], item["rr"]),
                    correct=top_hit,
                    same_formula=same_formula,
                    stage=stage(top_hit, item["rank"], item["n"], same_formula),
                )
            )
    return records


def stage(hit, rank, n, same_formula):
    if hit:
        return "correct"
    if not rank:
        return "missing" if n else "empty"
    if same_formula is None:
        return "unknown"
    return "same_formula" if same_formula else "different_formula"


def _alias(r, exact):
    if not r["correct"]:
        return "wrong"
    if r["smiles"] == r["top_smiles"]:
        return "literal"
    if exact is None:
        return "unverified"
    return "same_graph" if exact else "different_drawing"


def compare(records):
    names = {r[k] for r in records for k in ("smiles", "top_smiles", "offered_truth") if r[k]}
    graphs, bits = chem.load_drawings(names)
    identities = {s: graph_keys(g) for s, g in graphs.items() if "." not in s}

    # Certificates let a different spelling supply cached arrays only when
    # the exact same stereo-free labelled graph is in the store.
    def same(a, b):
        if identities.get(a) and identities.get(b):
            return identities[a][0] == identities[b][0]
        return None

    def equivalents(a, b):
        return [a, b] if a != b and same(a, b) else [a]

    cuts = {}
    pairs = {}

    def pair(a, b):
        if (a, b) not in pairs:
            if same(a, b) is None:
                return {"change": "unverified"}
            for k in (a, b):
                if k not in cuts:
                    cuts[k] = drawing(*graphs[k])
            frac, pieces = common_core(cuts[a], cuts[b])
            labels = chem.describe(graphs[a], graphs[b], same(a, b), identities[a][1] == identities[b][1])
            require(labels["change"] != "one_end" or pieces, "unconfirmed bridge witness")
            pairs[a, b] = {
                **labels,
                "core": frac,
                "same_pieces": pieces,
                "same_inventory": composition(graphs[a][0]) == composition(graphs[b][0]),
            }
        return pairs[a, b]

    targets = set()
    for r in records:
        a, b = r["smiles"], r["top_smiles"]
        exact = same(a, b)
        r["alias"] = _alias(r, exact)
        r["offered_same_graph"] = same(a, r["offered_truth"])
        options = equivalents(a, r["offered_truth"])
        fp = next((bits[k] for k in options if k in bits), None)
        if fp and b in bits:
            r["tan"] = (fp & bits[b]).bit_count() / (fp | bits[b]).bit_count()
        if r["stage"] != "same_formula":
            continue
        r.update(pair(a, b))
        proposed = r["offered_truth"]
        if r["offered_same_graph"] is False:
            r["as_scored"] = pair(proposed, b)["change"]
        counts = parse_formula(r["formula"])
        r["large_P"] = counts.get("C", 0) >= 30 and counts.get("O", 0) >= 6 and counts.get("P", 0) >= 1
        targets.update([a, b, proposed])
    print("frozen drawings", len(names), len(graphs), len(bits), process(), flush=True)
    fragments = chem.load_fragments(targets)
    bags = load_test_bags(checked(INPUTS / "test.parquet", PINS["test_sha256"]))
    scans = {b.molecule_id: b.scans for b in bags}
    require(len(scans) == len(bags) == 845, "changed measured cohort")
    evidence = {}
    for r in records:
        if r["stage"] != "same_formula":
            continue
        a, b = r["smiles"], r["top_smiles"]
        available = [k for k in equivalents(a, r["offered_truth"]) if k in fragments]
        if not available or b not in fragments:
            continue
        target = max(available, key=lambda k: fragments[k].max_cuts)
        r["fragment_alias"] = target != a
        for prefix, name in (("", target), ("as_scored_", r["offered_truth"])):
            if prefix and (r["offered_same_graph"] is not False or name not in fragments):
                continue
            key = (r["id"], name, b)
            if key not in evidence:
                x, y = fragments[name], fragments[b]
                evidence[key] = {**chem.collisions(x, y), **chem.observed(x, y, scans[r["id"]])}
            r.update({prefix + k: v for k, v in evidence[key].items()})
    return dict(
        distinct=len(names), graphs=len(graphs), fp=len(bits), requested=len(targets), stored=len(fragments)
    )


def totals(rows):
    n = len(rows)
    return {
        "n": n,
        "loss": sum(r["residual"] for r in rows),
        "gross": sum(r["gross"] for r in rows),
        "common": sum(r["common"] for r in rows),
        "same_top": sum(r["same_top"] for r in rows),
    }


def evidence(rows):
    counts = {}
    for key in (
        "local0",
        "local1",
        "local2",
        "same_charge",
        "set1",
        "counts1",
        "set2",
        "counts2",
        "set3",
        "counts3",
        "paths3",
    ):
        counts[key] = [sum(bool(r.get(key)) for r in rows), sum(key in r for r in rows)]
    measured = [r for r in rows if r.get("n_peaks")]
    for prefix in ("", "shift_"):
        for key in ("truth", "rival"):
            only = [
                r
                for r in measured
                if r[prefix + key] and not r[prefix + ("rival" if key == "truth" else "truth")]
            ]
            counts[prefix + key] = [sum(bool(r[prefix + key]) for r in measured), len(only)]
    counts["measured"] = len(measured)
    silent = [r for r in measured if not (r["truth"] or r["rival"])]
    for prefix in ("", "shift_"):
        # Additional resolution on the same fixed denominator, strongest band uninformative.
        counts[prefix + "weak_only"] = Counter(
            str(int(bool(r[prefix + "weak_truth"]))) + str(int(bool(r[prefix + "weak_rival"])))
            for r in silent
        )
    counts["no_exclusive"] = sum(not (r["truth"] or r["rival"]) for r in measured)
    counts["no_path_difference"] = sum(
        not (r["truth"] or r["rival"] or r["different_paths"]) for r in measured
    )
    return counts


def summary(records):
    residual = totals(records)
    n = len(records)
    same = [r for r in records if r["stage"] == "same_formula"]
    near = [r for r in same if r.get("tan", -1) >= 0.50]
    moved = [r for r in same if r.get("change") == "one_end"]

    def group(rows, key):
        return {k: totals([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})}

    return dict(
        total=residual,
        rr=1 - residual["loss"] / n,
        tie_delta=sum(abs(r["archive_rr"] - r["rr"]) > 1e-10 for r in records),
        stage=group(records, "stage"),
        aliases=Counter(r["alias"] for r in records if r["correct"]),
        change=group(same, "change"),
        generated=sum(r["generated"] for r in same),
        offered_graph=Counter(str(r["offered_same_graph"]) for r in same),
        tan_n=sum("tan" in r for r in same),
        near=totals(near),
        close=totals([r for r in near if r["tan"] >= 0.70]),
        fp_collision=totals([r for r in near if r["tan"] == 1]),
        fp_large_P=totals([r for r in near if r["tan"] == 1 and r["large_P"]]),
        common_core_75=totals([r for r in same if r.get("core", 0) >= 0.75]),
        same_pieces=totals([r for r in same if r.get("same_pieces")]),
        inventory=sum(r.get("same_inventory", False) for r in same),
        near_moved=totals([r for r in near if r.get("change") == "one_end"]),
        residues=Counter(r["moved_group"] for r in moved),
        sites=Counter(r["moved_sites"] for r in moved),
        aromatic=sum(r["both_aromatic"] for r in moved),
        evidence={"all": evidence(same), "near": evidence(near), "moved": evidence(moved)},
    )


def run():
    records = frozen()
    coverage = compare(records)
    cells = {
        "members": lambda r: True,
        "within": lambda r: abs(r["raw_ppm"]) <= 10,
        "above": lambda r: abs(r["raw_ppm"]) > 10,
        "C1": lambda r: r["v13_cls"] == "C1",
        "C2": lambda r: r["v13_cls"] == "C2",
    }
    report = {
        cell: {arm: summary([r for r in records if r["arm"] == arm and test(r)]) for arm in ARMS}
        for cell, test in cells.items()
    }
    for view in report.values():
        for arm, other in (ARMS, ARMS[::-1]):
            row = view[arm]["total"]
            require(abs(row["loss"] - row["gross"] - row["common"]) < 1e-8, "failed loss identity")
            require(abs(row["common"] - view[other]["total"]["common"]) < 1e-8, "unpaired owners")
    OUTPUT.mkdir(exist_ok=True)
    pl.DataFrame(records, infer_schema_length=None).write_parquet(OUTPUT / "pairs.parquet")
    return dict(coverage=coverage, **report)


if __name__ == "__main__":
    with Scope() as scope:
        result = run()
    result.update(usage=process(), scope=scope.report())
    (OUTPUT / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["within"]["direct"], indent=2), result["usage"])
