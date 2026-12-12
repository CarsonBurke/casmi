"""Classify literal structures after frozen historical and Direct issuance on masked NP97."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.screen import ANCHOR_SHA
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.discovery.incumbent_transfer import ISSUED, ROOT, SLATES
from scripts.discovery.ion_transfer_policy import direct
from scripts.discovery.np_structures_chem import Chemistry
from scripts.discovery.np_structures_control import evaluate, nominee


@dataclass(frozen=True)
class Candidate:
    key: str
    smiles: str
    source: str


def rr(rank):
    return 1 / rank if rank and rank <= 25 else 0.0


def place(rows, target):
    return next((i for i, r in enumerate(rows, 1) if r.key == target), None)


def historical(ids):
    owners = ids.implode()
    raw = (
        pl.scan_parquet(checked(ROOT / "v13_slates.parquet", SLATES))
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(owners))
        .select(
            "qid", "ik14", "mk", "score", "smiles", "generated", "guided", "member", "written", "in_library"
        )
        .collect()
        .sort(["qid", "score", "ik14"], descending=[False, True, False])
        .unique(["qid", "mk"], keep="first", maintain_order=True)
    )
    archive = pl.read_parquet(checked(ROOT / "v13_issued.parquet", ISSUED)).filter(
        pl.col("variant") == "ship_raw"
    )
    issued = dict(archive.select("qid", "issued").iter_rows())
    out = {}
    for (q,), frame in raw.group_by("qid", maintain_order=True):
        require(frame["mk"].head(25).to_list() == issued[q], "v13 issued keys changed")
        rows = []
        for key, smiles, gen, guided, member, written, library in frame.select(
            "mk", "smiles", "generated", "guided", "member", "written", "in_library"
        ).iter_rows():
            if written or member:
                source = "write" if written else "db"
            else:
                flags = ("np" if gen else "", "guide" if guided else "")
                source = "+".join(filter(None, flags)) or ("library" if library else "unknown")
            rows.append(Candidate(key, smiles, source))
        out[q] = rows
    require(set(out) == set(ids), "missing v13 order")
    return out


def inputs():
    panel, rows, issued, menu, score, _, _, _, details = direct()
    owners = panel.with_columns(direct_rr=pl.Series(details["rr"])).filter(
        pl.col("masked_c3") & (pl.col("pool") == "np")
    )
    require(len(owners) == 97, "wrong NP population")
    grades = pl.read_parquet(
        checked(ROOT / "per_query.parquet", ANCHOR_SHA), columns=["qid", "uid", "truth_key", "rr_ship_raw"]
    )
    owners = owners.join(grades, on=["qid", "uid", "truth_key"], how="left", validate="1:1").sort("qid")
    v13 = historical(owners["qid"])
    require(
        len(menu.owner) == len(rows) and panel["uid"].gather(menu.owner).equals(rows["uid"]),
        "Direct row owner mismatch",
    )
    wanted = owners["uid"].implode()
    ranked = rows.with_columns(direct_score=pl.Series(score)).sort(
        ["uid", "direct_score", "mk"], descending=[False, True, False]
    )
    direct_orders = {}
    for (u,), frame in ranked.group_by("uid", maintain_order=True):
        order = [
            Candidate(key, smi, "writer" if raw is None else "edit" if gen else "db")
            for key, smi, raw, gen in frame.select("mk", "smiles", "metric_key", "generated").iter_rows()
        ]
        require(len(order) == len({r.key for r in order}), "repeated Direct key")
        direct_orders[u] = order
    search = issued.filter(pl.col("uid").is_in(wanted) & (pl.col("is_alt_precursor_hyp") == 0))
    present = set(search.select("uid", "mk").iter_rows())
    actual = [rr(place(direct_orders[u], t)) for u, t in panel.select("uid", "truth_key").iter_rows()]
    np.testing.assert_allclose(actual, details["rr"], atol=1e-12, rtol=0)
    cases = []
    for row in owners.iter_rows(named=True):
        q, u, t = row["qid"], row["uid"], row["truth_key"]
        old, new = v13[q], direct_orders[u]
        a, b = place(old, t), place(new, t)
        require(
            abs(rr(a) - row["rr_ship_raw"]) < 1e-12 and abs(rr(b) - row["direct_rr"]) < 1e-12, "RR mismatch"
        )
        cases.append((q, Candidate(t, row["smiles"], "truth"), old, new, (u, t) in present))
    return cases, panel, direct_orders, details["rr"]


def chemistry(cases, orders):
    values = {}
    for _, truth, old, new, _ in cases:
        for c in (truth, old[0], new[0], *[v for order in (old, new) for v in order if v.key == truth.key]):
            require(values.setdefault(c.smiles, c.key) == c.key, "same spelling assigned different keys")
    n = len(values)
    for order in orders.values():
        j = nominee(order)
        if j is not None:
            for c in (order[0], order[j]):
                require(values.setdefault(c.smiles, c.key) == c.key, "conflicting competitor spellings")
    chem = Chemistry(values)
    print("verified drawings", n, "with controls", len(values), process(), flush=True)
    return chem


def observations(cases, chem):
    rows = []
    for q, truth, old, new, search in cases:
        key, t = truth.key, truth.smiles
        a, b = place(old, key), place(new, key)
        delta = rr(a) - rr(b)
        gen = [v for v in new if v.source != "db"]
        first, previous = new[0], old[0]
        d, move, core, sim = chem.compare(first.smiles, t)
        v, m, _, vsim = chem.compare(previous.smiles, t)
        require(bool(move) == chem.one_end(first.smiles, t), "rooted witness mismatch")
        case = dict(
            qid=q,
            target=t,
            formula=chem.formula[t],
            size=len(chem.graph[t][0]),
            v13=previous.smiles,
            vsource=previous.source,
            vr=a,
            vkind=v,
            vsim=vsim,
            direct=first.smiles,
            dsource=first.source,
            dr=b,
            dkind=d,
            dsim=sim,
            direct_formula=chem.formula[first.smiles],
            core=core,
            move=asdict(move) if move else None,
            retained_move=chem.one_end(first.smiles, new[b - 1].smiles) if b else None,
            vmove=asdict(m) if m else None,
            winner="v13" if delta > 0 else "direct" if delta < 0 else "tied",
            delta=delta,
            same_first=chem.identity(first.smiles, previous.smiles),
            gen_rank=place(gen, key),
            vtruth=old[a - 1].source if a else None,
            dtruth=new[b - 1].source if b else None,
            d_access="retained" if b else "pruned" if search else "missing",
            vdraw=chem.identity(old[a - 1].smiles, t) if a else None,
            ddraw=chem.identity(new[b - 1].smiles, t) if b else None,
            before=Counter(v.source for v in new[: b - 1]) if b else None,
        )
        rows.append(case)
    return rows


def summarize(rows):
    def count(*fields):
        return dict(Counter(tuple(r[k] for k in fields) for r in group))

    print("all", len(rows), np.mean([rr(r["vr"]) for r in rows]), np.mean([rr(r["dr"]) for r in rows]))
    groups = {
        "all": rows,
        "v13": [r for r in rows if r["winner"] == "v13"],
        "shared": [r for r in rows if r["winner"] == "v13" and r["dr"]],
        "absent": [r for r in rows if r["winner"] == "v13" and not r["dr"]],
        "direct": [r for r in rows if r["winner"] == "direct"],
        "tied": [r for r in rows if r["winner"] == "tied"],
    }
    require([len(v) for v in groups.values()] == [97, 54, 46, 8, 10, 33], "changed archived comparison")
    for name, group in groups.items():
        print("GROUP", name, len(group), "delta sum", sum(r["delta"] for r in group))
        print(
            "firsts", sum(r["vr"] == 1 for r in group), sum(r["dr"] == 1 for r in group), count("same_first")
        )
        print(
            "source",
            count("vsource"),
            count("dsource"),
            "target via",
            count("vtruth"),
            count("dtruth"),
            count("d_access"),
        )
        print("drawing", count("vdraw"), count("ddraw"))
        print("first vs target", count("vkind"), count("dkind"))
        print(
            "median similarity",
            *[
                np.median(x) if x else None
                for x in [
                    [r[k] for r in group if r[rank] != 1] for k, rank in [("vsim", "vr"), ("dsim", "dr")]
                ]
            ],
        )
        if name not in ("v13", "shared", "absent"):
            continue
        moves = [r["move"] for r in group if r["move"]]
        print(
            "moves",
            Counter(m["residue"] for m in moves),
            Counter((m["source"], m["destination"]) for m in moves),
            Counter(m["distance"] for m in moves),
        )
        print(
            "generated rank",
            count("gen_rank"),
            "Direct rank",
            count("dr"),
            "debits",
            sum((r["before"] or Counter() for r in group), Counter()),
        )
        print("by source", count("dsource", "dkind"))
        print(
            "actual retained",
            count("retained_move"),
            "v13 correct",
            sum(r["vr"] == 1 and r["gen_rank"] == 1 for r in group),
        )
        for source in ("db", "edit", "writer"):
            cell = [r for r in group if r["dsource"] == source]
            print(
                source,
                len(cell),
                sum(r["gen_rank"] == 1 for r in cell),
                sum(r["delta"] for r in cell),
                sum(rr(r["gen_rank"]) - rr(r["dr"]) for r in cell),
            )
    return groups


def examples(groups):
    cases = {}
    for r in sorted(groups["all"], key=lambda r: (r["size"], r["qid"])):
        if r["winner"] == "v13":
            categories = [r["d_access"], r["dkind"]]
            if r["dr"]:
                categories += ["shared-" + r["dsource"]]
            if r["move"]:
                categories += ["move-" + r["move"]["residue"]]
            if r["vr"] != 1:
                categories += ["both wrong"]
        else:
            categories = [r["winner"]]
        for key in ("vkind", "dkind"):
            if r[key] == "different drawing":
                categories += ["same key different drawing " + key]
        for k in categories:
            cases.setdefault(k, r)
    for name, r in cases.items():
        print("EXAMPLE", name, json.dumps(r))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-cases", action="store_true", help="Print each of the 97 graded cases as JSON.")
    args = parser.parse_args()
    cases, panel, orders, base = inputs()
    chem = chemistry(cases, orders)
    evaluate(panel, orders, chem, base)
    rows = observations(cases, chem)
    groups = summarize(rows)
    if args.all_cases:
        for row in rows:
            print("CASE", json.dumps(row))
    else:
        examples(groups)
    print(process())


if __name__ == "__main__":
    main()
