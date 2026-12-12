"""Pre-outcome robustness panels for reference removal on the frozen owner axis."""

import argparse
import json

import polars as pl

from casmi import usage

from ..v13.v13_domain_data import check, publish, sha
from .cross_v13_pool import ROOT, STARTS
from .cross_v13_seal import impact

LITERAL = "fac572e7896ed08dd14103ec157d86c5c9cf2321c5f9a6523079d3abbffd34e8"
TIES = "64cc0041dc2ac3e52c515035e5b97d1c615df474e8445eddfd691cd00fbb2ae2"
KEYS = ["qid", "ik14"]


def load(root, pin):
    info = json.loads(check(root / "seal.json", pin).read_text())
    slots = pl.read_parquet(check(root / "slots.parquet", info["slots"]))
    top = []
    for start in STARTS:
        ticket = root / f"rank-grown-{start:03d}.json"
        text = json.loads(check(ticket, info["receipts"][ticket.name]).read_text())
        g = root / f"grown-{start:03d}.json"
        grown = json.loads(check(g, text["parents"][g.name]).read_text())
        p = root / f"rank-pool-{start:03d}.json"
        prices = json.loads(check(p, grown["rank"]).read_text())
        x = pl.read_parquet(check(p.with_suffix(".parquet"), prices["prices"]))
        above = x.filter(pl.col("score").rank("ordinal", descending=True).over("qid") <= 6).sort(
            ["qid", "score"], descending=[False, True], maintain_order=True
        )
        top.append(above)
    return slots, pl.concat(top)


def compare(x, y, u, v):
    def head(t):
        return t.group_by("qid", maintain_order=True).head(5)

    def tie(t):
        return t.group_by("qid").agg(pl.col("score").tail(2).n_unique() == 1)["score"].sum()

    keys = x.select("qid").unique().sort("qid")

    def counts(table):
        return keys.join(table.group_by("qid").len(), on="qid", how="left")["len"].fill_null(0)

    def first(t):
        return t.filter(pl.col("slot") == 0).select("qid", "ik14", "formula")

    def prefix(t):
        return t.filter(pl.col("member")).group_by("qid", maintain_order=True).head(15)

    changes = first(x).join(first(y), on="qid", validate="1:1")
    overlap = counts(head(u).join(head(v), on=KEYS, how="semi"))
    listed = prefix(x)
    common = listed.join(prefix(y), on=[*KEYS, "smiles", "formula"], how="semi", nulls_equal=True)
    return dict(
        n=len(keys),
        boundary_tie_before=int(tie(u)),
        boundary_tie_after=int(tie(v)),
        changed_five=int((overlap < 5).sum()),
        formula_changes=int((changes["formula"] != changes["formula_right"]).sum()),
        prefix_rows=len(listed),
        prefix_common=len(common),
        prefix_share=len(common) / len(listed),
        **impact(x, y),
    )


def run(pin):
    ties = json.loads(check(ROOT / "library-ties.json", TIES).read_text())
    x, u = load(ROOT, LITERAL)
    y, v = load(ROOT / "masked", pin)
    result = {}
    for name, drop in (("all", []), ("strict_cuts", ties["cuts"]), ("strict_all", ties["any"])):
        use = ~pl.col("qid").is_in(drop)
        result[name] = compare(*(t.filter(use) for t in [x, y, u, v]))
    print(result, flush=True)
    return dict(literal=LITERAL, masked=pin, ties=TIES, results=result, code=sha(__file__))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pin")
    with usage.Scope() as scope:
        result = run(p.parse_args().pin)
    publish(ROOT / "masked/shift.json", scope, **result)
