"""Keep generated slot positions fixed when reconciling two catalogue rankings."""

from __future__ import annotations

import argparse
import json

import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from scripts.discovery.dual_policy import ARCHIVE, ROOT, consensus, grade, masked_policy, policies, require

TAPE = "39661f6a018ef0badb09872083396657c84fc0aa605e2eed849df7bdfe67705d"
SLATES = "d32a5a1b8f1f7f44a57e4150acd731ecda9466af4cacfbe96b42c920abb7a40f"


def preserve(old, new, fixed, weight, expand):
    base = {k: None for k in old if k not in fixed}
    extra = [k for k in new if k not in fixed]
    ordered = iter(consensus(base, extra, weight, expand))
    return [k if k in fixed else next(ordered) for k in old]


def issue():
    tape = json.loads(checked(ROOT / "issued.json", TAPE).read_bytes())
    ids = pl.read_parquet(checked(ARCHIVE / "panel.parquet", masked_policy.PANEL), columns=["uid", "qid"])
    source = (
        pl.scan_parquet(checked(ARCHIVE / "v13_slates.parquet", SLATES))
        .filter((pl.col("variant") == "ship_raw") & (pl.col("mk") != ""))
        .select("qid", "mk", "score", "ik14", (pl.col("written") | ~pl.col("member")).alias("fixed"))
        .sort(["qid", "score", "ik14"], descending=[False, True, False], nulls_last=True)
        .unique(["qid", "mk"], maintain_order=True, keep="first")
        .group_by("qid", maintain_order=True)
        .agg(pl.col("mk").head(25), pl.col("fixed").head(25))
        .collect()
    )
    slates = {q: (x, y) for q, x, y in source.iter_rows()}
    result = {}
    for uid, qid in ids.iter_rows():
        u = masked_policy.opaque(uid)
        if u not in tape:
            continue
        old, flags = slates.get(qid, ([], []))
        require(old == tape[u]["v13"] and None not in flags, "changed channel order")
        fixed = {k for k, b in zip(old, flags, strict=True) if b}
        new = tape[u]["scalar"]
        row = policies(old, new)
        for w in (0.5, 1, 2):
            for mode in ("closed", "open"):
                row[f"{mode}_{w}"] = preserve(old, new, fixed, w, mode == "open")
        result[u] = row
    require(result.keys() == tape.keys(), "owner axis changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin")
    pin = parser.parse_args().pin
    source = ROOT / "exact_channels.json"
    target = ROOT / "exact_report.json" if pin else source
    with usage.Scope() as scope:
        result = grade(json.loads(checked(source, pin).read_bytes())) if pin else issue()
        with target.open("x") as stream:
            json.dump(result, stream, allow_nan=False)
        target.chmod(0o444)
        print(file_digest(target), scope.report(), usage.process())
