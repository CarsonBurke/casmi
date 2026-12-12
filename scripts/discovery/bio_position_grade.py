"""Fixed positional contests on the previously graded v13 prefix pairs."""

import argparse
import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import atom_literal_council as prefix
from scripts.discovery import bio_position as issue
from scripts.discovery import head_contest_grade as judge
from scripts.discovery import source_selection_grade as prior
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "5ce756320832bbb7708f3e605b0887af673a6026843b5c4da643a84517a10179"
ROOT = issue.ROOT
C = pl.col


def read():
    d = json.loads(checked(ROOT / "issue.json", PIN).read_bytes())
    require(
        d["world"] == issue.PIN
        and d["program"] == digest(issue.__file__)
        and d["mask"] == digest(issue.source.__file__)
        and not d["promotion"],
        "changed projection",
    )
    return pl.read_parquet(checked(ROOT / "offers.parquet", d["payload"])), d["stats"]["block"]


def offers(panel, d, block):
    original, doc = prior.release(panel)
    require(doc["block"] == block, "changed mask")
    c = judge.data.c
    if panel == "w1":
        ids, slots, _, loc, _ = c.menus.literal(("score", "member", "written", "mk"))
        owner = loc[0]
        key = slots["mk"].to_numpy().astype("S14")
        tie = slots["ik14"].to_numpy().astype("S14")
        z = slots["score"].to_numpy()
        order = c.ordered(owner, key, tie, z)
        sizes = np.bincount(owner[order], minlength=len(ids))
        top = order[np.where(d["valid"], (sizes.cumsum() - sizes)[:, None] + np.arange(15), 0)]
        hashes = c.read_receipt(c.ROOT / "w1.json", judge.data.PINS[panel])["input_hashes"]["v13"]
        require(hashes == [sha(z), sha(owner[order]), sha(key[order])], "different W1")
        prior.controls(panel, original.active, slots)
    else:
        base = prefix.incumbent(panel)
        slots = issue.source.data.axes(panel)
        require(np.array_equal(base.qid[base.owner], slots["qid"]), "wrong owner")
        top = base.top[base.qid.argsort()]
        key, tie, z = base.key, base.tie, base.score
    require(
        issue.source.data.binding(slots) == doc["axes"][panel]
        and np.array_equal(tie, slots["ik14"].to_numpy().astype("S14"))
        and np.array_equal(z[top], d["v13"]),
        "changed address",
    )
    active = original.active[top]
    valid = d["valid"] & d["member"] & active
    metadata = valid & valid[:, :1]
    for flag in (original.number, original.natural):
        metadata &= (flag[top] > 0) == (flag[top][:, :1] > 0)
    i, j = np.nonzero(valid)
    rows = pl.DataFrame(
        dict(
            i=i,
            j=j,
            ik14=np.char.decode(tie[top[i, j]], "ascii"),
            key=np.char.decode(key[top[i, j]], "ascii"),
        )
    )
    return rows, metadata


def effects(rows, ct, shape):
    x = rows.join(ct, on=["ik14", "key"]).select("i", "j", "sub", "free", "n_core", "other").unique()
    x = x.with_columns(v=C("other").log1p())
    heads = x.filter(C("j") == 0)
    others = x.filter(C("j") > 0)
    common = others.join(heads, on=["i", "free", "sub", "n_core"], suffix="_head")
    exact = (
        common.filter(C("n_core") == C("n_core").max().over("i", "j"))
        .group_by("i", "j")
        .agg(effect=(C("v") - C("v_head")).mean())
    )
    strongest = x.group_by("i", "j").agg(C("v").max())
    broad = (
        strongest.filter(C("j") > 0)
        .join(strongest.filter(C("j") == 0), on="i", suffix="_head")
        .with_columns(effect=C("v") - C("v_head"))
    )

    def array(frame):
        a = np.full(shape, np.nan)
        a[frame["i"].to_numpy(), frame["j"].to_numpy()] = frame["effect"].to_numpy()
        return a

    return {"exact": array(exact), "broad": array(broad)}


def detail(p, a, mask):
    correct = mask & p.head[:, None]
    missed = mask & p.win
    info = correct | missed

    def acc(v):
        count = info.sum(1)
        if not count.any():
            return None
        agree = 0.5 + 0.5 * np.sign(np.where(missed, v, -v))
        return float((np.where(info, agree, 0).sum(1) / count.clip(1))[count > 0].mean())

    matches = []
    for i, j in zip(*np.nonzero(missed), strict=True):
        diff = np.abs(p.gap[:, j] - p.gap[i, j])
        ids = np.flatnonzero(correct[:, j] & (diff <= 0.5))
        if len(ids):
            rows = ids[diff[ids].argsort(kind="stable")[:10]]
            matches.append(
                [
                    0.5 + 0.5 * np.sign(v[i, j] - v[rows, j]).mean()
                    for v in (a, p.diff["prior"], p.diff["physical"])
                ]
            )
    return dict(
        pairs=int(info.sum()),
        heads=int(correct.any(1).sum()),
        misses=int(missed.sum()),
        nonzero=int((info & (a != 0)).sum()),
        oracle=float(p.w @ (missed * (1 - 1 / judge.RANK)).sum(1)),
        direction=acc(a),
        prior=acc(p.diff["prior"]),
        physical=acc(p.diff["physical"]),
        matched=len(matches),
        concordance=np.mean(matches, axis=0).tolist() if matches else None,
    )


def grade(panel):
    ct, block = read()
    d = judge.load(panel)
    rows, metadata = offers(panel, d, block)
    scores = effects(rows, ct, d["valid"].shape)
    p = judge.Panel(d)
    fixed = p.live & d["member"]
    tied = (d["strong"] == 0) & (d["opposed"] == 0)
    report = {}
    deltas = []
    for k, a in scores.items():
        p.live = fixed & np.isfinite(a)
        stats = {
            cell: detail(p, a, p.live & filt)
            for cell, filt in dict(
                all=True, close=p.gap <= 2, tied=tied, matched_source=metadata, close_tied=tied & (p.gap <= 2)
            ).items()
        }
        swap, delta = judge.decision(p, a - p.gap)
        deltas.append(delta)
        report[k] = dict(stats=stats, swap=swap)
        print(k, stats["all"], swap, flush=True)
    bands = judge.intervals(p.w, d["family"], d["c3"], np.column_stack(deltas), np.ones(len(p.w), bool))
    for k, band in zip(scores, bands, strict=True):
        report[k]["band"] = band
    return dict(panel=panel, issue=PIN, judge=judge.PINS[panel], program=digest(__file__), summary=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=judge.PINS)
    args = parser.parse_args()
    with usage.Scope() as scope, judge.threadpool_limits(limits=1):
        result = grade(args.panel)
        issue.source.io.publish(ROOT / (args.panel + ".json"), scope, **result)
