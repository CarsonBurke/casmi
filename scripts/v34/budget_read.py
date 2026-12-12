"""Replay archived posterior selectors and reconstruct the development seed in memory."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval import cumulative as c
from casmi.eval.replay import Judge, require
from casmi.eval.screen import anchors
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.posterior import domains, selection
from scripts.posterior import leaderboard as board
from scripts.posterior.prepare import INPUTS, PANEL, SPLIT, TEST
from scripts.posterior.protocol import TENSORS, verify_inputs


def dense(x):
    return np.unique(x, return_inverse=True)[1]


def archive(data):
    """Only project the W1 owner and family columns needed to link all panel views."""
    root = selection.ROOT
    require(not board._census(root) and verify_inputs(root)[1] == selection.PREP, "different archive")
    panel = pl.read_parquet(
        checked(data / "tmp" / PANEL, INPUTS[PANEL]),
        columns=["uid", "truth_key", "family", "masked_c3", "v13_cls"],
    ).sort("uid")
    ids = panel["uid"].to_list()
    path = f"{SPLIT}/{TEST}/panel_meta.json"
    meta = json.loads(checked(data / "tmp" / path, INPUTS[path]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    require([meta["uid_to_family"][u] for u in ids] == panel["family"].to_list(), "family mismatch")
    member = panel["v13_cls"].to_numpy() != "C3"
    masked = panel["masked_c3"].to_numpy()
    keep = member | masked
    require(len(ids) == 1012 and (member.sum(), masked.sum(), keep.sum()) == (607, 238, 845), "bad mix")
    owners = pl.read_parquet(checked(data / domains.Q, domains.INPUTS[domains.Q]), columns=["mol_id"])
    frame = pl.read_parquet(
        checked(data / domains.FRAME, domains.INPUTS[domains.FRAME]), columns=["qid", "family"]
    ).sort("qid")
    lookup = {m: i for i, m in enumerate(owners["mol_id"])}
    require(len(lookup) == owners.height == 2750 and np.array_equal(frame["qid"], np.arange(2750)), "bad W1")
    views = np.array([lookup[int(u.split(":")[1])] for u in ids])
    require(len(np.unique(views[keep])) == 845, "repeated owner")
    merged = domains.family_union(frame["family"].to_numpy(), views, panel["family"])[views[keep]]
    old = panel["family"].to_numpy()[keep]
    ledger = pl.read_parquet(checked(root / "rows.parquet", TENSORS["rows.parquet"])).rename(
        {"query_id": "uid"}
    )
    judge = Judge.build(panel, ledger)
    require(ledger.select("uid", "metric_key").equals(judge.ids), "slot order")
    runs, choices, aliases = board._tapes(root, ledger, judge, {"v13_C1C2": member, "c3": masked})
    require(
        len(choices) == 40 and len(aliases) == 41 and all(r["report_sha256"] for r in runs.values()), "menu"
    )
    full, clear = [np.column_stack([pair[j][keep] for pair in choices.values()]) for j in (0, 1)]
    return (
        panel.filter(pl.Series(keep))["uid"].to_list(),
        member[keep],
        dense(old),
        dense(merged),
        dense(folds[keep]),
        list(choices),
        full,
        clear,
        anchors(data, panel)["v32"][keep],
    )


def exposure(groups, merged, member):
    """Count distinct owners, then selection exclusions with multiplicity across held blocks."""
    pairs = np.unique(np.column_stack((groups, merged)), axis=0)
    split = np.bincount(pairs[:, 1]) > 1
    hit = split[merged]
    # Count each linked family once per block, then remove the block itself.
    removed = np.bincount(pairs[:, 0], weights=np.bincount(merged)[pairs[:, 1]]) - np.bincount(groups)
    return dict(
        split_families=int(split.sum()),
        blocks=len(removed),
        affected_blocks=int(np.count_nonzero(removed)),
        members=int((hit & member).sum()),
        masked=int((hit & ~member).sum()),
        exclusions=int(removed.sum()),
        maximum=int(removed.max()),
    )


def replay(names, values, member, old, merged, folds):
    cells = {selection.MEMBER: member, selection.MASKED: ~member}

    def choose(groups):
        return selection.held_choices(groups, cells, values)[groups]

    def score(rr):
        return selection._mix(rr[member].mean(axis=0), rr[~member].mean(axis=0))

    purged = np.full(len(folds), -1)
    for i in np.unique(folds):
        held = folds == i
        extra = ~held & np.isin(merged, merged[held])
        allowed = {key: mask & ~extra for key, mask in cells.items()}
        purged[held] = selection.held_choices(folds, allowed, values)[i]
    results = {}
    for label, before, after in (("family", choose(old), choose(merged)), ("fold", choose(folds), purged)):
        a, b = [values[np.arange(len(member)), arm] for arm in (before, after)]
        results[label] = dict(
            before=score(a),
            after=score(b),
            difference=score(b - a),
            changed_choice=int((before != after).sum()),
            changed_rr=int((a != b).sum()),
            owners_by_choice=[Counter(names[i] for i in arm) for arm in (before, after)],
        )
    return results


def screen(ids, member, groups, contrasts):
    design = c.Design.build(ids, groups, member)
    rows, maxima = design.measure(contrasts)
    seed = dict(
        roster=design.roster,
        families=design.families.tolist(),
        member=member.tolist(),
        rows=rows,
        maxima=maxima.round(10).tolist(),
    )
    critical = np.quantile(maxima, 0.95)
    calls = np.array(
        [np.sign(r["delta"]) if abs(r["delta"]) > critical * r["se"] else 0 for r in rows.values()]
    )
    return dict(
        digest=c.digest(c.encode(seed)),
        critical=critical,
        wins=int((calls > 0).sum()),
        losses=int((calls < 0).sum()),
    ), calls


def main():
    ids, member, old, merged, folds, names, full, clear, v32 = archive(Path("data"))
    require((old.max(), merged.max(), folds.max()) == (610, 580, 4), "changed partition")
    require(
        len(set(zip(old, merged, strict=True))) == len(set(zip(old, folds, strict=True))) == 611,
        "old family split",
    )
    control = names.index(board.CONTROL)
    contrasts = {}
    for j, name in enumerate(names):
        contrasts[name + " vs v32"] = full[:, j] - v32
        if j != control:
            contrasts[name + " vs source"] = full[:, j] - full[:, control]
            contrasts[name + " vs source cleared"] = clear[:, j] - clear[:, control]
    current, calls = screen(ids, member, merged, contrasts)
    require(len(contrasts) == 118 and current["digest"] == c.PREFIX_SHA, "seed mismatch")
    previous, prior = screen(ids, member, old, contrasts)
    require(
        [name.split("/")[0] in selection.RELEASES for name in names] == [True] * 16 + [False] * 24,
        "arm order",
    )
    result = dict(
        merged=current,
        archived_partition=previous,
        changed_calls=int((calls != prior).sum()),
        family=exposure(old, merged, member),
        fold=exposure(folds, merged, member),
        control=selection._mix(full[member, control].mean(), full[~member, control].mean()),
        selectors={n: replay(names[:n], full[:, :n], member, old, merged, folds) for n in (16, 40)},
        usage=process(),
        allow_promotion=False,
    )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
