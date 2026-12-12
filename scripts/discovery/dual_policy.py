"""Frozen, literal top-25 policy comparisons on exposed historical questions."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.replay import paired, require, roster
from casmi.eval.transfer import checked
from scripts.v33 import masked_policy

DATA = Path("data")
ROOT = DATA / "tmp/discovery_dual_policy_20261212"
ARCHIVE = DATA / "tmp/reach_vs_order_20261211"
ISSUED = "6536aa3185dd415cf4e40f8f641f2097caa4f6ee9e30907deb880296aea6396f"


UNIT = math.lcm(*range(1, 26))


def consensus(old, new, weight=1, expand=True):
    """Exact reciprocal ranks in half-units, stable in incumbent insertion order."""
    require(weight in (0.5, 1, 2) and max(len(old), len(new)) <= 25, "unsupported rank law")
    values = {k: 2 * (UNIT // i) for i, k in enumerate(old, 1)}
    for i, key in enumerate(new, 1):
        if expand or key in values:
            values[key] = values.get(key, 0) + int(2 * weight) * (UNIT // i)
    return sorted(values, key=lambda k: -values[k])


def policies(old, new):
    """Preserve non-overlap positions exactly when reordering the intersection."""
    require(all(len(x) == len(set(x)) <= 25 for x in (old, new)), "invalid slate")
    a = set(old)
    b = set(new)
    it = iter(k for k in new if k in a)
    shared = [next(it) if k in b else k for k in old]
    union = consensus(old, new)
    return dict(
        v13=old, scalar=new, shared=shared, endorsed=shared if new and new[0] in a else old, mix=union[:25]
    )


def issue():
    from scripts.discovery import observed_issue_rank as rank
    from scripts.discovery import observed_search
    from scripts.discovery import regate_innovation_grade as frozen
    from scripts.discovery.refit_model_data import sha

    raw = pl.read_parquet(checked(*observed_search.DATA["history"]), columns=["molecule_id"])
    ids = raw["molecule_id"].unique(maintain_order=True).to_list()
    panel = pl.read_parquet(checked(ARCHIVE / "panel.parquet", masked_policy.PANEL), columns=["uid", "qid"])
    lookup = {masked_policy.opaque(uid): q for uid, q in panel.iter_rows()}
    require(len(lookup) == len(panel) and len(ids) == 845, "wrong roster")
    tab = pl.read_parquet(checked(ARCHIVE / "v13_issued.parquet", ISSUED)).filter(
        pl.col("variant") == "ship_raw"
    )
    old = dict(tab.select("qid", "issued").iter_rows())
    require(len(old) == len(tab) == 926, "wrong v13 archive")
    final, proof = frozen.trial.load(frozen.PIN)
    require(sha(np.asarray(ids)) == proof["owners"]["history"], "changed scalar order")
    menu, scores = final["history"]["balanced"]
    z = scores["D"]["scalar"]
    ix = np.argsort(-np.where(menu.valid, z, -np.inf), axis=1, kind="stable")[:, :25]
    sid = np.take_along_axis(menu.sid, ix, axis=1)
    keys = np.full(sid.shape, b"", dtype="S14")
    keys[sid >= 0] = rank.witnesses(sid[sid >= 0])
    return {
        u: policies(old.get(lookup[u], []), [k.decode() for k in row if k])
        for u, row in zip(ids, keys, strict=True)
    }


def grade(tape):
    from scripts.posterior.domains import _design

    panel, masks = roster(DATA)
    frame, qids = _design(DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    rows = panel.filter(pl.Series(exact))
    ids = [masked_policy.opaque(u) for u in rows["uid"]]
    require(set(ids) == set(tape) and len(ids) == 845, "different issue")
    truth = rows["truth_key"].to_list()
    rr = {}
    for name in tape[ids[0]]:
        lists = [tape[u][name] for u in ids]
        rr[name] = np.array(
            [1 / (x.index(y) + 1) if y in x else 0 for x, y in zip(lists, truth, strict=True)]
        )
    rr["oracle"] = np.maximum(rr["v13"], rr["scalar"])
    cells = {k: mask[exact] for k, mask in masks.items()}
    report = paired(
        frame[qids]["family"].to_numpy(), cells, rr, [(k, "v13") for k in rr if k != "v13"], draws=8192
    )
    report["rescues"] = {}
    for a, b in (("scalar", "v13"), ("v13", "scalar")):
        report["rescues"][a] = {
            k: dict(
                better=int((mask & (rr[a] > rr[b])).sum()),
                exclusive=int((mask & (rr[a] > 0) & (rr[b] == 0)).sum()),
            )
            for k, mask in cells.items()
        }
    return report


if __name__ == "__main__":
    import argparse

    from casmi.receipt import file_digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin")
    pin = parser.parse_args().pin
    ROOT.mkdir(exist_ok=True)
    source = ROOT / "issued.json"
    target = ROOT / "report.json" if pin else source
    with usage.Scope() as scope:
        result = grade(json.loads(checked(source, pin).read_bytes())) if pin else issue()
        with target.open("x") as stream:
            json.dump(result, stream, allow_nan=False)
        target.chmod(0o444)
        print(file_digest(target), scope.report(), usage.process())
