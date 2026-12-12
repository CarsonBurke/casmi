"""Resolve held-key availability and rank for the signed W1 hypothesis permutations."""

import argparse

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.inverse import completion_raw_export as export
from scripts.discovery import system_grade
from scripts.discovery import valence_guided_grade as ref
from scripts.discovery import valence_guided_v13 as issue
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt


def additions(panel, keys, sk, available, cells):
    x, raw, scores = issue.inputs()
    n = np.searchsorted(x.owner, len(keys))
    owner = x.owner[:n]
    slots = x.slots[:n]
    use = np.flatnonzero((x.sk[slots] == 0) | (x.sk[slots] == sk[owner]))
    ids, inverse = np.unique(slots[use], return_inverse=True)
    words = export.literals(raw, x.off, ids, grant())
    metric = chem.metric_keys([s or None for s in words], workers=grant())
    hit = np.zeros(n, bool)
    hit[use] = metric[inverse.ravel()] == keys[owner[use]]
    require(hit.sum() == 240 and len(ids) == 6760, "different guided products")
    ranks = {
        k: ref.grading.rank(len(keys), owner, hit, scores[:n, issue.guided.ARMS.index(k)])
        for k in ("measured", "both_measured", "both_adjusted", "alone")
    }
    old = panel["v13_raw_window"].to_numpy()
    return {
        name: dict(
            available=int((available & m).sum()),
            missing=int((~available & m).sum()),
            paid=int(((old > 0) & m).sum()),
            arms={k: ref.detail(rank, ~available & m) for k, rank in ranks.items()},
        )
        for name, m in cells.items()
    }


def run(pin):
    rec = read_receipt(issue.ROOT / "receipt.json", pin)
    require(rec["program"] == digest(issue.__file__) and rec["control"] == issue.PIN, "different pricing")
    arms = rec["arms"]
    o = issue.IO.load(issue.ROOT / "orders.npz", rec["payload"])
    owners, rows, _, loc, _ = issue.menu.literal(("score", "member", "written", "mk"))
    owner = loc[0]
    require(
        sha(owner) == rec["owner"]
        and sha(owners) == rec["menu"]["owners"]
        and sha(rows["ik14"].to_numpy().astype("S14")) == rec["tie"]
        and sha(rows["score"].to_numpy().astype(np.float64)) == rec["base"]
        and np.array_equal(o.hyp, ~(rows["member"] & ~rows["written"]).to_numpy()),
        "order mismatch",
    )
    panel = ref.audit.audit.align(owners)
    _, keys, _, _, sk = ref.judge.labels.receivers("history")
    require(np.array_equal(keys, panel["truth_key"].to_numpy().astype("S14")), "target mismatch")
    hit = rows["mk"].to_numpy().astype("S14") == keys[owner]
    available = np.bincount(owner[hit], minlength=len(owners))
    require(available.sum() == 792 and available.max() == 1, "different v13 support")
    cells = {
        k: v
        for k, v in ref.audit.audit.cells(panel).items()
        if k in ("all", "c3", "v13_C1C2", "C1", "C2_np", "C2_e180", "C3_np", "C3_e180")
    }
    start = np.r_[0, np.bincount(owner, minlength=len(owners)).cumsum()]
    scores = {}
    for name in arms:
        idx = getattr(o, name)
        match = np.flatnonzero(hit[idx])
        i = owner[idx[match]]
        rank = match - start[i] + 1
        z = np.zeros(len(owners))
        z[i] = np.where(rank <= 25, 1 / rank, 0)
        scores[name] = z
    require(
        np.allclose(scores["v13"], panel["v13_raw_window"].to_numpy(), rtol=0, atol=1e-8), "different release"
    )
    active = hit & o.hyp
    supported = o.index >= 0
    opportunity = {
        name: dict(
            hyp=int(m[owner[active]].sum()),
            overlap=int(m[owner[active & supported]].sum()),
            total=int(m[owner[supported]].sum()),
        )
        for name, m in cells.items()
    }
    stats = system_grade.intervals(
        panel["merged_family"].to_numpy(), cells, scores, [(name, "v13") for name in arms[1:]]
    )
    movement = {
        k: dict(
            gained=int(((v == 1) & (scores["v13"] < 1)).sum()),
            lost=int(((v < 1) & (scores["v13"] == 1)).sum()),
        )
        for k, v in scores.items()
    }
    extra = additions(panel, keys, sk, available > 0, cells)
    print("primary", stats["contrasts"]["both_measured_0.25 - v13"]["exact"], flush=True)
    print("extra", extra["all"], opportunity["all"], flush=True)
    return dict(
        pin=pin,
        program=digest(__file__),
        stats=stats,
        opportunity=opportunity,
        extras=extra,
        movement=movement,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        issue.IO.publish(issue.ROOT / "grade.json", scope, **run(parser.parse_args().pin))
