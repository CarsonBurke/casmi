"""Count paid and retained incremental answers only on the original exposed owner axes."""

import argparse

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_export as export
from scripts.discovery import valence_exchange_grade as grading
from scripts.discovery import valence_guided_price as issue
from scripts.discovery import valence_legacy as audit
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = issue.ROOT
io = issue.io
stage = audit.stage
judge = audit.grade.judge


def prior(role):
    family, keys, _, _, sk = judge.labels.receivers(role)
    controls = {}
    for system in stage.SETS:
        db, x, p = stage.exposure(system, role)
        root = stage.duplex.ROOT if system == "duplex" else io.ROOT
        path = "joint_grade.json" if system == "duplex" else "grade.json"
        ref = read_receipt(root / role / path, audit.grade.GRADES[system][role])
        hit, check = judge.target(db, x, sk, keys)
        require(
            check == ref["match"]
            and ref["owners"] == sha(db.owners)
            and ref["family"] == sha(family)
            and ref["truth"] == sha(keys),
            "wrong control",
        )
        controls[system] = hit.any(1)
        controls[system + "_external"] = (hit & np.isfinite(p.external)).any(1)
    if role == "history":
        panel = audit.audit.align(db.owners)
        cells = audit.audit.cells(panel)
        old, _ = audit.historical(panel)
        focus = dict(
            all=cells["all"],
            np=cells["C3_np"],
            enveda=cells["C3_e180"],
            members=cells["v13_C1C2"],
            legacy_np=cells["C3_np"] & old["nw"],
            legacy_missed_np=cells["C3_np"] & ~old["nw"],
        )
        require(
            (focus["np"] & controls["duplex"]).sum() == 75
            and (focus["np"] & controls["balanced"]).sum() == 80
            and (focus["legacy_np"] & ~controls["duplex"] & ~controls["balanced"]).sum() == 11,
            "different historical menu",
        )
    else:
        y, _ = judge.judge.prev.openings(role, db)
        masks = judge.judge.prev.judge.split(y, "mask_")
        focus = {k: masks[k] for k in ("all", "unindexed", "unindexed_known", "unindexed_unknown", "tims")}
        focus["unindexed_tims"] = masks["tims"] & masks["unindexed"]
        require(
            (focus["unindexed"] & controls["balanced_external"]).sum() == 25,
            "different prospective authority",
        )
    return db.owners, keys, sk, controls, focus


def detail(rank, mask):
    v = rank[mask & (rank > 0)]
    return dict(
        n=int(mask.sum()),
        reached=len(v),
        top128=int((v <= 128).sum()),
        paid=int((v <= 25).sum()),
        first=int((v == 1).sum()),
        credit=float((1 / v[v <= 25]).sum()),
    )


def judge_role(role, rows, x, native, raw, owners):
    roster, keys, sk, controls, cells = prior(role)
    require(sha(roster) == owners["owners"], "role mismatch")
    n = len(keys)
    loc = np.flatnonzero((x.owner >= rows) & (x.owner < rows + n))
    owner = x.owner[loc] - rows
    slot = x.slots[loc]
    selected = np.flatnonzero((x.sk[slot] == 0) | (x.sk[slot] == sk[owner]))
    ids, inverse = np.unique(slot[selected], return_inverse=True)
    words = export.literals(raw, x.off, ids, grant())
    out = chem.metric_keys([s or None for s in words], workers=grant())
    hit = np.zeros(len(loc), bool)
    hit[selected] = out[inverse.ravel()] == keys[owner[selected]]
    print(role, "screened", len(selected), len(ids), "matched", int(hit.sum()), flush=True)
    ranks = {}
    from types import SimpleNamespace

    subset = SimpleNamespace(weights=x.weights[loc], precursor=x.precursor[loc])
    for name, take, values in issue.arms(subset, native[loc]):
        ranks[name] = grading.rank(n, owner[take], hit[take], values)
    new = ~controls["balanced"] & ~controls["duplex"]
    result = {}
    for name, cell in cells.items():
        s = {}
        for label, rank in ranks.items():
            s[label] = dict(
                total=detail(rank, cell),
                new=detail(rank, cell & new),
                **{key: detail(rank, cell & ~m) for key, m in controls.items()},
            )
        s["new_guided_exclusive"] = detail(ranks["guided"], cell & new & (ranks["direct"] == 0))
        s["new_direct_exclusive"] = detail(ranks["direct"], cell & new & (ranks["guided"] == 0))
        if name in ("np", "unindexed", "enveda", "unindexed_tims"):
            print(name, s["union"], flush=True)
        result[name] = s
    return n, dict(screened=len(ids), count=len(loc), matches=int(hit.sum()), grade=result)


def run(pin):
    seal = read_receipt(ROOT / "prices.json", pin)
    require(
        seal["program"] == digest(issue.__file__) and seal["arms"] == list(issue.ARMS), "wrong signed prices"
    )
    doc, x = issue.ledger(seal["inputs"])
    native = io.load(ROOT / "native.npz", seal["payload"]).native
    raw = np.memmap(checked(ROOT / "products" / "data", doc["raw"]), mode="r", dtype=np.int32)
    require(raw.size == x.off[-1] and native.shape == x.owner.shape, "incomplete file")
    owners = read_receipt(ROOT / "receipt.json", issue.stage.PIN)
    results = {}
    rows = 0
    for role in io.ROLES:
        n, results[role] = judge_role(role, rows, x, native, raw, owners["reports"][role])
        require(n == doc["owners"][role], "crossed roster")
        rows += n
    require(sum(x["count"] for x in results.values()) == len(native), "missing grade")
    return dict(program=digest(__file__), legacy=digest(audit.__file__), pin=pin, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pin")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        io.publish(ROOT / "grade.json", scope, **run(p.parse_args().pin))
