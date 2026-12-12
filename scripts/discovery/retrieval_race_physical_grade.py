"""Full fixed-writer and physical outcomes, including packing and slope sensitivity."""

import argparse
import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import duplex_regate_grade as standard
from scripts.discovery import retrieval_race_prices as issue
from scripts.discovery import writer_balanced as io
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.v13_scalar_audit import align, cells

ROOT = issue.ROOT
PINS = {
    "history": "93f4e877f0b724fed8e112563f63495a14b58f026cf13ef2adef2f96df765b2d",
    "prospective": "c51630d947e07b10df7aa8590f3c4755bee04c81105454a0aec4b96d16748390",
}
PAIRS = (("three", "duplex"), ("four", "duplex"), ("free", "duplex"), ("three", "free"), ("four", "three"))
judge = standard.judge
base = judge.prev.base


def score_sets(role, pin):
    original, x, control, e, settings = issue.support(role)
    treatments = {"duplex": (original, control, {})}
    gates, _ = issue.physical.sweep.load(role, issue.physical.GATES[role])
    grid = issue.old.observed_search.catalogue()
    for arm in issue.MODELS:
        m, p = issue.load(role, arm, pin)
        require(np.array_equal(original.owners, m.owners), "owner axis drift")
        overlap = issue.physical.sweep.gate.overlap(gates["duplex"]["products"], gates[arm]["products"])
        i, j = np.nonzero(overlap >= 0)
        cached = m.absolute.copy()
        cached[i, j] = original.absolute[i, overlap[i, j]]
        recomputed = issue.price(m.groups, m.native.astype(float) * issue.BETA, m.base, cached, settings)
        z = SimpleNamespace(**(vars(m) | dict(absolute=cached, prices=recomputed)))
        xx = SimpleNamespace(**(vars(x) | dict(alias=p.alias)))
        reuse = issue.old.prior.price(z, xx, e, grid, settings)
        diagnostics = {"cache_db": reuse["db"], "cache_external": reuse["external"]}
        for tag in ("low", "high"):
            values = p.db.copy()
            values[:, :128] = np.where(m.sid >= 0, getattr(m, tag), -np.inf)
            diagnostics[tag] = values
        treatments[arm] = m, p, diagnostics
    return x, treatments


def masks_for(role, db, y):
    masks = judge.prev.judge.split(y, "mask_")
    if role == "history":
        flags = cells(align(db.owners))
        for k in ("C2_np", "C2_truth_in_np_db", "C2_e180"):
            masks[k] = flags[k]
    return masks


def summary(role, y, masks, data, pairs):
    values = {k: dict(rr=v[:, 0]) for k, v in data.items()}
    points, confidence = base.control.compare(role, y["family"], masks, values, pairs)
    strata = {}
    for key, m in masks.items():
        if not m.any():
            continue
        strata[key] = dict(n=int(m.sum()), points={k: x[m].mean(0).tolist() for k, x in data.items()})
    return dict(points=points, confidence=confidence, strata=strata)


def run(role, pin):
    x, treatments = score_sets(role, pin)
    original = treatments["duplex"][0]
    _, y, sk, keys = standard.benchmark(role, original)
    masks = masks_for(role, original, y)
    old = json.loads(checked(issue.old.ROOT / role / "joint_grade.json", PINS[role]).read_bytes())
    require(
        old["owners"] == sha(original.owners)
        and old["truth"] == sha(keys)
        and old["family"] == sha(y["family"])
        and old["pin"] == issue.BASE,
        "benchmark drift",
    )
    control = io.load(issue.old.ROOT / role / "joint_grades.npz", old["payload"])
    targets, _ = standard.previous.target(original, x, sk, keys)
    scores = {k: {} for k in ("db", "c", "external")}
    checks = {}
    payload = {}
    for arm, (db, p, extra) in treatments.items():
        known = standard.previous.composition(y["known"], p.formula)
        hit = targets.copy()
        if arm != "duplex":
            hit[:, :128], _ = standard.previous.identify(
                db.sid, db.sid >= 0, db.shared, sk, keys, standard.previous.rank.witnesses
            )

        def credit(z, hit=hit, p=p, known=known):
            return base.decompose(z, hit, p.group, known)[0]

        for key, values in scores.items():
            values[arm] = credit(getattr(p, key))
            payload[arm + "_" + key] = values[arm]
            if arm == "duplex":
                require(
                    np.array_equal(values[arm], control.credits[old["summary"]["arms"].index(key)]),
                    "changed historical control",
                )
        if extra:
            checks[arm] = {}
            for k, z in extra.items():
                a = credit(z)
                b = scores["external" if k == "cache_external" else "db"][arm]
                checks[arm][k] = dict(
                    changed=int((a[:, 0] != b[:, 0]).sum()),
                    max=float(np.max(np.abs(a - b))),
                    delta=base.control.compare(
                        role,
                        y["family"],
                        masks,
                        dict(fresh=dict(rr=b[:, 0]), other=dict(rr=a[:, 0])),
                        [("other", "fresh")],
                    )[1]["other - fresh"],
                )
    report = {k: summary(role, y, masks, data, PAIRS) for k, data in scores.items()}
    print(role, {k: (d["points"], d["confidence"]["three - duplex"]) for k, d in report.items()}, flush=True)
    return dict(
        role=role,
        pin=pin,
        control=PINS[role],
        owners=sha(original.owners),
        family=sha(y["family"]),
        truth=sha(keys),
        report=report,
        checks=checks,
        program=digest(__file__),
        payload=io.save(ROOT / role / "grades.npz", **payload),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=io.ROLES)
    p.add_argument("pin")
    args = p.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        io.publish(ROOT / args.role / "grade.json", scope, **run(args.role, args.pin))
