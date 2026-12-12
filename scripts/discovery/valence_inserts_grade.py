"""Compare sealed paid lists, with measured gains and displaced reciprocal credit."""

import argparse

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_menu_inputs as menu
from scripts.discovery import observed_physical_early_grade as bootstrap
from scripts.discovery import v13_scalar_audit as archive
from scripts.discovery import valence_global_grade as global_grade
from scripts.discovery import valence_inserts as issue
from scripts.discovery import writer_balanced_grade as judge
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt


def credit(values, truth):
    hit = values == truth[:, None]
    require((hit.sum(1) <= 1).all() and (truth != b"").all(), "duplicate payment")
    return hit.any(1) / (hit.argmax(1) + 1)


def axes(role, owners, truth, db):
    if role == "history":
        panel = archive.align(owners)
        cells = {
            k: m
            for k, m in archive.cells(panel).items()
            if k in ("all", "v13_C1C2", "c3", "C1", "C2_np", "C2_e180", "C3_np", "C3_e180")
        }
        ids, rows, _, loc, _ = menu.literal(("mk",))
        require(
            np.array_equal(ids, owners)
            and np.array_equal(panel["truth_key"].to_numpy().astype("S14"), truth),
            "misaligned labels",
        )
        hit = rows["mk"].to_numpy().astype("S14") == truth[loc[0]]
        cells["missing"] = np.bincount(loc[0][hit], minlength=len(ids)) == 0
        require(cells["missing"].sum() == 53, "wrong archive")
        return panel["merged_family"].to_numpy(), cells, dict(archive=panel["v13_raw_window"].to_numpy())
    y, _ = judge.judge.prev.openings(role, db)
    cells = {
        k: m
        for k, m in judge.judge.prev.judge.split(y, "mask_").items()
        if k
        in (
            "all",
            "unindexed",
            "unindexed_known",
            "unindexed_unknown",
            "tims",
            "enveda-180",
            "train_and_v13_clear",
        )
    }
    cells["unindexed_tims"] = cells["tims"] & cells["unindexed"]
    root = issue.stage.duplex.ROOT / role
    ref = read_receipt(root / "joint_grade.json", global_grade.GRADES["duplex"][role])
    require(
        ref["truth"] == sha(truth) and ref["owners"] == sha(owners) and ref["family"] == sha(y["family"]),
        "changed controls",
    )
    prior = issue.io.load(root / "joint_grades.npz", ref["payload"])
    return (
        y["family"],
        cells,
        {
            k: prior.credits[judge.issue.ARMS.index(a), :, 0]
            for k, a in (("catalogue", "db"), ("joint", "external"))
        },
    )


def detail(cell, old, values, offers, truth):
    new = {k: credit(x, truth) for k, x in offers.items()}
    return dict(
        n=int(cell.sum()),
        base=float(old[cell].mean()),
        potential={
            k: dict(
                missing=int((cell & (old == 0) & (v > 0)).sum()),
                first=int((cell & (old == 0) & (v == 1)).sum()),
                rank_credit=float(v[cell & (old == 0)].sum()),
            )
            for k, v in new.items()
        },
        change={
            k: dict(
                delta=float((v - old)[cell].mean()),
                gain=float(np.maximum(v - old, 0)[cell].sum()),
                loss=float(np.maximum(old - v, 0)[cell].sum()),
                first=int(((v == 1) & (old < 1) & cell).sum()),
                lost=int(((v < 1) & (old == 1) & cell).sum()),
                paid=int(((v > 0) & (old == 0) & cell).sum()),
                evicted=int(((v == 0) & (old > 0) & cell).sum()),
            )
            for k, v in values.items()
        },
    )


def run(role, doc):
    db, _, _ = issue.stage.exposure("balanced", role)
    x = vars(issue.io.load(issue.ROOT / f"{role}.npz", doc["payload"]))
    require(doc["owners"] == sha(db.owners), "wrong exposure")
    _, truth, _, _, skeleton = judge.labels.receivers(role)
    family, cells, controls = axes(role, db.owners, truth, db)
    if role == "prospective":
        other, support, prices = issue.stage.exposure("duplex", role)
        require(np.array_equal(other.owners, db.owners), "different comparison order")
        target, _ = judge.target(other, support, skeleton, truth)
        for name, price in (("catalogue", prices.db), ("joint", prices.external)):
            top = np.argsort(-price, axis=1, kind="stable")[:, :25]
            hit = np.take_along_axis(target & np.isfinite(price), top, axis=1)
            require(np.array_equal(hit, x[name] == truth[:, None]), "unstable benchmark")
    offers = {k: x[k] for k in issue.SOURCES}
    outputs = {}
    for name in doc["bases"]:
        old = credit(x[name], truth)
        changed = ~np.isclose(old, controls[name], atol=1e-8, rtol=0)
        if role == "history":
            require(not changed.any(), "control mismatch")
        values = {
            k.removeprefix(name + "_"): credit(v, truth) for k, v in x.items() if k.startswith(name + "_")
        }
        points, ci = bootstrap.compare(
            role,
            family,
            cells,
            {k: dict(rr=v) for k, v in dict(base=old, **values).items()},
            [(k, "base") for k in values],
        )
        groups = dict(cells, empty=x[name][:, 0] == b"", short=x[name][:, -1] == b"")
        stats = {k: detail(m, old, values, offers, truth) for k, m in groups.items() if m.any()}
        print(name, points, ci["c_double - base"], int(changed.sum()), flush=True)
        outputs[name] = dict(
            points=points,
            ci=ci,
            groups=stats,
            changed=int(changed.sum()),
            stable_shift=float((old - controls[name]).mean()),
        )
    return outputs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pin")
    pin = p.parse_args().pin
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = read_receipt(issue.ROOT / "receipt.json", pin)
        require(
            doc["program"] == digest(issue.__file__) and doc["sources"] == issue.stage.SETS, "changed issue"
        )
        results = {role: run(role, doc["reports"][role]) for role in issue.io.ROLES}
        issue.io.publish(issue.ROOT / "grade.json", scope, program=digest(__file__), pin=pin, results=results)
