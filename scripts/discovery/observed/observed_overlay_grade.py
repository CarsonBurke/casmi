"""Paired effect of restoring raw chemical neighborhoods at frozen weights."""

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import cleavage_overlay_issue as projection
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_direct_grade as tied
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_transfer_grade as grader
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def affected(pin):
    path = projection.TARGET / "receipt.json"
    require(data.digest(path) == pin, "changed inventory proof")
    doc = json.loads(path.read_bytes())
    key = projection.TARGET / "catalogue.sid.npy"
    require(
        doc["binding"] == projection.binding()
        and data.digest(key) == doc["stats"]["catalogue"]["sid"]["sha"],
        "changed sparse graph IDs",
    )
    return np.load(key, allow_pickle=False)


def classification(mask, old, new):
    require(
        mask.shape == old.shape == new.shape
        and mask.dtype == bool
        and np.isfinite(old).all()
        and np.isfinite(new).all(),
        "different owner or price axes",
    )
    diff = np.abs(new - old)

    def stats(use):
        return dict(
            n=int(use.sum()),
            changed=int(np.count_nonzero(use & (diff > 0))),
            over_one=int(np.count_nonzero(use & (diff > 1))),
            maximum=float(diff[use].max(initial=0.0)),
            mean=float(diff[use].mean()) if use.any() else None,
        )

    return dict(affected=stats(mask), ordinary=stats(~mask))


def report(role, pin, inventory):
    require(role in event.ROLES, "development only")
    trial = event.trial("observed_overlay_table")
    restored, menus, meta = event.prices(trial, direct.HAZARD_FIT, pin)
    old, _, doc = event.prices(event.trial("ion_hazard_issue"), direct.HAZARD_FIT, direct.HAZARD)
    ids = affected(inventory)
    previous = event.ROOT / "ion_hazard_issue" / f"{role}_grade.json"
    require(data.digest(previous) == tied.PREVIOUS[role], "changed original grade")
    reference = json.loads(previous.read_bytes())
    bank, layout, z, base = rank.open_all(role, *judge.closure()[role])
    del z
    require(
        meta["reports"][role]["owners"] == doc["reports"][role]["owners"] == data.sha(bank.ids)
        and meta["reports"][role]["rows"] == doc["reports"][role]["rows"],
        "crossed raw axes",
    )
    labels = judge.labels(bank, layout, base)
    del bank, layout
    require(
        reference["truth"] == data.sha(labels.truth_key) and reference["family"] == data.sha(labels.family),
        "changed targets",
    )
    rows = {}
    audit = {}
    details = {}
    contrasts = []
    for base in event.BASES:
        menu = menus[role][base if base in event.POLICIES else "late"]
        mask = np.isin(menu.sid, ids, kind="sort")
        slot = grader.target_slots(menu, labels)
        live = slot < menu.sid.shape[1]
        a = mask[np.arange(len(live)), np.minimum(slot, menu.sid.shape[1] - 1)] & live
        strata = dict(labels.cells, affected_owner=mask.any(1), affected_answer=a, ordinary_answer=live & ~a)
        for name in event.arms(trial):
            key = base + "." + name
            previous = old[role][base][name]
            new = restored[role][base][name]
            audit[key] = classification(mask, previous, new)
            judged = common.outcomes({"paired": previous, "native": new}, menu, slot)
            rows[key] = judged["paired"]["rr"]
            rows[key + ".native"] = judged["native"]["rr"]
            contrasts.append((key + ".native", key))
            changed = (previous != new).any(1)
            selected = dict(strata, changed=changed) if name == "environment" else {"all": strata["all"]}
            details[key] = {k: common.summarize(judged, v) for k, v in selected.items() if v.any()}
    points, ci = common.intervals(role, labels.family, labels.cells, rows, contrasts)
    require(
        all(abs(reference["prices"][b] - points[b]) < 1e-12 for a, b in contrasts), "wrong paired controls"
    )
    return dict(
        role=role,
        pin=pin,
        inventory=inventory,
        controls=tied.PREVIOUS[role],
        truth=reference["truth"],
        owners=reference["owners"],
        family=reference["family"],
        prices=points,
        contrasts=ci,
        audit=audit,
        details=details,
        draws=8192,
        grader=data.digest(__file__),
        allow_promotion=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pin")
    p.add_argument("inventory")
    p.add_argument("role", choices=event.ROLES)
    args = p.parse_args()
    with usage.Scope() as scope:
        result = report(args.role, args.pin, args.inventory)
    result.update(scope=scope.report(), usage=usage.process())
    out = event.ROOT / "observed_overlay_table" / f"{args.role}_grade.json"
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(data.digest(out), result["usage"], result["scope"])
    for base in event.BASES:
        key = base + ".environment"
        print(
            base,
            result["prices"][key + ".native"],
            result["contrasts"][key + ".native - " + key],
            result["audit"][key],
        )
