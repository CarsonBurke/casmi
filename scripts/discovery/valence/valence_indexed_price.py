"""Frozen catalogue chemistry interventions on identical source and formula score slots."""

import argparse

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import valence_indexed_fit as fit
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

data = fit.data
stage = data.prior
ARMS = ("db", "external", *fit.FITS, "half", "independent")
PAIRS = tuple((k, "external") for k in ARMS[2:])


def slots(price, groups, delta):
    r, c = np.nonzero(np.isfinite(price))
    keys = r * (int(groups.max()) + 1) + groups[r, c]
    old = price[r, c]
    order = np.lexsort((-old, keys))
    require(np.isfinite(delta[r, c]).all() and (groups[r, c] >= 0).all(), "broken support")
    scores = []
    for arm in ARMS[2:]:
        if arm == "half":
            trial = old + 0.5 * delta[r, c, 0]
        elif arm == "standalone":
            trial = delta[r, c, -1]
        elif arm == "independent":
            trial = old + delta[r, c, -1]
        else:
            trial = old + delta[r, c, fit.FITS.index(arm)]
        shift = np.lexsort((-trial, keys))
        changed = price.copy()
        changed[r[shift], c[shift]] = old[order]
        scores.append(changed)
    return np.stack(scores)


def run(pin):
    receipt = read_receipt(fit.ROOT / "fit.json", pin)
    require(receipt["program"] == digest(fit.__file__) and receipt["controls"] == fit.PIN, "changed fit")
    beta = np.array([receipt["report"][k]["beta"] for k in fit.FITS])
    bundle, _ = fit.load()
    reports = {}
    for system in stage.SETS:
        for role in stage.io.ROLES:
            name = system + "_" + role
            db, _, p = stage.exposure(system, role)
            ids = getattr(bundle, name)
            valid = ids >= 0
            require(
                np.array_equal(valid, db.sid >= 0)
                and np.array_equal(bundle.addresses[ids[valid]], db.sid[valid] * 3 + 2),
                "changed held addresses",
            )
            increments = bundle.features[ids] @ beta.T
            price = slots(p.external[:, :128], p.group[:, :128], increments)
            record = stage.io.save(fit.ROOT / (name + ".npz"), price=price)
            reports[name] = dict(payload=record, control=sha(p.external), owners=sha(db.owners))
    return dict(fit=pin, controls=fit.PIN, reports=reports, arms=ARMS, program=digest(__file__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        stage.io.publish(fit.ROOT / "prices.json", scope, **run(parser.parse_args().pin))
