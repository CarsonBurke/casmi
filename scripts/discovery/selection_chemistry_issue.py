"""Seal each prior intervention on its own fixed catalogue or catalogue-plus-writer menu."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from scripts.discovery import selection_chemistry_data as assay
from scripts.discovery import selection_chemistry_fit as fit
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = assay.ROOT
SOURCE = "e9e51b40581cf2d5f0c8b85b005c8dad279c0395a80ee0e432517f72c7680db4"
ANCHOR = "3aa41a2e6190bbf25014d8e096fec10f705cc7e8f211b17a4d3987fa7f997388"
WIDTHS = {"catalogue": 128, "writer": 256}
PRIMARY = ("writer.full", "writer.base")
ROLES = assay.prior.ROLES


def observation():
    raw = ROOT / "diagnostic"
    receipt = json.loads(assay.checked(raw / "receipt.json", SOURCE).read_bytes())
    require(receipt["binding"] == fit.bind(), "wrong public contrast")
    z = np.load(assay.checked(raw / "z.npy", receipt["sha"]), allow_pickle=False)
    x, inputs = assay.load(fit.PIN)
    require(z.shape == (len(x["features"]), 2) and np.isfinite(z).all(), "wrong graph scores")
    return x, inputs["stats"]["reports"], z


def price(menu, take, landmarks, gradient, public):
    m = menu["price"]
    direct = menu["id"] >= 0
    use = take >= 0
    banned = assay.prior.observed_search.exclusions("history")
    require(
        np.array_equal(use, np.isfinite(m) & ~np.isin(menu["id"], banned))
        and (take[use] < len(gradient)).all()
        and np.array_equal(landmarks["base"], m),
        "changed public or written support",
    )
    terms = np.zeros_like(m)
    terms[use & direct] = public[menu["id"][use & direct]]
    z = np.zeros((*m.shape, 2), np.float64)
    z[use] = gradient[take[use]]
    # Maintain exactly one formula-only price per composition, including the
    # occasional tail batch whose tensor kernel rounds low bits differently.
    _, first, inv = np.unique(menu["group"][use], return_index=True, return_inverse=True)
    f = z[:, :, 0][use]
    shared = f[first][inv]
    rounding = float(np.max(np.abs(f - shared), initial=0.0))
    z[:, :, 0][use] = shared
    prices = {}
    for name, w in WIDTHS.items():
        sl = (slice(None), slice(None, w))
        out = assay.chem.apply(
            m[sl], menu["group"][sl], use[sl], z[sl], assay.PI, landmarks["tilt"][sl], terms[sl]
        )
        require(tuple(out) == assay.chem.ARMS, "unexpected chemistry controls")
        interventions = dict(base=m[sl], **out)
        for arm, values in interventions.items():
            require(
                np.array_equal(np.isfinite(values), np.isfinite(m[sl]))
                and np.array_equal(values[~use[sl]], m[sl][~use[sl]]),
                "withheld or invalid address changed",
            )
            prices[name + "." + arm] = values
    return prices, terms, rounding


def project():
    x, records, z = observation()
    controls, _ = assay.prior.load(ANCHOR)
    menus = assay.prior.anchors()
    public = assay.prior.sweep.load(assay.prior.early.SWEEP)["public"]
    scores = {}
    details = {}
    reports = {}
    pos = 0
    fitted = x["pairs"][~assay.chem.holdout(x["nominal"])]
    for role in ROLES:
        m = menus[role]
        contract = records[role]
        require(
            all(
                contract[key] == sha(m[name])
                for name, key in (("id", "sid"), ("price", "scores"), ("group", "group"))
            )
            and all(contract[key] == m[key] for key in ("alias", "slot"))
            and contract["owners"] == m["owner"]
            and np.array_equal(controls[role][0], m["group"]),
            "changed physical or written order",
        )
        take = x["take"][pos : pos + len(m["price"])]
        unmatched = ~np.isin(take[:, :128], fitted).any(1)
        require(int((~unmatched).sum()) == contract["owners_overlap"], "changed overlap set")
        y, terms, err = price(m, take, controls[role][1], z, public)
        reports[role] = dict(arms={k: sha(v) for k, v in y.items()}, overlap=sha(unmatched), rounding=err)
        scores[role] = y
        details[role] = (m["group"], take, terms, unmatched)
        pos += len(take)
    require(pos == len(x["take"]), "wrong menu length")
    release = dict(
        schema="casmi.diagnostic.public-prior.v1",
        public=SOURCE,
        anchor=ANCHOR,
        inputs=fit.PIN,
        producer=digest(__file__),
        reports=reports,
        primary=list(PRIMARY),
        allow_promotion=False,
        allow_training=False,
        allow_evaluation=False,
    )
    return scores, details, x["features"], release


def load(pin):
    sealed = json.loads(assay.checked(ROOT / "issue.json", pin).read_bytes())
    scores, details, features, release = project()
    require(sealed["release"] == release, "modified diagnostic")
    return scores, details, features


if __name__ == "__main__":
    with usage.Scope() as scope:
        *_, receipt = project()
    path = ROOT / "issue.json"
    with path.open("x") as f:
        json.dump(
            dict(release=receipt, usage=usage.process(), scope=scope.report()), f, allow_nan=False, indent=2
        )
    print(
        digest(path),
        {k: v["rounding"] for k, v in receipt["reports"].items()},
        usage.process(),
        scope.report(),
    )
