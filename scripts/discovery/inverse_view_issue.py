"""Freeze the eight fixed-menu posterior comparisons before further outcome joins."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import conditional_view
from scripts.discovery import inverse_view_project as projection
from scripts.discovery import inverse_view_support as support
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PROJECTION = "a19f3c4010cde7c3207a750b87618bd641e8cf659c9051594f414acc176fc8c6"
ROOT = support.ROOT
ROLES = support.ROLES
POLICIES = conditional_view.POLICIES


def binding():
    return dict(
        schema="casmi.inverse.conditional-view.v1",
        projection=PROJECTION,
        support=projection.SUPPORT,
        control=support.CONTROL,
        issuer=data.digest(__file__),
        conditional=data.digest(conditional_view.__file__),
        portable=support.control.PORTABLE,
        roles=list(ROLES),
        policies=list(POLICIES),
        **support.control.BOUNDS,
    )


def _read(path, expected, bound):
    require(
        path.resolve() == path.absolute()
        and not path.stat().st_mode & 0o222
        and len(expected) == 64
        and data.digest(path) == expected,
        "untrusted receipt",
    )
    receipt = json.loads(path.read_bytes())
    require(receipt["binding"] == bound, "changed input scope or implementation")
    return receipt


def _role(m, base, physical, release, parts):
    require(
        release["slots"] == support.control.support(m)
        and release["queries"] == len(m.valid)
        and release["prices"] == m.valid.sum()
        and set(parts) == {"delta", "anchors", "peaks", "tail_power"}
        and parts["delta"].shape == (3, release["prices"])
        and all(parts[k].shape == (len(m.valid),) for k in ("anchors", "peaks", "tail_power"))
        and np.isfinite(parts["delta"]).all()
        and np.array_equal(parts["anchors"], np.minimum(96, parts["peaks"]))
        and np.all((parts["tail_power"] >= 0) & (parts["tail_power"] <= 1)),
        "changed positions or measurements",
    )
    arrays = np.zeros((3, *m.valid.shape), np.float64)
    arrays[:, m.valid] = m.native[m.valid].astype(float) + parts["delta"]
    prices, slope = conditional_view.prices(m.groups, m.native, base, physical, arrays)
    same = parts["tail_power"] == 0
    require(
        tuple(prices) == POLICIES
        and np.isfinite(slope).all()
        and all(
            np.array_equal(prices[s][same], prices["half"][same]) for s in ("anchor", "orthogonal", "shapley")
        ),
        "unknown policy or identical-view drift",
    )
    stats = {k: v for k, v in parts.items() if k != "delta"}
    return (m, prices, dict(**stats, slope=slope))


def _issue():
    support_doc = projection.manifest()
    projection_doc = _read(projection.ROOT / "receipt.json", PROJECTION, projection.binding())
    require(set(projection_doc["files"]) == set(ROLES), "incomplete projection")
    fixed = support.fixed()
    released, reports = {}, {}
    for role, original in support.parents().items():
        path = projection.ROOT / f"{role}.npz"
        require(
            path.absolute() == path.resolve()
            and not path.stat().st_mode & 0o222
            and data.digest(path) == projection_doc["files"][role],
            "changed response or order",
        )
        with np.load(path, allow_pickle=False) as z:
            item = _role(*original, support_doc["reports"][role], dict(z))
        m, prices, stats = item
        releases = {k: support.control.reader.sha(v) for k, v in prices.items()}
        for policy in ("unchanged", "half"):
            require(
                releases[policy] == fixed["reports"][role][f"balanced.like.D.{policy}"]["prices"],
                "failed 40486 control",
            )
        released[role] = item
        reports[role] = dict(prices=releases, stats={k: data.sha(v) for k, v in stats.items()})
    return released, reports


def load(pin):
    doc = _read(ROOT / "issue.json", pin, binding())
    released, reports = _issue()
    require(doc["reports"] == reports, "price identity drift")
    return released, doc


def issue():
    path = ROOT / "issue.json"
    require(bool(PROJECTION) and not path.exists(), "missing projection or existing release")
    with usage.Scope() as scope:
        start = perf_counter()
        _, reports = _issue()
        doc = dict(binding=binding(), reports=reports, seconds=perf_counter() - start)
    doc.update(process=usage.process(), scope=scope.report())
    print(support.save(doc, path), doc["seconds"], doc["process"], doc["scope"])


if __name__ == "__main__":
    issue()
