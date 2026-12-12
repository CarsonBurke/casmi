"""Precompute intervention digests on two previously exposed, observed products releases."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import observed_conditional_cleavage_grade as activation
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as physical
from scripts.discovery import observed_issue as source
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release as previous
from scripts.discovery import observed_physical_resolve as resolved
from scripts.discovery import observed_residual_grade as chemical
from scripts.discovery import observed_transfer as transfer
from scripts.discovery import prospective_cap as cap
from scripts.discovery import prospective_native_calibration as control
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery.prospective_frame import require, sha

ROOT = control.ROOT
ROLES = ("history", "prospective")
BRANCHES = {"posterior": activation, "chemistry": chemical}
SOURCES = ("native", "fingerprint", "learned", "public", "graph")
SCALES = {"zero": 0.0, "half": 0.5, "extra": 1.5}
digest = activation.data.sha


class FixedGroups:
    """Keep total score mass fixed in each owner-specific composition segment."""

    def __init__(self, groups, prices):
        require(
            groups.shape == prices.shape and np.isfinite(prices).all() and not prices[groups < 0].any(),
            "malformed prices",
        )
        self.prices = prices
        self.r, self.c, self.starts = transfer._groups(groups)
        self.length = np.diff(np.r_[self.starts, len(self.r)])
        self.mass = np.logaddexp.reduceat(prices[self.r, self.c], self.starts)
        self.single = self.starts[self.length == 1]

    def change(self, term, beta):
        y = self.prices.copy()
        values = y[self.r, self.c] + (beta - 1) * term[self.r, self.c]
        amended = np.logaddexp.reduceat(values, self.starts)
        values -= np.repeat(amended - self.mass, self.length)
        values[self.single] = self.prices[self.r[self.single], self.c[self.single]]
        require(
            np.isfinite(values).all()
            and np.allclose(np.logaddexp.reduceat(values, self.starts), self.mass, atol=1e-10, rtol=0),
            "moved a formula",
        )
        y[self.r, self.c] = values
        return y


def variants(groups, prices, terms):
    fixed = FixedGroups(groups, prices)
    for source_name in SOURCES:
        basis = terms[source_name]
        require(
            np.isfinite(basis).all() and basis.shape == prices.shape and not basis[groups < 0].any(),
            "invalid component",
        )
        for strength, scale in SCALES.items():
            yield f"{source_name}.{strength}", fixed.change(basis, scale)
    yield "native.cross", prices - 0.5 * terms["native"]


def composition(m, raw):
    """Authenticate the release-specific inventory convention, including charged variants."""
    require(np.array_equal(m.sid, raw.sid[raw.index]), "wrong physical row")
    keep = m.sid >= 0
    column = m.groups[keep]
    registered = catalogue._read("group_formula")[column]
    whole = raw.whole[raw.index]
    formula = whole[:, :, 8:24]
    require(np.array_equal(registered, formula[keep]), "mismatched elemental inventory")
    charge = whole[:, :, 6].astype(np.int16) - 128
    order, first, starts = transfer._groups(m.groups)
    values = charge[order, first]
    mixed = np.maximum.reduceat(values, starts) != np.minimum.reduceat(values, starts)
    return charge, dict(
        offers=len(column),
        charged=int((values != 0).sum()),
        groups=len(starts),
        varying_charge=int(mixed.sum()),
        owners_with_mixed_charge=int(len(np.unique(order[starts[mixed]]))),
    )


def extract(m, bank, layout, z):
    valid = m.sid >= 0
    r, c = np.nonzero(valid)
    positions = m.positions[r, c]
    j = np.searchsorted(layout.slot, positions, side="right") - 1
    require(
        (positions >= 0).all()
        and (positions < layout.offsets[-1]).all()
        and np.array_equal(layout.owner[j], r)
        and np.array_equal(bank.search.routes.group[layout.routes[j]], m.groups[valid])
        and np.array_equal(bank.sid[layout.starts[j] + positions - layout.slot[j]], m.sid[valid])
        and tuple(source.CHANNELS) == ("native", "fingerprint", "learned")
        and np.array_equal(z[0, positions], m.native[valid]),
        "shifted native positions",
    )
    a, b = z[1, positions], z[2, positions]
    require(np.allclose(z[0, positions], a + b, rtol=1e-6, atol=2e-5), "different native decomposition")
    coeff = float(cap.weights.load_weights()[0])
    parts = {}
    for key, val in (("fingerprint", a), ("learned", b)):
        x = np.zeros_like(m.scores)
        x[valid] = val.astype(float) * coeff
        parts[key] = x
    residual = np.abs(a.astype(float) + b.astype(float) - z[0, positions])
    return parts, dict(coeff=coeff, max_error=float(residual.max()), mean_error=float(residual.mean()))


def supports(role, readers):
    require(role in ROLES, "unreleased role")
    bank, layout, z, _ = readers
    menu, doc = event.products.menus()
    m = menu[role]["products"]
    owners = digest(bank.ids)
    require(doc["reports"][role]["owners"] == owners, "changed owners")
    anchors, cross = {}, []
    for arm, module in BRANCHES.items():
        run = event.trial(module.TRIAL)
        response, report = physical.load(run, module.FIT, module.PIN)
        require(
            report["reports"][role]["owners"] == owners
            and digest(m.sid) == report["reports"][role]["rows"]["products"],
            "changed reader",
        )
        rates = response[role]["products"]
        names = event.arms(run)
        event.physical.validate(rates, m.sid >= 0)
        anchors[arm] = m.scores + rates[names.index(arm)]
        cross.append(rates[names.index("cross")])
    require(np.array_equal(*cross), "different shared physical anchor")
    terms = cap.decompose(SimpleNamespace(role=role, menu=m, base=m.scores))
    del terms["physical"]
    subterms, profile = extract(m, bank, layout, z)
    terms.update(subterms)
    raw = resolved.load(role)["products"].source
    charge, inventory = composition(m, raw)
    return SimpleNamespace(
        prices=anchors,
        terms=terms,
        owners=owners,
        charge=charge,
        menu=m,
        details=dict(agreement=profile, inventory=inventory),
    )


def proof(role, x):
    return dict(
        script=sha(__file__),
        role=role,
        support=previous.PINS[role],
        branches={k: v.PIN for k, v in BRANCHES.items()},
        upstream=cap.early.SWEEP,
        decomposition=sha(cap.__file__),
        binding={k.__name__: sha(k.__file__) for k in (physical, resolved, transfer, control, rank)},
        products=event.products.PRODUCTS,
        components={k: digest(v) for k, v in x.terms.items()},
        charge=digest(x.charge),
        owners=x.owners,
        positions=digest(x.menu.positions),
        groups=digest(x.menu.groups),
        details=x.details,
        **control.BOUNDS,
    )


def issue(role):
    require(role in ROLES, "only exposed projections")
    x = supports(role, rank.open_all(role, *previous.PINS[role]))
    prices = {}
    for arm, anchor in x.prices.items():
        prices[arm] = dict(unchanged=digest(anchor))
        for key, v in variants(x.menu.groups, anchor, x.terms):
            prices[arm][key] = digest(v)
        require(len(prices[arm]) == 17, "wrong intervention count")
    return dict(proof=proof(role, x), prices=prices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    role = parser.parse_args().role
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / (role + "_issue.json")
    require(not path.exists(), "existing issue")
    with usage.Scope() as scope:
        result = issue(role)
    result.update(process=usage.process(), scope=scope.report())
    with path.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(sha(path), result["proof"]["details"], result["process"], result["scope"])
