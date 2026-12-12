"""Joint measured owner and formula lookup for generated and catalogue rows."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import observed_search_absent_release as signed
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_universal_composition_20261212")
issue = signed.issue
model = issue.model
ROLES = ("history", "prospective")


@dataclass(slots=True)
class Evidence:
    mass: np.ndarray
    compact: np.ndarray
    count: np.ndarray
    present: np.ndarray
    catalogue: np.ndarray

    @property
    def covered(self):
        return self.present | self.catalogue


@njit(cache=True)
def _locate(offsets, order, sorted_keys, owners, keys):
    positions = np.full(len(keys), -1, np.int64)
    for j in range(len(keys)):
        i = owners[j]
        a = offsets[i]
        b = offsets[i + 1]
        slot = a + np.searchsorted(sorted_keys[a:b], keys[j])
        if slot < b and sorted_keys[slot] == keys[j]:
            positions[j] = order[slot]
    return positions


def index(off, keys):
    require(off[0] == 0 and off[-1] == len(keys) and np.all(np.diff(off) >= 0), "invalid address axis")
    order = np.empty(len(keys), np.int32)
    for a, b in zip(off[:-1], off[1:], strict=True):
        order[a:b] = a + np.argsort(keys[a:b])
    sorted_keys = keys[order]
    duplicate = np.r_[False, sorted_keys[1:] == sorted_keys[:-1]] if len(keys) else np.empty(0, bool)
    duplicate[off[:-1][np.diff(off) > 0]] = False
    require(not duplicate.any(), "ambiguous composition address")
    return off, order, sorted_keys


@dataclass(slots=True)
class Table:
    ids: np.ndarray
    grid: object
    observed: object
    generated: tuple
    catalogue: tuple
    frames: dict
    records: np.ndarray
    calibrated: np.ndarray
    weights: np.ndarray

    def lookup(self, owner, formula):
        owner = np.asarray(owner)
        formula = np.asarray(formula)
        require(
            owner.ndim == 1
            and formula.shape == (len(owner), 16)
            and owner.dtype.kind in "iu"
            and formula.dtype.kind in "iu"
            and (owner >= 0).all()
            and (owner < len(self.ids)).all()
            and (formula >= 0).all()
            and (formula < 2**31).all(),
            "bad lookup axes",
        )
        owner = np.ascontiguousarray(owner, dtype=np.int64)
        keys = model.law.signature(np.ascontiguousarray(formula, dtype=np.int32))
        match = _locate(*self.generated, owner, keys)
        idx = _locate(*self.catalogue, owner, keys)
        ok = match >= 0
        found = idx >= 0
        live = found & self.observed.active[idx.clip(min=0)]
        z = np.zeros(len(keys), np.float64)
        mass = z.copy()
        count = np.zeros(len(keys), np.int32)
        if ok.any():
            j = match[ok]
            observed = self.records[j]
            require(
                np.array_equal(model.decode(observed, self.grid.formula), formula[ok]),
                "other generated target",
            )
            mass[ok] = observed["score"]
            z[ok] = self.frames["delta"][j]
            count[ok] = self.frames["counts"][j, 0]
        if found.any():
            j = idx[found]
            require(
                np.array_equal(self.grid.formula[self.observed.group[j]], formula[found]),
                "other measured target",
            )
            # Check the two independent mass integrations for every overlapping placement.
            both = ok & live
            reference = self.observed.evidence[idx[both]]
            require(np.allclose(mass[both], reference, rtol=2e-7, atol=2e-7), "different carrier priors")
            only = live & ~ok
            if only.any():
                j = idx[only]
                mass[only] = self.observed.evidence[j].astype(np.float32)
                z[only] = model.field.transport(self.calibrated[j][:, model.field.COLUMNS], self.weights)
        return Evidence(mass, z, count, ok, live)


def load(role):
    require(role in ROLES, "unapproved role")
    obs = issue.prior.observation
    raw = obs.obs.load(role, obs.chemistry.PINS[role])
    grid = obs.obs.catalogue()
    x, records, _ = issue.load(signed.PINS[role], role)
    calibrated, _, meta = issue.prior.load(issue.fit.source.FULL, role)
    require(
        np.array_equal(x["source"], np.arange(len(raw.ids)))
        and data.sha(raw.routes.group) == meta["groups"]
        and data.sha(np.diff(raw.routes.offsets).astype(np.int32)) == meta["counts"],
        "misaligned measured role",
    )
    signatures = model.law.signature(grid.formula)
    code = records["code"]
    generated = signatures[code // model.N_SHIFT] + model.law.DELTA_HASH[code % model.N_SHIFT]
    return Table(
        raw.ids,
        grid,
        raw.routes,
        index(x["off"], generated),
        index(raw.routes.offsets, signatures[raw.routes.group]),
        x,
        records,
        calibrated,
        issue.fit.load(issue.HEAD)[0],
    )


def audit(role):
    table = load(role)
    plan = issue.archive.load(issue.PLANS[role], role)[1]
    owner = np.repeat(np.arange(len(table.ids)), np.diff(plan["target_off"]))
    target = table.lookup(owner, plan["formula"])
    price = target.mass + target.compact + np.log(target.count.astype(float))
    require(
        target.present.all() and np.array_equal(price, signed.prices(role, plan)),
        "changed target prices",
    )
    r = table.observed
    n = both = 0
    for block in issue.windows(r.offsets):
        sl = slice(r.offsets[block.start], r.offsets[block.stop])
        states = table.lookup(r.owner[sl], table.grid.formula[r.group[sl]])
        require(np.array_equal(states.catalogue, r.active[sl]), "different indexed support")
        keep = states.catalogue
        expected = model.field.transport(table.calibrated[sl][:, model.field.COLUMNS], table.weights)
        require(np.array_equal(states.compact[keep], expected[keep]), "other signed likelihood")
        n += int(keep.sum())
        both += int((keep & states.present).sum())
    return dict(
        n=len(table.ids),
        formulas=n,
        generated_in_catalogue=int(target.catalogue.sum()),
        addressed=len(owner),
        catalogue_in_generated=both,
        sha=data.sha(price),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        reports = {role: audit(role) for role in ROLES}
        doc = dict(
            reports=reports,
            code=data.digest(__file__),
            source=signed.PINS,
            usage=usage.process(),
            scope=scope.report(),
        )
    ROOT.mkdir(parents=True, exist_ok=True)
    p = ROOT / "lookup.json"
    with p.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(reports, data.digest(p), doc["usage"], doc["scope"])
