"""Charge signs and measured centers, after observing metadata and before a fit."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import chem, usage
from scripts.discovery import observed_search_regime as review
from scripts.discovery import observed_search_regime_context as context
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def verify(names):
    table = {}
    for name in names:
        ion = chem.parse_adduct(name)
        neutral = np.array([100.0, 314.159265, 630.0, 960.01])
        atom = chem.formula_vector(dict(ion.delta)).astype(float) @ chem.ELEMENT_MASSES
        values = (neutral * ion.n_mol + atom - ion.charge * chem.ELECTRON) / abs(ion.charge)
        require(
            np.allclose(values, ion.ion_mz(neutral), atol=1.0e-11, rtol=0)
            and np.allclose(ion.neutral_mass(values), neutral, atol=1.0e-11, rtol=0),
            "wrong carrier mass",
        )
        table[name] = dict(charge=ion.charge, delta=ion.delta_mass, offset=float(values[0] - neutral[0]))
    return table


def describe(x, m, err, sign):
    present = x.values[m, 2] > 0
    result = dict(
        n=int(m.sum()),
        present=int(present.sum()),
        parent=review.quantiles(x.mz[m]),
        metadata_minus_apex_mda=review.quantiles(-x.values[m, 3][present] * 1000),
    )
    if err is None:
        return result

    e = err[m]
    active = sign[m] * chem.ELECTRON
    valid = x.mz[m]

    def measure(d):
        return dict(
            mda=review.quantiles(d * 1.0e3),
            absolute_mda=review.quantiles(np.abs(d) * 1.0e3),
            sub_ppm=int((np.abs(d) / valid < 1.0e-6).sum()),
            near=int((np.abs(d) < 0.00005).sum()),
        )

    result.update(
        nominal=measure(e),
        omit=measure(e - active),
        double=measure(e + active),
        always_plus=measure(e - chem.ELECTRON),
        fixedppm=measure(e - valid * 1.75e-6),
        apex_mda=review.quantiles((e + x.values[m, 3])[present] * 1.0e3),
    )
    return result


def assess(role, pin, grid, known):
    names = context.inverse_live.adducts()
    x = context.load(pin, role)
    q = x.owner
    sign = np.array([chem.parse_adduct(n).charge for n in names])[x.adduct]
    cells = dict(all=np.ones(len(x.mz), bool))
    err = None
    valid = np.ones(len(x.mz), bool)
    if role != "test":
        if role == "fit":
            truth = known
            knownq = np.ones(len(known), bool)
        else:
            raw = context.obs.load(role, context.chemistry.PINS[role])
            labels, knownq, truth = review.table(role, raw, grid, known)
            cells.update(
                {
                    k: labels[k][q]
                    for k in (
                        "tims",
                        "heavy550_notwin",
                        "enveda-180",
                        "gnps",
                        "massbank",
                        "enveda-np-examples",
                    )
                    if k in labels
                }
            )
        _, declared, _, _ = review.resolve(x.mz, x.adduct, q, names, truth, knownq)
        valid = declared > 0
        err = x.mz - declared
        approximate = np.abs(err) > 0.00005
        cells["approx"] = approximate
        if "tims" in cells:
            cells["tims_approx"] = cells["tims"] & approximate

    result = {}
    for k, m in cells.items():
        for side, polarity in (("neg", sign < 0), ("pos", sign > 0)):
            scope = m & valid & polarity
            if not scope.any():
                continue
            entry = result[k + "_" + side] = dict(all=describe(x, scope, err, sign))
            for j, subset in (
                ("light", x.mz < 300),
                ("mid", (x.mz >= 300) & (x.mz < 450)),
                ("large", x.mz >= 450),
            ):
                if (scope & subset).any():
                    entry[j] = describe(x, scope & subset, err, sign)
            for a in np.unique(x.adduct[scope]):
                mask = scope & (x.adduct == a)
                entry[names[a]] = describe(x, mask, err, sign)
    return result


def run(pin, scope):
    names = context.inverse_live.adducts()
    table = verify(names)
    grid = context.obs.catalogue()
    fit = review.rel_bank_issue._fit_formula()[1].astype(np.int32)
    roles = {role: assess(role, pin, grid, fit) for role in context.ROLES}
    doc = dict(
        release=pin,
        code=data.digest(__file__),
        roles=roles,
        table=table,
        usage=usage.process(),
        scope=scope.report(),
    )
    out = context.ROOT / "charge.json"
    with out.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
    print(data.digest(out), doc["usage"], doc["scope"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("measurements")
    args = parser.parse_args()
    with usage.Scope() as job:
        run(args.measurements, job)
