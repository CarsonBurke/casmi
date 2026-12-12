"""Inventory-conditioned, family-excluded TRAIN diagnostic. No candidate seeds."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np

from casmi import usage
from casmi.chem import ELEMENTS
from scripts.discovery import panel_nested, panel_targets, refit_structure

PLAN = "a635b0832480ca9054a0f75e5356bd12b99860e37757a28659e9767e94f083b0"
FORMULAS = "73a914f256f883e4a37cfead018570a40784c17dfb6def3f520c51fa734bbc79"
SPECTRA = "1749ccdc3289b2d3fb28036f78e7ce365a465101e45be1805e0aa1fc659ef611"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def eligible(f, hi=7):
    require(ELEMENTS[:4] == ("C", "H", "N", "O"), "wrong element order")
    require(
        f.ndim == 2 and f.shape[1] == len(ELEMENTS) and f.dtype.kind in "iu" and np.all(f >= 0),
        "invalid formulas",
    )
    n = f[:, (0, 2, 3)].sum(1)
    return (n >= 3) & (n <= hi) & ~np.any(f[:, 4:], axis=1)


@dataclass(frozen=True, slots=True)
class Role:
    idx: np.ndarray
    formulas: np.ndarray

    @property
    def inventory(self):
        return tuple(tuple(map(int, row)) for row in self.formulas)


def split(plan, targets, *, train_hi=7, query_hi=7):
    """Graph labels stay in their own projection. Return only formula and owner index."""
    require(plan.sha256 == PLAN, "wrong TRAIN plan")
    pack = refit_structure.load(FORMULAS)
    require(np.array_equal(pack.owners, targets.owners), "unaligned targets")
    tr = targets.teacher(plan, (0,))
    fit = pack.for_fit(plan.fit_rows((0,)), teacher=(0,))
    q = targets.indices(np.unique(plan.rows(0)[:, 1]))
    require(
        np.array_equal(tr, np.flatnonzero(targets.fold != 0))
        and np.array_equal(q, np.flatnonzero(targets.fold == 0))
        and np.array_equal(targets.owners[tr], fit.owners)
        and not np.intersect1d(targets.family[tr], targets.family[q]).size,
        "unsafe training or receiving role",
    )

    def take(idx, formulas, hi):
        keep = eligible(formulas, hi)
        return Role(idx[keep], formulas[keep, :4].astype(np.int64))

    return take(tr, fit.formula, train_hi), take(q, pack.formula[q], query_hi)


def counts(role, targets):
    size = role.formulas[:, (0, 2, 3)].sum(1)
    return dict(
        owners=len(size),
        families=len(np.unique(targets.family[role.idx])),
        formulas=len(set(role.inventory)),
        n3_to_n7=np.bincount(size, minlength=8)[3:8].tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("count", "inventory"))
    args = parser.parse_args()
    plan, targets = panel_nested.Plan(), panel_targets.load()
    hi = 18 if args.action == "inventory" else 7
    fit, query = split(plan, targets, train_hi=hi, query_hi=hi)
    if args.action == "count":
        print(
            json.dumps(
                dict(
                    fit=counts(fit, targets),
                    query=counts(query, targets),
                    total_formulas=len(set(query.inventory + fit.inventory)),
                    distinct_new=len(set(query.inventory) - set(fit.inventory)),
                    plan=plan.sha256,
                    targets=targets.sha256,
                    formulas=FORMULAS,
                )
            )
        )
    if args.action == "inventory":
        for role in (fit, query):
            c, h, n, o = role.formulas.T
            print("owners, inventories, dbe 0,1,2,3,4,5,6+")
            for i in range(7, 19):
                v = c + n + o == i
                d = 2 + 2 * c + n - h
                print(
                    i,
                    int(v.sum()),
                    len(np.unique(role.formulas[v], axis=0)),
                    np.bincount((d[v] // 2).clip(0, 6), minlength=7).tolist(),
                )
    print(usage.process())


if __name__ == "__main__":
    main()
