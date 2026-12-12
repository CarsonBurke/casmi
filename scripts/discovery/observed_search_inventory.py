"""Analytic workload census. Does not evaluate formula or structure accuracy."""

import json

import numpy as np

from casmi import chem, usage
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_chemistry as arms
from scripts.discovery import observed_search_training as training
from scripts.discovery.refit_model_data import require

PIN = "21577dc7da77c61a15323bc5154cac4c9d04be7fe6a156a0849bb693f501ae4d"


def count(batch, grid, owner, group):
    counts = grid.formula[group].astype(np.int64)
    n = len(batch.owners)
    peaks = np.diff(batch.peak_off)
    scans = np.repeat(np.arange(n), np.diff(batch.owner_offsets))
    product = states = visits = 0
    high = 0
    for k in np.unique(batch.adduct_id):
        ion = chem.parse_adduct(batch._vocab[k])
        keep = batch.adduct_id == k
        axis = np.bincount(scans[keep], minlength=n)[owner]
        length = np.bincount(scans[keep], weights=peaks[keep], minlength=n)[owner]
        active = np.flatnonzero(axis)
        m = counts[active] * ion.n_mol + chem.formula_vector(dict(ion.delta))
        size = np.maximum(1, m[:, 2:] + 1).prod(1)
        states += int(axis[active] @ size)
        product += int(length[active].sum())
        visits += int(length[active] @ size)
        high = max(high, int(size.max(initial=0)))
    return dict(
        owners=n,
        scans=len(batch),
        peaks=len(batch.mz),
        positions=len(owner),
        pairs=product,
        states=states,
        lookups=visits,
        max_high=high,
        max_branches=int(np.bincount(owner).max()),
        max_ch=[int(counts[:, k].max()) for k in (0, 1)],
        max_pmz=float(batch.precursor_mz.max()),
    )


def main():
    path = arms.ROOT / "work.json"
    require(not path.exists(), "census exists")
    with usage.Scope() as scope:
        grid = obs.catalogue()
        cells = {}
        for role in arms.PINS:
            x, batch = arms.load(role, "all", PIN, batch=True)
            require((x.counts > 0).all(), "unexpected empty owner")
            cells[role] = count(batch, grid, x.routes.owner, x.routes.group)
            print(role, cells[role], flush=True)
        fit = {}
        for batch, _ in training.blocks():
            owner, group = training.declared(batch, grid)
            row = count(batch, grid, owner, group)
            for name, x in row.items():
                if name.startswith("max_"):
                    fit[name] = np.maximum(fit.get(name, 0), x).tolist()
                else:
                    fit[name] = fit.get(name, 0) + x
        cells["fit"] = fit
        print("fit", fit, usage.process(), scope.report(), flush=True)
        doc = dict(cells=cells, usage=usage.process(), scope=scope.report())
        with path.open("x") as f:
            json.dump(doc, f, indent=2)


if __name__ == "__main__":
    main()
