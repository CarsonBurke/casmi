"""Sensitivity on whole owners whose deposited precursor never matches their composition."""

import numpy as np

from casmi import chem, usage
from scripts.discovery import atom_measurement_deployment as adapter
from scripts.discovery.atom_measurement_deployment_release import PIN
from scripts.discovery.atom_measurement_store import require


def check(x, formula, vocab):
    lengths = np.diff(x.owner_offsets)
    neutral = np.repeat(formula @ chem.ELEMENT_MASSES, lengths)
    shift = (
        np.array([chem.parse_adduct(k).delta_mass for k in vocab])
        - np.array([chem.parse_adduct(k).charge for k in vocab]) * chem.ELECTRON
    )
    error = np.abs(x.pmz - (neutral + shift[x.adduct]) / np.abs(x.charge))
    tolerance = np.maximum(0.002, x.pmz * 1e-5)
    failed = ~np.logical_or.reduceat(error <= tolerance, x.owner_offsets[:-1])
    free = formula[:, chem.ELEMENT_INDEX["N"]] == 0
    require(failed.sum() == 439 and (failed & free).sum() == 125, "changed precursor agreement")
    take = np.repeat(failed, lengths)
    off = np.r_[0, np.cumsum(lengths[failed])[:-1]]
    same = np.zeros(take.sum(), bool)
    opposite = np.zeros_like(same)
    for k in vocab:
        species = chem.parse_adduct(k)
        match = np.abs(species.ion_mz(neutral[take]) - x.pmz[take]) <= tolerance[take]
        same |= match & (species.charge == x.charge[take])
        opposite |= match & (species.charge == -x.charge[take])
    result = {}
    for name, selected in (("full", failed), ("n_free", failed & free)):

        def count(mask, rows=selected[failed]):
            return int(np.logical_or.reduceat(mask, off)[rows].sum())

        result[name] = dict(
            owners=int(selected.sum()),
            within_50=count(error[take] <= 5 * tolerance[take]),
            within_point_one=count(error[take] <= 0.1),
            same=count(same),
            opposite=count(opposite),
            either=count(same | opposite),
        )
    return result


def run():
    x, y = adapter.load()
    require(np.array_equal(x.owners, y.owners) and np.diff(y.indptr).max() == 629, "changed decoder")
    source = adapter.source
    doc = adapter.receipt(source.ROOT, adapter.deployment_release.SHA)
    dt, shape = source.geometry(*doc["geometry"])["formula"]
    size = int(np.prod(shape) * np.dtype(dt).itemsize)
    raw = source.read(source.ROOT / "formula", doc["files"]["formula"], size)
    return check(x, np.frombuffer(raw, dt).reshape(shape), doc["adducts"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    print(PIN, result, scope.report(), usage.process())
