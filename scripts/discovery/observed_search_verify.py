"""A FIT-only absence diagnostic, then independent raw projection verification."""

import json

import numpy as np

from casmi import chem, usage
from scripts.discovery import observed_search_chemistry as arms
from scripts.discovery import observed_search_data as data
from scripts.discovery import observed_search_training as training


def audit(unknown):
    missing = []
    start = 0
    for batch, vectors in training.blocks():
        for i in unknown[(start <= unknown) & (unknown < start + len(vectors))] - start:
            mass = vectors[i].astype(np.float64) @ chem.ELEMENT_MASSES
            s = []
            for j in range(batch.owner_offsets[i], batch.owner_offsets[i + 1]):
                name = batch._vocab[batch.adduct_id[j]]
                ion = chem.parse_adduct(name)
                mz = batch.precursor_mz[j]
                calc = ion.ion_mz(mass)
                neutral = ion.neutral_mass(mz)
                s.append(
                    dict(
                        adduct=name,
                        observed=float(mz),
                        expected=float(calc),
                        ion=float(1e6 * (mz - calc) / calc),
                        neutral=float(1e6 * (neutral - mass) / neutral),
                        mda=float((neutral - mass) * 1e3),
                    )
                )
            missing.append(s)
        start += len(vectors)
        if len(missing) == len(unknown):
            break
    return missing


def main():
    with usage.Scope() as scope:
        x = data.fit()
        unknown = np.flatnonzero(x.target < 0)
        del x
        missing = audit(unknown)
        verified = {
            role: {arm: [len(row.counts), len(row.visible)] for arm, row in data.raw(role)}
            for role in arms.PINS
        }
        doc = dict(pins=data.PINS, missing=missing, raw=verified, usage=usage.process(), scope=scope.report())
        with (arms.ROOT / "verified.json").open("x") as out:
            json.dump(doc, out, allow_nan=False, indent=2)
        print(doc, flush=True)


if __name__ == "__main__":
    main()
