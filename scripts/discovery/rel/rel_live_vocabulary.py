"""Compute a role-isolated FIT mask for the reader's categorical parameters."""

import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from scripts.discovery import rel_ions
from scripts.discovery.refit_model_data import digest, require

PATH = Path("data/tmp/discovery_rel_live_20261212/fit-vocabulary.json")
WIDTH = 2048


def masks(ions):
    mass = np.zeros((2, WIDTH), bool)
    adduct = np.zeros(rel_ions.ADDUCTS, bool)
    for first in range(0, len(ions.values), 2048):
        sl = slice(first, first + 2048)
        v = ions.values[sl][ions.valid[sl]]
        ids = np.rint(v[:, :2]).astype(np.int32) % WIDTH
        exact = torch.from_numpy(v[:, :2]).round().long().remainder(WIDTH)
        require(
            np.array_equal(exact.numpy(), ids)
            and (v[:, 3] > 0).all()
            and ((v[:, 6] >= 0) & (v[:, 6] < rel_ions.ADDUCTS)).all()
            and np.array_equal(v[:, 6].astype(np.int32), v[:, 6]),
            "invalid lookup or rounding",
        )
        mass[0, ids[:, 0]] = True
        mass[1, ids[:, 1]] = True
        adduct[v[:, 6].astype(np.int32)] = True
    return dict(mz=mass[0], loss=mass[1], adduct=adduct)


def main():
    with usage.Scope() as scope:
        supported = masks(rel_ions.load_fit())
        counts = [int(x.sum()) for x in supported.values()]
        require(counts == [830, 960, 16], "signature mismatch")
    doc = dict(
        role="fit",
        ions=rel_ions.FIT,
        loader=digest(rel_ions.__file__),
        issuer=digest(__file__),
        width=WIDTH,
        supported={k: np.flatnonzero(v).tolist() for k, v in supported.items()},
        usage=usage.process(),
        scope=scope.report(),
    )
    with PATH.open("x") as f:
        json.dump(doc, f, allow_nan=False)
    print(digest(PATH), counts, np.flatnonzero(~supported["adduct"]), doc["usage"], doc["scope"])


if __name__ == "__main__":
    main()
