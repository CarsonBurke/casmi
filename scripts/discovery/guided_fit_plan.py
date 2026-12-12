"""Blind composition neighbourhoods at each possible single-deletion leading anchor."""

from pathlib import Path

import numpy as np

from casmi import chem, usage
from scripts.discovery import refit_catalogue_build as cat
from scripts.discovery import rival_mask as blind
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_guided_fit_20261212")
PLAN = "78dcc93975ae6947d789cb4982d8181efb534861f55b544a7117ea6fd1888963"
LAWS = ("same", "CH2", "O", "H2", "-H2", "CH2O", "C2H2O")


def groups(target, key, index, formula):
    shifts = np.stack(
        [
            chem.formula_vector({} if x == "same" else chem.parse_formula(x.strip("-")))
            * (-1 if x.startswith("-") else 1)
            for x in LAWS
        ]
    )
    wanted = (formula[target].astype(np.int16)[..., None, :] - shifts).reshape(-1, shifts.shape[1])
    k = cat.formula_keys(wanted)
    at = np.minimum(np.searchsorted(key, k), len(key) - 1)
    valid = (k == key[at]) & (wanted == formula[index[at]]).all(1)
    return np.where(valid, index[at], -1).astype(np.int32).reshape(*target.shape, len(shifts))


def issue(scope):
    plan = blind.load(PLAN)
    key, index, formula, off, rep = map(
        cat._read, ["formula_key", "formula_group", "group_formula", "group_off", "group_rep"]
    )
    ref = plan.sid[:, :2].copy()
    target = np.searchsorted(off, ref, side="right") - 1
    require(
        (ref >= off[target]).all() and (ref < off[target] + rep[target]).all(),
        "outside representative prefix",
    )
    g = groups(target, key, index, formula)
    require(np.array_equal(g[:, :, 0], target), "bad anchor formula")
    size = np.where(g >= 0, rep[g], 0)
    survey = {}
    for j, k in enumerate(LAWS):
        a = size[..., j]
        survey[k] = dict(
            first=int(a[:, 0].sum()),
            both=int(a.sum()),
            present=int((a > 0).sum()),
            p=np.percentile(a, [50, 90, 99, 100]).tolist(),
        )
    footprint = int(rep[np.unique(g[g >= 0])].sum())
    print(survey, footprint, flush=True)
    payload = blind.io.save(ROOT / "plan.npz", ref=ref, groups=g)
    blind.io.publish(
        ROOT / "plan.json",
        scope,
        program=digest(__file__),
        upstream=PLAN,
        payload=payload,
        pins=cat.PINS,
        survey=survey,
        footprint=footprint,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
