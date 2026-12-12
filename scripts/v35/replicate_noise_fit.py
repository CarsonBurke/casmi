"""Estimate recurring-ion variance on folds 1–3 and calibrate decisions on fold 4."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v33 import issue_physical
from scripts.v33 import response_energies_inputs as data
from scripts.v33 import response_energies_model as model
from scripts.v33 import response_energies_series as pack
from scripts.v35 import replicate_noise as noise

ROOT = Path("data/tmp/v35_replicate_noise_20261211")
FIT = "1ad91f7ff24f8cc4afd88d4b4dcd3523cacb791686eada841cbcb977e67cacf0"
HELD = "c61b733316f7a6f5d563b503ec908af22b6a5674200ec3e3706088a6986ade82"
INTERNAL = "d78ff43b3db91fe8fd6a77982b9488cdef6c2eaaac9da475888070c587d228b7"
SEAL = "e69e02ea5be4e34792b1bb5063928f3be6a12169866bee5833d7b810e59333ce"
PROJECTIONS = {
    "fit": "565b7be2b1dae1bd7aabac934e1e054e6cab246c4663859906c3b0d9eff1528a",
    "held": "edf785996dfa35d9414bdbe7d8bab2362ece4c98add5a220cba2cd4d2e00632a",
}


def prefit():
    manifest = json.loads(data.checked(data.TARGET / "internal.json", INTERNAL).read_bytes())
    require(
        manifest["cohort"] == FIT
        and manifest["evaluation_fold"] == 4
        and manifest["projection"] == PROJECTIONS["fit"]
        and manifest["seal"] == SEAL,
        "changed calibration split",
    )
    for path, sha in manifest["sources"].items():
        data.checked(Path(path), sha)
    return manifest


def inputs(role):
    args = SimpleNamespace(
        role=role,
        cohort=FIT if role == "fit" else HELD,
        seal=None if role == "fit" else SEAL,
        projection=PROJECTIONS[role],
    )
    table = data.cohort(args)
    return pack.arrange(table), pack.original(table), pack.addition(args, table)


def select(series, folds):
    keep = series.groups["selected"].to_numpy() & np.isin(series.groups["fold"].to_numpy(), folds)
    return series.groups.filter(keep), np.flatnonzero(np.repeat(keep, 2))


def rows(series, which):
    sizes = np.diff(series.off)[which]
    bounds = np.r_[0, sizes.cumsum()]
    ix = np.arange(bounds[-1]) + np.repeat(series.off[which] - bounds[:-1], sizes)
    require(np.array_equal(series.index[ix] % 2, np.repeat(which % 2, sizes)), "changed side or setting")
    return ix, bounds


def recurring(series, old, new, which):
    eligible = which[np.diff(series.off)[which] >= 2]
    pieces = []
    for start in range(0, len(eligible), 384):
        owners = eligible[start : start + 384]
        idx, bounds = rows(series, owners)
        obs, _, off, mz = pack.take(old, new, series.index[idx])
        ce = series.ce[idx].astype(float)
        means = ce.sum(1) / (ce > 0).sum(1)
        links = model.links(mz, off, bounds, means)
        scan = np.repeat(np.arange(len(idx)), np.diff(off))
        require(
            np.isfinite(means).all()
            and (means > 0).all()
            and (scan[links[:, 1]] >= bounds[links[:, 0]]).all()
            and (scan[links[:, 2]] < bounds[links[:, 0] + 1]).all(),
            "cross-channel link",
        )
        pieces.append(noise.recurrence(obs, scan, owners % 2, links))
    return tuple(np.concatenate(a) for a in zip(*pieces, strict=True))


def evidence(obs, g, off, anchor, variance):
    lengths = issue_physical._check_observations(obs, g, off)
    cols = issue_physical._reduce(obs, g, lengths)
    f = model.predict(anchor, anchor["names"], np.column_stack([cols[k] for k in anchor["names"]]))
    z = noise.scores(obs, off, variance)
    return np.column_stack((f, *(v for k in noise.ARMS for v in z[k])))


def extract(series, old, new, ids, anchor, variance):
    chunks = []
    for start in range(0, len(ids), 1536):
        obs, g, off, _ = pack.take(old, new, series.index[ids[start : start + 1536]])
        chunks.append(evidence(obs, g, off, anchor, variance))
    return np.vstack(chunks)


def designs(x):
    require(x.shape[1] == 10 and np.isfinite(x).all(), "invalid competition terms")
    features = {"scaled": noise.design(x[:, 0])}
    for i, k in enumerate(noise.ARMS):
        features[k] = noise.design(x[:, 0], x[:, 1 + 3 * i : 4 + 3 * i].T)
    return features


def run():
    check = prefit()
    anchor = check["fit"]["anchor"]
    series, old, new = inputs("fit")
    train, which = select(series, [1, 2, 3])
    calibration, q = select(series, [4])
    require(
        set(train["fold"]) == {1, 2, 3}
        and set(calibration["fold"]) == {4}
        and len(train) + len(calibration) == 13639
        and not set(train["component"]).intersection(calibration["component"]),
        "contaminated split",
    )
    phi, outcomes = recurring(series, old, new, which)
    variance = noise.fit(phi, outcomes)
    report = noise.report(phi, outcomes, variance)
    del phi, outcomes
    idx, _ = rows(series, q)
    selected = idx[series.selected[idx]]
    require(len(selected) == len(q), "not one anchor per acquisition")
    x = extract(series, old, new, selected, anchor, variance)
    with np.load(
        data.checked(data.TARGET / "internal.npz", check["margins"]), allow_pickle=False
    ) as internal:
        require(
            np.array_equal(internal["pair"], calibration["pair"].to_numpy())
            and np.allclose(x[:, 0], internal["anchor"].ravel(), atol=1e-11, rtol=0),
            "precomputed calibration anchor changed",
        )
    sign = np.tile([1.0, -1.0], len(calibration))
    weight = np.repeat(np.where(calibration["similarity"].to_numpy() >= 0.5, 4.0, 1.0), 2)
    arms = {k: model.calibrate(names, features, sign, weight) for k, (names, features) in designs(x).items()}
    return dict(
        schema="casmi.v35.replicate-noise.v1",
        code=data.sha(__file__),
        noise=data.sha(noise.__file__),
        reducer=data.sha(issue_physical.__file__),
        source=INTERNAL,
        anchor=anchor,
        variance=variance,
        moments=report,
        fit_pairs=len(train),
        calibration_pairs=len(calibration),
        arms=arms,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with Scope() as scope:
        result = run()
    result.update(usage=process(), scope=scope.report())
    ROOT.mkdir(exist_ok=False)
    path = ROOT / "frozen.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(
        json.dumps(
            {"sha": data.sha(path), **{k: v for k, v in result.items() if k not in ("anchor", "scope")}}
        )
    )
