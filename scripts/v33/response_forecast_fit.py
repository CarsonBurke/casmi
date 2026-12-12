"""Fit the training-only spectral forecast, freeze its signs and grade by component."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import response_forecast as forecast
from scripts.v33 import response_judge as judge

ROOT = Path("data/tmp")
OUT = ROOT / "v33_response_forecast_20261211"
EDIT = "80af1000d9a1f141efaa365179851c1944690b4fe99bb9007f48721942e141e9"
INTENSITY = "983221cf9639eaf9863ef2f41935de1eeb2c096c95ad31522e6de54ee1b0f4a0"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def projection(root, sha, names):
    info = json.loads(checked(root / "receipt.json", sha).read_bytes())
    arrays = {}
    for k in names:
        f = k + ".npy"
        arrays[k] = np.load(checked(root / f, info["files"][f]), mmap_mode="r", allow_pickle=False)
    return arrays, info


def load_inputs():
    pairs = pl.read_parquet(checked(ROOT / "v33_ion_pairs_20261211/pairs.parquet", judge.PAIRS))
    held = pairs.filter(pl.col("fold") == 0)
    require(
        len(pairs) == 16850 and held.height == 3204 and judge.roster_sha256(held) == judge.ROSTER,
        "Unexpected paired roster",
    )
    for key in ("component", "formula"):
        require(pairs.group_by(key).agg(pl.col("fold").n_unique())["fold"].max() == 1, f"Shared {key}")
    for a, b in (("s", "t"), ("row_x", "row_y"), ("owner_x", "owner_y")):
        require(pl.concat([pairs[a], pairs[b]]).n_unique() == 2 * len(pairs), "Shared acquisition or owner")
    base, meta = projection(judge.INPUT, judge.PROJECTION, ("x", "off", "q", "y"))
    edits, edit = projection(ROOT / "v34_edit_20261211", EDIT, ("obs",))
    targets, sup = projection(ROOT / "v34_intensity_20261211", INTENSITY, ("valid", "ratio"))
    require(
        meta["pairs"] == edit["pairs"] == sup["pairs_sha256"] == judge.PAIRS
        and edit["parent"] == judge.PROJECTION
        and edit["candidates"] == ["x", "y"]
        and sup["observations_sha256"] == meta["sources"]["observations"]
        and sup["train_folds"] == [1, 2, 3, 4],
        "Misaligned projections",
    )
    require((base["y"][targets["valid"]] == 2).all(), "Non-shared intensity target")
    fit = pairs["fold"].to_numpy() != 0
    data = forecast.Observations(base["off"], base["x"], edits["obs"], base["q"])
    return data, fit, targets, held


def summarize(scores, groups, components):
    """Pair treatment and controls on the same resampled chemical components."""
    rows = {key: judge.measures(value) for key, value in scores.items()}
    rng = np.random.default_rng(941)
    result = {}
    for group, keep in groups.items():
        keys, inv = np.unique(components[keep], return_inverse=True)
        values = np.column_stack([entry["single"][keep] for entry in rows.values()])
        # Repeated component draws count each component's original number of pairs.
        total = np.zeros((len(keys), len(scores)))
        np.add.at(total, inv, values)
        draws = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=4096)
        sample = (draws @ total) / (draws @ np.bincount(inv))[:, None]
        full = list(scores).index("full")
        metrics = {}
        for i, (key, r) in enumerate(rows.items()):
            stats = {
                k: float(r[k][keep].mean()) for k in ("single", "both", "exchange", "exchange_half", "ties")
            }
            stats["ci95"] = np.quantile(sample[:, i], [0.025, 0.975]).tolist()
            if i != full:
                delta = values[:, full] - values[:, i]
                stats["full_minus_arm"] = [
                    float(delta.mean()),
                    *np.quantile(sample[:, full] - sample[:, i], [0.025, 0.975]).tolist(),
                ]
                stats["pairs_won_lost"] = [int((delta > 0).sum()), int((delta < 0).sum())]
            metrics[key] = stats
        result[group] = dict(pairs=int(keep.sum()), components=len(keys), metrics=metrics)
    return result


def run(stage):
    start = perf_counter()
    data, fit, targets, held = load_inputs()
    loaded = perf_counter()
    models, counts = forecast.fit(data, fit, **targets)
    fitted = perf_counter()
    del targets
    np.savez(
        stage / "parameters.npz",
        **{f"{k}_{name}": v for k, m in models.items() for name, v in vars(m).items()},
    )
    scans = np.flatnonzero(~np.repeat(fit, 2))
    scores = forecast.predict(data, scans, models)
    reverse = replace(data, path=data.path[:, ::-1], edit=data.edit[:, ::-1])
    check = forecast.predict(reverse, scans, models)
    for key, value in scores.items():
        require(np.array_equal(value, -check[key]), f"Graph order changed {key}")
    del data, reverse
    path = stage / "margins.npz"
    np.savez(path, **{k: v.reshape(-1, 2) for k, v in scores.items()})
    files = {p.name: digest(p) for p in stage.iterdir()}
    frozen = perf_counter()
    # Derive retrospective strata only after every decision is frozen.
    from casmi.cache import release_random
    from casmi.molstore import MolStore, mol_cache
    from scripts.v33.ion_direction_read import strata

    masks = strata(held, MolStore(mol_cache()))
    release_random()
    with np.load(checked(path, files[path.name]), allow_pickle=False) as tape:
        groups = summarize(dict(tape), masks, held["component"].to_numpy())
    return dict(
        inputs=dict(paths=judge.PROJECTION, edit=EDIT, intensity=INTENSITY, pairs=judge.PAIRS),
        code={p.name: digest(p) for p in (Path(__file__), Path(forecast.__file__), Path(judge.__file__))},
        held_sha256=judge.ROSTER,
        training=counts,
        files=files,
        exact_swap_scans=len(scans),
        seconds=dict(
            load=loaded - start,
            fit=fitted - loaded,
            predict_and_verify=frozen - fitted,
            grade=perf_counter() - frozen,
        ),
        groups=groups,
    )


def main():
    require(not OUT.exists(), "Forecast already issued")
    with TemporaryDirectory(dir=ROOT) as scratch:
        stage = Path(scratch) / "forecast"
        stage.mkdir()
        with Scope() as scope:
            report = run(stage)
        report.update(usage=process(), scope=scope.report())
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(OUT)
    print(report["usage"], report["seconds"], report["groups"]["near"], flush=True)


if __name__ == "__main__":
    main()
