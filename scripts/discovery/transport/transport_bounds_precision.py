"""Family-weight sensitivity for post-read held-library comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval import acquisition
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import transport_bounds as bounds
from scripts.discovery import transport_bounds_read as source

READ = "1b314f31207230706638605dfe29a95ec91e66240b64e10f7f5c7f2ef9d5aabb"
DRAWS = 4096


def errors(x, src, target, y, weights):
    """Recompute cell prevalences and both conditional means for each positive family draw."""
    require(
        (weights > 0).all()
        and np.isfinite(weights).all()
        and weights.shape[1] == len(y)
        and not (src & target).any()
        and target.any(),
        "invalid family draw or roles",
    )
    _, index = np.unique(x, axis=0, return_inverse=True)
    shared, t = np.unique(index[target], return_inverse=True)
    available = src & np.isin(index, shared)
    s = np.searchsorted(shared, index[available])
    require(np.unique(s).size == len(shared), "missing cell")
    membership = np.eye(len(shared))
    left, right = weights[:, available], weights[:, target]
    ratio = (right @ membership[t]) / (left @ membership[s])
    return ((left * ratio[:, s]) @ y[available] - right @ y[target]) / right.sum(1)[:, None]


def read():
    initial = json.loads(checked(source.OUT, READ).read_bytes())
    for mod in (bounds, source):
        path = Path(mod.__file__)
        require(file_digest(path) == initial["code"][path.name], "changed primary analysis")
    table, _, family, lib, _, mask, refit, columns, y, _ = source.response_archive()
    use = refit & (table["sensor"].to_numpy() > 0)
    x = bounds.cells(table)[use]
    y, family, lib = y[use], family[use], lib[use]
    joint = np.column_stack((x, mask[use]))
    groups, inv = np.unique(family, return_inverse=True)
    rng = np.random.default_rng(120611)
    sample = np.vstack([np.ones(len(groups)), rng.exponential(size=(DRAWS, len(groups)))])
    result = {}
    for name, library in acquisition.LIBRARIES.items():
        held = lib == library
        fit = ~np.isin(family, family[held])
        _, cover = bounds.overlap(x, fit, held, family)
        _, common = bounds.overlap(joint, fit, held, family)
        require(np.all(~common | cover), "extended support grew")
        records = {}
        for label, grid, target in (
            ("primary", x, cover),
            ("matched_roster", x, common),
            ("class_oracle", joint, common),
        ):
            w, active = bounds.overlap(grid, fit, target, family)
            require(np.array_equal(active, target), "changed matched population")
            delta = np.vstack(
                [errors(grid, fit, target, y, sample[a : a + 256, inv]) for a in range(0, len(sample), 256)]
            )
            np.testing.assert_allclose(delta[0], w @ y - y[target].mean(axis=0), atol=1e-12, rtol=0)
            if label == "primary":
                old = initial["refit"]["exact"]["libraries"][name]["held"]
                expected = [old[k]["supported_error"] for k in columns]
                np.testing.assert_allclose(delta[0], expected, atol=1e-12, rtol=0)
            if label == "class_oracle":
                require(np.max(np.abs(delta[:, 0])) < 1e-12, "class composition drifted")
            errors95 = np.quantile(delta[1:], [0.025, 0.975], axis=0).T
            records[label] = dict(
                n=int(target.sum()),
                families=len(np.unique(family[target])),
                source=acquisition.ess(w, family),
                error={
                    k: dict(mean=float(a), sensitivity95=b.tolist())
                    for k, a, b in zip(columns, delta[0], errors95, strict=True)
                },
            )
        result[name] = records
    return dict(primary=READ, posthoc=True, draws=DRAWS, code=file_digest(Path(__file__)), shifts=result)


if __name__ == "__main__":
    output = source.OUT.with_name("precision.json")
    require(not output.exists(), "precision check exists")
    result = read()
    result["usage"] = process()
    with output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(file_digest(output), result["usage"])
    for lib, shifts in result["shifts"].items():
        for label, record in shifts.items():
            print(lib, label, record["n"], record["families"], round(record["source"]["family_ess"], 2))
            for key in ("masked", "generated_fraction", "full-direct", "forward-direct"):
                print(key, record["error"][key])
