"""Internal FIT validation on complete same-formula menus, independent of the exposed rosters."""

import json

import numpy as np

from casmi import usage
from scripts.discovery import biosynthesis_fit as trainer
from scripts.discovery import fit_routes_bridge, fit_routes_target, reader_fit_gap_grade
from scripts.discovery.biosynthesis_inputs import FIT_GRAPH, ROOT, checked
from scripts.discovery.refit_model_data import digest, require, sha


def project():
    fit, _ = trainer.read("fit")
    menu, z, proof = reader_fit_gap_grade.load_fit()
    labels = fit_routes_target.load(proof["policy"]["target"])
    doc, spec = fit_routes_bridge._manifest(FIT_GRAPH)
    require(doc["binding"]["menu"] == labels.menu == proof["policy"]["menu"], "invalid menu ancestry")
    ix = fit["held"]
    rows = fit["rows"][ix]
    target = labels.target[rows]
    require(np.array_equal(target, fit["slots"][ix, 0]) and len(rows) == 4008, "shifted targets")
    same = (menu.groups[rows] == menu.groups[rows, target, None]) & (menu.sid[rows] >= 0)
    need, index = np.unique(np.where(same, menu.sid[rows], -1), return_inverse=True)
    require(need[0] == -1 and np.all(need[1:] >= 0), "changed calibration support")
    axis = np.fromfile(checked(fit_routes_bridge.ISSUE / "sid", doc["files"]["sid"]), dtype=np.int32)
    loc = np.searchsorted(axis, need)
    require(np.array_equal(axis[loc], need), "unrecognized FIT graph")
    _, dtype, shape = spec["unique"]
    sites = np.memmap(
        checked(fit_routes_bridge.ISSUE / "unique", doc["files"]["unique"]),
        mode="r",
        dtype=dtype,
        shape=shape,
    )
    stored = fit["sid"]
    inverse = np.searchsorted(stored, need)
    missing = stored[np.minimum(inverse, len(stored) - 1)] != need
    inverse[missing] = np.arange(missing.sum()) + len(stored)
    require(
        np.array_equal(np.r_[stored, need[missing]][inverse[index]], np.where(same, menu.sid[rows], -1)),
        "bad lookup",
    )
    arrays = dict(
        index=inverse[index].astype(np.int32),
        target=target,
        score=np.where(same, z[rows], -np.inf),
        sites=sites[loc[missing]],
        sid=need[missing],
    )
    report = dict(
        parent=trainer.PINS["fit"],
        owners=sha(rows),
        added=int(missing.sum()),
        valid=int(same.sum()),
        script=digest(__file__),
        source=FIT_GRAPH,
        control=reader_fit_gap_grade.FIT_PIN,
    )
    return report, arrays


if __name__ == "__main__":
    with usage.Scope() as scope:
        report, arrays = project()
        path = ROOT / "calibration.npz"
        with path.open("xb") as f:
            np.savez(f, **arrays)
        path.chmod(0o444)
        report.update(payload=digest(path), scope=scope.report(), process=usage.process())
        with path.with_suffix(".json").open("x") as f:
            json.dump(report, f, allow_nan=False, indent=2)
        print(digest(path.with_suffix(".json")), report)
