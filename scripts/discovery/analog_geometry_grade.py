"""Check every sealed analog offer before attaching exposed outcomes."""

import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import analog_geometry_fit as fit
from scripts.discovery import observed_context_grade as common
from scripts.discovery import reference_scalar_grade as control
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "0ea518c8bb3782db8cf3aba7cc085d968dd6a8c525ede92a886cc1cfb0494988"
kernel = fit.kernel


def restore():
    path = fit.ROOT / "fit.json"
    require(digest(path) == PIN, "wrong issuance")
    doc = json.loads(path.read_bytes())
    require(
        doc["issuer"] == digest(fit.__file__)
        and doc["geometry"] == fit.GEOMETRY
        and doc["profile"] == fit.PROFILE
        and doc["fit"] == fit.FIT
        and doc["arms"] == list(fit.ARMS)
        and doc["contrasts"] == [list(t) for t in fit.PAIRS]
        and doc["sha"] == digest(path.with_suffix(".npz")),
        "changed model",
    )
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        issued = dict(f)
    path = kernel.scalar.ROOT / "receipt.json"
    require(digest(path) == kernel.SCALAR == control.PIN, "unrecognized anchor")
    receipt = json.loads(path.read_bytes())
    result = {}
    offset = 0
    for i, role in enumerate(kernel.ROLES[1:]):
        key = f"{role}_{role}"
        meta = receipt["reports"][key]
        path = kernel.scalar.ROOT / (key + ".npz")
        require(digest(path) == meta["sha"] and issued["owners"][i] == meta["owners"], "bad control")
        with np.load(path, allow_pickle=False) as f:
            m = SimpleNamespace(**{k: f[k][:, : kernel.K] for k in ("sid", "groups", "positions")})
            z = f["energy"][:, : kernel.K]
        s = slice(offset, offset + len(z))
        require(
            np.array_equal(np.isfinite(z), m.sid >= 0)
            and np.array_equal(m.sid, issued["sid"][s])
            and np.array_equal(m.groups, issued["groups"][s])
            and np.array_equal(np.where(m.sid >= 0, z, 0.0), issued["base"][s]),
            "changed anchor slots",
        )
        arms = {k: issued[k][s] for k in fit.ARMS}
        result[role] = m, arms, meta["owners"], issued["strong"][s]
        offset += len(z)
    require(offset == len(issued["sid"]), "extra positions")
    return result


def grade(role, m, arms, owners, strong):
    first = kernel.scalar.first
    bank, layout, _, menus = first.rank.open_all(role, *first.census.PINS[role])
    path = control.anchor.ROOT / role / "report.json"
    require(digest(path) == control.REFERENCE[role], "unrecognized anchor report")
    doc = json.loads(path.read_bytes())
    require(
        doc["issue"] == kernel.scalar.SCALAR and owners == doc["scope_owners"] == sha(bank.ids),
        "wrong owners",
    )
    labels = control.prior.judge.labels(bank, layout, menus)
    require(doc["family"] == sha(labels.family) and doc["truth"] == sha(labels.truth_key), "changed labels")
    target = control.metric.target_slots(m, labels)
    rows = common.outcomes(arms, m, target)
    points, ci = common.intervals(
        role, labels.family, labels.cells, {k: r["rr"] for k, r in rows.items()}, fit.PAIRS
    )
    require(abs(points["base"] - doc["prices"]["balanced.D.scalar"]) < 1e-12, "changed signed baseline")
    masks = {
        k: v
        for k, v in labels.cells.items()
        if k
        in (
            "all",
            "tims",
            "np250",
            "enveda-180",
            "enveda-np-examples",
            "gnps",
            "massbank",
            "train_and_v13_clear",
            "v13_C1",
            "c3",
        )
    }
    masks.update(strong=strong, weak=~strong)
    by_arm = {"paired" if k == "base" else k: v for k, v in rows.items()}
    detail = {}
    for name, mask in masks.items():
        if mask.any():
            result = common.summarize(by_arm, mask)
            result["scores"]["base"] = result["scores"].pop("paired")
            detail[name] = result
    print(role, points, flush=True)
    return dict(
        points=points,
        intervals=ci,
        draws=8192,
        details=detail,
        owners=owners,
        family=doc["family"],
        truth=doc["truth"],
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports = {r: grade(r, *inputs) for r, inputs in restore().items()}
    report = dict(
        scope=scope.report(),
        process=usage.process(),
        issue=PIN,
        grader=digest(__file__),
        reports=reports,
        allow_promotion=False,
    )
    path = fit.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), report["scope"], report["process"])
