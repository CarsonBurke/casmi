"""Fixed-support counterfactuals on the previously released 39334 answer axis."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_search_acquisition as issue
from scripts.discovery import observed_search_regime_grade as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import selection_cross_grade as original
from scripts.discovery.refit_model_data import require

PIN = "29c5248bb2bdf5f1d227d3b4e138f7c627b7bc0cc497e0cba6c45525444eadb7"
SELECTION = "11763e4d58ac86705c402228242db9816c58cdcbfa9048e6be700ad26e94155f"
MIXED = {
    "history": "c3781448969be11c455202b808a41158c9f6c524e5cbd954094e594b2046410b",
    "prospective": "de9e3f6c62accbc8fa148dbe6af225b54572b1dd2babb0e04c0ece9ce69c7f9f",
}


def contrasts():
    raw = [(f"{k}.{p}.{a}", f"{k}.{p}.control") for k, p, a in issue.policies() if a != "control"]
    shifts = [(f"{k}.raw.{s}_signed", f"{k}.raw.{s}") for k in issue.SPECIAL for s in ("minus", "plus")]
    both = [(f"{k}.density.compact", f"{k}.raw.control") for k in issue.MODELS]
    return tuple(raw + shifts + both)


def masks(role, known, cells, owner):
    raw = issue.obs.obs.load(role, issue.obs.chemistry.PINS[role])
    require(data.sha(raw.ids) == owner, "different role roster")
    x = issue.obs.load(issue.model.CONTEXT, role)
    sign = prior.polarities(x.counts, x.adduct, issue.obs.inverse_live.adducts())
    grid = issue.obs.obs.catalogue()
    valid = known >= 0
    mass = np.zeros(len(known))
    mass[valid] = grid.mass[known[valid]]
    diag = prior.diagnostics
    _, inventory = diag.rel_bank_issue._fit_formula()
    contact = np.zeros(len(known), bool)
    contact[valid] = np.isin(diag.key(grid.formula[known[valid]]), diag.key(inventory))
    if role == "history":
        source = diag.prospective_history_masks
        clear = source.masks(raw.ids, source.PIN)["fit_family_clear"]
    else:
        clear = cells["fit_clear"]
    focus = {
        k: cells[k]
        for k in (
            "all",
            "tims",
            "v13_C1",
            "np250",
            "v13_C2_np",
            "heavy550_notwin",
            "enveda-np-examples",
            "gnps",
            "massbank",
            "outside",
            "train_and_v13_clear",
        )
        if k in cells
    }
    focus.update(sign)
    focus.update(
        other=~cells["tims"],
        mass550=mass > 550,
        tims_mass550=cells["tims"] & (mass > 550),
        clear_novel=clear & valid & ~contact,
        tims_clear_novel=cells["tims"] & clear & valid & ~contact,
        clear_known=clear & contact,
        one_mz=x.counts == 1,
        multi_mz=x.counts > 1,
        tims_positive=cells["tims"] & sign["positive_only"],
        tims_negative=cells["tims"] & sign["negative_only"],
        tims_mixed=cells["tims"] & sign["mixed_sign"],
    )
    return {k: v for k, v in focus.items() if v.any()}


def summary(selector, rows, nll):
    hit = selector & rows["cross.raw.control"]["match"]
    result = {}
    for name, row in rows.items():
        tag = name.rsplit(".", 1)[0] + ".control"
        base = rows[tag]
        rr = row["rr"][selector]
        change = rr - base["rr"][selector]
        first = (row["rank"] == 1) & selector
        old = (base["rank"] == 1) & selector
        result[name] = dict(
            rr=float(rr.mean()),
            delta=float(change.mean()),
            gained=float(np.maximum(change, 0).sum()),
            lost=float(-np.minimum(change, 0).sum()),
            first=int(first.sum()),
            rescued=int((first & ~old).sum()),
            spoiled=int((old & ~first).sum()),
            nll=float(nll[name][hit].mean()) if hit.any() else None,
        )
    return dict(n=int(selector.sum()), hit=int(hit.sum()), prices=result)


def check(role, reproduced, family, owner):
    original_path = issue.frozen.ROOT / "grade.json"
    mixture = issue.production.train.ROOT / role / "report.json"
    require(
        data.digest(original_path) == SELECTION and data.digest(mixture) == MIXED[role],
        "other control grade",
    )
    known = json.loads(original_path.read_bytes())["results"][role]["points"]
    ref = json.loads(mixture.read_bytes())
    require(
        ref["family"] == data.sha(family) and ref["owners"] == owner and ref["issue"] == issue.DEPLOYMENT,
        "unverified production role",
    )
    for k in issue.MODELS[:4]:
        for p, t in zip(issue.D, ("", "_D"), strict=True):
            require(abs(reproduced[k + "." + p + ".control"] - known[k + t]) < 1e-12, "39862 grade changed")
    for k, t in zip(("mixed", "mixed_int"), ("native", "integrated"), strict=True):
        require(
            abs(reproduced[k + ".raw.control"] - ref["prices"]["products.joint.mixed." + t]) < 1e-12,
            "39910 grade changed",
        )


def assess(role, menu, scores, meta, labels):
    cells = {k.removeprefix("cell_"): v for k, v in labels.items() if k.startswith("cell_")}
    family = labels["family"]
    target = labels["target"]
    rows = original.auth.common.outcomes(scores, menu, target)
    exact = target[:, None] == np.arange(menu.sid.shape[1])
    rr = {}
    nll = {}
    isomer = {}
    for k, z in scores.items():
        loss = original.auth.losses(np.where(menu.valid, z, -np.inf), exact, menu.groups)
        base = k.rsplit(".", 1)[0] + ".control"
        rr[k] = rows[k]["rr"]
        nll[k] = loss[:, 1]
        isomer[k] = loss[:, 2]
        require(
            np.allclose(loss[:, 1] + loss[:, 2], rows[k]["nll"], atol=1e-10, rtol=0)
            and np.allclose(isomer[k], isomer[base], atol=1e-10, rtol=0),
            "different isomer loss",
        )
    pairs = contrasts()
    points, intervals = original.auth.common.intervals(role, family, cells, rr, pairs)
    check(role, points, family, meta["owners"])
    hit = rows["cross.raw.control"]["match"]
    conditional = original.intervals(family, dict(nll=nll), hit, pairs)["nll"]
    focus = masks(role, labels["known"], cells, meta["owners"])
    details = {k: summary(selection, rows, nll) for k, selection in focus.items()}
    return dict(
        family=data.sha(family),
        roster=meta["owners"],
        points=points,
        intervals=intervals,
        conditional=conditional,
        cells=details,
        isomer={k: float(x[hit].mean()) for k, x in isomer.items() if k.endswith(".raw.control")},
    )


def run():
    offers = {role: issue.load(PIN, role) for role in issue.frozen.ROLES}
    signed = original.auth.grade_keys()
    result = {}
    for role in issue.frozen.ROLES:
        result[role] = assess(role, *offers[role], signed[role][0])
        for k in issue.SPECIAL:
            print(role, k, result[role]["intervals"][k + ".raw.signed - " + k + ".raw.control"], flush=True)
    return dict(
        orders=PIN,
        selection=SELECTION,
        production=MIXED,
        judgment=original.auth.JUDGE,
        code=data.digest(__file__),
        results=result,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as job:
        doc = run()
        doc.update(usage=usage.process(), scope=job.report())
    path = issue.fit.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(data.digest(path), doc["usage"], doc["scope"])
