"""Exposed whole-key controls only. No new cohort, test identity or per-owner output."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import beta

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_transfer_grade as metric
from scripts.discovery import reference_portable_issue as release
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "f9820fb77e2d9e8ac2ce7193e9cbb9117ab7cc323fdd10ef644b75bf5f402f4d"
PREVIOUS = {
    "history": "1fe7677796a80ddcfdc38e7b3941d234760a968383c79671f4066cccfb5cf671",
    "prospective": "28b4a1ca26be0b7b47a154397e570475d2bd5fa34ec798ef453874a8fb3be46e",
}
PATH = release.ROOT.parent / "negative.json"
PAIRS = tuple((k, "base") for k in release.ARMS[1:]) + (("guarded", "direct"),)


def negatives(m, family):
    subjects = np.unique(family)
    events = np.unique(family[m])
    n = len(subjects)
    k = len(events)
    return dict(
        cases=int(m.sum()),
        families=k,
        n_families=n,
        hypothetical_family_upper=float(beta.ppf(0.95, k + 1, n - k)) if k < n else 1.0,
    )


def report(use, family, x, rows, energies):
    risk = {}
    for j, kind in enumerate(("direct", "guarded")):
        p = expit(x["access"][j, use] - np.log(24))
        risk[kind] = dict(
            expected=float(p.sum()), brier=float(np.mean(p**2)), **negatives(p >= 0.5, family[use])
        )
    impact = {}
    for arm, values in rows.items():
        d = values["rr"][use] - rows["base"]["rr"][use]
        changed = values["top"][use] != rows["base"]["top"][use]
        impact[arm] = dict(
            rr=float(values["rr"][use].mean()),
            delta=float(d.mean()),
            changed=int(changed.sum()),
            first=float(values["first"][use].sum()),
            paid=float(values["paid"][use].sum()),
            harmed=int((d < 0).sum()),
            helped=int((d > 0).sum()),
            maximum=float(np.max(energies[arm][use] - energies["base"][use], initial=0)),
        )
    return dict(
        n=int(use.sum()),
        with_key=int(np.isfinite(x["access"][0, use]).sum()),
        with_address=int((x["matched"][use] > 0).sum()),
        vetoes=int(x["removed"][use].sum()),
        risk=risk,
        impact=impact,
    )


def grade(role, x, m, z, info):
    bank, layout, _, menus = release.rank.open_all(role, *release.observed_issue_release.PINS[role])
    require(sha(bank.ids) == info["owners"], "wrong owner roster")
    labels = judge.labels(bank, layout, menus)
    earlier = Path("data/tmp/discovery_observed_event_20261212/path_reader_issue") / f"{role}_grade.json"
    require(digest(earlier) == PREVIOUS[role], "changed K2 controls")
    ref = json.loads(earlier.read_bytes())
    require(
        ref["owners"] == info["owners"]
        and ref["truth"] == sha(labels.truth_key)
        and ref["family"] == sha(labels.family)
        and ref["pin"] == release.hazard.PATHS,
        "different answer exposure",
    )
    require(not (labels.truth_key[x["owner"]] == x["keys"]).any(), "forbidden reference identity")
    target = metric.target_slots(m, labels)
    energies = {"base": z, **dict(zip(release.ARMS[1:], z[None] + x["terms"], strict=True))}
    rows = {k: metric.outcome(m, target, v) for k, v in energies.items()}
    point, intervals = common.intervals(
        role, labels.family, labels.cells, {k: r["rr"] for k, r in rows.items()}, PAIRS
    )
    require(abs(point["base"] - ref["prices"]["products.independent"]) < 1.0e-12, "wrong control score")
    mask = {
        k: labels.cells[k]
        for k in (
            "all",
            "tims",
            "v13_C1",
            "v13_C2",
            "np250",
            "train_and_v13_clear",
            "enveda-180",
            "enveda-np-examples",
            "gnps",
            "massbank",
        )
        if k in labels.cells and labels.cells[k].any()
    }
    mask["other"] = ~labels.cells["tims"]
    cells = {k: report(keep, labels.family, x, rows, energies) for k, keep in mask.items()}
    print(role, point, intervals["guarded - base"], cells["tims"], flush=True)
    return dict(controls=PREVIOUS[role], prices=point, intervals=intervals, cells=cells)


def run():
    require(not PATH.exists(), "existing comparison")
    releases, doc = release.load(PIN)
    print("readout closure", PIN, flush=True)
    out = {role: grade(role, *releases[role], doc["reports"][role]) for role in release.ROLES}
    result = dict(pin=PIN, reports=out, reader=digest(__file__), allow_promotion=False)
    PATH.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    print("report", digest(PATH), usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(scope.report())
