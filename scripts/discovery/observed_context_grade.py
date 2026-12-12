"""Matched effects of raw physical readers with erasures, before and after early joint selection."""

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import (
    observed_cleavage_issue,
    observed_early_release,
    observed_physical_early,
    round_grade,
    system_grade,
)
from scripts.discovery import observed_context_issue as issue
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_transfer_grade as grader
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "13e8381229839084f4eff304844b71940f5562409d678363619deae81bf0b20f"
REFERENCE = {
    "history": (
        "b008ab03722918d057cd6c8cd729e22cfd307fdbca98f54421a7383a82a09202",
        "af1a9c5e7864f236778d49afd342f1cd41c24fb98681318013360099068ac909",
    ),
    "prospective": (
        "2ed8df4c432fb34a1794191e977bd10c9ddb993a6c778f36d91deca5e3af4ce3",
        "c16326fc15b85089b70dc02e63cc0edd2de9520db29254ec9cdf702dea948a6e",
    ),
}


def pairs():
    result = []
    for k in issue.BASES:
        result.extend((f"{k}.{a}", f"{k}.paired") for a in issue.OUTPUT[1:])
        result.extend((f"{k}.context", f"{k}.{a}") for a in ("root", "donor", "erased_root", "erased_donor"))
        result.append((f"{k}.conditional", f"{k}.context"))
    result.extend((f"full.{a}", f"joint.{a}") for a in issue.OUTPUT)
    return tuple(result)


def intervals(role, family, cells, rr, contrasts):
    if role == "history":
        out = system_grade.intervals(
            family, {k: cells[k] for k in ("all", "v13_C1C2", "c3")}, rr, contrasts, draws=8192
        )
        return out["scores"]["exact"], {k: v["exact"] for k, v in out["contrasts"].items()}
    require(role == "prospective", "no test labels")
    matrix = np.column_stack([rr[a] - rr[b] for a, b in contrasts])
    ci, limits = round_grade.intervals(family, matrix[..., None], draws=8192)
    return {k: float(x.mean()) for k, x in rr.items()}, {
        f"{a} - {b}": dict(
            delta=float(matrix[:, j].mean()), ci95=ci[j, 0].tolist(), simultaneous95=limits[j, 0].tolist()
        )
        for j, (a, b) in enumerate(contrasts)
    }


def reference(role, labels, owner, points):
    a, b = REFERENCE[role]
    old = observed_cleavage_issue.ROOT / f"{role}_grade.json"
    new = observed_physical_early.ROOT.parent / f"{role}_grade.json"
    require(data.digest(old) == a and data.digest(new) == b, "changed previous physical grades")
    late = json.loads(old.read_bytes())
    full = json.loads(new.read_bytes())
    require(
        late["pin"] == issue.LATE
        and full["pin"] == issue.EARLY
        and data.sha(labels.family) == late["family"] == full["family"]
        and data.sha(labels.truth_key) == full["truth"]
        and owner == full["owners"],
        "different grade inputs",
    )
    require(
        abs(points["full.paired"] - full["prices"]["paired"]) < 1e-12
        and all(
            abs(points[k + ".paired"] - late["prices"][k + ".isotope.paired.cross"]) < 1e-12
            for k in ("transfer", "joint")
        ),
        "different paired baseline",
    )


def outcomes(arms, m, target):
    """All ranks include ties and every missing owner. Log loss is conditional on retention."""
    result = {}
    hit = target < m.sid.shape[1]
    i = np.flatnonzero(hit)
    for k, z in arms.items():
        row = grader.outcome(m, target, z)
        x = np.where(m.sid[i] >= 0, z[i], -np.inf)
        loss = np.zeros(len(hit))
        loss[hit] = np.logaddexp.reduce(x, axis=1) - z[i, target[hit]]
        row["nll"] = loss
        result[k] = row
    return result


def summarize(rows, cell):
    control = rows["paired"]
    hit = control["match"] & cell
    result = {}
    for k, row in rows.items():
        measure = {
            key: float(row[key][cell].mean())
            for key in ("rr", "first", "paid", "within", "ordered", "oracle")
        }
        delta = row["rr"] - control["rr"]
        measure.update(
            gain=float(np.maximum(delta[cell], 0).mean()),
            cost=float(np.maximum(-delta[cell], 0).mean()),
            rescued=int((cell & (row["rank"] == 1) & (control["rank"] != 1)).sum()),
            spoiled=int((cell & (row["rank"] != 1) & (control["rank"] == 1)).sum()),
            changed=int((cell & (row["top"] != control["top"])).sum()),
            nll=float(row["nll"][hit].mean()) if hit.any() else None,
        )
        result[k] = measure
    return dict(n=int(cell.sum()), retained=int(hit.sum()), scores=result)


def run(role):
    require(role in REFERENCE, "no test labels")
    scores, doc = issue.load(PIN)
    orders, source = observed_early_release.load(issue.physical.EARLY)
    original, _ = observed_cleavage_issue.load(issue.LATE)
    early, _ = observed_physical_early.load(issue.EARLY)
    current = scores[role]
    late = orders[role]["late"]
    full = orders[role]["full"]
    report = doc["reports"][role]
    _, paired = issue.controls(role, late, full, original[role], early[role])
    bank, layout, z, menus = rank.open_all(role, *judge.closure()[role])
    del z
    require(
        data.sha(bank.ids) == report["owners"] == source["reports"][role]["owners"]
        and data.sha(late.sid) == report["sid"]["evidence"]
        and data.sha(full.sid) == report["sid"]["full"]
        and all(
            np.array_equal(getattr(menus["evidence"], k), getattr(late, k))
            for k in ("sid", "positions", "native", "groups")
        )
        and all(np.array_equal(paired[k], current[k]["paired"]) for k in issue.BASES),
        "changed activation, owners or physical anchors",
    )
    labels = judge.labels(bank, layout, menus)
    del bank, layout
    before = grader.target_slots(late, labels)
    after = grader.target_slots(full, labels)
    rows = {
        k: outcomes(current[k], full, after) if k == "full" else outcomes(current[k], late, before)
        for k in issue.BASES
    }
    rr = {f"{k}.{a}": m["rr"] for k, group in rows.items() for a, m in group.items()}
    prices, contrasts = intervals(role, labels.family, labels.cells, rr, pairs())
    reference(role, labels, report["owners"], prices)
    a, b = before < late.sid.shape[1], after < full.sid.shape[1]
    cells = dict(labels.cells, retained=a & b, new=b & ~a, lost=a & ~b)
    return dict(
        role=role,
        pin=PIN,
        owners=report["owners"],
        family=data.sha(labels.family),
        references=list(REFERENCE[role]),
        grader=data.digest(__file__),
        draws=8192,
        prices=prices,
        contrasts=contrasts,
        details={
            k: {base: summarize(row, v) for base, row in rows.items()} for k, v in cells.items() if v.any()
        },
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tuple(REFERENCE))
    role = parser.parse_args().role
    with usage.Scope() as scope:
        report = run(role)
    report.update(scope=scope.report(), usage=usage.process())
    path = issue.ROOT / f"{role}_grade.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(role, data.digest(path), report["usage"], report["scope"])
    print(report["prices"])
    for k in issue.BASES:
        print(k, report["contrasts"][f"{k}.context - {k}.paired"])
