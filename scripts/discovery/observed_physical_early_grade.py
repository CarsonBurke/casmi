"""Open physical early interventions on the signed development populations only."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_early_release as menus
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_physical_early as issue
from scripts.discovery import observed_physical_extend as ext
from scripts.discovery import observed_transfer_grade as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade, system_grade
from scripts.discovery.refit_model_data import require

PIN = "2bae8fd39b8cb7944d84eabfa29218b6195ba9908c82a6f2301e0eaf8b28d649"
REFERENCE = {"history": 0.3667957374430209, "prospective": 0.6153587103644265}
PAIRS = (("paired", "old"), ("paired", "preserve"), ("paired", "base"), ("paired", "rewired"))


def compare(role, family, cells, rows, pairs):
    rr = {k: v["rr"] for k, v in rows.items()}
    if role == "history":
        out = system_grade.intervals(
            family, {k: cells[k] for k in ("all", "v13_C1C2", "c3")}, rr, pairs, draws=8192
        )
        return out["scores"]["exact"], {k: c["exact"] for k, c in out["contrasts"].items()}
    matrix = np.column_stack([rr[a] - rr[b] for a, b in pairs])
    ci, limits = round_grade.intervals(family, matrix[..., None], draws=8192)
    return {k: float(x.mean()) for k, x in rr.items()}, {
        f"{a} - {b}": dict(
            delta=float(matrix[:, j].mean()), ci95=ci[j, 0].tolist(), simultaneous95=limits[j, 0].tolist()
        )
        for j, (a, b) in enumerate(pairs)
    }


def measure(role, pin, owners, offers, prices, pairs):
    require(role in ext.ROLES and set(offers) == set(prices), "unmatched inventory")
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    require(data.sha(bank.ids) == owners, "owner mismatch")
    del z
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    rows = {}
    slots = {}
    for name, menu in offers.items():
        if id(menu) not in slots:
            slots[id(menu)] = prior.target_slots(menu, labels)
        rows[name] = prior.outcome(menu, slots[id(menu)], prices[name])
    cells = dict(labels.cells)
    leading, old = pairs[0]
    hit = rows[leading]["match"]
    control = rows[old]["match"]
    cells.update(added=hit & ~control, lost=control & ~hit, shared=hit & control)
    grouped = {"old" if k == old else f"old.{k}": v for k, v in rows.items()}
    details = {k: prior.summarize(grouped, mask) for k, mask in cells.items() if mask.any()}
    rr, interval = compare(role, labels.family, cells, rows, pairs)
    return dict(
        role=role,
        pin=pin,
        owners=owners,
        truth=data.sha(labels.truth_key),
        family=data.sha(labels.family),
        grade=data.digest(__file__),
        draws=8192,
        prices=rr,
        contrasts=interval,
        details=details,
        allow_promotion=False,
    )


def grade(role):
    scores, proof = issue.load(PIN)
    choices, receipt = menus.load(ext.EARLY)
    q = choices[role]
    report = proof["reports"][role]
    require(
        report["owners"] == receipt["reports"][role]["owners"]
        and report["support"] == data.sha(q["full"].sid)
        and np.array_equal(q["full"].scores, scores[role]["base"]),
        "changed early support",
    )
    offers = {k: q["late" if k == "old" else "full"] for k in issue.PRICES}
    result = measure(role, PIN, report["owners"], offers, {k: scores[role][k] for k in offers}, PAIRS)
    require(abs(result["prices"]["old"] - REFERENCE[role]) < 1e-11, "changed physical baseline")
    return result


def report(role, result, scope, root):
    result.update(usage=usage.process(), scope=scope.report())
    path = root / (role + "_grade.json")
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(role, data.digest(path), result["usage"], result["scope"])
    print(result["prices"], result["contrasts"])
    print(
        {
            k: (v["n"], v["scores"]["old.paired"])
            for k, v in result["details"].items()
            if k in ("added", "lost", "shared", "all")
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=ext.ROLES)
    role = p.parse_args().role
    with usage.Scope() as scope:
        result = grade(role)
    report(role, result, scope, ext.ROOT)
