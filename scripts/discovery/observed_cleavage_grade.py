"""Open only complete raw physical comparisons on the two development panels."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_cleavage as core
from scripts.discovery import observed_cleavage_issue as issue
from scripts.discovery import (
    observed_issue_grade as judge,
)
from scripts.discovery import (
    observed_issue_rank as rank,
)
from scripts.discovery import (
    observed_transfer_grade as prior,
)
from scripts.discovery import (
    observed_transfer_issue as baseline,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    round_grade,
    system_grade,
)
from scripts.discovery.observed_cleavage import require

PIN = "673a75dc9c2adad961ae9a1e44ad4448ee248126de322ad4b1dc048a570e116d"
REFERENCE = {
    "history": "4cbabcb36fd1cddf31dab3fca9860b065696913058cc1c672ad8f6d77f0a996a",
    "prospective": "89a5dd341cb02bd7bde6e7acebf81a9ea57c33541d70fc07d9cec0545c899266",
}


def comparisons():
    pairs = []
    for name in core.BASES:
        primary = name + ".isotope.paired.cross"
        preserved = name + ".isotope.paired.preserve"
        pairs.extend([(primary, name), (preserved, name), (primary, preserved)])
        pairs.extend(
            (primary, name + "." + control + ".cross")
            for control in ("declared.paired", "carrier.paired", "isotope.single", "isotope.rewired")
        )
    return tuple(pairs)


def interval(role, family, cells, rows):
    rr = {k: v["rr"] for k, v in rows.items()}
    pairs = comparisons()
    if role == "history":
        strat = system_grade.intervals(
            family, {k: cells[k] for k in ("all", "v13_C1C2", "c3")}, rr, pairs, draws=8192
        )
        return strat["scores"]["exact"], {k: c["exact"] for k, c in strat["contrasts"].items()}
    matrix = np.column_stack([rr[a] - rr[b] for a, b in pairs])
    ci, simultaneous = round_grade.intervals(family, matrix[..., None], draws=8192)
    return {k: float(x.mean()) for k, x in rr.items()}, {
        f"{a} - {b}": dict(
            delta=float(matrix[:, j].mean()),
            ci95=ci[j, 0].tolist(),
            simultaneous95=simultaneous[j, 0].tolist(),
        )
        for j, (a, b) in enumerate(pairs)
    }


def grade(role):
    # Validate both signed roles and their complete lists before access to any answers.
    locked, doc = issue.load(PIN)
    base, old = baseline.load(issue.BASE)
    selected = locked[role]
    report = doc["reports"][role]
    scope = old["reports"][role]
    bank, layout, z, menus = rank.open_all(role, *judge.closure()[role])
    prior.verify(menus, base[role], scope)
    menu = menus[issue.POLICY]
    control = base[role][issue.POLICY]
    require(
        data.sha(menu.ids) == report["owners"] == scope["owners"]
        and data.sha(menu.sid) == report["menu"]
        and data.sha(menu.groups) == report["groups"]
        and np.array_equal(menu.groups, selected.groups)
        and all(
            np.array_equal(selected.base[i], control.cross[control.arms.index(k)])
            for i, k in enumerate(core.BASES)
        ),
        "prior menu or price mismatch",
    )
    del z, base
    labels = judge.labels(bank, layout, menus)
    del bank, layout
    slots = prior.target_slots(menu, labels)
    rows = {k: prior.outcome(menu, slots, price) for k, price in selected.prices()}
    family = labels.family
    cells = dict(labels.cells)
    cells["reached"] = rows["joint"]["match"]
    raw, carrier, final = selected.effects[:, 1]
    cells["carrier_changed"] = np.any(np.abs(raw - carrier) > 1e-5, axis=1)
    cells["isotope_changed"] = np.any(np.abs(carrier - final) > 1e-5, axis=1)
    cells["large_effect"] = np.max(np.abs(final), axis=1) >= 10.0
    cells["different_group"] = ~rows["joint"]["correct_group"] & cells["reached"]
    details = {k: prior.summarize(rows, m) for k, m in cells.items() if m.any()}
    rr, uncertainty = interval(role, family, cells, rows)
    path = baseline.ROOT.parent / f"{role}_grade.json"
    require(data.digest(path) == REFERENCE[role], "different baseline grade")
    archived = json.loads(path.read_bytes())
    require(
        data.sha(family) == archived["family"]
        and archived["owners"] == report["owners"]
        and archived["scores"] == issue.BASE,
        "changed signed opening",
    )
    for b in core.BASES:
        key = f"evidence.{b}.cross"
        expected = (
            archived["inference"]["all"]["scores"]["exact"][key]
            if role == "history"
            else archived["details"]["all"]["scores"][key]["rr"]
        )
        require(abs(rr[b] - expected) < 1e-12, "changed control MRR")
    return dict(
        role=role,
        pin=PIN,
        fit=issue.FIT,
        prior=REFERENCE[role],
        family=data.sha(family),
        physical=report["menu"],
        draw_count=8192,
        primary="joint.isotope.paired.cross",
        prices=rr,
        contrasts=uncertainty,
        details=details,
        grader=data.digest(__file__),
        allow_promotion=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=issue.ROLES)
    role = p.parse_args().role
    with usage.Scope() as scope:
        result = grade(role)
    result.update(usage=usage.process(), scope=scope.report())
    path = issue.ROOT / (role + "_grade.json")
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(role, data.digest(path), result["usage"], result["scope"])
    for b in core.BASES:
        print(
            b,
            result["prices"][b],
            result["prices"][b + ".isotope.paired.cross"],
            result["contrasts"][b + ".isotope.paired.cross - " + b],
        )
