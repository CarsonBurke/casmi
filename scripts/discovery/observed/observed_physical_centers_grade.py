"""Score physical location and width on the same accepted raw observations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_grade as output
from scripts.discovery import observed_matched_grade as grade
from scripts.discovery import observed_objective_grade as objective
from scripts.discovery import observed_physical_resolve as resolve
from scripts.discovery import observed_precision_path_grade as earlier
from scripts.discovery import path_scan_table as scan
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = "physical_centers_issue"
FIT = "718a9594a618c05fa3a1760dd8712f82ce8c6507c1fec29048285209bd56a1bc"
PIN = "e23d78dadd543901f5260ee67429aee9a0e1bf8302e6c60a9d7ea7ea60f3690a"
REFERENCE = {
    "history": "e1418b6abe407317a5a2b6e35b65e41b73ef4cd013775cd177174b4ffc5c8202",
    "prospective": "0b30ad8d17dad26bb383db3406bcbf16494758776b4a7b99e241a5c9038b8d22",
}
FAMILY_FILE = Path("data/tmp/discovery_rel_raw_completion_20261212/k2/grade.npz")
FAMILY_SHA = "a78e434cdca06e1806b5e1063299232aff6639019b1c393ee73e59822d421df4"
CONTROLS = ("calibrated", "conditioned", "chemistry", "cross", "repeat")
ANCHORS = (
    grade.Anchor(earlier.TRIAL, earlier.FIT, earlier.PIN, CONTROLS),
    earlier.ANCHORS[0],
    *earlier.ANCHORS[2:],
)
CHECKS = ("stationary", "unit_width", "zeroed")
ARMS = ("width", "physical", *CONTROLS, *CHECKS)
PAIRS = (
    *(("physical", a) for a in ("width", "calibrated", "conditioned", "chemistry", "cross")),
    ("width", "calibrated"),
    ("width", "conditioned"),
    *(("physical", a) for a in CHECKS),
    ("unit_width", "zeroed"),
    ("stationary", "zeroed"),
    ("stationary", "width"),
)


def decomposition(values):
    """Symmetric two-order attribution on per-owner scores at fixed weights."""
    both, scale, location, zero = (values[k] for k in ("physical", *CHECKS))
    first = ((both - scale) + (location - zero)) / 2
    second = ((both - location) + (scale - zero)) / 2
    joint = both - scale - location + zero
    require(np.allclose(first + second, both - zero, atol=1e-12, rtol=0), "inconsistent frozen effects")
    return dict(center=first, width=second, interaction=joint, total=both - zero)


def effects(mask, rows, losses):
    hit = mask & rows["physical"]["match"]
    require(hit.any(), "empty retained effect")
    rr = {k: v["rr"][mask] for k, v in rows.items()}
    x = {k: v[0][hit] for k, v in losses.items()}
    y = {k: v[1][hit] for k, v in losses.items()}
    parts = dict(rr=rr, structure=x, formula=y, total={k: x[k] + y[k] for k in x})
    return {
        m: {k: float(v.mean()) for k, v in decomposition(columns).items()} for m, columns in parts.items()
    }


def family(role, previous):
    """Read only the current family column after signed roster and outcome verification."""
    require(
        role in event.ROLES
        and FAMILY_FILE.resolve() == FAMILY_FILE.absolute()
        and data.digest(FAMILY_FILE) == FAMILY_SHA,
        "wrong family archive",
    )
    with np.load(FAMILY_FILE, allow_pickle=False) as f:
        ids = f[role + "_family"]
    require(data.sha(ids) == previous["family"], "different family ordering")
    return ids


def extra(role, menus, values, slot, rows, losses, owner):
    path = event.ROOT / earlier.TRIAL / f"{role}_grade.json"
    require(data.digest(path) == REFERENCE[role], "changed displacement reference")
    previous = json.loads(path.read_bytes())
    ids = family(role, previous)
    source, columns = scan.columns(role)
    require(source["roster"] == owner == previous["owners"], "wrong acquisition order")
    groups, median = earlier.displacement(columns["features"].read()[0])
    require(
        median == previous["extra"]["median"] and len(ids) == source["owners"], "wrong displacement cutoff"
    )
    views = resolve.load(role)
    out = dict(median=median, scan=getattr(scan.release, role.upper()), family_archive=FAMILY_SHA)
    for p, m in menus.items():
        v = views.pop(p)
        require(
            data.sha(v.source.owners) == owner and np.array_equal(v.sid[v.source.index], m.sid),
            "wrong physical positions",
        )
        censored = earlier.censor(v).any(1)
        del v
        panels = dict(groups, censored=censored, uncensored=~censored)
        cells = {}
        for name, h in panels.items():
            old = previous["extra"][p]["cells"][name]
            cell = objective.describe(h, rows[p], losses[p], PAIRS)
            require(
                cell["n"] == old["n"]
                and cell["retained"] == old["retained"]
                and all(abs(cell["scores"][a]["rr"] - old["scores"][a]["rr"]) < 1e-12 for a in CONTROLS),
                "different displacement group",
            )
            cells[name] = cell
        all_groups = dict(groups, all=np.ones(len(ids), bool))
        out[p] = dict(
            cells=cells,
            decomposition={k: effects(h, rows[p], losses[p]) for k, h in all_groups.items()},
        )
    high = groups["high"] & rows["products"]["physical"]["match"]
    out["high_intervals"] = objective.intervals(ids, high, losses["products"], PAIRS)
    return out


def assess(run, role):
    require(run.name == TRIAL, "wrong location trial")
    report = grade.assess(
        run,
        role,
        FIT,
        PIN,
        ARMS,
        PAIRS,
        ANCHORS,
        REFERENCE,
        extra=extra,
        dependencies=(earlier, earlier.clips, earlier.second, scan, scan.scan_context, resolve),
    )
    require(
        len(report["contrasts"]) == 28 and len(report["extra"]["high_intervals"]) == 13, "wrong contrasts"
    )
    report["grader"] = data.digest(__file__)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=event.ROLES)
    args = cli.parse_args()
    run = event.trial(TRIAL)
    with usage.Scope() as scope:
        result = assess(run, args.role)
    output.report(run, FIT, PIN, args.role, result, scope)
    for p in ("products", "full"):
        key = f"{p}.physical - {p}.width"
        print(key, result["contrasts"][key])
    print("high", result["extra"]["high_intervals"]["physical - width"])
