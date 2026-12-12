"""Attribute endpoint multiplicity effects to formula and conditional support."""

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_counts_issue as counts
from scripts.discovery import observed_counts_release, path_counts_issue
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_direct_grade as anchored
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import observed_withheld_grade as previous
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def comparisons(keys):
    pairs = grade.comparisons("resolved", keys, direct.POLICIES)
    extras = ("root", "exponent", "mixed", "public")
    pairs += tuple((f"{p}.{a}", f"{p}.repeat") for p in direct.POLICIES for a in extras)
    require(
        len(set(pairs)) == len(pairs) == 47 and set(extras) <= set(keys) and "repeat" in keys,
        "unexpected orbit arms",
    )
    return pairs


def redundancy(offsets, codes, levels):
    """One vote per inventory across m paths, each of weight 1/m. Undefined if no paths."""
    n = len(offsets) - 1
    width = np.diff(offsets)
    require(
        n > 0
        and width.min() >= 0
        and offsets[0] == 0
        and offsets[-1] == len(codes)
        and levels.min() > 0
        and (not len(codes) or codes.max() < len(levels)),
        "invalid route counts",
    )
    out = np.full(n, np.nan)
    lookup = 1.0 / levels.astype(np.float64)
    for first in range(0, n, 8192):
        end = min(first + 8192, n)
        start, stop = offsets[first], offsets[end]
        idx = first + np.flatnonzero(width[first:end])
        if len(idx):
            u = np.add.reduceat(lookup[codes[start:stop]], offsets[idx] - start)
            integral = u.round()
            require(
                (np.abs(u - integral) < 1e-6).all() and (integral >= 1).all(), "nonintegral inventory count"
            )
            out[idx] = 1.0 - integral / width[idx]
    return out


def burden(role, menus):
    root = counts.ROOT / role
    cert = getattr(observed_counts_release, role.upper())
    doc = path_counts_issue._receipt(root, cert)
    sid = np.unique(np.r_[-1, menus["full"].sid.ravel(), menus["products"].sid.ravel()]).astype(np.int32)
    require(
        doc["binding"] == counts.binding(role)
        and len(sid) == doc["physical"]
        and data.sha(sid) == doc["sid"],
        "different physical count inventory",
    )
    offsets = path_counts_issue._array(root, doc, "offsets", "<i4", (len(sid) + 1,))
    codes = path_counts_issue._array(root, doc, "codes", "u1", (doc["products"],))
    levels = path_counts_issue._array(root, doc, "values", "<u2", (len(doc["histogram"]),))
    value = redundancy(offsets, codes, levels)
    require(np.isnan(value[0]), "nonempty padding")
    return {k: value[np.searchsorted(sid, menus[k].sid)] for k in direct.POLICIES}


def rivals(menu, slot, scores, fraction):
    """Highest-scored incorrect structure and incorrect formula under the frozen repeat fit."""
    n, k = menu.sid.shape
    require(scores.shape == fraction.shape == menu.sid.shape and slot.shape == (n,), "wrong diagnostic order")
    live = menu.sid >= 0
    hit = slot < k
    i = np.arange(n)
    col = np.minimum(slot, k - 1)
    wrong = live & (np.arange(k) != slot[:, None])
    result = {}
    for name, mask in (("rival", wrong), ("cross", wrong & (menu.groups != menu.groups[i, col, None]))):
        j = np.where(mask, scores, -np.inf).argmax(1)
        delta = fraction[i, col] - fraction[i, j]
        keep = hit & mask.any(1) & np.isfinite(delta)
        result[name + "_more"] = keep & (delta > 0.1)
        result[name + "_less"] = keep & (delta < -0.1)
        result[name + "_similar"] = keep & (np.abs(delta) <= 0.1)
    return result


def diagnostics(role, menus, values, labels):
    fractions = burden(role, menus)
    rows, losses, grouped = {}, {}, {}
    for p in direct.POLICIES:
        menu = menus[p]
        slot = ladder.target_slots(menu, labels)
        scores = values[p]
        row = rows[p] = common.outcomes(scores, menu, slot)
        loss = losses[p] = audit.costs(menu, scores, slot, row)
        strata = rivals(menu, slot, scores["repeat"], fractions[p])
        strata["wrong_formula"] = row["repeat"]["match"] & ~row["repeat"]["correct_group"]
        grouped[p] = {
            k: previous.describe(mask, row, loss, "repeat") for k, mask in strata.items() if mask.any()
        }
    return rows, losses, grouped


def assess(run, fit, pin, role):
    require(role in event.ROLES and run.PRIMARY == ("resolved", "repeat"), "wrong development role")
    prices, menus, doc = previous.replay(run, fit, pin)
    path = event.ROOT / "yield_reader_issue" / f"{role}_grade.json"
    require(data.digest(path) == previous.CONTROL[role], "changed repeat controls")
    control = json.loads(path.read_bytes())
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    owner = data.sha(bank.ids)
    require(owner == control["owners"] == doc["reports"][role]["owners"], "different raw owner roster")
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        control["pin"] == previous.PARENT
        and control["family"] == data.sha(labels.family)
        and control["truth"] == data.sha(labels.truth_key),
        "changed prior targets",
    )
    rows, losses, grouped = diagnostics(role, menus[role], prices[role], labels)
    rr = {f"{p}.{a}": v["rr"] for p, base in rows.items() for a, v in base.items()}
    keys = tuple(rows["products"])
    require(all(tuple(x) == keys for x in rows.values()), "different alternatives")
    points, ci = common.intervals(role, labels.family, labels.cells, rr, comparisons(keys))
    grade.reference(role, labels, points, owner)
    require(
        all(abs(points[k + ".repeat"] - control["prices"][k + ".repeat"]) < 1e-12 for k in direct.POLICIES),
        "changed repeated assignments",
    )
    a, b = (rows[p]["repeat"]["match"] for p in ("products", "full"))
    cells = dict(labels.cells, product_only=a & ~b, early_only=b & ~a, both=a & b)
    report = dict(
        owners=owner,
        truth=control["truth"],
        family=control["family"],
        role=role,
        prices=points,
        contrasts=ci,
        reference=previous.CONTROL[role],
        primary=list(run.PRIMARY),
        draws=8192,
        details={
            k: {p: previous.describe(mask, rows[p], losses[p], "repeat") for p in direct.POLICIES}
            for k, mask in cells.items()
            if mask.any()
        },
        redundancy=grouped,
        inventory=getattr(observed_counts_release, role.upper()),
        sources={
            m.__name__: data.digest(m.__file__) for m in (audit, common, grade, anchored, previous, counts)
        },
        grader=data.digest(__file__),
        allow_promotion=False,
    )
    anchored.verify(role, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    parser.add_argument("pin")
    parser.add_argument("role", choices=event.ROLES)
    args = parser.parse_args()
    run = event.trial("path_orbit_issue")
    with usage.Scope() as scope:
        result = assess(run, args.fit, args.pin, args.role)
    grade.report(run, args.fit, args.pin, args.role, result, scope)
    for k in direct.POLICIES:
        print(k, result["contrasts"][f"{k}.resolved - {k}.repeat"])
