"""Count losses from the already signed sparse contacts, independently of the portable runtime."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from casmi import usage
from scripts.discovery import analog_parent_audit as audit
from scripts.discovery.observed_bundle import require

SUPPORT = "990a53d94070aa7094ee7ce77dafff265a639ffd46cd25e5b86792d3195f18c5"
CONTACT = "d3813190965d949f41458f001cbdb432553e3abe213a8e855611d033ec50a04a"


def counts():
    path = audit.ROOT / "support.json"
    require(audit.sha(path) == SUPPORT, "changed support audit")
    receipt = json.loads(path.read_bytes())
    rank = audit.load("rank", "ptr", "order")
    old = audit.load("base", "contacts")
    candidate = audit.load("candidates", "previous", "counts")
    order = rank["order"]
    prior = candidate["previous"][order]
    dropped = (candidate["counts"][order, -1] < 2) & (prior >= 0) & ~old["contacts"][prior, :2].any(1)
    require(hashlib.sha256(dropped).hexdigest() == receipt["drop"], "wrong withholding")
    ordered = audit.load("ordered", *(r + suffix for r in audit.ROLES for suffix in ("_slots", "_alias")))
    source = audit.WIDE / "grade.json"
    require(audit.sha(source) == CONTACT, "foreign contact list")
    data = source.with_suffix(".npz")
    require(audit.sha(data) == json.loads(source.read_bytes())["sha"], "changed contact slots")
    result = {}
    with np.load(data, allow_pickle=False) as saved:
        hits = saved["fresh"]
        owner = np.searchsorted(rank["ptr"][1:], hits, side="right")
        for role, groups in (("history", ("masked_np", "masked_e180")), ("prospective", ("unindexed", "no_formula"))):
            slots = ordered[role + "_slots"]
            distinct = np.isin(slots, hits) & (ordered[role + "_alias"] >= 0)
            kept = distinct & ~dropped[slots]
            all_owners = saved[role + "_owner"]
            for group in groups:
                cell = saved[role + "_subset_" + group]
                which = all_owners[cell]
                result[group] = dict(
                    n=len(which),
                    raw=int(np.isin(which, owner).sum()),
                    kept_raw=int(np.isin(which, owner[~dropped[hits]]).sum()),
                    old_physical=int(distinct[cell].any(1).sum()),
                    kept_physical=int(kept[cell].any(1).sum()),
                )
    return dict(support=SUPPORT, contacts=CONTACT, result=result)


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = counts()
    doc.update(process=usage.process(), scope=scope.report(), code=audit.sha(__file__))
    print(doc, flush=True)
    audit.stamp(audit.ROOT / "contacts.json", doc)
