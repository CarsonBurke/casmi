"""Check signed query and scan-graph axes. No grading, offer selection or owner data."""

from __future__ import annotations

import json

import numpy as np

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v33 import response_energies_domains as domains
from scripts.v34 import slate_inputs, slate_physics

PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
LEGACY = "075fa0502e8a64a499602301036db073e3c2f71b09fa47f66bfd8be1ee54a1d6"
MAPPING = "4476aecdd6ee9e94c60d658b75911eb0a5d0fe47581a4256ebf035b72dd17654"


def inputs():
    require(slate_inputs.sha(domains.__file__) == MAPPING, "domain helper changed")
    d, sp = slate_inputs.load(PROJECTION)
    sp, changed = domains.correct(sp)
    old = slate_physics.archive()
    _, slots = slate_physics.plan(d, old)
    source = slate_inputs.TRANSFER
    metadata = slate_physics.receipt(source, domains.TRANSFER)
    old.update(slate_physics._arrays(source, metadata, ("duel_off",)))
    off = old["duel_off"]
    require(
        len(old["scan_ids"]) == 9212
        and off[-1] == 9212
        and off[0] == 0
        and (np.diff(off) > 0).all()
        and slots.shape == (9212, 2)
        and np.array_equal(np.repeat(old["rows"][off[:-1]], np.diff(off), axis=0), old["rows"]),
        "candidate columns changed inside a duel",
    )
    return d, sp, changed, old, slots


def incidence(d, sp, changed, old, slots):
    ids = old["scan_ids"]
    off = old["duel_off"]
    drift = changed[ids]
    slate = changed[d["scan_ids"]]
    touched = np.logical_or.reduceat(drift, off[:-1])
    return dict(
        vote_domain=np.bincount(sp.domain_id[ids]).tolist(),
        distinct_votes=int(np.unique(slots).size),
        changed_votes=int(drift.sum()),
        changed_distinct=int(np.unique(slots[drift]).size),
        changed_ions=int(np.diff(old["off"])[drift].sum()),
        duels=len(off) - 1,
        touched=int(touched.sum()),
        all_changed=int(np.logical_and.reduceat(drift, off[:-1]).sum()),
        slate_domain=np.bincount(sp.domain_id[d["scan_ids"]]).tolist(),
        changed_slate=int(slate.sum()),
        changed_slate_ions=int(np.diff(d["off"])[slate].sum()),
    )


if __name__ == "__main__":
    with Scope() as scope:
        summary = incidence(*inputs())
    print(json.dumps(dict(summary=summary, usage=process(), scope=scope.report())))
