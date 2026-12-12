"""Authenticated FIT-only operator rosters with addresses into a physical legal product stream.

Within one operator all products are distinct. Across operators, digest equality is
provisional until every proposed merge has passed the separate certificate check.
"""

from dataclasses import dataclass

import numpy as np

from scripts.discovery import rel_completion_branch as issue
from scripts.discovery.refit_model_data import require


@dataclass(slots=True)
class Table:
    owner: np.ndarray
    sid: np.ndarray
    shift: np.ndarray
    rule: np.ndarray
    row: np.ndarray
    group: np.ndarray
    start: np.ndarray
    length: np.ndarray
    digest: np.ndarray
    moves: np.ndarray | None
    parents: np.ndarray
    operators: np.ndarray
    begin: np.ndarray
    width: np.ndarray
    source_pin: str


def combine(plan, layers, h, source_pin, moves):
    n = len(plan["sid"])
    start = np.full(n, -1, np.int32)
    lengths = np.empty(n, np.int32)
    offset = 0
    keys = []
    actions = []
    for entries, data in layers:
        idx = entries["index"]
        counts = entries["stats"][:, 2]
        require(
            (idx >= 0).all()
            and (idx < n).all()
            and (start[idx] == -1).all()
            and np.all(counts >= 0)
            and counts.sum() == len(data)
            and offset + len(data) <= np.iinfo(np.int32).max,
            "invalid physical partition",
        )
        lengths[idx] = counts
        start[idx] = offset + np.r_[0, counts.cumsum()[:-1]]
        offset += len(data)
        keys.append(data[:, 0])
        if moves:
            actions.append(data[:, 1])
    require(
        (start >= 0).all() and sum(len(layer[0]["index"]) for layer in layers) == n,
        "omitted or duplicated operator",
    )
    row = np.repeat(np.arange(len(h["owner"]), dtype=np.int32), np.diff(plan["ptr"]))
    group = plan["group"]
    sid = plan["sid"][group]
    rule = plan["rule"][group]
    shift = h["shift"][row]
    require(
        np.array_equal(h["sid"][row], sid)
        and np.array_equal(issue.law.SHIFTS[rule], shift)
        and np.array_equal(np.diff(plan["ptr"]), issue.law.LENGTH[h["shift"]]),
        "changed source alignment",
    )
    return Table(
        owner=h["owner"][row],
        sid=sid,
        shift=shift,
        rule=rule,
        row=row,
        group=group,
        start=start[group],
        length=lengths[group],
        digest=np.concatenate(keys),
        moves=np.concatenate(actions) if moves else None,
        parents=plan["sid"],
        operators=plan["rule"],
        begin=start,
        width=lengths,
        source_pin=source_pin,
    )


def load(pin, *, moves=False):
    rest = issue.receipt("remaining", pin)
    pilot = issue.receipt("profile", rest["previous"])
    require(pilot["binding"] == rest["binding"] and pilot["plan"] == rest["plan"], "crossed issuances")
    parent = rest["binding"]["measured_sources"]
    return combine(
        issue.read_plan(pilot),
        [issue.payload(pilot), issue.payload(rest)],
        issue.sources(parent),
        parent,
        moves,
    )
