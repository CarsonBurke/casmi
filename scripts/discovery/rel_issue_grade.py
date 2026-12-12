"""Attach targets only to pinned menu releases, after score and identity issuance."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass

import numpy as np

from casmi import metric, usage
from scripts.discovery import panel_nested, rel_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


@dataclass(frozen=True, slots=True, eq=False)
class Labels:
    target: np.ndarray
    family: np.ndarray
    indexed: np.ndarray
    sha256: str


def identify(sid, bank, slots):
    """Return a physical position or the outside event. Never equate padding and absence."""
    require(
        slots.shape == bank.group.shape == (len(sid),)
        and slots.dtype.kind == "i"
        and ((slots == -1) | ((slots >= bank.off[bank.group]) & (slots < bank.off[bank.group + 1]))).all(),
        "answer outside inventory",
    )
    present = slots >= 0
    physical = slots - bank.off[bank.group] + bank.rep_start[bank.group]
    found = (sid == physical[:, None]) & present[:, None]
    require((found.sum(axis=1) <= 1).all(), "duplicate answer")
    return np.where(found.any(axis=1), found.argmax(axis=1), sid.shape[1]).astype("<i8")


def _authenticate(menu):
    require(type(menu) is rel_issue.Menu and menu.role in ("fit", "receiver"), "unknown menu")
    ref = rel_issue.load_fit() if menu.role == "fit" else rel_issue.load_receiver()
    require(
        ref.sha256 == menu.sha256
        and all(
            a.dtype == b.dtype and np.array_equal(a, b)
            for a, b in ((menu.owners, ref.owners), (menu.sid, ref.sid), (menu.scores, ref.scores))
        ),
        "menu changed after issue",
    )
    return ref.bits.bank


def attach(menu):
    bank = _authenticate(menu)
    if menu.role == "receiver":
        from scripts.discovery import catalogue_replay

        slots, _, family = catalogue_replay.receiver(bank)
        witness = catalogue_replay.ANSWER_SHA
        require((slots == -1).sum() == 446, "changed receiver coverage")
    else:
        from scripts.discovery import rel_bank

        slots = rel_bank.answers(bank)
        witness = rel_bank.ANSWER_SHA
        plan = panel_nested.Plan()
        axis = plan._a
        keep = axis.assignment[axis.family] != 0
        require(
            plan.sha256 == data.PLAN
            and np.array_equal(axis.owners[keep], menu.owners)
            and (slots == -1).sum() == 1790,
            "changed FIT scope",
        )
        family = axis.family[keep]
    target = identify(menu.sid, bank, slots)
    indexed = slots >= 0
    pin = hashlib.sha256(
        "".join(
            (
                data.digest(__file__),
                menu.sha256,
                witness,
                data.sha(target),
                data.sha(family),
                data.sha(indexed),
            )
        ).encode("ascii")
    ).hexdigest()
    return Labels(*(np.frombuffer(t.tobytes(), t.dtype) for t in (target, family, indexed)), pin)


def assess(menu, labels):
    """Per-query tie-aware estimates. A miss scores zero, including catalogue absences."""
    target = labels.target
    hit = target < menu.sid.shape[1]
    price = menu.scores[np.arange(len(target)), np.where(hit, target, 0)]
    live = menu.valid
    above, tied = metric.place(menu.scores, price[:, None])
    higher, equal = (above & live).sum(axis=1), (tied & live).sum(axis=1) - 1
    require((live.any(1)).all() and (equal >= 0).all(), "invalid score mask")
    rr = metric.expected_rr(higher, equal) * hit
    result = dict(
        role=menu.role,
        menu=menu.sha256,
        labels=labels.sha256,
        owners=len(hit),
        families=len(np.unique(labels.family)),
        retained=int(live.sum()),
        hit=int(hit.sum()),
        missing=int((~labels.indexed).sum()),
        pruned=int((~hit & labels.indexed).sum()),
        reach=hit.mean(),
        first=((higher == 0) * hit / (1 + equal)).mean(),
        paid=(np.minimum(1.0, np.maximum(0, metric.MAX_RANK - higher) / (1 + equal)) * hit).mean(),
        rr=rr.mean(),
    )
    if menu.role == "receiver":
        from scripts.discovery import join_decisions, read_depth

        _, counts, order = join_decisions.control(read_depth.GRADE, len(hit))
        require(np.array_equal(order[0], menu.sid[:, : metric.MAX_RANK]), "changed first 25 IDs")
        full = metric.expected_rr(*counts[:, 0].T) * labels.indexed
        require(np.array_equal(full, rr), "changed receiver credit")
        result.update(exact_old_credit=True, exact_old_positions=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("receiver", "fit"))
    choice = parser.parse_args().role
    with usage.Scope() as scope:
        menu = rel_issue.load_fit() if choice == "fit" else rel_issue.load_receiver()
        report = assess(menu, attach(menu))
    print(json.dumps(dict(report, usage=usage.process(), scope=scope.report()), allow_nan=False))
