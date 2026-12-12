"""Issue depth and separation controls on fixed physical likelihood supports."""

from __future__ import annotations

import sys
from functools import lru_cache

import torch

from scripts.discovery import (
    event_fit,
    event_issue,
    path_reader_issue,
    transfer_prior,
    yield_reader_issue,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_site_fit as TRAIN
from scripts.discovery.refit_model_data import require

TRIAL = sys.modules[__name__]
ROOT = TRAIN.ROOT / "issue"
PARENT = "6a22030c494c2027fe3c4ae48086ce4af538481d1114a3a276a8bd6d694464a9"
VARIANTS = ("geodesic", "repeat", "two_hops", "root_only", "no_span", "span_only", "erased")
ARMS = (*VARIANTS, "geodesic_joint", "repeat_joint")
PRIMARY = ("geodesic", "repeat")
COMPARISONS = tuple(("geodesic", name) for name in VARIANTS[1:]) + (
    ("two_hops", "root_only"),
    ("span_only", "erased"),
    ("no_span", "erased"),
    ("geodesic_joint", "repeat_joint"),
)
Table = TRAIN.Table
EVENT_AXES = True
DEPENDENCIES = (yield_reader_issue, path_reader_issue, *path_reader_issue.DEPENDENCIES)


class EventTable(path_reader_issue.EventTable):
    def __init__(self, virtual, *, role, policy):
        super().__init__(virtual, role=role, policy=policy)
        TRAIN.activate(self, role, sid=data.sha(virtual.sid))


def binding(fit, role):
    require(role in event_issue.ROLES, "invalid physical site issue")
    return dict(
        schema="casmi.discovery.site-issue.v1",
        upstream=TRAIN.binding(role),
        fit=fit,
        parent=PARENT,
        issuer=data.digest(__file__),
        common=data.digest(event_issue.__file__),
        trainer=data.digest(TRAIN.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


@lru_cache(maxsize=1)
def reference():
    return event_fit.models(yield_reader_issue.TRAIN, PARENT)["repeat"]


def corrections(nets, table, ids, cap):
    args = TRAIN.batch(table, ids, cap)
    graph = args[-1]
    baseline = reference()
    net = nets["geodesic"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        states = net.graph(graph, snapshots=True)
        first = net.evaluate(*args[:-1], states[-1], graph.span)
        repeat = baseline(*args[:-1])
        effects = (
            first,
            repeat,
            net.evaluate(*args[:-1], states[2], graph.span),
            net.evaluate(*args[:-1], states[0], graph.span),
            net.evaluate(*args[:-1], states[-1], None),
            net.evaluate(*args[:-1], None, graph.span),
            net.evaluate(*args[:-1], None, None),
            first,
            repeat,
        )
    return torch.stack(effects), TRAIN.invalid(args)


def load(pin, fit, role):
    return event_issue.load(TRIAL, pin, fit, role)


if __name__ == "__main__":
    event_issue.main(TRIAL)
