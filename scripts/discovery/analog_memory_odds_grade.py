"""Assess the frozen independent-parent laws against 39503's published prices."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import analog_memory_odds as issue
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_completion_omission_grade as control
from scripts.discovery.refit_model_data import require

PIN = "2beade096b44ecbf760a4c72abdf7c644c4a17fe9decd88427ccaf80a10b5ed0"


def compare(role, price, meta, previous, answers, h):
    db = previous["db"]
    obs = issue.physical.load(role)
    require(
        meta["identity"] == data.sha(previous["alias"])
        and meta["owners"] == data.sha(h["owners"]) == data.sha(obs["owners"]),
        "changed alias or owner",
    )
    proposed = np.column_stack((answers["correct"], h["correct"]))
    correct = np.column_stack((np.arange(128) == answers["target"][:, None], proposed))
    group = np.column_stack((obs["group"][:, :128], previous["groups"]))
    known = answers["known"]
    masks = {k.removeprefix("cell_"): v for k, v in answers.items() if k.startswith("cell_")}
    unseen = masks["c3" if role == "history" else "unindexed"]
    clear = masks["outside" if role == "history" else "train_and_v13_clear"]
    masks.update(added=unseen & h["distinct"].any(1) & ~h["completion"].any(1), withheld=unseen & clear)
    if role == "history":
        masks["np_clear"] = masks["np"] & clear
        masks["np_added"] = masks["np_clear"] & masks["added"]
    values = {k: previous["logits"][issue.ORDER.ARMS.index(k)] for k in ("completion", "contact")}
    values.update(zip(issue.ARMS, price, strict=True))
    scores = {}
    loss = {}
    writers = {}
    controls = {}
    for name, z in values.items():
        controls[name] = (
            ("completion" if name.startswith("combined") else "contact") if name in issue.ARMS else name
        )
        scores[name], loss[name] = control.base.decompose(np.column_stack((db, z)), correct, group, known)
        writers[name] = control.base.decompose(z, proposed, previous["groups"], known)[0]
    require(
        np.array_equal(scores["completion"], answers["results"][:, 3])
        and np.array_equal(scores["contact"], h["results"][:, 1 + issue.ORDER.ARMS.index("contact")]),
        "original endpoint failure",
    )
    labels = SimpleNamespace(family=answers["family"])
    return control.base.summarize(role, labels, masks, h["distinct"], scores, loss, controls, writers)


def run(scope):
    updates, metadata = issue.load(PIN)
    require(control.custody.ORDER == issue.PREVIOUS, "unexpected source")
    original = issue.ORDER.load(issue.PREVIOUS)
    archive, _ = control.custody.grade.frozen.openings()
    h, _ = control.custody.openings()
    out = {}
    for role in issue.ORDER.ROLES:
        stats = compare(
            role, updates[role], metadata[role], *(control.subset(z, role) for z in (original, archive, h))
        )
        out[role] = stats
        print(role, stats["points"], stats["confidence"]["combined_poisson - completion"])
    doc = dict(
        order=PIN,
        grade=control.custody.GRADE,
        code=data.digest(__file__),
        results=out,
        scope=scope.report(),
        process=usage.process(),
        promotion=False,
    )
    path = issue.ROOT.parent / "odds.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
        f.write("\n")
    print(data.digest(path))


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(scope)
    print(usage.process(), scope.report())
