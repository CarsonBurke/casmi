"""Fit the locked conditional model separately for each projected acquisition role."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.discovery import attachment_rank as learned
from scripts.discovery import attachment_rank_fit as fit
from scripts.discovery import attachment_rank_verify as verify
from scripts.discovery import parent_rank_run as parent
from scripts.discovery import sibling
from scripts.discovery.far_proposer_grammar import require, sha
from scripts.discovery.parent_rank_witness import cohorts

ROOT = Path("data/tmp/discovery_attachment_apply_20261211")
PARAMETERS = ROOT / "projected.npz"
FIT = ROOT / "projected.json"


def roles(fold, train, deployment):
    require(
        train.shape == fold.shape == deployment.shape[1:] and train.dtype == deployment.dtype == bool,
        "unregistered roles",
    )
    return (fold != 0) & train & deployment


def train_mask(keep, tape):
    owners, counts = tape["owner"], tape["counts"]
    use = keep[owners]
    rows = np.repeat(use, counts)
    require(keep[owners[use]].all() and use.any(), "no training support")
    x = tape["x"][rows]
    z = np.column_stack([x, tape["z"][rows, 0]])
    labels = (counts[use], owners[use], tape["target"][use])
    a, i = fit.train(x, *labels)
    b, j = fit.train(z, *labels)
    return a, b, dict(owners=len(np.unique(owners[use])), questions=int(use.sum()), steps=[i, j])


def build():
    source = json.loads(checked(learned.REPORT, verify.FIT).read_bytes())
    for name, digest in source["sources"].items():
        checked(sibling(name), digest)
    frozen = json.loads(checked(learned.build.REPORT, source["tape"]).read_bytes())
    with np.load(checked(learned.build.OUT, frozen["tape"]), allow_pickle=False) as data:
        tape = dict(data)
    _, _, _, _, train, deployment = cohorts()
    _, saved = parent.models()
    require(np.array_equal(saved[:-1], deployment), "parent source projection differs")
    eligibility = roles(tape["fold"], train, deployment)
    unique, index = np.unique(eligibility, axis=0, return_inverse=True)
    print("projections", len(deployment), len(unique), process(), flush=True)
    with threadpool_limits(1), ThreadPoolExecutor(max_workers=min(2, grant())) as pool:
        fitted = list(pool.map(lambda mask: train_mask(mask, tape), unique))
    prior, full, reads = zip(*fitted, strict=True)
    np.savez(
        PARAMETERS,
        eligible=eligibility,
        projection=deployment,
        prior=np.stack(prior)[index],
        full=np.stack(full)[index],
    )
    return dict(
        features=source["tape"],
        recipe=verify.FIT,
        parent=parent.FITTED,
        domain=parent.DOMAINS,
        trainer=sha(Path(__file__)),
        parameters=sha(PARAMETERS),
        fits=list(reads),
        assignment=index.tolist(),
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    require(not FIT.exists() and not PARAMETERS.exists(), "existing projection")
    with Scope() as use:
        result = build()
    result.update(process=process(), usage=use.report())
    with FIT.open("x") as f:
        f.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(sha(FIT), result["process"], result["usage"])
