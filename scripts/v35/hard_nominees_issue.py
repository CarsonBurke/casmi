"""Issue all prespecified ambiguity-weighted scores on authenticated anonymous slates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.v34.nomination_model import sha as digest
from scripts.v34.slate_physics import require
from scripts.v35 import hard_nominees as issuer
from scripts.v35 import slates


def means(scores, off, order):
    require(tuple(scores) == issuer.ARMS and (np.diff(off) > 0).all(), "unregistered arms or missing slot")
    result = {}
    for name, value in scores.items():
        require(
            value.shape == order.shape and value.dtype == np.float64 and np.isfinite(value).all(),
            "invalid score vector",
        )
        result["hard_" + name] = np.add.reduceat(value[order], off[:-1]) / np.diff(off)
    return result


def issue(fit_sha):
    dest = issuer.ROOT / "slate"
    if dest.exists():
        raise FileExistsError(dest)
    model = issuer.load(issuer.FIT, fit_sha)
    d = slates.transfer()
    scores = issuer.predict(model, d["start"], d["ion_off"], d["obs"], d["global"])
    off, order, slots = slates.assignment()
    aggregated = means(scores, off, order)
    with TemporaryDirectory(dir=issuer.ROOT) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        np.savez(stage / "scores.npz", **aggregated)
        result = dict(
            schema=slates.SCHEMA,
            projection=slates.PROJECTION,
            physics=slates.PHYSICS,
            model=slates.MODEL,
            forward=slates.tape.FORWARD,
            fit=fit_sha,
            fit_role="fit",
            grid_sha=issuer.provenance.FIT,
            weights=fit_sha,
            slots=slots,
            arms=list(aggregated),
            direction="higher",
            allow_promotion=False,
            code=digest(__file__),
            aggregation="Arithmetic mean of every acquisition in each Direct slot",
            scans=slates.SCANS,
            instances=slates.INSTANCES,
            peaks=slates.PEAKS,
            scored=slates.SLOTS,
            empty=0,
            predictions=digest(stage / "scores.npz"),
        )
        (stage / "receipt.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        sha = digest(stage / "receipt.json")
        stage.rename(dest)
    print(dest, sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-sha", required=True)
    issue(parser.parse_args().fit_sha)
