"""Size and bind the disjoint FIT atlas before full accumulation."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import observed_calibration_atlas as atlas
from scripts.discovery import observed_search_training as training
from scripts.discovery import panel_nested, transfer_fit
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_charge_calibration_20261212")
SAMPLE = (0, 18000, 36000, 54000)


def proof():
    return dict(
        schema="casmi.discovery.recurrent.atlas.v1",
        fit=training.fit_projection.RECEIPT_SHA,
        spectra=training.panel_spectra.RECEIPT_SHA,
        owners=training.fit_projection.OWNERS_SHA,
        plan=data.PLAN,
        modules={
            m.__name__: data.digest(m.__file__)
            for m in (atlas, atlas.lattice, atlas.chem, training, transfer_fit, panel_nested)
        },
        issuer=data.digest(__file__),
        allow_promotion=False,
    )


def axes():
    plan = panel_nested.Plan()
    fold = transfer_fit.folds(plan)
    axis = plan._a
    keep = axis.assignment[axis.family] != 0
    family = axis.family[keep]
    owners, vectors = training.rel_bank_issue._fit_formula()
    require(
        np.array_equal(axis.owners[keep], owners)
        and len(owners) == len(fold) == len(family) == len(vectors)
        and vectors.min() >= 0
        and vectors.max() < 256
        and vectors.dtype.kind in "iu",
        "wrong FIT axes",
    )
    return owners, atlas.values(vectors.astype(np.uint8)), family, fold


def report(stage, name, payload):
    page = stage / name
    require(not page.exists(), "duplicate publication")
    (stage / "receipt.json").write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")
    dest = ROOT / name
    require(not dest.exists() and not dest.is_symlink(), "already published")
    stage.rename(dest)
    print(data.digest(dest / "receipt.json"), payload["usage"], payload["scope"], flush=True)


def profile(scope):
    binding = proof()
    owners, identity, family, fold = axes()
    start = perf_counter()
    cache = {}
    info = []
    q = 0
    for batch, truth in training.blocks():
        end = q + len(batch.owners)
        if any(q <= pivot < end for pivot in SAMPLE):
            now = perf_counter()
            block = atlas.collect(batch, truth)
            prefix = f"b{q}_"
            cache[prefix + "formula"] = block.formula
            cache[prefix + "key"] = block.key
            cache[prefix + "owner"] = block.owner
            info.append(
                dict(
                    begin=q,
                    n=end - q,
                    owners=data.sha(batch.owners),
                    scans=len(batch),
                    peaks=len(batch.mz),
                    matched=block.hits,
                    events=len(block.key),
                    atoms=len(block.formula),
                    elapsed=perf_counter() - now,
                )
            )
            print(info[-1], flush=True)
        q = end
    require(q == len(fold) and len(info) == len(SAMPLE) and binding == proof(), "incomplete FIT input")
    ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "sample"
        stage.mkdir()
        np.savez(stage / "partial.npz", **cache)
        doc = dict(
            proof=binding,
            blocks=info,
            elapsed=perf_counter() - start,
            sha256=data.digest(stage / "partial.npz"),
            usage=usage.process(),
            scope=scope.report(),
            axes=list(map(data.sha, (owners, identity, family, fold))),
        )
        report(stage, "profile", doc)


if __name__ == "__main__":
    with usage.Scope() as job:
        profile(job)
