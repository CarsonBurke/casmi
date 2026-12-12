"""Independent visible-only reference for the single separated readout, from archived raw geometry."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import selection_density, selection_production, yield_reader
from scripts.discovery import (
    cross_formula_fit,
    event_fit,
    event_issue,
    observed_cross,
    observed_path_check,
    observed_search,
    path_reader_fit,
    refit_model,
)
from scripts.discovery import observed_path_reference as ref
from scripts.discovery import observed_upgrade_weights as weights
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.observed_upgrade_stage import DENSITY
from scripts.discovery.refit_model_data import digest

ARM = "separated"
OUTPUT = weights.ROOT / ARM
REPLAY = "1d8211660b7059497a7844934deaf3f4aaa962431e1e85e36716fc3074906295"


def corrections(model, table, ids, cap):
    """Two absolute energies from the original issuer, with unrelated arms elided."""
    args = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        nominal, difference = model.response(*args, table.neighbors[ids]).unbind(0)
        result = torch.stack((nominal, nominal + difference))
    return result, args[0][0].overflow | args[3].batch.overflow


def control():
    metadata = event_fit.verify(cross_formula_fit, weights.CROSS)
    raw = verified(Path(metadata["parent"]["artifact"]), metadata["weights"])
    model = cross_formula_fit.make(ARM)
    model.load_state_dict(torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")[ARM])
    v, prices = ref.source()
    p = observed_path_check.SECONDARY
    doc = ref.old.load(ref.ROOT / "secondary.json", p)
    require(doc["control"] == ref.AUTHORITY and doc["driver"] == digest(ref.__file__), "different geometry")
    payload = ref.old.load(ref.ROOT / "secondary.npz", doc["sha256"])
    two = ref.observed_two_channel.Inputs(**payload, role=v.role, menu=v.menu, bridge=v.sha256, sha256=p)
    table = path_reader_fit.Physical(v, two, v.sites)
    table.neighbors = yield_reader.cache(table.peaks)
    trial = SimpleNamespace(TRAIN=path_reader_fit, ARMS=("nominal", "integrated"), corrections=corrections)
    z = event_issue.increments(trial, model.eval().cuda(), table)
    data = {k: prices[k] for k in ("sid", "groups", "ids", "positions", "scores", "native")}
    data["response"] = v.restore(z).cpu().numpy()
    return data


def run(scope):
    require(os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8", "incorrect workspace")
    require(not OUTPUT.with_suffix(".json").exists(), "already issued")
    replay = json.loads(verified(weights.ROOT / "replay.json", REPLAY))
    require(replay["fit"] == weights.CROSS, "wrong state")
    refit_model.configure()
    torch.use_deterministic_algorithms(True)
    data = control()
    grid = observed_search.catalogue()
    table = selection_production.read(DENSITY, grid, observed_search.search.exclusions([]))
    groups = data["groups"]
    data["density"] = selection_density.project(table.dense(), groups)
    for name, shift in (("none", 0), ("fixed", data["density"])):
        base = data["scores"] + shift
        physical = data["response"]
        data[name + "_nominal"] = base + physical[0]
        data[name + "_integrated"] = base + physical[1]
        data[name + "_hierarchy"] = observed_cross.hierarchy(groups, base, *physical)
    path = OUTPUT.with_suffix(".npz")
    with path.open("xb") as f:
        np.savez(f, **data)
    doc = dict(
        schema="casmi.discovery.deployment.test.v1",
        visible_only=True,
        fit=weights.CROSS,
        arm=ARM,
        state=replay["model"],
        replay=REPLAY,
        source=ref.AUTHORITY,
        secondary=observed_path_check.SECONDARY,
        prices=digest(path),
        producer=digest(__file__),
        density=selection_production.RECEIPT,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        usage=usage.process(),
        scope=scope.report(),
    )
    report = OUTPUT.with_suffix(".json")
    with report.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(digest(report), doc)


if __name__ == "__main__":
    with usage.Scope() as account:
        run(account)
