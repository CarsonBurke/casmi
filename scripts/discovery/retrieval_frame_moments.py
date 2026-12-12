"""Measure the nonlinear frame potential of the two normalized Duplex towers."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from casmi import usage
from scripts.discovery import fit_projection, panel_nested
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery import retrieval_amplitude_issue as duplex
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_retrieval_frame_20261212")
CONTROL = "16072f627ffdaaa71f1ed8f70ede3a377781256151ce977a7c08a8e20337a8af"


def geometry(x, y, *, scale=24):
    require(x.shape == y.shape and len(x) > 1, "different query and key populations")
    n = len(x)
    matched = (x * y).sum(1).mean().item()
    result = dict(owners=n, matched=matched)
    means = torch.stack((x.mean(0), y.mean(0))).double()
    gram = torch.stack((x.T @ x, y.T @ y)).double() / n
    for tag, moments in (("original", gram), ("centered", gram - means[:, :, None] * means[:, None, :])):
        trace = moments.diagonal(dim1=1, dim2=2).sum(1)
        squared = moments.square().sum((1, 2))
        cross = (moments[0] * moments[1]).sum()
        result[tag] = dict(
            trace=trace.tolist(),
            frame=squared.tolist(),
            rank=(trace.square() / squared).tolist(),
            rms=scale * cross.sqrt().item(),
        )
    result["mean_power"] = means.square().sum(1).tolist()
    return result


@torch.inference_mode()
def measure(model, table):
    started = perf_counter()
    n = len(table.groups)
    query = torch.empty(n, 1024, device="cuda")
    candidate = torch.empty_like(query)
    for j, ids in enumerate(torch.arange(n, device="cuda").split(data.BATCH)):
        idx, weight = table.observations(ids)
        q, _ = model.spectrum(idx, weight.float())
        c = model.candidate(table.fingerprints(ids))
        query[ids] = q[:, -1024:] / 24
        candidate[ids] = c[:, -1024:]
        if j == 3:
            torch.cuda.synchronize()
            print("First four blocks", perf_counter() - started, flush=True)
    out = geometry(query, candidate)
    require(all(abs(v - 1) < 1e-5 for v in out["original"]["trace"]), "not normalized")
    out["seconds"] = perf_counter() - started
    return out


def run(trial, pin, names):
    base.configure()
    plan = panel_nested.Plan()
    networks = trial.load(plan, pin)
    inputs = fit_projection.load()
    require(len(inputs.groups) == 70902, "wrong training axis")
    table = data.Device(inputs)
    scores = {k: measure(networks[k], table) for k in names}
    return dict(generation=pin, code=digest(__file__), scores=scores, allow_promotion=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        if args.frame:
            from scripts.discovery import retrieval_frame_issue as frame

            result = run(frame, args.frame, frame.NAMES)
            path = ROOT / "directions.json"
        else:
            result = run(duplex, CONTROL, ("duplex",))
            path = ROOT / "control.json"
    result.update(
        scope=scope.report(), process=usage.process(), reserved=torch.cuda.max_memory_reserved() / 2**30
    )
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(path, digest(path), result)
