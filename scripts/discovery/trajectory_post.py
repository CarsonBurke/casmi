"""Static post-training comparison of all three fitted transfer maps."""

import argparse
import json

import torch

from casmi import usage
from scripts.discovery import fit_projection, trajectory_fit, trajectory_weights
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt


def inspect(pin):
    fit = trajectory_fit.ROOT / "fit"
    receipt = read_receipt(fit / "fit.json", pin)
    path = fit / "weights.pt"
    require(
        receipt["contract"] == trajectory_fit.contract() and data.digest(path) == receipt["weights"],
        "unverified fit",
    )
    states = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require(tuple(states) == trajectory_fit.ARMS, "wrong weights")
    x = fit_projection.load().spectra
    require(len(x) == 70902 and x.width == 65536, "wrong role")
    stats = trajectory_weights.exposure(x)
    del x
    return {k: trajectory_weights.audit(state, *stats) for k, state in states.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    opts = parser.parse_args()
    out = trajectory_fit.ROOT / "post.json"
    require(not out.exists(), "post-fit audit already stored")
    with usage.Scope() as scope:
        report = inspect(opts.fit)
    report.update(
        fit=opts.fit,
        reader=data.digest(trajectory_weights.__file__),
        code=data.digest(__file__),
        process=usage.process(),
        scope=scope.report(),
    )
    with out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for k in trajectory_fit.ARMS:
        print(k, report[k]["power"], report[k]["support"][0])
    print(data.digest(out), report["process"], report["scope"])


if __name__ == "__main__":
    main()
