"""Read the active amplitude curves from a frozen response trial without answer access."""

import argparse
import json

import torch

from casmi import usage
from scripts.discovery import retrieval_response as model
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt


def curves(pin):
    root = model.ROOT / "fit"
    doc = read_receipt(root / "fit.json", pin)
    path = root / "weights.pt"
    require(
        doc["contract"] == model.contract()
        and doc["weights"] == digest(path)
        and path.stat().st_size == doc["weight_bytes"]
        and not path.is_symlink(),
        "untrusted knot source",
    )
    state = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    result = {}
    for arm in model.ARMS:
        x = state[arm]["knots"].float()
        shape = (2 if arm == "conditional" else 1, 2, 1 if arm == "global" else 8, 9)
        require(
            tuple(x.shape) == shape
            and torch.isfinite(x).all()
            and state[arm]["edges"].tolist() == list(model.CHANNELS[1:-1]),
            "wrong response table",
        )
        result[arm] = {}
        for condition in [0] if len(x) == 1 else [-1, 0, 1]:
            y = x[0] if not condition else x[0] + condition * x[1]
            log_gain = 4 * y.tanh()
            correction = (log_gain[..., 1:] - log_gain[..., :-1]) / (2 * torch.log(torch.tensor(2.0)))
            powers = correction + torch.tensor([1.0, 0.5])[:, None, None]
            result[arm][condition] = dict(
                gain=log_gain.exp().tolist(),
                secant_powers=powers.tolist(),
            )
            # Width covers [1/1024,1/4], between negligible and dominant tokens.
            print(arm, condition, "relative 1/1024 vs 1/4 gain", (log_gain[..., 3] - log_gain[..., 7]).exp())
    return dict(fit=pin, code=digest(__file__), curves=result, allow_promotion=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    with usage.Scope() as scope:
        report = curves(parser.parse_args().fit)
    report.update(scope=scope.report(), process=usage.process())
    target = model.ROOT / "curves.json"
    with target.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(target, digest(target), report["process"], report["scope"])
