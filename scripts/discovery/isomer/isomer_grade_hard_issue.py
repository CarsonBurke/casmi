"""Replay two matched catalogue encoders differing only in training exposure.

The published 38064 numerical kernel is byte-pinned. Its arm labels name
two array positions internally. At this boundary both positions must hold
the catalogue architecture.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import usage
from casmi.inverse import isomer
from scripts.discovery import isomer_grade_issue as first
from scripts.discovery import panel_ancestry, panel_nested, panel_spectra
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ISSUER = "1961f516a1095c8f05327467d9592a0f1245ccf10890fe582e558b49060ae9b8"
ENCODER = "fe9e4a0a355ea818c55c8d5efa8f2c74fdc794621964d86ac27218b9b3ac8ee6"
ARMS = ("stratified", "hard")
ROOT = first.ROOT.parent / "hard-issue"


def load_models(payload, pin, device):
    require(hashlib.sha256(payload).hexdigest() == pin, "changed model bytes")
    states = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    require(type(states) is dict and tuple(states) == ARMS, "wrong hard exposure model order")
    models = {}
    for name, state in states.items():
        with torch.device("meta"):
            model = isomer.Isomer("catalogue")
        schema = model.state_dict()
        require(
            state.keys() == schema.keys()
            and all(
                type(v) is torch.Tensor
                and v.dtype == torch.float32
                and v.shape == schema[k].shape
                and torch.isfinite(v).all()
                for k, v in state.items()
            ),
            "changed model architecture",
        )
        model.load_state_dict(state, strict=True, assign=True)
        models[name] = model.to(device).requires_grad_(False).eval()
    return models


def load(plan, pin):
    from scripts.discovery import isomer_hard_fit as trainer

    root = trainer.ROOT / "fit"
    decl = trainer.declaration(root)
    raw = (root / "fit.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "different fit")
    record = json.loads(raw)
    parent = panel_ancestry.Parent(**record["parent"])
    require(
        record["contract"] == trainer.contract()
        and record["trainer"] == data.digest(trainer.__file__)
        and plan.sha256 == data.PLAN
        and tuple(record["teacher"]) == data.TEACHER
        and record["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and record["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and all(record["binding"][k] == v for k, v in data.contract().items())
        and record["binding"]["n"] == 70902
        and record["binding"]["scans"] == 424020
        and record["allow_promotion"] is False
        and Path(parent.artifact) == decl["output"]
        and Path(parent.receipt) == decl["receipt"],
        "wrong catalogue fit or physical role",
    )
    digest = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(record["weights"] == digest, "unexpected weights")
    return load_models(Path(parent.artifact).read_bytes(), digest, "cuda")


def slots(models):
    require(
        tuple(models) == ARMS and all(m.policy == "catalogue" for m in models.values()),
        "mixed architecture or exposure",
    )
    return dict(zip(first.ARMS, models.values(), strict=True))


def proof(fit, bank, layout):
    require(
        data.digest(first.__file__) == ISSUER and data.digest(isomer.__file__) == ENCODER,
        "changed published implementation",
    )
    previous = first.binding(fit, bank, layout)
    return dict(
        **{k: v for k, v in previous.items() if k not in ("issuer", "arms")},
        arms=list(ARMS),
        issuer=data.digest(__file__),
        kernel=ISSUER,
        architecture="catalogue",
    )


def write(scores, report):
    with TemporaryDirectory(dir=ROOT.parent, prefix=".hard-issue-") as tmp:
        stage = Path(tmp)
        with (stage / "scores.f32").open("xb") as f:
            f.write(scores)
        report["sha256"] = data.sha(scores)
        (stage / "scores.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(ROOT)
    return data.digest(ROOT / "scores.json")


def tape(pin, fit):
    raw = (ROOT / "scores.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "wrong score receipt")
    receipt = json.loads(raw)
    require(proof(fit, *first.stream.open_bank(first.BANK)) == receipt["binding"], "changed score binding")
    path = ROOT / "scores.f32"
    shape = tuple(receipt["binding"]["shape"])
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size == 4 * np.prod(shape),
        "invalid storage",
    )
    z = np.memmap(path, dtype="<f4", mode="r", shape=shape)
    require(data.sha(z) == receipt["sha256"], "changed score array")
    return z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "issue"))
    parser.add_argument("--fit", required=True)
    opts = parser.parse_args()
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    base.configure()
    with usage.Scope() as scope:
        plan = panel_nested.Plan()
        models = load(plan, opts.fit)
        bank, layout = first.stream.open_bank(first.BANK)
        issued = proof(opts.fit, bank, layout)
        scores, times = first.score(plan, slots(models), bank, layout, profile=opts.command == "profile")
        require(
            issued == proof(opts.fit, *first.stream.open_bank(first.BANK)),
            "changed support or implementation",
        )
    report = dict(
        binding=issued,
        timings=times,
        usage=usage.process(),
        scope=scope.report(),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    if scores is not None:
        print("Frozen", write(scores, report), flush=True)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
