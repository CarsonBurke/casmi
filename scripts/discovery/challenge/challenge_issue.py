"""Score independent, fully trained inverse models over a single physical catalogue stream.

All arms take the original measured spectra. The stored tape has one row per new
fit. The separate judge can reuse earlier decisions only on these same axes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    fit_projection,
    isomer_fit,
    panel_ancestry,
    panel_nested,
    panel_spectra,
    refit_spectra,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import rotation_grade_issue as rotation
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_challenge_grade_20261212")
ISSUE = ROOT / "issue"
ROTATION_FIT = "00dda81bf0d99128360327022907c3360223cd9ba2590e7e643ac87a4f422afc"
ROTATION_ISSUE = "27bcc3dbd13ce646869c12d533415c137e311db876208ee74f0098f640ded3ee"
ROTATION_CODE = "0a48d22d0ef97ebed7d4462d1ca44596076e05c1bed525f47062a19984e59d7d"
NAMES = ("risk", "exchange", "acquisition", "tower", "joint")
open_bank = kernel.open_bank


def arms():
    from scripts.discovery import challenge_fit

    require(tuple(challenge_fit.ARMS) == NAMES, "changed treatment order")
    return NAMES


def control(bank, layout):
    """Verify the comparison population without reading scores or any answers."""
    require(data.digest(rotation.__file__) == ROTATION_CODE, "changed reference issuer")
    expected = rotation.binding(ROTATION_FIT, rotation.ROUND, rotation.ROUND_FIT, bank, layout)
    receipt = rotation.read_receipt(rotation.ISSUE / "scores.json", ROTATION_ISSUE)
    require(
        receipt["binding"] == expected
        and expected["arms"] == ["rot_catalogue", "rot_pair"]
        and expected["shape"] == [2, kernel.stream.COMPARISONS]
        and expected["allow_promotion"] is False,
        "different comparison population",
    )
    return expected


def binding(fit, bank, layout):
    from scripts.discovery import challenge_fit

    ref = control(bank, layout)
    names = arms()
    contract = challenge_fit.contract()
    require(
        contract["base"] == isomer_fit.contract()
        and contract["arms"] == list(names)
        and contract["rotation"] == ref["rotation"]
        and contract["trainer"] == data.digest(challenge_fit.DRIVER),
        "different candidate draws or treatment recipe",
    )
    return dict(
        ref,
        fit=fit,
        rotation_fit=ROTATION_FIT,
        rotation_issue=ROTATION_ISSUE,
        rotation_contract=ref["contract"],
        arms=list(names),
        shape=[len(names), ref["shape"][1]],
        model=contract["trainer"],
        issuer=data.digest(__file__),
        contract=isomer_fit.contract_digest(contract),
        observations="original",
    )


def load(plan, pin):
    """Authenticate role, complete step count, source hashes and checkpoint before inference."""
    from scripts.discovery import challenge_fit as trainer

    root = trainer.ROOT / "fit"
    decl = trainer.declaration(root)
    doc = rotation.read_receipt(root / "fit.json", pin)
    names = arms()
    kernel.check_recipe(doc, fit_projection._binding(), names)
    parent = panel_ancestry.Parent(**doc["parent"])
    path = Path(parent.artifact)
    require(
        doc["contract"] == trainer.contract()
        and doc["trainer"] == data.digest(trainer.DRIVER)
        and tuple(doc["teacher"]) == data.TEACHER
        and plan.sha256 == data.PLAN
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and doc["binding"]["n"] == 70902
        and doc["binding"]["scans"] == 424020
        and doc["allow_promotion"] is False
        and path == decl["output"] == root / "weights.pt"
        and Path(parent.receipt) == decl["receipt"]
        and not decl["parents"]
        and decl["schedule"] == ("fit",),
        "incorrect inverse ancestry or fit population",
    )
    identity = panel_ancestry._identity(path)
    digest = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(doc["weights"] == digest and doc["weight_bytes"] == identity[2], "unverified checkpoint")
    states = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    models = kernel.restore(states, names, trainer.make, "cuda")
    require(panel_ancestry._identity(path) == identity, "checkpoint changed during load")
    return models


def tape(pin, fit):
    """Check the entire row-major payload before handing the judge read-only scores."""
    proof = binding(fit, *open_bank())
    return kernel.open_prices(ISSUE, pin, proof), proof


@torch.inference_mode()
def score(models, pairs, bank, layout, *, profile):
    require(tuple(models) == NAMES, "changed model registry")
    x = refit_spectra.load().for_fit(pairs)
    require(np.array_equal(x.owners, bank.owners) and len(x.scan) == 106004, "changed measurement order")
    # Complementary views affect training only. Keep the same input for every encoder.
    q = kernel.queries(models, x, layout.order, adapter=lambda _, plain: plain)
    del x
    end = len(bank.bits)
    stream = kernel.stream
    windows = (
        [(a, a + 32 * stream.TILE) for a in (end // 16, end // 2, 7 * end // 8)] if profile else [(0, end)]
    )
    prices, timings = kernel.sweep(
        q, models, stream.Stream(bank, layout), layout, windows, stream.COMPARISONS, verify=True
    )
    del q
    expected = sum(
        np.maximum(0, np.minimum(layout.ends, b) - np.maximum(layout.starts, a)).sum() for a, b in windows
    )
    # Keep one host synchronization across all five rows, no dense host copy.
    covered = torch.stack([row.isfinite().sum(dtype=torch.int32) for row in prices])
    require(
        (profile or expected == stream.COMPARISONS) and (covered == int(expected)).all().item(),
        "incomplete or nonfinite scores",
    )
    return None if profile else prices, timings


def write(scores, report, scope):
    """Seal each score exactly once in arm order, with a bounded host transfer window."""
    proof = report["binding"]
    require(
        tuple(proof["arms"]) == NAMES
        and tuple(scores.shape) == tuple(proof["shape"])
        and len(scores) == len(NAMES)
        and scores.dtype == torch.float32
        and scores.is_contiguous(),
        "wrong score layout",
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with TemporaryDirectory(dir=ROOT, prefix=".issue-") as tmp:
        stage = Path(tmp)
        with (stage / "scores.f32").open("xb") as f:
            buf = torch.empty(min(2**24, scores.numel()), dtype=scores.dtype, pin_memory=scores.is_cuda)
            for piece in scores.view(-1).split(len(buf)):
                host = buf[: len(piece)].copy_(piece).numpy()
                require(f.write(host) == host.nbytes, "short score write")
                h.update(host)
        report.update(sha256=h.hexdigest(), usage=usage.process(), scope=scope.report())
        (stage / "scores.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(ISSUE)
    return data.digest(ISSUE / "scores.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "issue"))
    parser.add_argument("--fit", required=True)
    opts = parser.parse_args()
    require(not ISSUE.exists() and not ISSUE.is_symlink(), "already issued")
    kernel.base.configure()
    with usage.Scope() as scope:
        bank, layout = open_bank()
        proof = binding(opts.fit, bank, layout)
        plan = panel_nested.Plan()
        models = load(plan, opts.fit)
        prices, timings = score(models, plan.rows(0), bank, layout, profile=opts.command == "profile")
        require(proof == binding(opts.fit, *open_bank()), "changed score axes")
        report = dict(
            binding=proof,
            timings=timings,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        if prices is not None:
            print("Frozen", write(prices, report, scope), flush=True)
    report.update(usage=usage.process(), scope=scope.report())
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
