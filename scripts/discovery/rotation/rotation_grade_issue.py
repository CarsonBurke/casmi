"""Issue only the rotating catalogue fits. Share sealed fixed-control rows at grade."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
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
    round_models,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade_issue as fixed
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_rotation_grade_20261211")
ISSUE = ROOT / "issue"
KERNEL = "066ed1bbbddba80d4ec04a3816475428e347777b778434b00c564dd03e5e9b52"
ROUND = "509a509e3d9fc0d97db248a2d4faee249cb2399baaee77e1e33d345151aaf8e7"
ROUND_FIT = "f2e57ab3a99f574c999d040202f4f24ec4ec59856cbc379d9ad6662c152a9109"
open_bank = fixed.open_bank


def roster(names, prior):
    """Use each fixed control once, in the same order as its rotating counterpart."""
    require(
        prior
        and prior[0] == "catalogue"
        and names
        and len(names) == len(set(names))
        and set(names) <= set(prior),
        "unknown or duplicate treatment",
    )
    controls = ("catalogue", *(name for name in names if name != "catalogue"))
    fresh = tuple("rot_" + name for name in names)
    require(len(set(controls + fresh)) == len(controls) + len(fresh), "colliding score names")
    return controls, fresh


def arms():
    from scripts.discovery import rotation_fit

    controls, fresh = roster(rotation_fit.ARMS, fixed.arms())
    return controls + fresh


def read_receipt(path, pin):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 2**20, "invalid receipt path")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "untrusted receipt")
    return json.loads(raw)


def binding(fit, original, old_fit, bank, layout):
    from scripts.discovery import rotation_fit, rotation_support

    require(data.digest(fixed.__file__) == KERNEL, "changed scoring kernel")
    require(original == ROUND and old_fit == ROUND_FIT, "changed fixed controls")
    old = fixed.binding(old_fit, bank, layout)
    prior = read_receipt(fixed.ISSUE / "scores.json", original)
    require(old == prior["binding"], "different reference population or recipe")
    controls, fresh = roster(rotation_fit.ARMS, old["arms"])
    contract = rotation_fit.contract()
    require(
        contract["base"] == isomer_fit.contract()
        and contract["arms"] == list(rotation_fit.ARMS)
        and contract["rotation"] == rotation_support.RECEIPT_SHA
        and len(contract["rotation"]) == 64,
        "different rival support or training recipe",
    )
    # Reuse the same binding for every part of inference, including physical
    # query order, representative axes and the two projections' release pins.
    return dict(
        old,
        fit=fit,
        round=original,
        round_fit=old_fit,
        round_contract=old["contract"],
        controls=list(controls),
        arms=list(fresh),
        shape=[len(fresh), old["shape"][1]],
        kernel=KERNEL,
        issuer=data.digest(__file__),
        rotation=contract["rotation"],
        contract=isomer_fit.contract_digest(contract),
    )


def load(plan, pin):
    from scripts.discovery import rotation_fit as trainer

    root = trainer.ROOT / "fit"
    decl = trainer.declaration(root)
    doc = read_receipt(root / "fit.json", pin)
    fixed.check_recipe(doc, fit_projection._binding(), trainer.ARMS)
    parent = panel_ancestry.Parent(**doc["parent"])
    path = Path(parent.artifact)
    require(
        doc["contract"] == trainer.contract()
        and doc["trainer"] == data.digest(trainer.DRIVER)
        and tuple(doc["teacher"]) == data.TEACHER
        and plan.sha256 == data.PLAN
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and doc["allow_promotion"] is False
        and path == decl["output"] == root / "weights.pt"
        and Path(parent.receipt) == decl["receipt"]
        and not decl["parents"]
        and decl["schedule"] == ("fit",),
        "unexpected rotating fit, schedule or role",
    )
    identity = panel_ancestry._identity(path)
    digest = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(doc["weights"] == digest and doc["weight_bytes"] == identity[2], "unverified checkpoint")
    states = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    models = fixed.restore(states, tuple(trainer.ARMS), round_models.make, "cuda")
    require(panel_ancestry._identity(path) == identity, "checkpoint changed during load")
    # Retain the literal treatment names through inference, so the existing
    # smooth and combined arms see their signed continuous input exactly once.
    return models


@dataclass(frozen=True)
class Rows:
    """A read-only logical stack with distinct physical ownership for each tape."""

    control: np.memmap
    current: np.memmap
    indices: tuple[int, ...]

    @property
    def dtype(self):
        return self.current.dtype

    @property
    def shape(self):
        return (len(self.indices) + len(self.current), self.current.shape[1])

    def __iter__(self):
        for source, indices in ((self.control, self.indices), (self.current, range(len(self.current)))):
            for i in indices:
                try:
                    yield source[i]
                finally:
                    fixed.stream.release_pages(source)


def join(prices, reference, current, proof):
    old = tuple(reference["arms"])
    base = tuple(proof["controls"])
    new = tuple(proof["arms"])
    require(
        len(old) == len(set(old))
        and len(new) == len(set(new))
        and all(a.startswith("rot_") for a in new)
        and (base, new) == roster(tuple(a.removeprefix("rot_") for a in new), old)
        and tuple(reference["shape"]) == prices.shape
        and tuple(proof["shape"]) == current.shape
        and prices.shape[0] == len(old)
        and current.shape[0] == len(new)
        and prices.dtype == current.dtype == np.float32
        and prices.shape[1] == current.shape[1],
        "incompatible control prices or arm order",
    )
    rows = Rows(prices, current, tuple(old.index(arm) for arm in base))
    return rows, dict(
        proof,
        new_arms=list(new),
        new_shape=list(current.shape),
        arms=list(base + new),
        shape=list(rows.shape),
    )


def tape(pin, fit):
    # The whole prior issue is authenticated before mapping any control row.
    signed = read_receipt(ISSUE / "scores.json", pin)["binding"]
    proof = binding(fit, signed["round"], signed["round_fit"], *open_bank())
    current = fixed.open_prices(ISSUE, pin, proof)
    previous, ref = fixed.tape(proof["round"], proof["round_fit"])
    return join(previous, ref, current, proof)


def write(scores, report, scope):
    require(
        tuple(scores.shape) == tuple(report["binding"]["shape"])
        and scores.dtype == torch.float32
        and scores.is_contiguous(),
        "wrong tape layout",
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with TemporaryDirectory(dir=ROOT, prefix=".issue-") as tmp:
        stage = Path(tmp)
        with (stage / "scores.f32").open("xb") as file:
            # Score blocks fit in a bounded host transfer buffer. A block can
            # cross model boundaries because every arm is row contiguous.
            chunk = min(2**24, scores.numel())
            buf = torch.empty(chunk, dtype=scores.dtype, pin_memory=scores.is_cuda)
            for part in scores.view(-1).split(chunk):
                host = buf[: len(part)].copy_(part).numpy()
                require(file.write(host) == host.nbytes, "short score write")
                h.update(host)
        report.update(sha256=h.hexdigest(), usage=usage.process(), scope=scope.report())
        (stage / "scores.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(ISSUE)
    return data.digest(ISSUE / "scores.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "issue"))
    parser.add_argument("--fit", required=True)
    parser.add_argument("--round", default=ROUND)
    parser.add_argument("--round-fit", default=ROUND_FIT)
    opts = parser.parse_args()
    require(not ISSUE.exists() and not ISSUE.is_symlink(), "already issued")
    fixed.base.configure()
    with usage.Scope() as scope:
        pins = (opts.fit, opts.round, opts.round_fit)
        bank, layout = open_bank()
        proof = binding(*pins, bank, layout)
        plan = panel_nested.Plan()
        models = load(plan, opts.fit)
        require(["rot_" + key for key in models] == proof["arms"], "changed model order")
        prices, timings = fixed.score(models, plan.rows(0), bank, layout, profile=opts.command == "profile")
        require(proof == binding(*pins, *open_bank()), "changed scoring inputs")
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
