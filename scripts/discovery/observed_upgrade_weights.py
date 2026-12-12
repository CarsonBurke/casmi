"""Export exactly one state from verified event-fit ancestry."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from casmi import usage
from scripts.discovery import cross_formula_fit, event_fit, yield_reader_fit
from scripts.discovery import observed_upgrade_reader as reader
from scripts.discovery import refit_model_data as data
from scripts.discovery.observed_bundle import require, verified

ROOT = Path("data/tmp/discovery_observed_upgrade_20261212")
CROSS = "c3980ac332dbd057a8b6e09cf2a4adae3b60419fb7ad9d55ee28149f5ed3ca25"
REPEAT = "6a22030c494c2027fe3c4ae48086ce4af538481d1114a3a276a8bd6d694464a9"


def source(arm):
    if arm == "repeat":
        return yield_reader_fit, REPEAT
    require(arm in cross_formula_fit.ARMS, "unknown state")
    return cross_formula_fit, CROSS


def binding(arm):
    stage, fit = source(arm)
    return dict(
        schema="casmi.discovery.reader.state.v1",
        fit=fit,
        arm=arm,
        parent=data.digest(stage.__file__),
        exporter=data.digest(__file__),
        modules={
            m.__name__: data.digest(m.__file__)
            for m in (event_fit, reader.cross_formula, reader.yield_reader)
        },
    )


def load(arm, pin):
    proof = binding(arm)
    root = ROOT / "state" / arm
    require(root.resolve() == root.absolute() and not (root / "receipt.json").is_symlink(), "aliased state")
    doc = json.loads(verified(root / "receipt.json", pin))
    require(doc["binding"] == proof and not (root / "reader.pt").is_symlink(), "changed export")
    return verified(root / "reader.pt", doc["weights"]), doc


def network(arm, pin):
    raw, _ = load(arm, pin)
    state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    return reader.network(state, arm)


def export(arm, scope):
    proof = binding(arm)
    stage, fit = source(arm)
    parent = event_fit.verify(stage, fit)
    require(proof == binding(arm), "changed checkpoint lineage")
    payload = verified(Path(parent["parent"]["artifact"]), parent["weights"])
    states = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    require(tuple(states) == stage.ARMS and arm in states, "wrong checkpoint")
    state = states[arm]
    # Clone the selected tensors to avoid serializing an underlying storage
    # that another optimization arm might also reference.
    values = {k: v.detach().clone() for k, v in state.items()}
    require(all(v.isfinite().all().item() for v in values.values()), "invalid reader")
    dest = ROOT / "state" / arm
    dest.parent.mkdir(parents=True, exist_ok=True)
    require(not dest.exists(), "reader already emitted")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        temp = Path(tmp)
        torch.save(values, temp / "reader.pt")
        doc = dict(
            binding=proof,
            weights=data.digest(temp / "reader.pt"),
            source=parent["weights"],
            params=sum(v.numel() for v in values.values()),
            bytes=(temp / "reader.pt").stat().st_size,
            usage=usage.process(),
            scope=scope.report(),
        )
        check = temp / "receipt.json"
        check.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        for path in temp.iterdir():
            path.chmod(0o444)
        pin = data.digest(check)
        temp.rename(dest)
    output = network(arm, pin).state_dict()
    require(
        output.keys() == state.keys() and all(torch.equal(output[k], state[k]) for k in output),
        "portable reader parameters changed",
    )
    print("state", pin, arm, doc["params"], doc["weights"], doc["bytes"], usage.process(), scope.report())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm")
    args = cli.parse_args()
    with usage.Scope() as resources:
        export(args.arm, resources)
