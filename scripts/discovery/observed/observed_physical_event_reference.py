"""Apply the original environmental hazard issuer to previously authenticated test geometry."""

import hashlib
import io
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    event_fit,
    refit_model,
)
from scripts.discovery import (
    observed_bridge_channel as channel,
)
from scripts.discovery import (
    observed_event as event,
)
from scripts.discovery import (
    observed_physical_extend as ext,
)
from scripts.discovery import (
    observed_physical_reference as base,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery.refit_model_data import require

AUTHORITY = "166f2425e02ca47b7c96e555664ce6fcb446eb59076b728ca4e353509cdf161f"
FIT = "ce88b2c304e79847750b618484cb70f4cdcfa06093660f595fc7d9f0bd808389"
ROOT = base.ROOT / "environment"


def load(path, pin):
    blob = path.read_bytes()
    require(not path.is_symlink() and hashlib.sha256(blob).hexdigest() == pin, "wrong reference")
    if path.suffix == ".json":
        return json.loads(blob)
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def publish(scope):
    root = base.ROOT / "reference"
    old = load(base.ROOT / "authority.json", AUTHORITY)
    prices = load(base.ROOT / "authority.npz", old["prices"])
    doc = load(root / "receipt.json", old["reference"])
    x = load(root / "profile.npz", doc["profile"])
    inv = load(root / "drawing.npz", doc["inputs"]["sha256"])
    raw = SimpleNamespace(index=x["raw"], values=x["ions"], **inv)
    v = channel.Conditional(source=raw, **{k: x[k] for k in ext.VIRTUAL})
    require(
        np.array_equal(raw.sid[raw.index], prices["sid"])
        and np.array_equal(x["scores"], prices["scores"])
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "wrong source",
    )
    trial = event.trial("ion_hazard_issue")
    refit_model.configure()
    torch.use_deterministic_algorithms(True)
    nets = event_fit.models(trial.TRAIN, FIT)
    z, stats = event.physical.apply(trial, nets, v)
    effect = event.unique(trial, z)[event.arms(trial).index("environment")]
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "authority.npz"
    with path.open("xb") as f:
        np.savez(f, **dict(prices, paired=prices["final"], delta=effect, final=x["scores"] + effect))
    receipt = dict(
        driver=data.digest(__file__),
        control=AUTHORITY,
        proof=event.proof(trial, FIT),
        prices=data.digest(path),
        stats=stats,
        usage=usage.process(),
        scope=scope.report(),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )
    with (ROOT / "authority.json").open("x") as f:
        json.dump(receipt, f, allow_nan=False, indent=2)
    print(data.digest(ROOT / "authority.json"), receipt["prices"], stats, receipt["reserved"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(usage.process(), scope.report())
