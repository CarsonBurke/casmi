"""Reconstruct mid-training states without changing the original 40921 trajectory."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import observed_writer_score as score
from scripts.discovery import retrieval_null as null
from scripts.discovery import retrieval_production as fit
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_retrieval_early_20261212")
ISSUE = ROOT / "issue"
STEPS = (1, 3, 6, 12)
FIT = null.previous.previous.FIT


class Update(fit.Update):
    def __init__(self, arm, table, extra):
        super().__init__(arm, table, None)
        self.snapshots = extra

    def select(self, epoch, batch):
        if batch == 0 and epoch in STEPS:
            self.snapshots[epoch] = {k: v.clone() for k, v in self.net.state_dict().items()}
        return super().select(epoch, batch)


def proof():
    return dict(
        code=digest(__file__),
        reference=FIT,
        passes=list(STEPS),
        axes=null.proof(),
        encode=digest(null.__file__),
        allow_promotion=False,
    )


def read(name, pin):
    doc = read_receipt(ISSUE / "receipt.json", pin)
    path = ISSUE / f"{name}.npz"
    require(
        name in null.previous.PANELS
        and doc["proof"] == proof()
        and not path.is_symlink()
        and not path.stat().st_mode & 0o222
        and digest(path) == doc[name]["sha256"],
        "bad early scores",
    )
    prior = null.prior
    prices = null.previous.read(name, prior.GENERATION, prior.PREPARED, prior.ISSUE)
    with np.load(path, allow_pickle=False) as z:
        require(
            all(x.shape == prices["duplex"].shape and np.isfinite(x).all() for x in z.values()),
            "wrong prices",
        )
        return dict(prices, **z)


def train():
    original = read_receipt(fit.FIT / "receipt.json", FIT)
    require(fit.contract() == original["contract"], "generation mismatch")
    fit.reference.base.configure()
    table = fit.train.Table()
    fit.audit(table.stats, original["schedule"])
    torch.cuda.empty_cache()
    snapshots = {}
    model, stats = fit.catalogue_fit.optimize(sys.modules[__name__], fit.ARM, table, snapshots, max(STEPS))
    require(
        stats["loss"] == original["model"]["loss"][: max(STEPS)] and stats["steps"] == 1668,
        "changed training prefix",
    )
    snapshots[max(STEPS)] = model.state_dict()
    require(tuple(snapshots) == STEPS, "missed parameters")
    return snapshots, stats


@torch.inference_mode()
def issue(snapshots, report):
    models = {
        k: fit.round_grade_issue.restore({fit.ARM: v}, (fit.ARM,), fit.amplitude.make, "cuda")[fit.ARM]
        for k, v in snapshots.items()
    }
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        for name in null.previous.PANELS:
            start = perf_counter()
            sparse, owner, drawing, packed = null.previous.projected(name, null.prior.PREPARED)
            scores = {}
            for k, net in models.items():
                q = null.encode(net, sparse)
                scores[f"e{k}"] = score.Structure(net, q, refit.unpack)(packed, owner, drawing)
            path = stage / f"{name}.npz"
            np.savez(path, **scores)
            path.chmod(0o400)
            report[name] = dict(rows=len(owner), seconds=perf_counter() - start, sha256=digest(path))
            print(name, report[name], flush=True)
            del sparse, owner, drawing, packed, q
        (stage / "receipt.json").write_text(json.dumps(report, allow_nan=False, indent=2))
        require(not ISSUE.exists(), "duplicate release")
        stage.rename(ISSUE)
    print("Frozen", digest(ISSUE / "receipt.json"))


if __name__ == "__main__":
    with usage.Scope() as scope:
        started = perf_counter()
        states, stats = train()
        torch.cuda.empty_cache()
        issue(states, dict(proof=proof(), model=stats, setup_and_train_s=perf_counter() - started))
    print(usage.process(), scope.report(), torch.cuda.max_memory_reserved() / 2**30)
