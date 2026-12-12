"""Freeze ranking-blind independent decoder scores on the three exposed v13 panels."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import observed_issue, observed_writer_score, refit_model
from scripts.discovery import retrieval_agree_audit as prior
from scripts.discovery import retrieval_agree_issue as previous
from scripts.discovery import retrieval_free as fit
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = fit.ROOT / "issue"


def proof(generation):
    return dict(
        code=digest(__file__),
        generation=generation,
        fit=digest(fit.__file__),
        controls=prior.ISSUE,
        inputs=previous.proof(prior.GENERATION, prior.PREPARED),
        encoder=digest(observed_issue.__file__),
        allow_promotion=False,
    )


def read(name, generation, pin):
    doc = read_receipt(ROOT / "receipt.json", pin)
    require(name in previous.PANELS and doc["proof"] == proof(generation), "wrong release")
    path = ROOT / f"{name}.npy"
    require(
        digest(path) == doc[name]["sha256"] and not path.is_symlink() and not path.stat().st_mode & 0o222,
        "changed price tape",
    )
    prices = previous.read(name, prior.GENERATION, prior.PREPARED, prior.ISSUE)
    scores = np.load(path, allow_pickle=False)
    require(scores.shape == prices["agree"].shape and np.isfinite(scores).all(), "score axis")
    return dict(prices, free=scores)


@torch.inference_mode()
def run(generation):
    refit_model.configure()
    network = fit.load(generation)
    report = dict(proof=proof(generation))
    with TemporaryDirectory(dir=ROOT.parent) as temp:
        stage = Path(temp)
        for name in previous.PANELS:
            started = perf_counter()
            sparse, owner, drawing, packed = previous.projected(name, prior.PREPARED)
            layout = SimpleNamespace(offsets=np.r_[0, (np.diff(sparse[0]) > 0).cumsum()])
            q = observed_issue.encode(network, sparse, layout)
            values = observed_writer_score.Structure(network, q, refit.unpack)(packed, owner, drawing)
            path = stage / f"{name}.npy"
            np.save(path, values, allow_pickle=False)
            path.chmod(0o400)
            report[name] = dict(seconds=perf_counter() - started, sha256=digest(path), rows=len(owner))
            print(name, report[name], flush=True)
            del sparse, owner, drawing, packed, q
        (stage / "receipt.json").write_text(json.dumps(report, indent=2))
        require(not ROOT.exists(), "already issued")
        stage.rename(ROOT)
    print("Frozen", digest(ROOT / "receipt.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generation", required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        run(args.generation)
    print(usage.process(), scope.report(), torch.cuda.max_memory_reserved() / 2**30)
