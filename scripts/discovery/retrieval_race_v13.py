"""Price both complementary production readers on the exposed panels with labels absent."""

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
from scripts.discovery import retrieval_free_issue as control
from scripts.discovery import retrieval_race_production as fit
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = fit.ROOT / "v13"
FREE = "cf5a3a09ba5acca039c1df751d0436812e3a1b23c345eccb229a4a12c21f616e"


def proof(generation):
    return dict(
        code=digest(__file__),
        fit=generation,
        producer=fit.contract(),
        controls=FREE,
        inputs=control.proof(fit.FREE),
        allow_promotion=False,
    )


def read(name, generation, pin):
    doc = read_receipt(ROOT / "receipt.json", pin)
    require(name in control.previous.PANELS and doc["proof"] == proof(generation), "wrong panel")
    path = ROOT / f"{name}.npy"
    require(
        digest(path) == doc[name]["sha256"] and not path.is_symlink() and not path.stat().st_mode & 0o222,
        "changed prices",
    )
    scores = np.load(path, allow_pickle=False)
    prices = control.read(name, fit.FREE, FREE)
    require(scores.shape == (2, len(prices["free"])) and np.isfinite(scores).all(), "bad axis")
    prices.update(dict(zip(fit.ARMS, scores, strict=True)))
    prices["three"] = (prices["free"] + prices["rank"] + prices["adaptive"]) / 3
    prices["four"] = (prices["free"] + prices["rank"] + prices["adaptive"] + prices["duplex"]) / 4
    return prices


@torch.inference_mode()
def run(generation):
    refit_model.configure()
    models = [fit.load(arm, generation) for arm in fit.ARMS]
    report = dict(proof=proof(generation))
    with TemporaryDirectory(dir=ROOT.parent) as temp:
        stage = Path(temp)
        for name in control.previous.PANELS:
            start = perf_counter()
            sparse, owner, drawing, packed = control.previous.projected(name, control.prior.PREPARED)
            layout = SimpleNamespace(offsets=np.r_[0, (np.diff(sparse[0]) > 0).cumsum()])
            values = []
            for model in models:
                q = observed_issue.encode(model, sparse, layout)
                values.append(observed_writer_score.Structure(model, q, refit.unpack)(packed, owner, drawing))
            path = stage / f"{name}.npy"
            np.save(path, np.stack(values), allow_pickle=False)
            path.chmod(0o400)
            report[name] = dict(seconds=perf_counter() - start, sha256=digest(path), rows=len(owner))
            print(name, report[name], flush=True)
            del sparse, owner, drawing, packed
        (stage / "receipt.json").write_text(json.dumps(report, indent=2))
        require(not ROOT.exists() and report["proof"] == proof(generation), "changed implementation")
        stage.rename(ROOT)
    print("Frozen", digest(ROOT / "receipt.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        run(args.fit)
    print(usage.process(), scope.report(), torch.cuda.max_memory_reserved() / 2**30)
