"""Price exact exposed W1, H1 and NP500 offers without loading any label or rank."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import observed_issue, observed_search, observed_writer_score, refit_model
from scripts.discovery import retrieval_agree as fit
from scripts.discovery import retrieval_agree_inputs as inputs
from scripts.discovery import retrieval_production as duplex
from scripts.discovery import retrieval_v13_issue as previous
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = fit.ROOT / "issue"
CONTROL = "f1cc2d87680b2bcf755afb0fa4afb0f611373bc5e1bfc234dc30a56942ab177a"
PANELS = ("w1", "h1", "np500")


def proof(generation, prepared):
    return dict(
        code=digest(__file__),
        control=CONTROL,
        generation=generation,
        prepared=prepared,
        inputs=digest(inputs.__file__),
        fit=digest(fit.__file__),
        issuer=digest(previous.__file__),
        score=digest(observed_writer_score.__file__),
        allow_promotion=False,
    )


def projected(name, prepared):
    if name == "w1":
        ids, slots, _, drawing, packed = previous.drawings.load(previous.PACK)
        signed = previous.raw.receipt("history", previous.FIT, previous.ISSUE)
        x = observed_search.load("history", signed["axes"]["history"]["search"])
        require(np.array_equal(ids, x.ids), "changed query axis")
        return x.sparse, slots["owner"].to_numpy(), drawing, packed
    table = inputs.load(name, prepared)
    return (table["ptr"], table["idx"], table["w"]), table["owner"], table["drawing"], table["packed"]


def read(name, generation, prepared, issue):
    doc = read_receipt(ROOT / "receipt.json", issue)
    require(name in PANELS and doc["proof"] == proof(generation, prepared), "wrong release")
    path = ROOT / f"{name}.npz"
    require(
        digest(path) == doc[name]["sha256"] and not path.is_symlink() and not path.stat().st_mode & 0o222,
        "wrong tape",
    )
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


@torch.inference_mode()
def run(generation, prepared):
    refit_model.configure()
    models = {"agree": fit.load(generation), "duplex": duplex.load(previous.FIT)}
    report = dict(proof=proof(generation, prepared))
    with TemporaryDirectory(dir=ROOT.parent) as temp:
        stage = Path(temp)
        for name in PANELS:
            started = perf_counter()
            sparse, owner, drawing, packed = projected(name, prepared)
            sizes = np.diff(sparse[0])
            layout = type("Layout", (), {"offsets": np.r_[0, (sizes > 0).cumsum()]})
            prices = dict(depth=sizes)
            for tag, network in models.items():
                if name == "w1" and tag == "duplex":
                    prices[tag] = previous.load(CONTROL)
                    continue
                q = observed_issue.encode(network, sparse, layout)
                scores = observed_writer_score.Structure(network, q, refit.unpack)
                prices[tag] = scores(packed, owner, drawing)
            path = stage / f"{name}.npz"
            np.savez(path, **prices)
            path.chmod(0o400)
            report[name] = dict(seconds=perf_counter() - started, sha256=digest(path), rows=len(owner))
            print(name, report[name], flush=True)
            del sparse, owner, drawing, packed
        (stage / "receipt.json").write_text(json.dumps(report, indent=2))
        require(not ROOT.exists(), "already issued")
        stage.rename(ROOT)
    print("Frozen", digest(ROOT / "receipt.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generation", required=True)
    p.add_argument("--prepared", required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        run(args.generation, args.prepared)
    print(usage.process(), scope.report(), torch.cuda.max_memory_reserved() / 2**30)
