"""Fixed per-operation inputs and reach summaries. No labels or target-conditioned positions."""

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import novel_features as evidence
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_operator as physical
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = physical.ROOT
PIN = "7889b4f4d4f4af43ca60f90f7f34086c37a0a4a7fc6f689c55c3fa51dd1049a0"


def binding():
    return dict(
        roster=PIN,
        physical=physical.binding(),
        names=list(evidence.NAMES),
        summary=list(evidence.SUMMARIES),
        features=io.digest(evidence.__file__),
        issuer=io.digest(__file__),
        role="fit",
        allow_evaluation=False,
        allow_promotion=False,
    )


def run():
    _, q = physical.load(PIN)
    _, h = physical.supply.load(physical.PARENTS)
    for key in ("global_id", "degree", "code", "boundary", "offsets", "physical"):
        del q[key]
    flags = np.load(
        checked(
            physical.supply.catalogue.ISO / "flags.npy", physical.supply.grid.origin.binding("fit")["flags"]
        ),
        allow_pickle=False,
        mmap_mode="r",
    )
    x, s = evidence.project(q, h, flags, physical.ARM)
    ix = ROOT / "features.npz"
    with ix.open("xb") as f:
        np.savez(f, features=x, summary=s, fold=h["fold"], side=h["side"], ptr=q["ptr"], width=q["width"])
    return dict(
        binding=binding(),
        sha=io.digest(ix),
        shape=list(x.shape),
        rows=len(s),
        min=x.min(0).tolist(),
        max=x.max(0).tolist(),
    )


def load(pin):
    doc = read_receipt(ROOT / "features.json", pin)
    require(doc["binding"] == binding(), "changed operator features")
    with np.load(checked(ROOT / "features.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report.update(scope=scope.report(), process=usage.process())
    print(report["shape"], report["scope"], report["process"])
    io.stamp(ROOT / "features.json", report)
