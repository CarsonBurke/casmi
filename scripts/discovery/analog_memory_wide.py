"""Issue independent donor support on the exact blind 39787 product positions."""

from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.e2s import isomers
from casmi.eval.transfer import checked
from casmi.inverse import analog_memory_wide as law
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_rank as ranking
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_analog_raw_20261212/wide")
PIN = "7e05506a6e3a0e34242189818cac1ce4acfac4e17be7df1ab4c7d0688e735afe"
support = ranking.encode.support
inputs = ranking.scan.source.selection.inputs
NAMES = law.NAMES


def binding():
    return dict(
        schema="casmi.discovery.analog-wide.v1",
        producer=io.digest(__file__),
        ranking=PIN,
        flags=inputs.binding()["flags"],
        dependency=ranking.binding(),
        code={
            m.__name__: io.digest(m.__file__)
            for m in (law, law.odds, law.rank, law.local_transduction, law.local_parent)
        },
        names=list(NAMES),
        promotion=False,
    )


def issue():
    start = perf_counter()
    _, rows = ranking.load(PIN)
    _, cand = support.load(ranking.encode.verify.PIN)
    _, source = ranking.scan.source.load(ranking.scan.PIN)
    flags = np.load(
        checked(inputs.prior.ISO / "flags.npy", inputs.binding()["flags"]),
        allow_pickle=False,
        mmap_mode="r",
    )
    parent = flags[source["sid"]]
    natural = (parent & (isomers.COCONUT | isomers.LOTUS)) != 0
    require(natural[source["eq"][source["tier"]]].all(), "impossible supplemental donor")
    ready = perf_counter()
    values = law.features(cand, source, natural, rows)
    done = perf_counter()
    payload = ROOT / "values.npy"
    with payload.open("xb") as out:
        np.save(out, values, allow_pickle=False)
    return dict(
        binding=binding(),
        sha=io.digest(payload),
        shape=list(values.shape),
        order=io.sha(rows["order"]),
        counts=(values > 0).sum(axis=0).tolist(),
        maximum=values.max(axis=0).tolist(),
        load_s=ready - start,
        features_s=done - ready,
        write_s=perf_counter() - done,
    )


def load(pin):
    doc = read_receipt(ROOT / "receipt.json", pin)
    require(doc["binding"] == binding(), "different parent selection")
    values = np.load(checked(ROOT / "values.npy", doc["sha"]), mmap_mode="r", allow_pickle=False)
    require(
        list(values.shape) == doc["shape"] and values.dtype == np.float32 and values.shape[1] == len(NAMES),
        "incorrect feature axis",
    )
    return doc, values


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k != "binding"})
    io.stamp(ROOT / "receipt.json", doc)
