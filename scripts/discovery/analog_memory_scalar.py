"""Acquire one fitted scalar reader on the existing authenticated C and W geometry."""

import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_geometry_issue as source
from scripts.discovery import inverse_writer as io
from scripts.discovery import observed_scalar_reference as reader
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = source.ROOT
REFERENCE = "bd870987de18a189c6e2eaed5c3b9153ae3ee254831a6766eda68749f9c03a98"
ORDER = tuple((role, tag) for role, tag in source.layout.ORDER if tag in ("c", "w"))


def binding():
    return dict(
        geometry=source.binding(),
        reference=REFERENCE,
        reader=io.digest(reader.__file__),
        fit=reader.FIT,
        trainer=io.digest(reader.conditional_innovation_fit.__file__),
        settings=reader.PARAMETERS,
        publisher=io.digest(__file__),
        promotion=False,
    )


def issue():
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "unknown CUDA settings")
    start = perf_counter()
    reference = read_receipt(ROOT / "effects.json", REFERENCE)
    require(reference["binding"] == source.binding(), "different physical support")
    reader.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    outputs, report, shared = {}, {}, {}
    with ThreadPoolExecutor(max_workers=1) as jobs:
        stage = jobs.submit(source.layout.load, source.marks.PIN)
        model, settings = reader.state()
        model.cuda()
        require(model.calibration() == settings, "different calibrated likelihood")
        marks = source.marks.load(source.PIN)
        layout = stage.result()
        ready = perf_counter()
        seq = iter(ORDER)
        first = jobs.submit(source.prepare, layout, marks, *next(seq))
        for role, tag in ORDER:
            key = role + "_" + tag
            t = perf_counter()
            v, second, directed, graph, doc = first.result()
            doc["wait"] = perf_counter() - t
            nxt = next(seq, None)
            first = jobs.submit(source.prepare, layout, marks, *nxt) if nxt else None
            require(
                all(doc[k] == reference["reports"][key][k] for k in ("owners", "slots", "active", "virtual")),
                "different measured candidate addresses",
            )
            if tag == "c":
                proof, fields = source.marks.scans.columns(role)
                scan = fields["features"].read()[0]
            require(
                proof["roster"] == doc["owners"] and proof["values"] == io.sha(v.source.values),
                "unverified scans",
            )
            t = perf_counter()
            pack = source.device.Pack(v, second, scan, directed, graph)
            made = perf_counter()
            values = pack.read(model, "combined", native_bf16=True)
            doc.update(
                pack=made - t,
                infer=perf_counter() - made,
                reserved=torch.cuda.max_memory_reserved() / 2**30,
                allocated=torch.cuda.max_memory_allocated() / 2**30,
            )
            ids = getattr(layout[1], key)[v.source.index]
            require(values.shape == ids.shape, "unrestored proposal")
            if tag == "c":
                earlier = ids
            else:
                mapping = source.shared(earlier, ids, layout[0]["n"] + 1)
                shared[role] = source.direct.compare(outputs[role + "_c"][None], values[None], mapping)
            outputs[key] = values
            report[key] = doc
            print(key, doc, flush=True)
            del pack, v, second, directed, graph
    path = ROOT / "scalar.npz"
    with path.open("xb") as f:
        np.savez(f, **outputs)
    return dict(
        binding=binding(),
        reports=report,
        common=shared,
        sha=io.digest(path),
        load_s=ready - start,
        physics_s=perf_counter() - ready,
    )


def load(pin):
    doc = read_receipt(ROOT / "scalar.json", pin)
    require(doc["binding"] == binding(), "different response state")
    with np.load(checked(ROOT / "scalar.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k not in ("reports", "binding")})
    io.stamp(ROOT / "scalar.json", doc)
