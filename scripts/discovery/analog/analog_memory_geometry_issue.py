"""Signed absolute cooperative-reader increments on all raw C,H,W offers, never labels."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_geometry as layout
from scripts.discovery import analog_memory_geometry_marks as marks
from scripts.discovery import cooperative_cleavage_issue as cooperative
from scripts.discovery import inverse_writer as io
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_geometry_device as device
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "49775a75a9404f966edd8c5d507e5b306ce5375d184a884d4055ab18e4ecfbf0"
FIT = "72d84a2e5782c11747a0f2895637305b914bcae1b59154d225e09b5e81308e56"
PRIOR = "062186b345e290bbb20e36e397d2e67afeef3d022ba18e82996228614082f913"
TRIAL = direct.event.trial("cooperative_cleavage_issue")
ARMS = ("geometry", "affinity", "like", "factor")
ROOT = layout.ROOT


def binding():
    return dict(
        geometry=marks.binding(),
        marks=PIN,
        db=PRIOR,
        evidence=direct.proof(TRIAL, FIT),
        factor=cooperative.PARENT,
        pack=io.digest(device.__file__),
        issuer=io.digest(__file__),
        arms=list(ARMS),
        promotion=False,
    )


def prepare(rows, attached, role, tag):
    start = perf_counter()
    v, slots, second = layout.load_source(role, tag)
    require(np.array_equal(slots >= 0, v.source.index != 0), "incorrect padding")
    t = perf_counter()
    counts, graph = layout.gather_geometry(rows, role, tag, v, second)
    directed = marks.attachment(attached, role, tag, v, counts)
    docs = dict(
        load=t - start,
        gather=perf_counter() - t,
        owners=io.sha(v.source.owners),
        slots=io.sha(slots),
        active=int((slots >= 0).sum()),
        virtual=len(v.owner),
    )
    return v, second, directed, graph, docs


def shared(a, b, limit):
    """Map one physical occurrence per owner and spelling back to the earlier projection."""

    def index(z):
        i, j = np.nonzero(z)
        return i, j, i * limit + z[i, j]

    ai, aj, ak = index(a)
    bi, bj, bk = index(b)
    _, p, q = np.intersect1d(ak, bk, return_indices=True)
    require(np.array_equal(ai[p], bi[q]), "cross-owner collision")
    result = np.full(b.shape, -1, np.int32)
    result[bi[q], bj[q]] = aj[p]
    return result


def project(rows, attached, nets):
    require(set(ARMS).issubset(nets), "incorrect reader list")

    def read(batch):
        args = batch.arguments("combined")
        return torch.stack(tuple(nets[k](*args) for k in ARMS[:-1]) + (nets["factor"](*args[:-1]),))

    results, reports, common = {}, {}, {}
    seq = iter(layout.ORDER)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(prepare, rows, attached, *next(seq))
        prev = None
        for role, tag in layout.ORDER:
            t = perf_counter()
            v, second, directed, graph, doc = pending.result()
            doc["wait"] = perf_counter() - t
            nxt = next(seq, None)
            pending = executor.submit(prepare, rows, attached, *nxt) if nxt else None
            if prev != role:
                info, fields = marks.scans.columns(role)
                scan = fields["features"].read()[0]
                prev = role
            require(
                info["values"] == io.sha(v.source.values) and info["roster"] == doc["owners"], "unknown scan"
            )
            key = role + "_" + tag
            ids = getattr(rows[1], key)[v.source.index]
            start = perf_counter()
            pack = device.Pack(v, second, scan, directed, graph)
            t = perf_counter()
            z = pack.evaluate(read, native_bf16=True)
            require(z.shape == (len(ARMS), *ids.shape), "broken restored output")
            doc.update(
                pack=t - start,
                infer=perf_counter() - t,
                reserved=torch.cuda.max_memory_reserved() / 2**30,
                allocated=torch.cuda.max_memory_allocated() / 2**30,
            )
            del pack, v, second, directed, graph
            for peer, earlier in results.items():
                if peer.startswith(role + "_") and not peer.endswith("_id"):
                    mapping = shared(results[peer + "_id"], ids, rows[0]["n"] + 1)
                    common[peer + "_" + tag] = direct.compare(earlier, z, mapping)
            results[key], results[key + "_id"] = z, ids
            reports[key] = doc
            print(key, doc, usage.process(), flush=True)
    return results, reports, common


def issue():
    start = perf_counter()
    proof = binding()
    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == proof["evidence"]["source"]["physical"]["workspace"],
        "wrong CUBLAS configuration",
    )
    direct.event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    with ThreadPoolExecutor(max_workers=1) as exe:
        staged = exe.submit(layout.load, marks.PIN)
        nets = direct.event.event_fit.models(TRIAL.TRAIN, FIT)
        nets["factor"] = cooperative.reference()
        attached = marks.load(PIN)
        rows = staged.result()
    t = perf_counter()
    results, reports, common = project(rows, attached, nets)
    path = ROOT / "effects.npz"
    with path.open("xb") as f:
        np.savez(f, **results)
    return dict(
        binding=proof,
        sha=io.digest(path),
        reports=reports,
        common=common,
        ready=t - start,
        project=perf_counter() - t,
    )


def load(pin):
    doc = read_receipt(ROOT / "effects.json", pin)
    require(doc["binding"] == binding(), "changed generated measurement")
    with np.load(checked(ROOT / "effects.npz", doc["sha"]), allow_pickle=False) as f:
        data = dict(f)
    for key, r in doc["reports"].items():
        ids, values = data[key + "_id"], data[key]
        require(
            values.shape == (len(ARMS), *ids.shape)
            and np.isfinite(values).all()
            and values.dtype == np.float32
            and not values[:, ids == 0].any()
            and np.count_nonzero(ids) == r["active"],
            "corrupt measurement",
        )
    return doc, data


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k not in ("reports", "binding")}, flush=True)
    io.stamp(ROOT / "effects.json", doc)
