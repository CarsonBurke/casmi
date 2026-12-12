"""Complete only the missing directed products and seal a sparse K3 supplement."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_three_verify as oracle
from scripts.discovery import rival_three_plan as plan
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = plan.ROOT
PLAN = "7f8681bd22726435b69e4e499c4bc62d866479e0d4c3bd02fc207218fe30ef49"


@njit(cache=True)
def copy(ids, offsets, ref, starts, source, out):
    for d in ids:
        i = ref[d]
        a, b = starts[i], starts[i + 1]
        s, e = offsets[d], offsets[d + 1]
        if b - a != e - s:
            raise ValueError("inconsistent product count")
        out[s:e] = source[a:b]


def reuse(x, off, mass, path):
    for j, name in enumerate(plan.plan.ROLES):
        ids = np.flatnonzero(x.role == j)
        if not len(ids):
            continue
        doc = plan.base._proof(name, plan.base.PINS[name])
        n = doc["stats"]["drawings"]
        total = doc["stats"]["total"]

        def read(key, dtype, size, name=name, doc=doc):
            return plan.plan.build.read(plan.base.ROOT / name, doc, key, dtype, (size,))

        starts = read("offsets", "<i4", n + 1)
        active = read("active", "?", n)
        require(active[x.reference[ids]].all(), "inactive reference row")
        for key, out in [("mass", mass), ("path", path)]:
            copy(ids, off, x.reference, starts, read(key, out.dtype.str, total), out)
    twin = np.flatnonzero(x.root != np.arange(len(x.root)))
    for out in (mass, path):
        copy(twin, off, x.root, off, out, out)


def validate(x, graph, off, path, mass):
    n = len(x.parts)
    ids = np.unique(
        np.r_[
            np.flatnonzero(x.role >= 0),
            np.flatnonzero(x.root != np.arange(n)),
            np.argsort(np.diff(off))[-16:],
            np.arange(0, len(x.db), 257),
            np.arange(len(x.db), n, 4093),
        ]
    )
    counts, err = oracle.verify(ids, graph, off, path, mass)
    require(counts.sum() == np.diff(off)[ids].sum(), "incomplete deletion verification")
    return dict(drawings=len(ids), counts=counts.tolist(), error=float(err))


def run(scope, pool):
    doc = read_receipt(ROOT / "plan.json", PLAN)
    require(doc["binding"] == plan.binding(), "changed census")
    x = plan.io.load(ROOT / "plan.npz", doc["sha256"])
    graph = plan.compact(pool, x.db, x.h)
    off = plan.project.offsets(x, np.arange(len(x.parts)))
    require(off[-1] == doc["stats"]["total"], "invalid CSR")
    pending = x.kind != 255
    pending[x.sample] = False
    path = np.empty(off[-1], np.int32)
    mass = np.empty(off[-1], np.float32)
    for dest, source in [(path, x.paths), (mass, x.mass)]:
        plan.project.scatter(x.sample, off, dest, source)
    print("remaining", pending.sum(), usage.process(), flush=True)
    report = plan.project.generate(
        doc, x, graph, x.kind, x.loc, np.flatnonzero(pending).astype(np.int32), off, path, mass, pool
    )
    reuse(x, off, mass, path)
    audit = validate(x, graph, off, path, mass)
    print("verified", audit, usage.process(), flush=True)
    files = {}
    for k, values in [("mass", mass), ("path", path)]:
        p = ROOT / k
        with p.open("xb") as f:
            values.tofile(f)
        p.chmod(0o444)
        files[k] = digest(p)
    ids = np.r_[x.db, x.h + doc["stats"]["base"] - 1]
    require(np.all(np.diff(ids) > 0) and ids[-1] < doc["stats"]["drawings"], "bad axis")
    files["index"] = plan.io.save(ROOT / "index.npz", ids=ids, offsets=off)
    plan.io.publish(
        ROOT / "receipt.json",
        scope,
        plan=PLAN,
        base=plan.base.PINS["fit"],
        bank=plan.BANK,
        files=files,
        stats=doc["stats"],
        verification=audit,
        report=report,
        program=digest(__file__),
        fit_only=True,
        evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(4, grant())) as pool:
        run(scope, pool)
