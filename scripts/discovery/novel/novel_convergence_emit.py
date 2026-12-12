"""Seal exact writer-only and mixed prefixes with the original metric alias contract."""

from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_rank as policy
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = policy.ROOT
PIN = "7e05506a6e3a0e34242189818cac1ce4acfac4e17be7df1ab4c7d0688e735afe"
CONTROL = "14d57540bc2e75ee65058fc5bb463949ee78478153ee7af633dee5ec200383d0"
narrow = policy.narrow


def binding():
    return dict(
        scores=PIN,
        narrow=CONTROL,
        law=narrow.binding(),
        policy=policy.binding(),
        operator=io.digest(__file__),
        allow_promotion=False,
        oracle_inventory=False,
    )


def compare(links, issued):
    """Check the exact original molecular positions, including the retained index and ties."""
    _, prior = narrow.load(CONTROL)
    _, original, _ = policy.encode.narrow.model.load(policy.encode.narrow.PIN)
    _, data = policy.encode.support.load(policy.encode.verify.PIN)
    known = data["previous"][links["order"]]
    previous = len(narrow.policy.ARMS)
    current = len(policy.ARMS)
    old_index = narrow.policy.ARMS.index("opportunity")
    n = len(original["ptr"]) - 1
    for name, p, width in (("", 1, 0), ("mixed_", 2, 128)):
        aoff, boff = prior[name + "off"], issued[name + "off"]
        arank, brank = prior[name + "position"], issued[name + "position"]
        a = (np.arange(n) * previous + old_index)[:, None] * p + np.arange(p)
        b = (np.arange(n) * current)[:, None] * p + np.arange(p)
        la = np.diff(aoff)[a.ravel()]
        lb = np.diff(boff)[b.ravel()]
        require(np.array_equal(la, lb), "different control lengths")
        ia = np.arange(la.sum()) + np.repeat(aoff[a.ravel()] - np.r_[0, la.cumsum()[:-1]], la)
        ib = np.arange(lb.sum()) + np.repeat(boff[b.ravel()] - np.r_[0, lb.cumsum()[:-1]], lb)
        x, y = arank[ia], brank[ib].copy()
        fresh = y >= width
        q = np.repeat(np.arange(n * p) // p, la)[fresh]
        k = known[links["ptr"][q] + y[fresh] - width]
        require((k >= 0).all(), "new writer in original control")
        y[fresh] = k - original["ptr"][q] + width
        require(np.array_equal(x, y), "different narrow output")
    require(
        np.allclose(prior["shift"][:, old_index], issued["shift"][:, 0], rtol=0, atol=1e-12),
        "different narrow normalizers",
    )


def issue():
    start = perf_counter()
    _, links = policy.load(PIN)
    sid, joint = narrow.policy.controls()
    _, graphs, raw = policy.encode.verify.load(policy.encode.PIN)
    ready = perf_counter()
    values, report = narrow.issue_prefixes(
        links["scores"], sid, joint, links, narrow.Registry(raw, graphs["offset"])
    )
    emitted = perf_counter()
    compare(links, values)
    path = ROOT / "emitted.npz"
    with path.open("xb") as f:
        np.savez(f, **values)
    return dict(
        binding=binding(),
        sha=io.digest(path),
        report=report,
        load_s=ready - start,
        emit_s=emitted - ready,
        compare_s=perf_counter() - emitted,
    )


def load(pin):
    doc = read_receipt(ROOT / "emitted.json", pin)
    require(doc["binding"] == binding(), "changed physical emission")
    with np.load(checked(ROOT / "emitted.npz", doc["sha"]), allow_pickle=False) as f:
        issued = dict(f)
    _, rows = policy.load(PIN)
    b, j = issued["denied"].T
    rows["scores"][b, j] = -np.inf
    require(
        doc["report"]["owners"] == len(rows["ptr"]) - 1 and doc["report"]["branches"] == len(policy.ARMS),
        "invalid emitted policy layout",
    )
    return rows, issued


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / "emitted.json", result)
