"""Select the original measured public beam and classify physical reuse."""

from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_visible_price as price
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_scan as scan
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "484ae6a719cb6f012b377896afbd7066c91dd2ddba728121054b8cd99f25f31b"
ROOT = price.ROOT
source = scan.source


def binding():
    return dict(
        prices=PIN,
        operator=io.digest(__file__),
        reader=io.digest(price.__file__),
        original=scan.PIN,
        selection=source.binding(),
        admission=io.digest(source.__file__),
        diagnostics_only=True,
        allow_promotion=False,
    )


def issue():
    start = perf_counter()
    doc, rows, prices = price.load(PIN)
    skel = source.catalogue._read("skel")
    inputs = source.selection.inputs
    flags = np.load(
        checked(inputs.prior.ISO / "flags.npy", inputs.binding()["flags"]), allow_pickle=False, mmap_mode="r"
    )
    _, old = source.load(scan.PIN)
    _, earlier = source.selection.load(source.graph.PIN)
    ready = perf_counter()
    sizes, (code, score, evidence, tier) = source.pick(400, rows, prices, skel, flags)
    keys, eq = np.unique(code, return_inverse=True)
    eq = eq.ravel().astype(np.int32)
    width = len(source.law.SHIFT)
    sid, shift = np.divmod(keys, width)
    p = source.kernel.physical
    reused = source.kernel.reuse(keys, p(old["sid"], old["shift"], width))
    first = earlier["block"][:-1]
    narrow = source.kernel.reuse(keys, p(earlier["sid"][first], earlier["shift"][first], width))
    # Select the old expansion exactly once, including equations that
    # appeared only in the original singleton beam.
    require(
        np.array_equal(old["reused"][reused[reused >= 0]], narrow[reused >= 0]), "old action set mismatch"
    )
    narrow[reused >= 0] = -1
    handle = np.repeat(np.arange(400), sizes) * len(keys) + eq
    require(
        len(handle) == len(np.unique(handle)) == len(score)
        and np.isfinite(score + evidence).all()
        and (skel[sid] > 0).all(),
        "ambiguous measured parent",
    )
    path = ROOT / "chosen.npz"
    with path.open("xb") as f:
        np.savez(
            f,
            ptr=np.r_[0, sizes.cumsum()],
            eq=eq,
            score=score,
            evidence=evidence,
            tier=tier,
            sid=sid.astype(np.int32),
            shift=shift.astype(np.int16),
            skeleton=skel[sid],
            reused=reused,
            narrow=narrow,
        )
    return dict(
        binding=binding(),
        sha=io.digest(path),
        owners=doc["owners"],
        n=400,
        active=int((sizes > 0).sum()),
        chosen=len(code),
        supplement=int(tier.sum()),
        equations=len(keys),
        shared=int((reused >= 0).sum()),
        earlier=int((narrow >= 0).sum()),
        new=int(((reused < 0) & (narrow < 0)).sum()),
        load_s=ready - start,
        choose_s=perf_counter() - ready,
    )


def load(pin):
    doc = read_receipt(ROOT / "chosen.json", pin)
    require(doc["binding"] == binding(), "selection contract changed")
    with np.load(checked(ROOT / "chosen.npz", doc["sha"]), allow_pickle=False) as f:
        rows = dict(f)
    require(
        len(rows["sid"]) == doc["equations"] and rows["ptr"][-1] == len(rows["eq"]) == doc["chosen"],
        "selection shape mismatch",
    )
    return doc, rows


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k != "binding"})
    io.stamp(ROOT / "chosen.json", doc)
