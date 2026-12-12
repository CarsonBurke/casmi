"""Retain every guided offer. Use a single precursor convention across all origins."""

from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import observed_search_absent_lookup as prior
from scripts.discovery import valence_guided_law as first
from scripts.discovery import valence_guided_products as source
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = source.ROOT / "align"
PIN = "ad19ca0d1474b0340b06f8cd35caca751a2c93d986dd054812bf63614bb768ee"
ARMS = ("union", "mixed_both", "alone", "native", "measured", "adjusted", "both_measured", "both_adjusted")
io = source.io


def unify(x, raw):
    formulas = source.graphs.formulas(raw, x.off)
    ptr = np.zeros(2, np.int64)
    marker = read_receipt(source.ROOT / "receipt.json", source.PIN)
    scores = np.empty((len(x.owner), 2), np.float64)
    report = {}
    for role in io.ROLES:
        table = prior.load(role)
        require(sha(table.ids) == marker["reports"][role]["owners"], "changed orders")
        ptr[1] += len(table.ids)
        a, b = np.searchsorted(x.owner, ptr)
        owner = x.owner[a:b] - ptr[0]
        slot = x.slots[a:b]
        code = prior.model.law.signature(formulas[slot].astype(np.int32))
        index = np.rec.fromarrays((owner, code))
        _, ix, rev = np.unique(index, return_index=True, return_inverse=True)
        require(np.array_equal(formulas[slot], formulas[slot[ix[rev.ravel()]]]), "nonunique formula")
        estimates = table.lookup(owner[ix], formulas[slot[ix]])
        require(estimates.present.all() and (estimates.count > 0).all(), "no parent support")
        adjusted = estimates.mass + estimates.compact + np.log(estimates.count.astype(np.float64))
        scores[a:b] = np.column_stack((estimates.mass, adjusted))[rev.ravel()]
        mask = x.mode[a:b]
        measured = (mask & 7) > 0
        calibrated = (mask & 8) > 0
        applied = np.maximum(
            np.where(measured, scores[a:b, 0], -np.inf), np.where(calibrated, scores[a:b, 1], -np.inf)
        )
        err = np.abs(applied - x.precursor[a:b])
        report[role] = dict(
            max_error=float(err.max()),
            distinct=len(ix),
            positions=len(mask),
            uncurated_only=int((~measured).sum()),
            overlap=int((measured & calibrated).sum()),
        )
        print(role, report[role], flush=True)
        require(np.allclose(applied, x.precursor[a:b], rtol=1e-6, atol=3e-6), "unmatched original convention")
        del table
        ptr[0] = ptr[1]
    require(b == len(x.owner), "leftover owner")
    return scores.astype(np.float32), report


def run():
    start = perf_counter()
    doc = read_receipt(first.ROOT / "receipt.json", PIN)
    require(doc["program"] == digest(first.__file__) and doc["arms"] == list(first.ARMS), "changed price")
    y = io.load(first.ROOT / "prices.npz", doc["payload"]).scores
    x, raw, native = first.inputs()
    z, report = unify(x, raw)
    log = np.log(x.weights[:, -1])
    rows = [y[:, 0], y[:, 3], y[:, 4], native]
    for value in (native, y[:, 4]):
        rows.extend(value + col + log for col in z.T)
    require(
        np.array_equal(y[:, 0], native + x.precursor + log)
        and np.array_equal(y[:, 3], y[:, 4] + x.precursor + log),
        "mismatched old inputs",
    )
    return dict(
        law=PIN,
        arms=ARMS,
        program=digest(__file__),
        pricing=digest(prior.__file__),
        source=prior.signed.PINS,
        report=report,
        elapsed=perf_counter() - start,
        payload=io.save(ROOT / "prices.npz", scores=np.column_stack(rows)),
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        io.publish(ROOT / "receipt.json", scope, **run())
