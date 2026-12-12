"""Alternative measured priors on the same tagged physical source positions."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_full_spans as grid
from scripts.discovery import observed_search_absent_release as compact
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

LAYOUT = "29d05e5397d921b1dbcd6e682a8eb157fee59dbeaaa858f66bc79b2f8dbdc5ae"
ROOT = grid.ROOT


def binding():
    return dict(
        index=LAYOUT,
        alternative=compact.PINS,
        adapter=io.digest(compact.__file__),
        issuer=io.digest(__file__),
        original=grid.binding(),
        law="structure + measured + compact + log displacement count",
        allow_promotion=False,
    )


def max_price(arrays, values):
    """Vectorized maximal shift for a shared source, independent of the sparse span kernel."""
    parent = arrays["parent"]
    first = np.empty(len(parent), bool)
    first[0] = True
    first[1:] = parent[1:] != parent[:-1]
    begins = arrays["eq_off"][:-1]
    first[begins[begins < len(parent)]] = True
    return np.maximum.reduceat(values[arrays["branch"]], np.flatnonzero(first)).astype(np.float32)


def issue():
    d, h = grid.load(LAYOUT)
    cursor = 0
    widths = {}
    raw = {}
    adjusted = np.empty_like(h["margin"])
    for stage, pin in grid.INPUTS.items():
        s = d["reports"][stage]
        role = "fit" if stage == "profile" else stage
        _, a = grid.origin.load(pin, role, stage)
        require(io.sha(a["owners"]) == s["owners"], "different owners")
        start = s["start"]
        require(np.array_equal(h["source"][start : start + s["n"]], a["source"]), "source drift")
        price = compact.prices(stage, a)

        margin = max_price(a, a["evidence"])
        cost = max_price(a, price)
        stop = cursor + len(margin)
        require(
            len(margin) == s["addresses"]
            and np.array_equal(h["margin"][cursor:stop], margin)
            and np.isfinite(cost).all(),
            "changed physical objective",
        )
        adjusted[cursor:stop] = cost
        raw[stage] = price
        widths[stage] = dict(start=cursor, end=stop, n=len(price), sha=io.sha(price))
        cursor = stop
        del a
    require(cursor == len(adjusted), "partial exposure")
    path = ROOT / "context.npz"
    with TemporaryDirectory(dir=ROOT) as scratch:
        tmp = Path(scratch) / path.name
        np.savez(tmp, adjusted=adjusted, **raw)
        if path.exists():
            require(io.digest(path) == io.digest(tmp), "different prior")
        else:
            tmp.rename(path)
    return dict(binding=binding(), sha=io.digest(path), reports=widths)


def load(pin):
    doc = read_receipt(ROOT / "margins.json", pin)
    require(doc["binding"] == binding(), "different composition prior")
    with np.load(checked(ROOT / "context.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = issue()
    report.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in report.items() if k != "binding"})
    io.stamp(ROOT / "margins.json", report)
