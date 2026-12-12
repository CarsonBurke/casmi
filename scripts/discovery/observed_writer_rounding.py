"""Propagate the isolated BLAS contrast through all candidate prices, including cross-source normalization."""

import argparse
import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import observed_search
from scripts.discovery import observed_writer_verify as audit
from scripts.discovery import observed_writer_visible as ref
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.refit_model_data import digest


def compare(x, y):
    require(np.array_equal(np.isfinite(x), np.isfinite(y)) and not np.isnan(y).any(), "changed support")
    mismatch = x != y
    return dict(
        count=int(mismatch.sum()),
        rows=int(mismatch.any(1).sum()),
        maximum=float(np.abs(x[mismatch] - y[mismatch]).max(initial=0)),
    )


def replay(pin):
    d = json.loads(verified(ref.C / "rounding.json", pin))
    rec = ref.load(ref.C / "rounding.npz", d["arrays"])
    paths = audit.sources()
    c, w, drawn, expected, menu = (
        ref.load(*paths[k]) for k in ("c", "w", "spelling", "decision", "catalogue")
    )
    source = json.loads(verified(ref.scalar.ROOT / "reference.json", ref.PRIOR))
    base = ref.load(ref.scalar.ROOT / "reference.npz", source["witness"])
    grid = observed_search.catalogue()
    require(np.array_equal(c.before, rec.original), "wrong C baseline")

    def project(values):
        trial = SimpleNamespace(**{**vars(c), "before": values})
        price = ref.joint.posterior(
            grid,
            menu,
            menu.base,
            base.absolute,
            trial,
            w,
            drawn,
            drawn.alias,
            expected.effects,
            source["settings"],
        ).price()
        order = np.argsort(-price, axis=1, kind="stable")
        return dict(
            prior=compare(c.before, values),
            final=compare(expected.price, price),
            changed_top25=int((order[:, :25] != expected.order).sum()),
            changed_all=int((order != np.argsort(-expected.price, axis=1, kind="stable")).sum()),
        )

    return dict(shift=pin, price=audit.PRICE, one=project(rec.one), two=project(rec.two))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = replay(args.pin)
    path = ref.VISIBLE / "rounding.json"
    result.update(scope=scope.report(), usage=usage.process(), code=digest(__file__))
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(digest(path), result)
