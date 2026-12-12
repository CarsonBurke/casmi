"""Read-only developmental exposure diagnostic on already-issued sparse observation maps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import external_prior_release, fit_projection, observed_issue_release, observed_search
from scripts.discovery.refit_model_data import digest, require

OUTPUT = external_prior_release.reader.ROOT.parent / "coverage.json"
LABELS = Path("data/tmp/discovery_observed_anatomy_20261212")
PINS = {
    "history": ("12ccb536f64e1d3263b406df568a050dc02853730a17a3dcdb8d051836c7b0d4", "np250", "e180"),
    "prospective": (
        "7b1a268f8e03e79209572f49cc5596b7103d6d626383b66f61ec3a3cf3e49fd5",
        "enveda-np-examples",
        "enveda-180",
    ),
}
WIDTH = 65536


def counts(ref):
    s = ref.spectra
    rows = np.repeat(np.arange(len(ref)), np.diff(s.indptr))
    peer = np.bincount(ref.groups)[ref.groups] > 1
    uniq = np.unique(s.indices.astype(np.int64) + WIDTH * ref.family[rows].astype(np.int64))
    return dict(
        owner=np.bincount(s.indices, minlength=WIDTH),
        peer=np.bincount(s.indices[peer[rows]], minlength=WIDTH),
        family=np.bincount(uniq % WIDTH, minlength=WIDTH),
    )


def report(role, fit, added):
    q = observed_search.load(role, observed_issue_release.PINS[role][0])
    pin, *columns = PINS[role]
    path = LABELS / role / "owners.parquet"
    require(digest(path) == pin, "unknown cohort proof")
    labels = pl.read_parquet(path, columns=["owner", "offered", "rare_power", "unseen_power", *columns])
    require(np.array_equal(labels["owner"].to_numpy(), np.arange(len(q.ids))), "changed cohort axis")
    ptr, idx, val = q.sparse
    owners = np.repeat(np.arange(len(q.ids)), np.diff(ptr))
    weights = val.astype(float) ** 2

    def power(mask):
        return np.bincount(owners, weights=weights * mask, minlength=len(q.ids))

    rare = power(fit[idx] < 10)
    unseen = power(fit[idx] == 0)
    require(
        np.allclose(rare, labels["rare_power"].to_numpy())
        and np.allclose(unseen, labels["unseen_power"].to_numpy()),
        "different baseline power",
    )
    out = {}

    def quantify(a):
        return dict(
            rare_recovered=float((rare - power((fit + a)[idx] < 10))[subset].mean()),
            unseen_recovered=float((unseen - power((fit + a)[idx] == 0))[subset].mean()),
            rare_touched=float(power((fit[idx] < 10) & (a[idx] > 0))[subset].mean()),
            any_unseen=int(np.sum(power((fit[idx] == 0) & (a[idx] > 0))[subset] > 0)),
        )

    for col in columns:
        subset = labels[col].to_numpy() & labels["offered"].to_numpy()
        out[col] = dict(
            n=int(subset.sum()),
            rare=float(rare[subset].mean()),
            unseen=float(unseen[subset].mean()),
            **{name: quantify(a) for name, a in added.items()},
        )
    return out


def main(scope):
    require(not OUTPUT.exists(), "existing study")
    ref = external_prior_release.load()
    x = fit_projection.load().spectra
    require(len(x) == 70902 and not np.isin(x.owners, ref.owners).any(), "wrong roster")
    fit = np.bincount(x.indices, minlength=WIDTH)
    del x
    added = counts(ref)
    result = {role: report(role, fit, added) for role in PINS}
    doc = dict(
        fit=fit_projection.RECEIPT_SHA,
        independent=ref.sha256,
        assay=PINS,
        results=result,
        usage=usage.process(),
        scope=scope.report(),
        producer=digest(__file__),
    )
    with OUTPUT.open("x") as f:
        f.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print("Coverage", digest(OUTPUT), result["prospective"], usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        main(scope)
    print(scope.report())
