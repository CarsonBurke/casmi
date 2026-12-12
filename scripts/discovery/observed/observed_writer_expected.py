"""Publish the expected visible-only CSV from sealed menu addresses and measured physical arrays."""

import json
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import observed_bundle_runtime as submission
from scripts.discovery import observed_writer_verify as audit
from scripts.discovery.observed_bundle import read_smiles, require, verified


def issue():
    sources = audit.sources()

    def columns(key, *names):
        path, stamp = sources[key]
        require(audit.digest(path) == stamp, "wrong " + key)
        with np.load(path, allow_pickle=False) as f:
            return tuple(f[n] for n in names)

    ids, sid = columns("catalogue", "ids", "sid")
    (names,) = columns("spelling", "names")
    price, order = columns("decision", "price", "order")
    ranked = np.array([sorted(range(len(v)), key=lambda j: -v[j])[:25] for v in price])
    require(
        np.array_equal(order, ranked) and np.isfinite(np.take_along_axis(price, order, axis=1)).all(),
        "changed order",
    )
    release = audit.ROOT / "release"
    receipt = json.loads(verified(release / "release.json", audit.RELEASE))
    pins = json.loads(verified(release / "reader/manifest.json", receipt["manifest"]))["pins"]
    text = np.empty(order.shape, object)
    i, j = np.nonzero(order < sid.shape[1])
    text[i, j] = read_smiles(audit.mount["CATALOGUE"] / "identity", sid[i, order[i, j]], pins["identity"])
    i, j = np.nonzero(order >= sid.shape[1])
    text[i, j] = np.char.decode(names[i, order[i, j] - sid.shape[1]], "ascii")
    path = audit.ROOT / "reference/submission.csv"
    submission.submit(path, ids, text, audit.RAW / "sample_submission.csv")
    return dict(
        sha256=audit.digest(path),
        rows=len(ids),
        positions=text.size,
        bytes=path.stat().st_size,
        release=audit.RELEASE,
        price=audit.PRICE,
        code=audit.digest(Path(__file__)),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), usage=usage.process())
    report = audit.ROOT / "reference/expected.json"
    with report.open("x") as f:
        json.dump(result, f, indent=2)
    print(audit.digest(report), result)
