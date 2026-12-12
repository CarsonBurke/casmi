"""Post-read decomposition of the signed source-held mass control. No refit."""

import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import natural_incidence as ni
from scripts.discovery.natural_incidence_judge import (
    FITTED,
    RAW,
    interval,
    matched_pairs,
    pair_auc,
    population,
    read_predictions,
)


def main():
    scope = usage.Scope()
    ids, scores = read_predictions()
    y, _, family, gnps, strata = population(ids)
    raw = pl.read_parquet(RAW / "query/test.parquet", columns=["molecule_id", "adduct", "precursor_mz"])
    mass, _ = ni.measured_masses(raw["precursor_mz"].to_numpy(), raw["adduct"])
    arrays = np.c_[np.log(mass), np.sin(2 * np.pi * mass), np.cos(2 * np.pi * mass)]
    counts = raw["molecule_id"].rle().struct.field("len").to_numpy().astype(np.int64)
    starts = np.r_[0, counts.cumsum()[:-1]]
    x = np.add.reduceat(arrays, starts, axis=0) / counts[:, None]
    fit = json.loads(checked(ni.ROOT / "fit.json", FITTED).read_bytes())
    packet = json.loads(checked(ni.ROOT / "reporter.json", fit["packet"]["sha256"]).read_bytes())
    b = packet["models"]["outside_gnps"]["fits"]["mass"]
    terms = x * np.array(b["coefficient"])
    z = terms.sum(1) + b["intercept"]
    np.testing.assert_allclose(z, scores["outside_gnps_mass"], rtol=0, atol=2e-12)
    _, group = np.unique(family, return_inverse=True)
    k = int(group.max()) + 1
    draws = np.vstack(
        (np.ones(k), np.random.default_rng(20261211).multinomial(k, np.full(k, 1 / k), size=4096))
    )
    subtype = (strata & 4) != 0
    blank = np.zeros_like(y)
    for name, mask, labels in [
        ("pooled", gnps, blank),
        ("within", gnps, subtype),
        ("plain", gnps & ~subtype, blank),
        ("multiplex", gnps & subtype, blank),
    ]:
        n, m = int(mask.sum()), int(y[mask].sum())
        print(name, n, m)
        if 0 < m < n:
            pairs = matched_pairs(y[mask], labels[mask])
            result = {
                title: pair_auc(values[mask], pairs, draws[:, group[mask]])
                for title, values in [("mass", terms[:, 0]), ("defect", terms[:, 1:].sum(1)), ("both", z)]
            }
            result["defect_minus_both"] = result["defect"] - result["both"]
            print({key: interval(value) for key, value in result.items()})
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
