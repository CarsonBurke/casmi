"""Exact candidate burden if only an isolated encoded neutral token reaches search."""


import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.e2s.isomers import formula_keys
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import precursor_rescue as source
from scripts.discovery import raw_gate as gate
from scripts.discovery import raw_gate_shift as shift
from scripts.discovery.refit_model_data import require


def quantize(m):
    if m < 700.0:
        k = int(m * 10 + 0.5)
        z = k / 10
        return z, z - 0.05, z + 0.05 if k < 7000 else z + 0.25
    k = min(8191, 7000 + int((m - 700) * 2 + 0.5))
    z = 700.0 + (k - 7000) / 2
    return z, z - 0.25 if k > 7000 else z - 0.05, z + 0.25 if k < 8191 else np.inf


def tolerance(m):
    return max(0.004, 2e-5 * m)


def routes(grid, bags):
    raw = []
    dec = []
    aggregate = []
    n = len(grid.mass)
    for i, b in enumerate(bags):
        values = sorted({chem.parse_adduct(s.adduct).neutral_mass(s.precursor_mz) for s in b.scans})
        raw.extend((i, m, None) for m in values)
        for z, left, right in sorted(set(map(quantize, values))):
            dec.append((i, z, None))
            a = np.searchsorted(grid.mass, left - tolerance(left))
            u = np.searchsorted(grid.mass, right + tolerance(right), side="right")
            aggregate.append(np.arange(a, u) + n * i)
    offers = dict(
        raw=gate.windows(grid, raw)[0],
        decoded=gate.windows(grid, dec)[0],
        preimage=np.unique(np.concatenate(aggregate)),
    )
    require(np.isin(offers["raw"], offers["preimage"], assume_unique=True).all(), "incomplete union")
    return {k: v[grid.reps[v % n] > 0] for k, v in offers.items()}


def measure():
    grid = shift.masked()
    bags = source.load_test_bags(source.checked(source.INPUTS / "test.parquet", source.PINS["test_sha256"]))
    offers = routes(grid, bags)
    hashes = {k: grammar.sha(v) for k, v in offers.items()}
    print(hashes, flush=True)
    frame = pl.read_parquet(source.checked(source.OWNERS, source.OWNER_SHA)).filter(pl.col("cell") != "extra")
    uid = {source.opaque(row["uid"]): row for row in frame.iter_rows(named=True)}
    require(len(uid) == len(bags) == 845 and set(uid) == {b.molecule_id for b in bags}, "changed owner axis")
    labels = [uid[b.molecule_id] for b in bags]
    v = np.stack([chem.formula_vector(chem.parse_formula(row["formula"])) for row in labels])
    key = gate.groups._read("formula_key")
    group = gate.groups._read("formula_group")
    g = group[np.minimum(np.searchsorted(key, formula_keys(v)), len(key) - 1)]
    matched = (v == grid.formula[g]).all(1)
    n = len(grid.mass)
    target = np.arange(len(bags)) * n + g
    hits = {name: np.isin(target, codes, assume_unique=True) & matched for name, codes in offers.items()}
    tims = np.array([r["instrument"].lower() == "timstof" for r in labels])
    c3 = np.array([r["cell"] == "C3" for r in labels])
    usable = matched & (grid.reps[g] > 0)
    require(
        np.array_equal(hits["raw"], usable & np.array([r["all_scan_formula"] for r in labels])),
        "drift in measured subset",
    )
    report = {}
    for name, mask in dict(all=np.ones(len(bags), bool), tims=tims, c3=c3, other=~tims).items():
        report[name] = dict(
            n=int(mask.sum()),
            hits={k: int((mask & ok).sum()) for k, ok in hits.items()},
            retained={k: int((mask & ok & hits["raw"]).sum()) for k, ok in hits.items()},
            slots={k: int(grid.reps[c[mask[c // n]] % n].sum()) for k, c in offers.items()},
        )
    return dict(
        cells=report,
        sha=hashes,
        code=grammar.digest(__file__),
        reader=grammar.digest(shift.__file__),
        pins=source.PINS,
        owners=source.OWNER_SHA,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = measure()
    doc.update(scope=scope.report(), process=usage.process())
    grammar.stamp(gate.ROOT / "quantized.json", doc)
    print(doc["cells"], doc["process"], doc["scope"])
