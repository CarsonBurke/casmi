"""Does a common rooted graph identify two unknowns on the frozen relational toy panels?"""

from __future__ import annotations

import argparse
import json
import time
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
from relational import SIZES, Evidence, H, endpoints, fit, metric, stable

from casmi.chem import ELECTRON, formula_mass, parse_formula
from casmi.generate.products import SeedGraphs
from casmi.usage import Scope, process


def run(data, out):
    panels = pl.read_parquet(out / "relation_panels.parquet")
    keys = sorted(set(panels.explode("candidates", empty_as_null=False)["candidates"]))
    mol = pl.read_parquet(data / "corpus/structures.parquet", columns=["key", "smiles", "n_heavy"]).filter(
        pl.col("key").is_in(keys)
    )
    store = SeedGraphs(data / "decoys/reach/splits/graphs")
    spectra = Evidence(data)
    signs = dict(
        pl.scan_parquet(data / "library/spectra_store/meta.parquet")
        .with_row_index("row")
        .filter(pl.col("row").is_in(panels["spectrum"].implode()))
        .select("row", pl.when(pl.col("adduct") == "[M+H]+").then(1).otherwise(-1))
        .collect()
        .iter_rows()
    )
    core_ids = store.coded["core"][1]
    formula_ids, formulas = store.coded["formula"][1:]

    @cache
    def mass(formula):
        return formula_mass(parse_formula(formulas[int(formula)].as_py()))

    cores, sizes, missing = {}, {}, []
    for key, smiles, n_heavy in mol.iter_rows():
        row = store.find(smiles)
        sizes[key] = n_heavy
        if row < 0 or store.key(row) != key:
            missing.append(key)
            cores[key] = {}
            continue
        lo, hi = store.cut_range(row)
        cores[key] = {
            int(c): (int(n), int(f))
            for c, n, f in zip(core_ids[lo:hi], store._get("atoms", row), formula_ids[lo:hi], strict=True)
            if 2 * n >= n_heavy
        }

    @cache
    def peak(sid, f):
        x, w = spectra.peaks(sid)
        sign = signs[sid]
        targets = mass(f) + H * (np.arange(-1, 2) + sign) - sign * ELECTRON
        tol = np.maximum(0.003, 30.0e-6 * targets)
        return max(
            (
                w[a:b].max(initial=0)
                for a, b in zip(
                    np.searchsorted(x, targets - tol),
                    np.searchsorted(x, targets + tol, side="right"),
                    strict=True,
                )
            ),
            default=0.0,
        )

    edges = []
    panel = {r["qid"]: r for r in panels.iter_rows(named=True)}
    for a in panel.values():
        b = panel[a["mate"]]
        if a["qid"] >= b["qid"]:
            continue
        x = np.zeros((len(a["candidates"]), len(b["candidates"]), 5))
        for i, ak in enumerate(a["candidates"]):
            for j, bk in enumerate(b["candidates"]):
                common = cores[ak].keys() & cores[bk].keys()
                denom = max(sizes[ak], sizes[bk])
                frac, witness = 0.0, 0.0
                for c in common:
                    n, f = cores[ak][c]
                    assert (n, f) == cores[bk][c]
                    frac = max(frac, n / denom)
                    if n >= 0.75 * denom:
                        witness = max(witness, peak(a["spectrum"], f) * peak(b["spectrum"], f))
                x[i, j] = (frac, frac >= 0.75, frac >= 0.9, frac * a["score"], witness)
        edges.append(
            dict(
                x=x,
                a=a["qid"],
                b=b["qid"],
                pool=a["pool"],
                score=a["score"],
                split=a["split"],
                has_missing=any(k in missing for p in (a, b) for k in p["candidates"]),
            )
        )
    train = sorted((e for e in edges if e["split"] == "train"), key=lambda e: stable((e["a"], e["b"])))
    outer = [e for e in edges if e["split"] == "test"]
    reports, rows = [], []
    for width in SIZES:
        for fraction in (0.125, 0.25, 0.5, 1.0):
            n = max(1, round(fraction * len(train)))
            beta, info = fit(train[:n], width, np.arange(5))
            reports.append(dict(width=width, fraction=fraction, n=n, weights=beta.tolist(), **info))
            for e in outer:
                x = e["x"][:width, :width]
                models = {"core": x @ beta}
                if fraction == 1.0:
                    models.update(
                        {"size": x[:, :, 0], "oracle": np.where(x[:, :, 1] == x[0, 0, 1], 0.0, -np.inf)}
                    )
                for name, z in models.items():
                    # 'size' uses a best compatible partner. 'core' and oracle integrate over partners.
                    ms = [metric(z.max(axis=axis)) for axis in (1, 0)] if name == "size" else endpoints(z)
                    for qid, (rr, t1) in zip((e["a"], e["b"]), ms, strict=True):
                        rows.append(
                            dict(
                                qid=qid,
                                pair=e["a"],
                                fraction=fraction,
                                width=width,
                                model=name,
                                pool=e["pool"],
                                strong=e["score"] >= 0.8,
                                exact=bool(x[0, 0, 1]),
                                any_relation=bool(x[:, :, 1].any()),
                                seen_core_ion=x[0, 0, 4] > 0,
                                missing=e["has_missing"],
                                rr=rr,
                                top1=t1,
                            )
                        )
    pl.DataFrame(rows).write_parquet(out / "relation_core_predictions.parquet")
    return {
        "fits": reports,
        "missing_keys": missing,
        "unique_keys": len(keys),
        "train_exact": sum(bool(e["x"][0, 0, 1]) for e in train),
        "train_pairs": len(train),
        "test_exact": sum(bool(e["x"][0, 0, 1]) for e in outer),
        "test_pairs": len(outer),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    started = time.perf_counter()
    with Scope(0.1) as scope:
        report = run(args.data, args.out)
    report["resources"] = {
        "scope": scope.report(),
        "process": process(),
        "elapsed": time.perf_counter() - started,
    }
    (args.out / "relation_core_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "fits"})
