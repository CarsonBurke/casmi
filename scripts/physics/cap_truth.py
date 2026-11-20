"""Measure native peak mass omitted by the depth cap on the frozen listed truths."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.e2s.explain import scan_peaks
from casmi.e2s.fragment_overflow import ExactFragmentStore
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.data import I_H, I_O, MATCH_ABS, MATCH_PPM, N_LOSS, item_table, match_peaks
from casmi.forward.spectrum_subset import SpectrumSubset
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import CORPUS

EVAL = Path("data/eval_lists/v1")


def matched(mz, mass, formula, packed, scan):
    precursor = packed.precursor_mz[scan]
    x, valid = item_table(mass, formula[:, I_H], formula[:, I_O], packed.charge[scan],
                          packed.carrier_mass[scan], packed.carrier_h[scan], N_LOSS - 1)
    limit = precursor + max(MATCH_ABS, precursor * MATCH_PPM * 1e-6)
    peaks, _, _ = match_peaks(x, valid & (x <= limit), mass, np.argsort(mass), mz, MATCH_PPM, MATCH_ABS)
    result = np.zeros(len(mz), bool)
    result[peaks] = True
    return result


def run(root):
    target = pl.read_parquet(root / "truth_rows.parquet")
    draws = (pl.scan_parquet(EVAL / "structures.parquet").select("drawing_id", "smiles")
             .join(target.select("drawing_id").unique().lazy(), on="drawing_id", how="semi").collect())
    q = pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "q_spectra"])
    cache = mol_cache()
    base, full = MolStore(cache), ExactFragmentStore(cache)
    rows = cache.found(draws["smiles"])
    nodes = target.join(draws.join(rows, on="smiles", validate="m:1"), on="drawing_id", validate="m:1").join(q, on="qid", validate="m:1")
    capped = nodes.filter(pl.Series(base.status[nodes["row"].to_numpy()] == 1))
    scan_ids = np.unique(capped["q_spectra"].explode(empty_as_null=False).to_numpy())
    path = CORPUS / "spectra_store"
    vocab = hashlib.sha256((path / "adducts.txt").read_bytes()).hexdigest()
    spec = SpectrumSubset(path, scan_ids, expected_vocabulary_sha256=vocab)
    known = np.flatnonzero(spec.adduct_id >= 0)
    known = known[np.abs(spec.adducts.charge[spec.adduct_id[known]]) == 1]
    packed = PackedSpectra.build(spec, known)
    output = []
    for qid, row, scans in capped.select("qid", "row", "q_spectra").iter_rows():
        if row not in full.extra:
            output.append((qid, len(scans), None, None, None))
            continue
        f2, m2 = base.formula_table(row)
        f3, m3 = full.formula_table(row)
        f3, m3 = f3[len(f2):], m3[len(m2):]
        observed = []
        for scan in scan_ids.searchsorted(scans):
            mz, _, w = scan_peaks(packed, scan)
            if not len(w) or not np.isfinite(w).all():
                continue
            b = matched(mz, m2, f2, packed, scan)
            n = matched(mz, m3, f3, packed, scan) & ~b
            observed.append((float(w[b].sum()), float(w[n].sum())))
        if len(observed) == len(scans) and scans:
            b, n = np.mean(observed, axis=0)
            output.append((qid, len(scans), b, n, b + n))
        else:
            output.append((qid, len(scans), None, None, None))
    evidence = pl.DataFrame(output, schema=["qid", "scans", "depth2", "depth3_added", "depth3_total"], orient="row")
    table = capped.drop("q_spectra", "smiles").join(evidence, on="qid", validate="1:1")
    return table, {"initially_absent_truth_rows": nodes.filter(pl.col("fragment_status") == -1).height,
                   "cap_truth_rows": len(capped), "fragment_upgrade_rows": len(full.extra)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        frame, report = run(args.out)
        frame.write_parquet(args.out / "truth_peak_mass.parquet")
        w = pl.col("judge_weight")
        x = pl.col("depth3_added")
        summary = (frame.group_by("pool", "cls").agg(
            rows=pl.len(), readable=x.count(), judge_weight=w.sum(),
            depth2=pl.col("depth2").mean(), added=x.mean(), p90=x.quantile(.9),
            positive=(x > .01).sum(), weight_above_one_percent=w.filter(x > .01).sum(),
        ).sort("pool", "cls"))
        summary.write_csv(args.out / "truth_peak_mass.tsv", separator="\t")
        added = frame["depth3_added"].drop_nulls().to_numpy()
        report.update(readable=len(added), mean_added=float(added.mean()),
                      median_added=float(np.median(added)), above_one_percent=int((added > .01).sum()))
    report.update(scope=scope.report(), main=usage.process())
    (args.out / "truth_peak_mass.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
