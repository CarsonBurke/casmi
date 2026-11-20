"""Read peak-aligned fragment support on the archived .510 placement crossings."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.cache import random_access
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.data import I_H, I_O, ITEMS, MATCH_ABS, MATCH_PPM, N_CARRIER, N_LOSS, item_table, match_peaks
from casmi.forward.spectrum_subset import SpectrumSubset
from casmi.molstore import mol_cache
from casmi.receipt import file_digest
from casmi.spectra import CORPUS

PLACEMENT = Path("data/tmp/toys_20261119/astra/challenge_f0_placement")
CROSSINGS = PLACEMENT / "displacement/chem/chemistry.parquet"
QUERIES = Path("data/eval_lists/v1/queries.parquet")
TIERS = ("full", "ten_ppm", "no_shift_or_loss", "one_cut_no_shift_or_loss")


def support(n_peaks, peak, item, error, mz, min_cuts):
    """Boolean evidence at each peak, pooling alternative ion assignments within each tier."""
    formula, ion = np.divmod(item, ITEMS)
    shift, loss = np.divmod(ion // N_CARRIER, N_LOSS)
    unshifted = (shift == 3) & (loss == 0)
    has = np.zeros((len(TIERS), n_peaks), dtype=bool)
    has[0, peak] = True
    has[1, peak[np.abs(error) <= mz[peak] * 1e-5]] = True
    has[2, peak[unshifted]] = True
    has[3, peak[unshifted & (min_cuts[formula] <= 1)]] = True
    return has


def difference(truth, rival, weights):
    """Return exclusive, shared and unsupported sqrt-intensity mass by tier."""
    return np.stack(((truth & ~rival) @ weights, (rival & ~truth) @ weights,
                     (truth & rival) @ weights, (~truth & ~rival) @ weights), axis=-1)


class Reader:
    def __init__(self, cache, spectra):
        all_columns = cache.columns()
        names = ("formula_off", "formulas", "formula_mass", "frag_off", "frag_cuts", "frag_formula", "status")
        self.columns = {name: np.asarray(all_columns[name]) for name in names}
        for name in ("formulas", "formula_mass", "frag_cuts", "frag_formula"):
            random_access(all_columns[name])
        self.spectra = spectra

    def read(self, row, spectrum_ids):
        """One drawing against the whole bag, sharing fragment reductions and adduct item tables."""
        col, sp = self.columns, self.spectra
        form = slice(col["formula_off"][row], col["formula_off"][row + 1])
        fragment = slice(col["frag_off"][row], col["frag_off"][row + 1])
        formulas, masses = col["formulas"][form], col["formula_mass"][form]
        cuts = np.full(len(masses), 127, np.int8)
        np.minimum.at(cuts, col["frag_formula"][fragment], col["frag_cuts"][fragment])
        order = np.argsort(masses)
        tables = {}
        result = []
        for s in spectrum_ids:
            adduct = sp.adduct_id[s]
            if adduct not in tables:
                tables[adduct] = item_table(masses, formulas[:, I_H], formulas[:, I_O], sp.charge[s],
                                            sp.carrier_mass[s], sp.carrier_h[s], N_LOSS - 1)
            item_mz, valid = tables[adduct]
            precursor = sp.precursor_mz[s]
            valid = valid & (item_mz <= precursor + max(MATCH_PPM * 1e-6 * precursor, MATCH_ABS))
            mz = sp.mz[sp.off[s]:sp.off[s + 1]]
            peak, item, error = match_peaks(item_mz, valid, masses, order, mz, MATCH_PPM, MATCH_ABS)
            result.append(support(len(mz), peak, item, error, mz, cuts))
        return result, len(masses)


def read():
    columns = ["qid", "pool", "cls", "band", "truth_key", "rival_key", "allocated_judge_loss",
               "allocated_central", "allocated_loss", "target_smiles", "rival_smiles", "formula_state",
               "truth_source", "rival_source", "truth_f", "rival_f"]
    all_edges = pl.read_parquet(CROSSINGS, columns=columns)
    assert not all_edges.select("qid", "rival_key").is_duplicated().any()
    assert (all_edges["truth_key"] != all_edges["rival_key"]).all()
    edges = all_edges.filter(pl.col("formula_state") == "same")
    result, info = read_support(edges)
    info.update(crossings=all_edges.height, crossing_judge_loss=all_edges["allocated_judge_loss"].sum(),
                inputs=[file_digest(p) for p in (CROSSINGS, QUERIES)])
    return result, info


def read_support(edges):
    """Read native peak support on an existing same-formula ledger with exact input drawings."""
    edges = edges.sort("qid", "rival_key").with_row_index("edge")
    queries = pl.read_parquet(QUERIES, columns=["qid", "spectra"])
    queries = queries.join(edges.select("qid").unique(), on="qid", validate="1:1")
    physical_ids = np.unique(queries["spectra"].explode(empty_as_null=False).to_numpy())
    path = CORPUS / "spectra_store"
    vocab_hash = hashlib.sha256((path / "adducts.txt").read_bytes()).hexdigest()
    spectra = SpectrumSubset(path, physical_ids, expected_vocabulary_sha256=vocab_hash)
    ids = np.flatnonzero(spectra.adduct_id >= 0)
    ids = ids[np.abs(np.asarray(spectra.adducts.charge)[spectra.adduct_id[ids]]) == 1]
    packed = PackedSpectra.build(spectra, ids)
    query_spectra = {qid: physical_ids.searchsorted(scans) for qid, scans in queries.iter_rows()}
    cache = mol_cache()
    smiles = pl.concat([edges["target_smiles"], edges["rival_smiles"]]).alias("smiles").unique()
    rows = dict(cache.found(smiles).iter_rows())
    reader = Reader(cache, packed)
    status = reader.columns["status"]

    n = edges.height
    evidence = np.full((n, len(TIERS), 4), np.nan)
    breadth = np.zeros(n, dtype=np.int32)
    reasons = np.full(n, "scored", dtype="U32")
    total_peaks = n_pairs = 0
    for (qid,), group in edges.group_by("qid", maintain_order=True):
        ids = query_spectra[qid]
        weights = []
        for s in ids:
            scan = slice(packed.off[s], packed.off[s + 1])
            mz = packed.mz[scan]
            precursor = packed.precursor_mz[s]
            fragment = abs(mz - precursor) > max(MATCH_PPM * 1e-6 * precursor, MATCH_ABS)
            weights.append(packed.w[scan] * fragment)
        if not len(ids) or any(not len(w) or not np.isfinite(w).all() for w in weights):
            reasons[group["edge"].to_numpy()] = "unsupported acquisition"
            continue
        draws = {}
        for edge, target, rival in group.select("edge", "target_smiles", "rival_smiles").iter_rows():
            pair = [rows.get(smiles) for smiles in (target, rival)]
            if None in pair:
                reasons[edge] = "missing fragment record"
                continue
            states = [status[r] for r in pair]
            if any(state != 0 for state in states):
                reasons[edge] = "incomplete fragment record"
                continue
            for row in pair:
                if row not in draws:
                    draws[row] = reader.read(row, ids)
                    n_pairs += len(ids)
                    total_peaks += sum(map(len, weights))
            (a, a_count), (b, b_count) = [draws[r] for r in pair]
            evidence[edge] = np.mean([difference(t, r, w) for t, r, w in zip(a, b, weights, strict=True)], axis=0)
            breadth[edge] = a_count - b_count
    result = edges.drop("edge", "target_smiles", "rival_smiles").with_columns(
        support_state=pl.Series(reasons), formula_count_margin=pl.Series(breadth).set(pl.Series(reasons != "scored"), None))
    for i, tier in enumerate(TIERS):
        result = result.with_columns(
            pl.Series(f"{tier}_{part}", evidence[:, i, j]).fill_nan(None)
            for j, part in enumerate(("truth_only", "rival_only", "shared", "neither"))
        )
    info = {
        "same_formula_crossings": n, "unique_drawings": len(smiles), "cached_drawings": len(rows),
        "drawing_acquisitions_read": n_pairs, "drawing_peaks_read": total_peaks, "fragment_store": cache.root.name,
        "fragment_generation": cache.generation(),
        "spectrum_files": spectra.source_stamps, "adduct_vocabulary_sha256": vocab_hash,
    }
    return result, info


def summarize(frame, groups):
    debit = pl.col("allocated_judge_loss")

    def sum_if(condition, name):
        return debit.filter(condition).sum().alias(name)

    summaries = []
    for tier in TIERS:
        t, r = pl.col(f"{tier}_truth_only"), pl.col(f"{tier}_rival_only")
        different = t + r > .01
        summaries.append(frame.group_by(groups).agg(
            pairs=pl.len(),
            queries=pl.col("qid").n_unique(),
            judge_loss=debit.sum(),
            readable_pairs=t.count(),
            differing_pairs=different.sum(),
            truth_coverage_wins=(t - r > .01).sum(),
            rival_coverage_wins=(r - t > .01).sum(),
            truth_only_mean=t.mean(),
            rival_only_mean=r.mean(),
            shared_mean=pl.col(f"{tier}_shared").mean(),
            neither_mean=pl.col(f"{tier}_neither").mean(),
            truth_only_fewer_formulas=((t > .01) & (pl.col("formula_count_margin") <= 0)).sum(),
            **{
                "supported_debit": sum_if(t.is_not_null(), "supported_debit"),
                "differing_debit": sum_if(different, "differing_debit"),
                "truth_only_debit": sum_if(t > .01, "truth_only_debit"),
                "truth_coverage_win_debit": sum_if(t - r > .01, "truth_coverage_win_debit"),
                "rival_coverage_win_debit": sum_if(r - t > .01, "rival_coverage_win_debit"),
                "different_same_coverage_debit": sum_if(different & ((t - r).abs() <= .01), "different_same_coverage_debit"),
            },
        ).with_columns(tier=pl.lit(tier)))
    return pl.concat(summaries).sort("tier", *groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        result, info = read()
        summary = summarize(result, ["pool", "band"])
        finite = pl.col("truth_f").is_finite() & pl.col("rival_f").is_finite()
        by_margin = result.with_columns(
            f_ahead=pl.when(finite).then(pl.col("rival_f") > pl.col("truth_f")).otherwise(None))
        margins = summarize(by_margin, ["pool", "f_ahead"])
        result.write_parquet(args.out / "crossings.parquet")
        summary.write_csv(args.out / "summary.tsv", separator="\t")
        margins.write_csv(args.out / "f_margin.tsv", separator="\t")
    info["support"] = result.group_by("pool", "support_state").agg(
        pairs=pl.len(), judge_loss=pl.col("allocated_judge_loss").sum()).sort("pool", "support_state").to_dicts()
    info.update(scope=scope.report(), main=usage.process())
    (args.out / "usage.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
