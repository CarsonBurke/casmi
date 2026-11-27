"""Run the signed product-ion core and frozen-ranking falsifier on the CPU."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.metric import grouped_rr
from casmi.spectra import SpectrumStore
from scripts.iso_unified.evaluate import paired
from scripts.subspec.graphs import GraphBook
from scripts.subspec.library import library
from scripts.subspec.panels import panels
from scripts.subspec.search import Hit, LibrarySearch, top_keys

BASELINES = ("e2e", "forward_v3_ll", "stage2_score", "h1_release_stage2_2q", "kin2")
ACQUISITIONS = 9


def tolerance(hit: Hit) -> float:
    return max(.008, 20.e-6 * (hit.mz_parent + hit.mz_product))


def query_strata(queries: pl.DataFrame) -> list[tuple[str, pl.Expr]]:
    strata = [("all", pl.lit(True))]
    if "mass" in queries.columns:
        strata.append(("heavy", pl.col("mass") >= 550.))
    for col in ("low_tani", "analog_absent", "never_sampled"):
        if col in queries.columns:
            strata.append((col, pl.col(col).fill_null(False)))
    if "low_tani" in queries.columns and "mass" in queries.columns:
        strata.append(("heavy_low_tani", (pl.col("mass") >= 550.) & pl.col("low_tani").fill_null(False)))
    if "never_sampled" in queries.columns and "low_tani" in queries.columns:
        strata.append(("never_sampled_low_tani", pl.col("never_sampled") & pl.col("low_tani").fill_null(False)))
    return strata


def discover(mol: str, formula: str, book: GraphBook, hits: list[tuple[Hit, int]],
             donors: dict[int, dict]) -> dict:
    first = None
    physical = one = shifted = False
    witness = {}
    for i, (hit, shift) in enumerate(hits, start=1):
        core = donors[hit.mol]
        found = book.pair(mol, core["smiles"], formula, core["formula"])
        if found is None:
            continue
        if first is None:
            first = i
        good = found.compatible(hit.neutral_loss, tolerance(hit))
        physical |= good
        shifted |= good and shift >= 2
        if good and found.one_cut and not one:
            one = True
            witness = {"residual": found.loss_formula, "witness_donor": hit.key,
                       "attachment_count": len(found.attachment_atoms), "residual_mass": found.lost_mass}
    return {"top1": first == 1, "top5": first is not None, "physical": physical, "one_cut": one,
            "shifted": shifted, "hit": bool(hits), **witness}


def scores_for(mol: str, formula: str, book: GraphBook, hits: list[tuple[Hit, int]],
               donors: dict[int, dict]) -> tuple[float, float]:
    structural = physical = 0.
    for hit, _ in hits:
        core = donors[hit.mol]
        found = book.pair(mol, core["smiles"], formula, core["formula"])
        if found is None:
            continue
        structural = max(structural, hit.score)
        if found.compatible(hit.neutral_loss, tolerance(hit)):
            physical = max(physical, hit.score)
    return physical, structural


def supported_rr(rows: pl.DataFrame, bags: pl.DataFrame, fields: list[str]) -> pl.DataFrame:
    rows = rows.sort("qid", "ik14")
    ids = rows["qid"].to_numpy()
    if not len(ids):
        return bags.with_columns(pl.lit(0.).alias(c) for c in fields)
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    truth = rows["is_true"].to_numpy()
    keys = rows["key"].to_list()
    values = {}
    for c in fields:
        a = rows[c].cast(pl.Float64).to_numpy().copy()
        a[~np.isfinite(a)] = np.nan
        values[c] = np.nan_to_num(grouped_rr(starts, truth, a, keys=keys))
    per = pl.DataFrame({"qid": pl.Series(ids[starts], dtype=bags.schema["qid"]), **values})
    return bags.join(per, on="qid", how="left", validate="1:1").with_columns(pl.col(fields).fill_null(0.))


def standardize(c: str) -> pl.Expr:
    field = pl.when(pl.col(c).is_finite()).then(pl.col(c))
    scale = field.std(ddof=0).over("qid")
    return pl.when(field.is_not_null()).then(
        pl.when(scale > 0.).then((field - field.mean().over("qid")) / scale).otherwise(0.))


def rank_panel(panel, hits: dict, book: GraphBook, owners: dict) -> tuple[dict, pl.DataFrame]:
    rows = panel.rows
    names = [c for c in BASELINES if c in rows.columns and rows[c].is_not_null().any()]
    scores = np.asarray([scores_for(mol, formula, book, hits[(qid, "spectral")], owners)
                         for qid, mol, formula in rows.select("qid", "smiles", "formula").iter_rows()])
    rows = rows.with_columns(pl.Series("core_mass", scores[:, 0]), pl.Series("core", scores[:, 1]),
                             pl.lit(0.).alias("uniform"),
                             *( (standardize(c) + .5 * pl.Series(scores[:, 0])).alias(f"{c}_fusion") for c in names))
    result = {}
    fields = ["core_mass", "core", "uniform", *names, *(f"{c}_fusion" for c in names)]
    by_query = supported_rr(rows, panel.queries, fields)
    for name, select in query_strata(panel.queries):
        sample = by_query.filter(select)
        if sample.is_empty():
            continue
        candidates = rows.join(sample.select("qid"), on="qid", how="semi")
        fam = sample["family"] if "family" in sample.columns else sample["qid"]
        result[name] = {"n": len(sample),
                        "mrr": sample.select(pl.col(fields).mean()).row(0, named=True),
                        "positive_core_queries": candidates.filter(pl.col("core") > 0)["qid"].n_unique(),
                        "positive_mass_queries": candidates.filter(pl.col("core_mass") > 0)["qid"].n_unique(),
                        "positive_scored_truths": candidates.filter(pl.col("is_true") & (pl.col("core_mass") > 0.))["qid"].n_unique(),
                        "fusion_delta": {c: paired((sample[f"{c}_fusion"] - sample[c]).to_numpy(), fam.to_numpy())
                                         for c in names}}
    return result, rows.select("qid", "ik14", "key", "core_mass", "core")


def truth_panel(panel, seen: dict, book: GraphBook, owners: dict) -> tuple[dict, pl.DataFrame]:
    records = []
    for qid, mol, formula in panel.queries.select("qid", "truth_smiles", "truth_formula").iter_rows():
        row = {"qid": qid, "truth_cached": mol in book.rows}
        for mode in ("spectral", "mass_only"):
            det = discover(mol, formula, book, seen[(qid, mode)], owners)
            row.update({f"{mode}_{field}": val for field, val in det.items()})
        records.append(row)
    measured = pl.DataFrame(records, infer_schema_length=None).cast({"qid": panel.queries.schema["qid"]})
    qs = panel.queries.join(measured, on="qid", validate="1:1")
    metrics = ["truth_cached", *(f"{mode}_{kind}" for mode in ("spectral", "mass_only")
                                for kind in ("hit", "top1", "top5", "physical", "one_cut", "shifted"))]
    report = {}
    for label, mask in query_strata(qs):
        q = qs.filter(mask)
        if not len(q):
            continue
        gain = (q["spectral_top5"].cast(pl.Int8) - q["mass_only_top5"].cast(pl.Int8)).to_numpy()
        family = q["family"] if "family" in q.columns else q["qid"]
        report[label] = {"n": len(q), **q.select(pl.col(metrics).sum()).row(0, named=True),
                         "top5_paired_gain": paired(gain, family.to_numpy())}
    return report, measured


def campaign(data: Path, output: Path) -> dict:
    work = list(panels(data))
    targets = {str(k) for p in work for k in p.queries["truth_key"].drop_nulls().to_list()}
    donor_store, allowed, owner_table, donor_audit, libraries = library(data, targets)
    owners = {int(owner["mol_id"]): owner for owner in owner_table.to_dicts()}
    search = LibrarySearch(donor_store, allowed, owners)
    acquisition = {}
    polarity = {}
    cached = {}
    proposals = {}
    raw_hits = []
    for panel in work:
        if panel.spectra not in acquisition:
            store = acquisition[panel.spectra] = SpectrumStore(panel.spectra)
            mode = pl.read_parquet(store.path / "meta.parquet", columns=["mode"])["mode"].to_numpy()
            charges = store.adducts.charge[np.maximum(store.adduct_id, 0)]
            polarity[panel.spectra] = (store.adduct_id >= 0) & (
                ((charges > 0) & (mode == "positive")) | ((charges < 0) & (mode == "negative")))
        store = acquisition[panel.spectra]
        proposal = {}
        for qid, scans in panel.queries.select("qid", "spectra").iter_rows():
            spectra, mass = [], []
            for scan in scans[:ACQUISITIONS]:
                k = panel.spectra, int(scan)
                if k not in cached:
                    cached[k] = search.search_scan(store, int(scan)) if polarity[panel.spectra][scan] else ([], [])
                good, simple = cached[k]
                spectra.extend(good)
                mass.extend(simple)
            for name, raw in (("spectral", spectra), ("mass_only", mass)):
                chosen = [(hit, search.shift(store, hit)) for hit in top_keys(raw)]
                if any(hit.key in targets for hit, _ in chosen):
                    raise ValueError("held exact truth encountered in the admitted search")
                proposal[qid, name] = chosen
                raw_hits.extend({"panel": panel.name, "qid": qid, "method": name, "rank": i,
                                 "shifted_pairs": shift, **asdict(hit)}
                                for i, (hit, shift) in enumerate(chosen, start=1))
        proposals[panel.name] = proposal
    table = output / "hits.parquet"
    if not raw_hits:
        raise ValueError("no physical mass-window result reached any declared query")
    pl.DataFrame(raw_hits).write_parquet(table)
    receipt.write(output / "retrieval.json", receipt.receipt(
        {"hits": table, "donor_proof": libraries, "query_sources": sorted({p for w in work for p in w.inputs}),
         "script_sources": sorted(Path(__file__).parent.glob("*.py"))},
        {"donors": donor_audit, "scans": search.eligible_scans, "anchors": search.anchors,
         "nonempty_windows": search.windows, "spectral_pairs": search.comparisons}))
    print(json.dumps({"donors": len(allowed), "anchor_count": search.anchors, "pairs": search.comparisons,
                      "retrieval_rows": len(raw_hits)}), flush=True)

    smiles = {owners[row["mol"]]["smiles"] for row in raw_hits}
    for panel in work:
        smiles.update(panel.queries["truth_smiles"].drop_nulls().to_list())
        if panel.rows is not None:
            supported = [qid for (qid, mode), hits in proposals[panel.name].items() if mode == "spectral" and hits]
            smiles.update(panel.rows.filter(pl.col("qid").is_in(supported))["smiles"].drop_nulls().to_list())
    book = GraphBook(smiles)
    result = {}
    for panel in work:
        hits = proposals[panel.name]
        report, truth = truth_panel(panel, hits, book, owners)
        result[panel.name] = {"discovery": report}
        truth.write_parquet(output / f"{panel.name}-discovery.parquet")
        if panel.rows is not None:
            rank, score = rank_panel(panel, hits, book, owners)
            result[panel.name]["ranking"] = rank
            score.write_parquet(output / f"{panel.name}-scores.parquet")
        print(json.dumps({"panel": panel.name, "queries": len(panel.queries), "graphs": dict(book.flags)}), flush=True)
    return {"panels": result, "graph_bindings": book.cache_bindings, "graph_flags": dict(book.flags),
            "permission": "signed training-fit measured donor subset and held query/physical candidate manifests"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    with usage.Scope() as scope:
        config = campaign(a.data, a.out)
        recorded = receipt.receipt({"retrieval": a.out / "retrieval.json",
                                    "readouts": sorted(a.out.glob("*.parquet"))}, config)
    receipt.write(a.out / "report.json", recorded | {"usage": scope.report()})
    print(json.dumps({"report": str(a.out / "report.json")}), flush=True)


if __name__ == "__main__":
    main()
