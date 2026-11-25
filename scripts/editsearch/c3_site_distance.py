"""Certify local edit reach on the actual frozen clean-z site and portfolio founders."""
from __future__ import annotations

import argparse
from multiprocessing import get_context
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.analogs import TOL_DA
from casmi.compile_cache import grant
from casmi.generate.delta import COMPOSED, DIRECT, ZERO, H, counts, graph_counts, subtract
from casmi.generate.edit_beam import parent_graph
from casmi.generate.switch import skeleton_hash
from scripts.editsearch.c3_audit import _audit, _hit, _intermediates, _options
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_macro_autopsy import _prior_pairs
from scripts.editsearch.c3_neighbor_beam import _init
from scripts.editsearch.c3_shift_inputs import exact_mass
from scripts.editsearch.c3_site_benchmark import C3, POOLS, _baselines, _late, _output

FORMAT = "c3-site-distance-v1"
SITE = Path("tmp/c3_site_20261125/slate")
PORTFOLIO = Path("tmp/c3_formula_portfolio_20261125/slate")
ARCHIVE = Path("tmp/c3_neighbor_20261125")
PAIR = ["qid", "mkey", "smiles"]


def _read(data, portfolio):
    panel = data / C3 / "manifest.json"
    c3 = receipt.file_digest(panel)
    site, port = data / SITE / "proposals.json", portfolio / "proposals.json"
    signed_site, signed_port = read_json(site), read_json(port)
    parent = signed_port["config"]["parents"]["site_admission"]
    if (signed_site["inputs"]["c3"] != c3 or signed_port["inputs"]["panel"] != c3
            or parent["formula_ranks"] != signed_site["config"]["parents"]["formula_ranks"]):
        raise ValueError("the measured founders must share the signed panel and fitted formulas")
    queries = pl.read_parquet(_output(site.with_name("queries.parquet"), signed_site)).sort("qid")
    port_queries = pl.read_parquet(_output(port.with_name("queries.parquet"), signed_port)).sort("qid")
    if not queries.equals(port_queries.select(queries.columns)):
        raise ValueError("the two exact tests have different physical acquisitions")
    inputs = {"panel": panel, "site": site, "portfolio": port}
    direct, references = _baselines(data, c3)
    if references != signed_site["config"]["baseline"]:
        raise ValueError("the raw direct lanes changed after the measured K16 proposals")

    def table(path, info, name, columns):
        active = _output(path.with_name(f"{name}.parquet"), info)
        inputs[f"{path.parent.parent.name}_{name}"] = active
        return pl.read_parquet(active, columns=columns)

    k16 = table(site, signed_site, "donors", ["qid", "metric_key", "smiles", "formula", "rank"]).rename(
        {"metric_key": "mkey", "formula": "reader_formula", "rank": "k16_rank"})
    offers = table(port, signed_port, "plans", [*PAIR, "formula", "founder_formula", "position",
                                                        "source", "site_signal"])
    menus = table(site, signed_site, "formulas", ["qid", "formula", "rank"])
    one_port = table(site, signed_site, "witnesses", ["qid", "mkey", "formula"])
    inputs["direct"] = direct["direct"]
    direct_rows = pl.read_parquet(direct["direct"], columns=["qid", "mkey"])

    truth, truth_path = _late(data, queries)
    full = pl.read_parquet(truth_path, columns=["panel", "qid", "smiles"]).filter(panel="clean_z")
    population = truth.join(full.select("qid", target_smiles="smiles"), on="qid", validate="1:1")
    if (k16["mkey"].is_in(truth["truth_key"].implode()).any()
            or offers["mkey"].is_in(truth["truth_key"].implode()).any()):
        raise ValueError("an exact held truth key was admitted as a founder")
    target = {"left_on": ["qid", "formula"], "right_on": ["qid", "truth_formula"]}
    chosen = menus.join(population, how="semi", **target).select("qid", formula_rank="rank")
    offers = offers.join(population, how="semi", **target).drop("formula").rename(
        {"founder_formula": "reader_formula"})
    support = one_port.join(population, left_on=["qid", "mkey", "formula"],
                            right_on=["qid", "truth_key", "truth_formula"], how="semi")
    population = population.join(direct_rows, left_on=["qid", "truth_key"], right_on=["qid", "mkey"], how="anti")
    founders = (k16.join(offers, on=PAIR, how="full", coalesce=True, validate="1:1", suffix="_portfolio")
                .join(population, on="qid", how="inner", validate="m:1"))
    if founders.filter(pl.col("reader_formula").ne(pl.col("reader_formula_portfolio")).fill_null(False)).height:
        raise ValueError("duplicate founder drawings have inconsistent formulae")
    founders = founders.with_columns(pl.coalesce("reader_formula", "reader_formula_portfolio").alias("reader_formula"))
    archived, files = _prior_pairs(data / ARCHIVE / "read", data / ARCHIVE / "slates", truth_path)
    archived = archived.filter(panel="clean_z")
    founders = (founders.join(archived.select(*PAIR, "edit_distance").with_columns(archived=pl.lit(True)),
                              on=PAIR, how="left", validate="1:1")
                .sort("qid", "mkey", "smiles").with_row_index("pair_id"))
    archive_path = data / ARCHIVE / "read/pairs.parquet"
    archive_meta = read_json(files["prior_read"])
    require_digest(archive_path, archive_meta["outputs"][archive_path.name])
    pmi = (pl.scan_parquet(archive_path).filter(panel="clean_z", source="db_pmi")
           .filter(pl.col("edit_distance").is_between(1, 2)).select("qid").unique().collect())
    return population, founders, chosen, support, pmi, inputs | files | {"truth": truth_path}


def _task(item):
    target, rows = item
    missing = [{"panel": "clean_z", "qid": row["qid"], "source": "exact", "rank": row["pair_id"],
                "mkey": row["mkey"], "smiles": row["smiles"]} for row in rows if not row["archived"]]
    witnessed, _ = _audit((target, missing))
    fresh = {row["rank"]: row["distance"] for row in witnessed}
    paths = []
    truth_graph = parent_graph(target["smiles"])
    reverse = {}
    for row in rows:
        distance = row["edit_distance"] or fresh.get(row["pair_id"])
        open_completion = None
        if distance == 2 and row["position"] is not None and truth_graph is not None:
            source = parent_graph(row["smiles"])
            if source is not None:
                source_formula = graph_counts(source)
                target_formula = graph_counts(truth_graph)
                if source_formula not in reverse:
                    reverse[source_formula] = _options(truth_graph, source_formula, 2)
                target_skel = skeleton_hash(truth_graph.element, truth_graph.hs, truth_graph.bonds)
                open_completion = any(
                    (remaining := subtract(target_formula, graph_counts(child))) != ZERO
                    and remaining in DIRECT
                    and _hit(_options(child, target_formula, 1), target_formula, target_skel, target["mkey"])
                    for child in _intermediates(_options(source, target_formula, 2), reverse[source_formula])
                )
        paths.append((row["pair_id"], distance or None, open_completion, row["pair_id"] in fresh))
    return paths, usage.process()


def _composition(row):
    a, b = counts(row["truth_formula"]), counts(row["reader_formula"])
    upper = sum(min(x, y) for i, (x, y) in enumerate(zip(a, b, strict=True)) if i != H)
    delta = subtract(a, b)
    return {"mass_resolved": abs(exact_mass(row["truth_formula"]) - exact_mass(row["reader_formula"])) > 2 * TOL_DA,
            "heavy_overlap_upper": upper / max(1, sum(a) - a[H]),
            "composition_reachable": delta == ZERO or delta in DIRECT or delta in COMPOSED}


def measure(data: Path, out: Path, portfolio: Path) -> None:
    with usage.Scope() as scope:
        population, founders, chosen, support, pmi, inputs = _read(data, portfolio)
        jobs = (({"panel": "clean_z", "qid": qid, "mkey": rows["truth_key"][0], "smiles": rows["target_smiles"][0]},
                 rows.select("qid", "mkey", "smiles", "archived", "edit_distance", "pair_id", "position").to_dicts())
                for (qid,), rows in founders.group_by("qid", maintain_order=True))
        workers = min(2, grant())
        paths, work = [], usage.Workers()
        with get_context("forkserver").Pool(workers, initializer=_init) as pool:
            for rows, used in pool.imap_unordered(_task, jobs, chunksize=1):
                paths.extend(rows)
                work.add(used)
        evidence = pl.DataFrame(paths, schema={"pair_id": pl.UInt32, "steps": pl.Int64, "open_completion": pl.Boolean,
                                             "fresh_grammar_tested": pl.Boolean}, orient="row")
        # Join the descriptors by pair identity. The process pool can return rows out of order.
        descriptors = pl.DataFrame([_composition(row) for row in founders.iter_rows(named=True)]).with_columns(
            pair_id=founders["pair_id"])
        pairs = founders.join(evidence, on="pair_id", validate="1:1").join(descriptors, on="pair_id", validate="1:1")
        k16 = pl.col("k16_rank").is_not_null()
        portfolio = pl.col("position").is_not_null()
        cert = pl.col("steps").is_not_null()
        flags = pairs.group_by("qid").agg(
            k16_count=k16.sum(), port_count=portfolio.sum(),
            k16_compatible=(k16 & pl.col("composition_reachable")).any(),
            k16_heavy_upper=pl.col("heavy_overlap_upper").filter(k16).max(),
            k16_steps=pl.col("steps").filter(k16).min(),
            k16_nonzero=(k16 & cert & pl.col("mass_resolved")).any(),
            port_spectral=(portfolio & pl.col("source").eq("spectral").fill_null(False)).any(),
            port_signed_site=(portfolio & pl.col("site_signal").fill_null(False)).any(),
            port_steps=pl.col("steps").filter(portfolio).min(),
            port_open=(portfolio & pl.col("open_completion").fill_null(False)).any(),
        )
        held = (population.select("qid", "pool").join(flags, on="qid", how="left", validate="1:1")
                .join(chosen, on="qid", how="left", validate="1:1")
                .with_columns(one_port=pl.col("qid").is_in(support["qid"].unique().implode()),
                              historical_pmi=pl.col("qid").is_in(pmi["qid"].implode())).sort("qid"))
        metrics = {}
        for (label,), q in held.group_by("pool"):
            spectral = q["k16_steps"].is_not_null()
            local = q["port_steps"].is_not_null()
            only_two = (q["port_steps"] == 2).fill_null(False)
            formula = q["formula_rank"].is_not_null()
            with_donors = (q["k16_count"] > 0).fill_null(False)
            metrics[label] = {
                "all_queries": POOLS[label], "outside_direct": len(q), "with_k16": with_donors.sum(),
                "fitted_true_formula": formula.sum(), "k16_composition_compatible": q["k16_compatible"].sum(),
                "with_donors_but_element_bound_below_80": (with_donors & (q["k16_heavy_upper"] < .8)).sum(),
                "k16_exact_one": (q["k16_steps"] == 1).sum(), "k16_exact_two_only": (q["k16_steps"] == 2).sum(),
                "k16_cert_with_fitted_formula": (spectral & formula).sum(),
                "k16_cert_with_resolvable_mass_delta": q["k16_nonzero"].sum(),
                "one_port_exact": q["one_port"].sum(),
                "one_port_outside_generic_certificate": (q["one_port"] & ~spectral).sum(),
                "actual_portfolio_has_spectral_founder": q["port_spectral"].sum(),
                "actual_portfolio_has_nonconstant_site": q["port_signed_site"].sum(),
                "portfolio_exact_one": (q["port_steps"] == 1).sum(), "portfolio_exact_two_only": only_two.sum(),
                "portfolio_exact_two_with_open_path": (only_two & q["port_open"].fill_null(False)).sum(),
                "portfolio_or_k16": (local | spectral).sum(),
                "historical_oracle_formula_pmi_exact": q["historical_pmi"].sum(),
                "pmi_adds_beyond_both": (q["historical_pmi"] & ~local & ~spectral).sum(),
            }
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        held.write_parquet(dest / "per-query.parquet")
        pairs.select("qid", "pool", "k16_rank", "position", "archived", "steps", "open_completion",
                     "composition_reachable", "mass_resolved", "heavy_overlap_upper").sort(
                         "qid", "k16_rank", "position").write_parquet(dest / "pairs.parquet")
        info = receipt.receipt(inputs | {"runner": Path(__file__),
                                        "exact_grammar": Path(__file__).with_name("c3_audit.py")},
                               {"format": FORMAT, "scope": scope.report(), "workers": work.report(), "pools": metrics,
                                "groups": {"pairs": len(pairs), "archived": pairs["archived"].sum(),
                                           "fresh_checked": pairs["fresh_grammar_tested"].sum()}})
        info["outputs"] = {path.name: receipt.file_digest(path) for path in sorted(dest.iterdir())}
        receipt.write(dest / "read.json", info)
    print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--portfolio", type=Path)
    args = parser.parse_args()
    data = args.data.resolve()
    measure(data, args.out.resolve(), args.portfolio.resolve() if args.portfolio else data / PORTFOLIO)


if __name__ == "__main__":
    main()
