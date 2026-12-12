"""Measure scaffold and edit distance on frozen C3 retrieval slates."""
from __future__ import annotations

import argparse
import multiprocessing as mp
from dataclasses import asdict
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from scripts.editsearch.c3_neighbor_inputs import C3, CAP, KEY, SEEDS, clean_inputs, read

SIZES = {"z_np": 204, "z_other": 534, "w1_c3": 470}
CUTOFFS = (1, 4, CAP)
ANCHOR = "spectral"
CLEAN_LANES = ("db_pmi", "db_spec2fp", ANCHOR, "spectral_delta")
W1_LANES = ("db_w1_historical", "db_spec2fp", ANCHOR)


def _init_worker() -> None:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def stage(data: Path, out: Path) -> None:
    from casmi.aligned.feedback_contract import require_digest
    from scripts.editsearch.c3_evolve import _sealed_directory
    from scripts.editsearch.c3_evolve_inputs import _verified_output
    from scripts.editsearch.c3_neighbor_w1 import GUARD, w1_inputs

    c3 = data / C3
    panels = c3 / "panels.json"
    manifest = c3 / "manifest.json"
    if read(manifest)["inputs"][str(panels.resolve())] != receipt.file_digest(panels):
        raise ValueError("the C3 archive does not sign the holdout policy")
    guard = _verified_output(c3, read(panels), "guard_keys.parquet")
    with usage.Scope() as scope:
        w1_q, w1_seeds, w1_binding = w1_inputs(data)
        outer = require_digest(data / GUARD / "outer-keys.parquet", w1_binding["guard"]["outer_keys"])
        blocked = pl.concat([pl.read_parquet(guard)["mkey"],
                             pl.read_parquet(outer, columns=["metric_key"])["metric_key"].rename("mkey")]).unique()
        clean_q, clean_seeds, clean_binding = clean_inputs(data, blocked)
        if w1_seeds["mkey"].is_in(blocked.implode()).any():
            raise ValueError("W1 seeds crossed the joint slate holdout")
        queries = pl.concat([clean_q, w1_q], how="diagonal_relaxed").sort(*KEY)
        if dict(queries.group_by("pool").len().iter_rows()) != SIZES or queries.select(*KEY).is_duplicated().any():
            raise ValueError("C3 neighbor staging lost a query or crossed the panel binding")
        seeds = pl.concat([clean_seeds.select(*SEEDS), w1_seeds.select(*SEEDS)], how="vertical_relaxed")
        if (seeds.join(queries.select(*KEY), on=KEY, how="anti").height or
                seeds.select(*KEY, "source", "rank").is_duplicated().any() or
                seeds.select(*KEY, "source", "mkey").is_duplicated().any() or
                not seeds["rank"].is_between(1, CAP).all() or
                not seeds["mkey"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()):
            raise ValueError("the source slates need exact unique keys, observed ranks and fixed query IDs")
        seeds = seeds.sort(*KEY, "source", "rank")
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as work:
        queries.write_parquet(work / "queries.parquet")
        seeds.write_parquet(work / "seeds.parquet")
        info = receipt.receipt({"c3": manifest, "guard": guard,
                                "clean_adapter": Path(__file__).with_name("c3_neighbor_inputs.py"),
                                "w1_adapter": Path(__file__).with_name("c3_neighbor_w1.py")},
                               {"format": "c3-neighbor-slates-v1", "cap": CAP, "clean_z": clean_binding,
                                "w1": w1_binding, "scope": scope.report()})
        info["outputs"] = {p.name: receipt.file_digest(p) for p in work.glob("*.parquet")}
        receipt.write(work / "slates.json", info)
    print(seeds.join(queries.select(*KEY, "pool"), on=KEY, validate="m:1").group_by("pool", "source").agg(
        pl.len().alias("neighbors"), pl.col("qid").n_unique().alias("queries")).sort("pool", "source"), flush=True)


def _distance_job(task: tuple) -> tuple[list[dict], list[dict], dict]:
    from casmi.absent.evolve import Parent
    from casmi.absent.neighbor_distance import compare_drawings, load_drawing
    from scripts.editsearch.c3_audit import _audit
    from scripts.editsearch.c3_evolve_witness import _witness

    truth, rows, wires, timeout = task
    paired = []
    td = load_drawing(truth["smiles"])
    source_rows = {}
    for seed in rows:
        source_rows.setdefault(seed["source"], []).append(seed)
        paired.append({**{col: seed[col] for col in (*KEY, "source", "rank", "mkey")}, "pool": truth["pool"],
                       "same_formula": seed["formula"] == truth["formula"], "edit_distance": None})
    compared, routes = {}, {}
    if td is not None:
        # The same drawing may occur in more than one independently ranked lane.
        representatives = {}
        for seed in rows:
            representatives.setdefault(seed["smiles"], seed)
        for smiles in representatives:
            drawing = load_drawing(smiles)
            if drawing is not None:
                compared[smiles] = asdict(compare_drawings(td, drawing, timeout=timeout))
        exact, _ = _audit((truth, list(representatives.values())))
        routes = {(row["source"], row["rank"]): row["distance"] for row in exact}
        for row, seed in zip(paired, rows, strict=True):
            row.update(compared.get(seed["smiles"], {}))
            rep = representatives[seed["smiles"]]
            row["edit_distance"] = routes.get((rep["source"], rep["rank"]))

    assembly_groups = dict(source_rows)
    assembly_groups["union"] = rows
    witnesses = []
    wire_by_smiles = dict(zip((seed["smiles"] for seed in rows), wires, strict=True))
    for name, donors in assembly_groups.items():
        unique = {seed["mkey"]: seed for seed in reversed(donors)}
        if len(unique) < 2:
            continue
        parents = [Parent(seed["smiles"], seed["mkey"], 0.0, wire_by_smiles[seed["smiles"]])
                   for seed in unique.values()]
        hit = _witness(parents, truth["smiles"], truth["mkey"])
        witnesses.append({**{name: truth[name] for name in (*KEY, "pool")}, "source": name,
                          "parents": len(parents), "truth_bridges": hit.truth_bridges,
                          "both_pieces": hit.both_pieces, "witnessed": bool(hit.donor_keys)})
    return paired, witnesses, usage.process()


def _summarize(queries: pl.DataFrame, pairs: pl.DataFrame, assemblies: pl.DataFrame) -> dict:
    result, paired = [], []
    populations = [(group[0], bags) for group, bags in queries.partition_by("pool", as_dict=True).items()]
    if "subset" in queries.columns:
        w1 = queries.filter(pool="w1_c3")
        populations.extend((f"w1_c3/{group[0]}", bags) for group, bags in w1.partition_by("subset", as_dict=True).items())
    for label, bags in populations:
        n = len(bags)
        rows = pairs.join(bags.select(*KEY), on=KEY, how="semi")
        sources = W1_LANES if label.startswith("w1_c3") else CLEAN_LANES
        for k in CUTOFFS:
            measured = (rows.filter(pl.col("rank") <= k).group_by("qid", "source").agg(
                pl.len().alias("n"), pl.col("mcs_truth_fraction").is_not_null().sum().alias("mcs_tested"),
                pl.col("mcs_truth_fraction").max().alias("mcs"),
                pl.col("mcs_truth_fraction_upper").max().alias("mcs_upper"),
                pl.col("mcs_jaccard").max().alias("jaccard"),
                pl.col("mcs_jaccard_upper").max().alias("jaccard_upper"),
                pl.col("mcs_canceled").fill_null(False).sum().alias("timeouts"),
                pl.col("same_formula").any().alias("same_formula"), pl.col("scaffold_match").any().alias("scaffold"),
                (pl.col("brics_atoms") >= 3).any().alias("brics"), pl.col("brics_truth_fraction").max().alias("brics_max"),
                pl.col("edit_ops").filter(~pl.col("mcs_canceled")).min().alias("mapped_ops"),
                pl.col("edit_distance").filter(pl.col("edit_distance") > 0).min().alias("certified_steps")))
            anchor = measured.filter(source=ANCHOR).drop("source")
            for source in sources:
                m = measured.filter(source=source)
                row = m.select(
                    pl.len().alias("queries_with_neighbors"), pl.col("n").sum().alias("neighbors"),
                    pl.col("mcs_tested").sum().alias("mcs_pairs"), pl.col("timeouts").sum().alias("timeouts"),
                    pl.col("mcs").median().alias("mcs_median"), pl.col("mcs_upper").median().alias("mcs_upper_median"),
                    pl.col("jaccard").median().alias("jaccard_median"),
                    pl.col("jaccard_upper").median().alias("jaccard_upper_median"),
                    pl.col("scaffold", "brics", "same_formula").sum(), pl.col("brics_max").median().alias("median_brics"),
                    (pl.col("mcs") >= .8).sum().alias("mcs_ge80"),
                    (pl.col("mcs_upper") >= .8).sum().alias("mcs_upper_ge80"),
                    *( (pl.col("mapped_ops") <= i).sum().alias(f"mapped_le{i}") for i in (1, 2, 3)),
                    (pl.col("certified_steps") == 1).sum().alias("certified_one"),
                    (pl.col("certified_steps") <= 2).sum().alias("certified_two"),
                ).row(0, named=True)
                result.append({"pool": label, "source": source, "k": k, "queries": n, **row})
                if source != ANCHOR:
                    joint = m.join(anchor, on="qid", validate="1:1", suffix="_analog")
                    paired.append({"pool": label, "source": source, "k": k, "both": len(joint), **joint.select(
                        (pl.col("mcs").is_not_null() & pl.col("mcs_analog").is_not_null()).sum().alias("both_mcs"),
                        (pl.col("mcs") - pl.col("mcs_upper_analog")).median().alias("mcs_gap_lo"),
                        (pl.col("mcs_upper") - pl.col("mcs_analog")).median().alias("mcs_gap_hi"),
                        (pl.col("jaccard") - pl.col("jaccard_upper_analog")).median().alias("jaccard_gap_lo"),
                        (pl.col("jaccard_upper") - pl.col("jaccard_analog")).median().alias("jaccard_gap_hi"),
                        (pl.col("certified_steps").is_not_null() & pl.col("certified_steps_analog").is_null()).sum().alias("edit_only_lane"),
                        (pl.col("certified_steps").is_null() & pl.col("certified_steps_analog").is_not_null()).sum().alias("edit_only_analog"),
                    ).row(0, named=True)})
    exact = pairs.filter(pl.col("edit_distance") > 0).select(*KEY).unique().with_columns(has_edit=pl.lit(True))
    assembly_report = (assemblies.join(exact, on=KEY, how="left", validate="m:1").group_by("pool", "source").agg(
        pl.len().alias("bags_with_two_parents"), pl.col("both_pieces", "witnessed").sum(),
        (pl.col("witnessed") & ~pl.col("has_edit").fill_null(False)).sum().alias("beyond_two_edits"))
        .sort("pool", "source").to_dicts())
    return {"top_k": result, "versus_spectral": paired, "bridge_assembly_top8": assembly_report}


def evaluate(data: Path, slate: Path, out: Path, timeout: int) -> None:
    from casmi.absent.evolve import prepare_parents
    from casmi.aligned.feedback_contract import require_digest
    from scripts.editsearch.c3_evolve import _sealed_directory
    from scripts.editsearch.c3_evolve_read import _truth_path
    from scripts.editsearch.c3_neighbor_w1 import w1_truths

    seal = slate / "slates.json"
    info = read(seal)
    if info["config"]["format"] != "c3-neighbor-slates-v1" or info["config"]["cap"] != CAP:
        raise ValueError("unexpected C3 slate format")
    require_digest(data / C3 / "manifest.json", info["inputs"]["c3"])
    queries = pl.read_parquet(require_digest(slate / "queries.parquet", info["outputs"]["queries.parquet"]))
    seeds = pl.read_parquet(require_digest(slate / "seeds.parquet", info["outputs"]["seeds.parquet"]))
    c3 = _truth_path(data / C3)
    clean_truths = pl.read_parquet(c3).filter(panel="clean_z").select(*KEY, "pool", "smiles", "mkey", "formula")
    w1 = w1_truths(data, queries.filter(panel="w1"), binding=info["config"]["w1"])
    truths = pl.concat([clean_truths, w1.select(clean_truths.columns)], how="vertical_relaxed").sort(*KEY)
    if not queries.select(*KEY, "pool").sort(*KEY).equals(truths.select(*KEY, "pool")):
        raise ValueError("sealed query IDs and late labels differ")
    matches = seeds.join(truths.select("mkey").unique(), on="mkey", how="semi")
    if matches.height:
        raise ValueError(f"the nominated seed slate admits {matches.height} held truth keys")
    grouped = {key: rows.to_dicts() for key, rows in seeds.partition_by(*KEY, as_dict=True).items()}
    with usage.Scope() as scope:
        workers = min(grant(), 4)
        wire = prepare_parents(seeds["smiles"].unique().to_list(), min(workers, 2))
        tasks = ((truth, batch, [wire[seed["smiles"]] for seed in batch], timeout)
                 for truth in truths.iter_rows(named=True)
                 if (batch := grouped.get((truth["panel"], truth["qid"]))))
        stats = usage.Workers()
        pairs, witnesses = [], []
        with mp.get_context("forkserver").Pool(workers, initializer=_init_worker) as pool:
            for rows, bridge, used in pool.imap_unordered(_distance_job, tasks, chunksize=1):
                pairs.extend(rows)
                witnesses.extend(bridge)
                stats.add(used)
        pairs = pl.DataFrame(pairs, infer_schema_length=None).sort(*KEY, "source", "rank")
        witnesses = pl.DataFrame(witnesses, infer_schema_length=None).sort(*KEY, "source")
        report = _summarize(queries, pairs, witnesses)
    report.update(scope=scope.report(), workers=stats.report(), mcs_timeout_s=timeout,
                  interpretation="Atom-max strict connected MCS bounds, mapped operation proxies and certified ≤2 edits")
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as work:
        pairs.write_parquet(work / "pairs.parquet")
        witnesses.write_parquet(work / "assemblies.parquet")
        done = receipt.receipt({"slates": seal, "c3_truths": c3,
                                "distance": Path(__file__).resolve().parents[2] / "src/casmi/models/absent/neighbor_distance.py"}, report)
        done["outputs"] = {path.name: receipt.file_digest(path) for path in work.glob("*.parquet")}
        receipt.write(work / "read.json", done)
    print(pl.DataFrame(report["top_k"]).filter(k=CAP).select(
        "pool", "source", "queries", "queries_with_neighbors", "mcs_median", "jaccard_median", "scaffold",
        "brics", "mapped_le3", "certified_two"), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    sub = p.add_subparsers(dest="step", required=True)
    for step in ("stage", "read"):
        parser = sub.add_parser(step)
        parser.add_argument("--out", type=Path, required=True)
        if step == "read":
            parser.add_argument("--slates", type=Path, required=True)
            parser.add_argument("--timeout", type=int, default=1)
    a = p.parse_args()
    if a.step == "stage":
        stage(a.data.resolve(), a.out)
    else:
        if a.timeout < 1:
            p.error("the MCS timeout must be a positive whole number of seconds")
        evaluate(a.data.resolve(), a.slates, a.out, a.timeout)


if __name__ == "__main__":
    main()
